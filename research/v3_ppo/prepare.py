"""Prepare Game V3.1 PPO Colab CLI packets (`canary`, `ruler`, `train`, and `eval` modes).

Entry point: ``python -m research.v3_ppo.prepare``. This module binds the packet to the
repository (``ROOT``, the pinned commit and its shipped source inventory) and runs the five
stages; the stages live in sibling modules, all Mac-side only and never shipped to Colab:

* ``prepare_options`` -- ``PreparePacketOptions``, constants, and the stage records.
* ``prepare_cli`` -- argument parser and ``options_from_cli_args``.
* ``prepare_prior`` -- verified prior-run units and canary-receipt metrics.
* ``prepare_sizing`` -- stage 2 canary/ruler/train sizing and stage 3 export caps/headroom.
* ``prepare_eval`` / ``prepare_anchor`` / ``prepare_upload`` -- eval sizing, the anchor
  capacity model, and upload-time estimates.
* ``prepare_packet`` -- stage 4 input staging/ledger and stage 5 manifest/summary.

Every name these modules define is re-exported here, so existing
``from research.v3_ppo.prepare import ...`` imports keep working. Tests may rebind
``prepare.ROOT``; it is read from this module on every call.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research.arena_ppo.prepare import (
    SUPPORTED_GPUS,
    _build_canary_receipt_binding,
    re_safe_attempt,
)
from research.v3_ppo.anchor_eval import parse_anchor_scripted_opponents
from research.v3_ppo.arena_eval import (
    DEFAULT_EVAL_SEED,
    DEFAULT_H2H_MASS_BIN_TICKS,
    DEFAULT_LONG_GAME_WORLD_AGE_BINS,
)
from research.v3_ppo.config import (
    FullExportMode,
    NetSize,
    OpponentPolicy,
    V3PPOConfig,
    get_net_preset,
    parse_opponent_policies,
    parse_recipe_overrides,
    resolve_full_export_settings,
)
from research.v3_ppo.prepare_anchor import (
    EVAL_SESSION_OVERHEAD_SECONDS,
    _compute_anchor_capacity_summary,
    _count_fitting_anchor_candidates,
    _estimate_anchor_ms_per_tick,
    _largest_net_size,
    _print_anchor_capacity_stderr,
)
from research.v3_ppo.prepare_cli import build_arg_parser, options_from_cli_args
from research.v3_ppo.prepare_eval import (
    _load_and_validate_checkpoint_records,
    _resolve_and_validate_eval_layout,
    _resolve_eval_policy_specs,
    _size_eval_mode,
)
from research.v3_ppo.prepare_options import (
    EVAL_DEFAULT_SESSION_MINUTES,
    EVAL_RAW_UPLOAD_AUTO_STRIP_THRESHOLD_BYTES,
    EVAL_TIMING_SAFETY_FACTOR,
    FAMILY_PACKAGE,
    FAMILY_SCRIPT,
    PREPARE_MODES,
    REQUIREMENTS_RELPATH,
    UNLIMITED_HOURS_TOTAL_UPDATES,
    PreparePacketOptions,
    _CappedModePlan,
    _PriorSpec,
    _SizedModePlan,
    _StagedInputs,
    _ValidatedPacketContext,
)
from research.v3_ppo.prepare_packet import _stage_inputs, _stage_write_manifest
from research.v3_ppo.prepare_prior import (
    _check_foreign_checkpoints,
    _detect_prior_kind,
    _extract_canary_eval_metrics,
    _extract_canary_eval_smoke_metrics,
    _find_verified_prior_cells,
    _find_verified_prior_eval_candidates,
    _find_verified_prior_eval_pairs,
    _resolve_prior_spec,
    _resolve_verified_prior_checkpoint,
)
from research.v3_ppo.prepare_sizing import (
    _DEFAULT_TRAIN_EVAL_CFG,
    _resolve_measured_world_bytes,
    _scale_train_canary_eval_wall_seconds,
    _size_canary_mode,
    _size_ruler_mode,
    _size_train_mode,
    _stage_export_caps,
    _stage_size_and_memory_checks,
    _train_eval_cost_scale_vs_default,
    build_training_plan,
)
from research.v3_ppo.prepare_upload import (
    _compute_eval_bundle_fitting_policies,
    _est_compressed_policy_bytes,
    _estimate_eval_packet_upload,
)
from research.v3_ppo.ruler import (
    DEFAULT_RULER_ROLLOUT_LEN,
    DEFAULT_RULER_TIMED_UPDATES,
    DEFAULT_RULER_WARMUP_UPDATES,
    _parse_nets_csv,
)

__all__ = [
    # Public API.
    "ROOT",
    "FAMILY_SCRIPT",
    "FAMILY_PACKAGE",
    "REQUIREMENTS_RELPATH",
    "PREPARE_MODES",
    "UNLIMITED_HOURS_TOTAL_UPDATES",
    "EVAL_DEFAULT_SESSION_MINUTES",
    "EVAL_TIMING_SAFETY_FACTOR",
    "EVAL_RAW_UPLOAD_AUTO_STRIP_THRESHOLD_BYTES",
    "PreparePacketOptions",
    "runtime_source_paths",
    "build_training_plan",
    "prepare_packet_from_options",
    "prepare_v3_ppo_packet",
    "build_arg_parser",
    "options_from_cli_args",
    "main",
    # Stage records and helpers historically defined in this module (re-exported).
    "_PriorSpec",
    "_ValidatedPacketContext",
    "_SizedModePlan",
    "_CappedModePlan",
    "_StagedInputs",
    "_check_foreign_checkpoints",
    "_resolve_verified_prior_checkpoint",
    "_find_verified_prior_cells",
    "_find_verified_prior_eval_pairs",
    "_find_verified_prior_eval_candidates",
    "_detect_prior_kind",
    "_resolve_prior_spec",
    "_extract_canary_eval_metrics",
    "_extract_canary_eval_smoke_metrics",
    "_stage_validate_options",
    "_size_canary_mode",
    "_size_ruler_mode",
    "_resolve_measured_world_bytes",
    "_DEFAULT_TRAIN_EVAL_CFG",
    "_train_eval_cost_scale_vs_default",
    "_scale_train_canary_eval_wall_seconds",
    "_size_train_mode",
    "_load_and_validate_checkpoint_records",
    "_resolve_eval_policy_specs",
    "_estimate_anchor_ms_per_tick",
    "_est_compressed_policy_bytes",
    "_count_fitting_anchor_candidates",
    "_compute_anchor_capacity_summary",
    "_print_anchor_capacity_stderr",
    "_resolve_and_validate_eval_layout",
    "_size_eval_mode",
    "_stage_size_and_memory_checks",
    "_stage_export_caps",
    "_stage_inputs",
    "_estimate_eval_packet_upload",
    "_compute_eval_bundle_fitting_policies",
    "_stage_write_manifest",
    # New shared names.
    "EVAL_SESSION_OVERHEAD_SECONDS",
    "_largest_net_size",
]

ROOT = Path(__file__).resolve().parents[2]

# research/v3_ppo files shipped to the Colab runtime. The prepare*.py modules are Mac-only
# and deliberately absent.
_SHIPPED_ARENA_RUNTIME_NAMES = frozenset({"__init__.py", "runtime.py"})
_SHIPPED_GAME_V3_NAMES = frozenset(
    {"__init__.py", "config.py", "rng.py", "sim.py", "reference.py", "obs.py", "scripted.py"}
)
_SHIPPED_V3_PPO_NAMES = frozenset(
    {
        "__init__.py",
        "anchor_eval.py",
        "arena_eval.py",
        "buffer.py",
        "checkpoint_io.py",
        "config.py",
        "eval.py",
        "exports.py",
        "job.py",
        "job.sh",
        "net.py",
        "ppo.py",
        "requirements.txt",
        "resume.py",
        "ruler.py",
        "scripted_opponents.py",
        "trainer.py",
    }
)
# Shipped v3_ppo files a pinned commit may lack (older commits); checked per mode instead.
_OPTIONAL_V3_PPO_NAMES = frozenset({"anchor_eval.py", "arena_eval.py", "scripted_opponents.py"})
_HARDER_SCRIPTED_OPPONENTS = ("head_evader", "cut_off")


def runtime_source_paths(commit: str) -> list[str]:
    """Return minimal hash-bound source inventory shipped to the Colab CLI runtime.

    Ships ONLY ``research/arena_ppo/{__init__,runtime}.py``, ``research/game_v3``, and
    ``research/v3_ppo`` — zero modules from the legacy grid simulator or observation layout.

    Args:
        commit: Pinned commit whose tracked files are listed (via ``git ls-tree`` in ``ROOT``).

    Returns:
        Sorted repo-relative paths of the shipped files present at ``commit``.

    Raises:
        ValueError: ``commit`` lacks a required core runtime file.
    """
    tracked = sorted(
        set(
            subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", commit, "research"],
                cwd=ROOT,
                text=True,
            ).splitlines()
        )
    )
    shipped_by_dir = {
        "research/arena_ppo": _SHIPPED_ARENA_RUNTIME_NAMES,
        "research/game_v3": _SHIPPED_GAME_V3_NAMES,
        "research/v3_ppo": _SHIPPED_V3_PPO_NAMES,
    }
    selected = [
        name
        for name in tracked
        if name == "research/__init__.py"
        or Path(name).name in shipped_by_dir.get(Path(name).parent.as_posix(), frozenset())
    ]
    required_relpaths = (
        "research/arena_ppo/__init__.py",
        "research/arena_ppo/runtime.py",
        *(f"research/game_v3/{req}" for req in sorted(_SHIPPED_GAME_V3_NAMES)),
        *(
            f"research/v3_ppo/{req}"
            for req in sorted(_SHIPPED_V3_PPO_NAMES - _OPTIONAL_V3_PPO_NAMES)
        ),
    )
    missing_core = sorted(req for req in required_relpaths if req not in selected)
    if missing_core:
        raise ValueError(
            f"Pinned commit {commit} is missing required v3_ppo runtime files: {missing_core}"
        )
    return selected


def _resolve_pinned_commit(commit: str, *, allow_unmerged_commit: bool) -> str:
    """Resolve ``commit`` in ``ROOT`` and require it to be merged (or local with the opt-in).

    Args:
        commit: Commit-ish to pin.
        allow_unmerged_commit: Also accept ancestors of ``HEAD``, not only ``origin/main``.

    Returns:
        The full commit sha.

    Raises:
        ValueError: The commit is not an ancestor of an allowed ref.
    """
    resolved_commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    allowed_refs = ("HEAD", "origin/main") if allow_unmerged_commit else ("origin/main",)
    if not any(
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", resolved_commit, ref],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).returncode
        == 0
        for ref in allowed_refs
    ):
        raise ValueError(
            f"Refusing to prepare packet from unmerged commit {resolved_commit}: "
            f"commit is not an ancestor of {' or '.join(allowed_refs)}"
        )
    return resolved_commit


def _check_pinned_eval_sources(
    opts: PreparePacketOptions,
    resolved_commit: str,
    source_paths: Sequence[str],
) -> None:
    """Require the optional eval/scripted-opponent modules the request needs at the commit.

    Args:
        opts: Packet options.
        resolved_commit: Pinned commit sha (for messages).
        source_paths: Shipped inventory at the commit.

    Raises:
        ValueError: ``arena_eval.py``, ``anchor_eval.py`` or ``scripted_opponents.py`` is
            needed but missing.
    """
    if (
        opts.mode == "eval" or (opts.mode == "canary" and opts.has_eval_inputs)
    ) and "research/v3_ppo/arena_eval.py" not in source_paths:
        raise ValueError(
            f"Pinned commit {resolved_commit} is missing research/v3_ppo/arena_eval.py "
            "required for --mode eval"
        )
    if opts.wants_anchor and "research/v3_ppo/anchor_eval.py" not in source_paths:
        raise ValueError(
            f"Pinned commit {resolved_commit} is missing research/v3_ppo/anchor_eval.py "
            "required for --eval-mode anchor"
        )
    wants_harder_scripted = (
        opts.opponent_policy in _HARDER_SCRIPTED_OPPONENTS
        or (
            opts.eval_opponents is not None
            and any(
                op in _HARDER_SCRIPTED_OPPONENTS
                for op in parse_opponent_policies(opts.eval_opponents)
            )
        )
        or (
            opts.wants_anchor
            and any(
                op in _HARDER_SCRIPTED_OPPONENTS
                for op in parse_anchor_scripted_opponents(opts.anchor_scripted)
            )
        )
    )
    if wants_harder_scripted and "research/v3_ppo/scripted_opponents.py" not in source_paths:
        raise ValueError(
            f"Pinned commit {resolved_commit} is missing research/v3_ppo/scripted_opponents.py "
            "required for head_evader / cut_off scripted opponents"
        )


def _stage_validate_options(opts: PreparePacketOptions) -> _ValidatedPacketContext:
    """Stage 1: Validate mode/GPU/commit/paths/canary-receipt and resolve prior artifacts.

    Args:
        opts: Packet options.

    Returns:
        The validated context (paths, GPU, pinned commit and inventory, prior, canary).

    Raises:
        ValueError: Invalid option combination, unmerged commit, or missing runtime file.
        FileExistsError: The packet or output directory already exists.
    """
    if opts.mode not in PREPARE_MODES:
        raise ValueError(f"mode must be one of {PREPARE_MODES}, got {opts.mode!r}")
    gpu_norm = str(opts.gpu).strip().upper()
    if gpu_norm not in SUPPORTED_GPUS:
        raise ValueError(f"gpu must be one of {SUPPORTED_GPUS} (T4 unsupported), got {opts.gpu!r}")
    if not re_safe_attempt(opts.attempt):
        raise ValueError(f"Invalid attempt slug {opts.attempt!r}")
    if opts.net_size is not None:
        get_net_preset(opts.net_size)
    if opts.ruler_nets is not None:
        _parse_nets_csv(opts.ruler_nets)
    if opts.full_exports is not None or opts.max_periodic_full_exports is not None:
        resolve_full_export_settings(opts.full_exports, opts.max_periodic_full_exports)
    if (opts.recipe_json is not None or opts.recipe_overrides is not None) and opts.mode != "train":
        raise ValueError(f"--recipe-json is only supported in --mode train, got --mode {opts.mode}")
    if opts.allow_recipe_change and opts.mode != "train":
        raise ValueError(
            f"--allow-recipe-change is only supported in --mode train, got --mode {opts.mode}"
        )
    if opts.recipe_overrides is not None:
        parse_recipe_overrides(opts.recipe_overrides, source_label="recipe_overrides")
    if opts.recipe_json is not None:
        parse_recipe_overrides(opts.recipe_json, source_label="--recipe-json")
    if opts.mode == "canary" and opts.canary_receipt is not None:
        raise ValueError("canary mode produces a canary receipt and cannot bind --canary-receipt")
    if (
        opts.mode in ("ruler", "train", "eval")
        and opts.canary_receipt is None
        and not opts.allow_missing_canary_receipt
    ):
        raise ValueError(
            f"--mode {opts.mode} requires canary_receipt <path/to/receipt.json> "
            "(pass allow_missing_canary_receipt=True only for offline schema inspection)"
        )

    resolved_commit = _resolve_pinned_commit(
        opts.commit, allow_unmerged_commit=opts.allow_unmerged_commit
    )
    source_paths = runtime_source_paths(resolved_commit)
    _check_pinned_eval_sources(opts, resolved_commit, source_paths)

    gpu_slug = gpu_norm.lower()
    raw_out_dir = opts.output_dir
    if raw_out_dir is None:
        raw_out_dir = (
            ROOT.parent
            / "snake-dqn-artifacts"
            / "big-lever"
            / "exp"
            / "argon-20261026"
            / f"v3-ppo-{opts.mode}-{gpu_slug}-{opts.attempt}"
            / "output"
        )
    out_path = Path(raw_out_dir).resolve()
    if out_path.exists():
        raise FileExistsError(f"output_dir must be a fresh non-existent directory: {out_path}")

    pkt_dir = Path(opts.packet_dir).resolve()
    if pkt_dir.exists():
        raise FileExistsError(f"packet_dir must be a fresh non-existent directory: {pkt_dir}")

    prior = _resolve_prior_spec(opts)
    if opts.allow_recipe_change and prior.kind != "checkpoint":
        raise ValueError(
            "--allow-recipe-change requires a prior checkpoint continuation "
            "(--prior-output-dir containing a verified checkpoint)"
        )

    canary_block: dict[str, Any] | None = None
    canary_eval_metrics: dict[str, Any] | None = None
    canary_eval_smoke: dict[str, Any] | None = None
    if opts.mode == "canary":
        canary_block = {
            "schema": "colab-family-canary/v1",
            "mode": "probe",
            "family": FAMILY_SCRIPT,
        }
    elif opts.canary_receipt is not None:
        canary_block = _build_canary_receipt_binding(opts.canary_receipt, gpu_norm)
        if opts.mode == "train":
            canary_eval_metrics = _extract_canary_eval_metrics(opts.canary_receipt)
        elif opts.mode == "eval":
            canary_eval_smoke = _extract_canary_eval_smoke_metrics(opts.canary_receipt)

    return _ValidatedPacketContext(
        pkt_dir=pkt_dir,
        out_path=out_path,
        gpu_norm=gpu_norm,
        gpu_slug=gpu_slug,
        resolved_commit=resolved_commit,
        source_paths=source_paths,
        prior=prior,
        canary_block=canary_block,
        canary_eval_metrics=canary_eval_metrics,
        canary_eval_smoke=canary_eval_smoke,
    )


def prepare_packet_from_options(opts: PreparePacketOptions) -> dict[str, Any]:
    """Execute all five packet preparation stages on a ``PreparePacketOptions`` instance.

    Args:
        opts: Packet options.

    Returns:
        The packet summary (paths, manifest sha256, sizing records).
    """
    ctx = _stage_validate_options(opts)
    sized = _stage_size_and_memory_checks(opts, ctx)
    capped = _stage_export_caps(opts, ctx, sized)

    pkt_dir = ctx.pkt_dir
    pkt_dir.mkdir(parents=True, exist_ok=False)
    try:
        staged = _stage_inputs(ctx, capped, pkt_dir)
        return _stage_write_manifest(opts, ctx, capped, staged, pkt_dir, root=ROOT)
    except BaseException:
        shutil.rmtree(pkt_dir, ignore_errors=True)
        raise


def _optional_path(value: Path | str | None) -> Path | None:
    """Return ``Path(value)``, or ``None`` when ``value`` is ``None``."""
    return Path(value) if value is not None else None


def prepare_v3_ppo_packet(
    packet_dir: Path | str,
    *,
    commit: str = "HEAD",
    mode: str = "canary",
    gpu: str = "L4",
    hours: float = 2.0,
    expected_steps_per_sec: float | None = None,
    net_size: NetSize | None = None,
    num_envs: int | None = None,
    num_snakes: int | None = None,
    arena_radius: float | None = None,
    learner_slots: int | None = None,
    opponent_policy: OpponentPolicy | None = None,
    rollout_len: int | None = None,
    ruler_envs: str | None = None,
    ruler_nets: str | None = None,
    ruler_learners: str | None = None,
    ruler_rollout_len: int = DEFAULT_RULER_ROLLOUT_LEN,
    ruler_warmup_updates: int = DEFAULT_RULER_WARMUP_UPDATES,
    ruler_timed_updates: int = DEFAULT_RULER_TIMED_UPDATES,
    ruler_base_minutes: float | None = None,
    amp: bool | None = None,
    use_channels_last: bool | None = None,
    fast_learner_ops: bool | None = None,
    include_fp32: bool = False,
    compile_model: bool = False,
    full_exports: FullExportMode | None = None,
    max_periodic_full_exports: int | None = None,
    light_resume_margin_minutes: float | None = None,
    eval_estimated_seconds: float | None = None,
    eval_every_minutes: float | None = None,
    eval_every_updates: int | None = None,
    eval_envs: int | None = None,
    eval_ticks: int | None = None,
    eval_opponents: str | None = None,
    eval_mode: str | None = None,
    eval_policies: Sequence[Path | str] = (),
    eval_round_robin: Sequence[Path | str] = (),
    eval_candidates: Sequence[Path | str] = (),
    eval_references: Sequence[Path | str] = (),
    eval_labels: Sequence[str] | None = None,
    eval_reference_labels: Sequence[str] | None = None,
    anchor_scripted: str | None = None,
    eval_burnin_ticks: int | None = None,
    eval_window_ticks: int | None = None,
    eval_mass_bin_ticks: int = DEFAULT_H2H_MASS_BIN_TICKS,
    eval_world_age_bins: int = DEFAULT_LONG_GAME_WORLD_AGE_BINS,
    eval_seed: int = DEFAULT_EVAL_SEED,
    eval_greedy: bool = False,
    eval_sequential_pairs: bool = False,
    eval_max_pairs_per_batch: int | None = None,
    assume_ms_per_tick: float | None = None,
    eval_session_minutes: float = EVAL_DEFAULT_SESSION_MINUTES,
    eval_weights_only: str = "true",
    output_dir: Path | str | None = None,
    prior_output_dir: Path | str | None = None,
    prior_kind: str = "auto",
    canary_receipt: Path | str | None = None,
    allow_missing_canary_receipt: bool = False,
    ppo_config: V3PPOConfig | None = None,
    recipe_json: str | Path | None = None,
    recipe_overrides: Mapping[str, Any] | None = None,
    allow_recipe_change: bool = False,
    explicit_total_updates: bool = False,
    explicit_eval_estimated_seconds: bool = False,
    measured_packed_bytes_per_world: int | None = None,
    measured_checkpoint_bytes: int | None = None,
    attempt: str = "attempt-01",
    allow_unmerged_commit: bool = False,
) -> dict[str, Any]:
    """Prepare a Colab CLI packet for Game V3.1 PPO (`canary`, `ruler`, `train`, or `eval`).

    Refuses configurations whose estimated VRAM exceeds the target GPU memory budget (`22 GB` L4,
    `40 GB` A100, `80 GB` H100) OR whose single-world/per-file/total-session checkpoint exports
    exceed calibrated shard (`256 MiB` default), supervisor (`2 GiB`/file), or session export caps
    (`12 GiB` L4, `24 GiB` A100, `40 GiB` H100).

    Every keyword maps 1:1 onto the ``PreparePacketOptions`` field of the same name; path and
    sequence arguments are normalised to ``Path`` / tuples.

    Returns:
        The packet summary (see ``prepare_packet_from_options``).
    """
    params = dict(locals())
    params.update(
        packet_dir=Path(packet_dir),
        eval_policies=tuple(Path(p) for p in eval_policies),
        eval_round_robin=tuple(Path(p) for p in eval_round_robin),
        eval_candidates=tuple(Path(p) for p in eval_candidates),
        eval_references=tuple(Path(p) for p in eval_references),
        eval_labels=tuple(eval_labels) if eval_labels is not None else None,
        eval_reference_labels=(
            tuple(eval_reference_labels) if eval_reference_labels is not None else None
        ),
        output_dir=_optional_path(output_dir),
        prior_output_dir=_optional_path(prior_output_dir),
        canary_receipt=_optional_path(canary_receipt),
    )
    return prepare_packet_from_options(PreparePacketOptions(**params))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m research.v3_ppo.prepare``.

    Args:
        argv: Arguments (default ``sys.argv[1:]``).

    Returns:
        ``0`` on success; failures raise (exit 1) or exit 2 via ``argparse``.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    opts = options_from_cli_args(args, parser)
    info = prepare_packet_from_options(opts)
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
