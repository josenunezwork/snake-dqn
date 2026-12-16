"""Options, constants, and stage records shared by the ``research.v3_ppo.prepare`` modules.

This module is Mac-side only: it is not part of the source inventory shipped to Colab
(see ``research.v3_ppo.prepare.runtime_source_paths``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research.v3_ppo.arena_eval import (
    DEFAULT_H2H_MASS_BIN_TICKS,
    DEFAULT_LONG_GAME_WORLD_AGE_BINS,
)
from research.v3_ppo.config import FullExportMode, NetSize, OpponentPolicy, V3PPOConfig
from research.v3_ppo.ruler import (
    DEFAULT_RULER_ROLLOUT_LEN,
    DEFAULT_RULER_TIMED_UPDATES,
    DEFAULT_RULER_WARMUP_UPDATES,
)

# CLI description (``--help``); kept identical to the historical ``prepare.py`` docstring.
PREPARE_DESCRIPTION = (
    "Prepare Game V3.1 PPO Colab CLI packets (`canary`, `ruler`, `train`, and `eval` modes)."
)

FAMILY_SCRIPT = "research/v3_ppo/job.sh"
FAMILY_PACKAGE = "research/v3_ppo"
REQUIREMENTS_RELPATH = "research/v3_ppo/requirements.txt"

PREPARE_MODES: tuple[str, ...] = ("canary", "ruler", "train", "eval")
UNLIMITED_HOURS_TOTAL_UPDATES: int = 1_000_000_000
EVAL_DEFAULT_SESSION_MINUTES: float = 60.0
EVAL_TIMING_SAFETY_FACTOR: float = 1.5
EVAL_RAW_UPLOAD_AUTO_STRIP_THRESHOLD_BYTES: int = 150 * 1024 * 1024
PRIOR_KINDS: tuple[str, ...] = (
    "auto",
    "checkpoint",
    "ruler_cells",
    "eval_pairs",
    "eval_candidates",
)
VERIFIED_LEDGER_RELPATH = "inputs/verified-ledger.json"


@dataclass(frozen=True)
class PreparePacketOptions:
    """Single options specification driving all stages of ``prepare_v3_ppo_packet``."""

    packet_dir: Path
    commit: str = "HEAD"
    mode: str = "canary"
    gpu: str = "L4"
    hours: float = 2.0
    expected_steps_per_sec: float | None = None
    net_size: NetSize | None = None
    num_envs: int | None = None
    num_snakes: int | None = None
    arena_radius: float | None = None
    learner_slots: int | None = None
    opponent_policy: OpponentPolicy | None = None
    rollout_len: int | None = None
    ruler_envs: str | None = None
    ruler_nets: str | None = None
    ruler_learners: str | None = None
    ruler_rollout_len: int = DEFAULT_RULER_ROLLOUT_LEN
    ruler_warmup_updates: int = DEFAULT_RULER_WARMUP_UPDATES
    ruler_timed_updates: int = DEFAULT_RULER_TIMED_UPDATES
    ruler_base_minutes: float | None = None
    amp: bool | None = None
    use_channels_last: bool | None = None
    fast_learner_ops: bool | None = None
    include_fp32: bool = False
    compile_model: bool | None = None
    full_exports: FullExportMode | None = None
    max_periodic_full_exports: int | None = None
    light_resume_margin_minutes: float | None = None
    eval_estimated_seconds: float | None = None
    eval_every_minutes: float | None = None
    eval_every_updates: int | None = None
    eval_envs: int | None = None
    eval_ticks: int | None = None
    eval_opponents: str | None = None
    eval_mode: str | None = None
    eval_policies: tuple[Path, ...] = ()
    eval_round_robin: tuple[Path, ...] = ()
    eval_candidates: tuple[Path, ...] = ()
    eval_references: tuple[Path, ...] = ()
    eval_labels: tuple[str, ...] | None = None
    eval_reference_labels: tuple[str, ...] | None = None
    anchor_pool: str | None = None
    anchor_seed_bank: str | None = None
    anchor_scripted: str | None = None
    anchor_worlds: int | None = None
    anchor_learner_slots: int | None = None
    anchor_seed: int | None = None
    anchor_temperature: float | None = None
    anchor_temperatures: str | Sequence[float | int | str] | None = None
    anchor_reference_temperature: float | None = None
    anchor_headline_metric: str | None = None
    anchor_telemetry: bool = False
    eval_mode_options: str | None = None
    eval_burnin_ticks: int | None = None
    eval_window_ticks: int | None = None
    eval_mass_bin_ticks: int = DEFAULT_H2H_MASS_BIN_TICKS
    eval_world_age_bins: int = DEFAULT_LONG_GAME_WORLD_AGE_BINS
    eval_seed: int | None = None
    eval_greedy: bool = False
    eval_sequential_pairs: bool = False
    eval_max_pairs_per_batch: int | None = None
    assume_ms_per_tick: float | None = None
    eval_session_minutes: float = EVAL_DEFAULT_SESSION_MINUTES
    eval_weights_only: str = "true"  # "true" | "auto" | "false"
    eval_trunk_bf16: bool = False  # stage autocast-cast trunk tensors as bf16 (opt-in)
    output_dir: Path | None = None
    prior_output_dir: Path | None = None
    prior_kind: str = "auto"
    prior_weights_only: bool = False  # stage only the prior's weights; fresh optimizer (opt-in)
    canary_receipt: Path | None = None
    allow_missing_canary_receipt: bool = False
    retained_canary_handoff: bool = False
    validate_options_only: bool = False
    ppo_config: V3PPOConfig | None = None
    recipe_json: str | Path | None = None
    recipe_overrides: Mapping[str, Any] | None = None
    allow_recipe_change: bool = False
    explicit_total_updates: bool = False
    explicit_eval_estimated_seconds: bool = False
    measured_packed_bytes_per_world: int | None = None
    measured_checkpoint_bytes: int | None = None
    historical_pool: tuple[Path, ...] = ()
    historical_pool_trunk_bf16: bool = False  # stage the pool's trunk tensors as bf16 (opt-in)
    log_update_times: bool = False
    attempt: str = "attempt-01"
    allow_unmerged_commit: bool = False
    obs_ttv_channels: bool | None = None
    obs_ttv_horizon: int | None = None
    obs_s16_corpse_lut_fix: bool | None = None
    obs_enemy_head_visibility: bool | None = None
    obs_warm_start_adapter: bool | None = None

    @property
    def has_eval_inputs(self) -> bool:
        """Whether any eval checkpoint source (policies, round-robin, candidates) was given."""
        return bool(self.eval_policies or self.eval_round_robin or self.eval_candidates)

    @property
    def wants_anchor(self) -> bool:
        """Whether the request selects anchor evaluation (explicitly or via ``--candidates``)."""
        return self.eval_mode == "anchor" or (self.eval_mode is None and bool(self.eval_candidates))


@dataclass(frozen=True)
class _PriorSpec:
    """Resolved prior continuation artifact (checkpoint, ruler cells, eval pairs, or candidates)."""

    kind: str  # "none" | "checkpoint" | "ruler_cells" | "eval_pairs" | "eval_candidates"
    prior_dir: Path | None = None
    chosen_checkpoint: dict[str, Any] | None = None
    staged_base_cfg: V3PPOConfig | None = None
    ruler_cell_paths: tuple[Path, ...] = ()
    eval_pair_paths: tuple[Path, ...] = ()
    eval_candidate_paths: tuple[Path, ...] = ()
    # ``--prior-weights-only``: derived LIGHT bytes staged instead of the prior file.
    weights_only_bytes: bytes | None = None
    weights_only_source: dict[str, Any] | None = None


@dataclass(frozen=True)
class _ValidatedPacketContext:
    """Validated packet metadata produced by ``_stage_validate_options``."""

    pkt_dir: Path
    out_path: Path
    gpu_norm: str
    gpu_slug: str
    resolved_commit: str
    source_paths: list[str]
    prior: _PriorSpec
    canary_block: dict[str, Any] | None
    canary_eval_metrics: dict[str, Any] | None
    canary_eval_smoke: dict[str, Any] | None = None
    historical_pool_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class _SizedModePlan:
    """Mode-specific configuration, timing, and validated VRAM budget."""

    job_id: str
    est_minutes: float
    timeout_minutes: float
    base_sec: float
    eff_sec: float
    max_wall_sec_int: int
    extra_env: dict[str, str]
    required_exports: list[str]
    resume_fields: dict[str, Any]
    canary_block: dict[str, Any] | None
    train_cfg: V3PPOConfig | None = None
    training_plan: dict[str, Any] | None = None
    memory_estimate: dict[str, Any] | None = None
    wall_headroom: dict[str, Any] | None = None
    wall_headroom_by_mode: dict[FullExportMode, dict[str, Any]] | None = None
    recipe_overrides: dict[str, Any] | None = None
    recipe_change: dict[str, Any] | None = None
    minibatch_remainder: dict[str, Any] | None = None
    eval_plan: dict[str, Any] | None = None
    eval_policy_specs: tuple[dict[str, Any], ...] = ()
    anchor_ledger_spec: dict[str, Any] | None = None
    anchor_capacity: dict[str, Any] | None = None


@dataclass(frozen=True)
class _CappedModePlan:
    """Mode plan augmented with validated per-file and session checkpoint export caps."""

    sized: _SizedModePlan
    extra_env: dict[str, str]
    max_export_bytes: int
    checkpoint_export_caps: dict[str, Any] | None = None


@dataclass(frozen=True)
class _StagedInputs:
    """Staged input files, ledger, and post-staging per-file export cap."""

    inputs_list: list[dict[str, str]]
    ledger: dict[str, Any]
    max_export_bytes: int


def _on_by_default(flag: bool | None) -> bool:
    """Resolve a tri-state CLI flag whose unset (``None``) value means enabled.

    Args:
        flag: ``True``/``False`` when given explicitly, ``None`` when left at the default.

    Returns:
        ``True`` when unset, else ``bool(flag)``.
    """
    return True if flag is None else bool(flag)


def _resume_block(unit_kind: str) -> dict[str, Any]:
    """Build the standard resume-by-default manifest block for ``unit_kind`` units.

    Args:
        unit_kind: Ledger unit kind (``"checkpoint"`` for train, ``"eval_unit"`` for eval).

    Returns:
        ``{"resume": {...}}`` with the verified-ledger path, skip flag, and 2 blind retries.
    """
    return {
        "resume": {
            "unit_kind": unit_kind,
            "ledger_path": VERIFIED_LEDGER_RELPATH,
            "skip_verified": True,
            "max_outcome_blind_retries": 2,
        }
    }
