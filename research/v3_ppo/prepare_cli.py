"""Command-line parsing for ``python -m research.v3_ppo.prepare``.

``build_arg_parser`` defines every flag; ``options_from_cli_args`` turns parsed arguments into
``PreparePacketOptions``. Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.v3_ppo.anchor_eval import (
    VALID_ANCHOR_POOLS,
    VALID_ANCHOR_SEED_BANKS,
    resolve_anchor_seed,
)
from research.v3_ppo.arena_eval import (
    DEFAULT_EVAL_SEED,
    DEFAULT_H2H_MASS_BIN_TICKS,
    DEFAULT_LONG_GAME_WORLD_AGE_BINS,
    EVAL_MODES,
)
from research.v3_ppo.config import (
    RECIPE_OVERRIDE_KEYS,
    SUPPORTED_GPUS,
    VALID_FULL_EXPORT_MODES,
    VALID_NET_SIZES,
    VALID_OPPONENT_POLICIES,
    V3PPOConfig,
)
from research.v3_ppo.prepare_options import (
    EVAL_DEFAULT_SESSION_MINUTES,
    PREPARE_DESCRIPTION,
    PREPARE_MODES,
    PRIOR_KINDS,
    PreparePacketOptions,
)
from research.v3_ppo.ruler import (
    DEFAULT_RULER_ROLLOUT_LEN,
    DEFAULT_RULER_TIMED_UPDATES,
    DEFAULT_RULER_WARMUP_UPDATES,
)


def _add_core_args(parser: argparse.ArgumentParser) -> None:
    """Add packet, mode, GPU, world-size and ruler flags."""
    parser.add_argument(
        "--packet",
        "--packet-dir",
        dest="packet",
        type=Path,
        required=True,
        help="Fresh target packet directory.",
    )
    parser.add_argument("--commit", type=str, default="HEAD")
    parser.add_argument("--mode", choices=PREPARE_MODES, default="canary")
    parser.add_argument("--gpu", choices=SUPPORTED_GPUS, default="L4")
    parser.add_argument(
        "--hours",
        type=float,
        default=2.0,
        help="Whole-session timeout in hours for --mode train (default: 2.0).",
    )
    parser.add_argument("--expected-steps-per-sec", type=float, default=None)
    parser.add_argument("--net-size", choices=VALID_NET_SIZES, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-snakes", type=int, default=None)
    parser.add_argument("--arena-radius", type=float, default=None)
    parser.add_argument("--learner-slots", type=int, default=None)
    parser.add_argument("--opponent-policy", choices=VALID_OPPONENT_POLICIES, default=None)
    parser.add_argument("--rollout-len", type=int, default=None)

    parser.add_argument("--ruler-envs", type=str, default=None)
    parser.add_argument("--ruler-nets", type=str, default=None)
    parser.add_argument("--ruler-learners", type=str, default=None)
    parser.add_argument("--ruler-rollout-len", type=int, default=DEFAULT_RULER_ROLLOUT_LEN)
    parser.add_argument("--ruler-warmup-updates", type=int, default=DEFAULT_RULER_WARMUP_UPDATES)
    parser.add_argument("--ruler-timed-updates", type=int, default=DEFAULT_RULER_TIMED_UPDATES)
    parser.add_argument("--ruler-base-minutes", type=float, default=None)


def _add_runtime_and_train_args(parser: argparse.ArgumentParser) -> None:
    """Add precision/compile toggles and train checkpoint/in-training eval flags."""
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", default=None)
    amp_group.add_argument("--no-amp", "--fp32", dest="amp", action="store_false")

    cl_group = parser.add_mutually_exclusive_group()
    cl_group.add_argument(
        "--channels-last", dest="use_channels_last", action="store_true", default=None
    )
    cl_group.add_argument("--no-channels-last", dest="use_channels_last", action="store_false")

    fast_group = parser.add_mutually_exclusive_group()
    fast_group.add_argument(
        "--fast-learner-ops", dest="fast_learner_ops", action="store_true", default=None
    )
    fast_group.add_argument("--no-fast-learner-ops", dest="fast_learner_ops", action="store_false")

    parser.add_argument("--include-fp32", action="store_true")
    compile_group = parser.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", dest="compile", action="store_true", default=None)
    compile_group.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument(
        "--full-exports",
        choices=VALID_FULL_EXPORT_MODES,
        default=None,
        help="Simulator FULL export policy for --mode train: none (default), final, or periodic.",
    )
    parser.add_argument("--max-periodic-full-exports", type=int, default=None)
    parser.add_argument("--light-resume-margin-minutes", type=float, default=None)
    parser.add_argument("--eval-estimated-seconds", type=float, default=None)
    parser.add_argument(
        "--eval-every-minutes",
        type=float,
        default=None,
        help="Wall-clock interval in minutes between in-training evaluations for --mode train.",
    )
    parser.add_argument(
        "--eval-every-updates",
        type=int,
        default=None,
        help="Optional PPO update cadence for in-training evaluations in --mode train.",
    )
    parser.add_argument(
        "--eval-envs",
        type=int,
        default=None,
        help="Parallel world count for in-training evaluations in --mode train (default: 192).",
    )
    parser.add_argument(
        "--eval-ticks",
        type=int,
        default=None,
        help="Measurement window ticks per opponent in --mode train (default: 2000).",
    )
    parser.add_argument(
        "--eval-opponents",
        type=str,
        default=None,
        help=(
            "Comma-separated scripted opponent policies for --mode train in-training eval "
            "(default unchanged: food_seeking,random_safe)."
        ),
    )


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    """Add standalone eval (``--mode eval``) and eval-canary flags."""
    parser.add_argument("--eval-mode", choices=EVAL_MODES, default=None)
    parser.add_argument(
        "--eval-policies",
        "--policies",
        dest="eval_policies",
        nargs="+",
        type=Path,
        default=None,
        help="Checkpoints to stage for --mode eval (1 for long-game, 2..6 for head-to-head).",
    )
    parser.add_argument(
        "--eval-round-robin",
        "--round-robin",
        dest="eval_round_robin",
        nargs="+",
        type=Path,
        default=None,
        help="Directory, .txt/.json list, or checkpoints for --mode eval round-robin.",
    )
    parser.add_argument(
        "--candidates",
        "--eval-candidates",
        dest="eval_candidates",
        nargs="+",
        type=Path,
        default=None,
        help="Candidate checkpoint list file, directory, or checkpoints for --eval-mode anchor.",
    )
    parser.add_argument(
        "--references",
        "--eval-references",
        dest="eval_references",
        nargs="*",
        type=Path,
        default=None,
        help=(
            "Frozen reference checkpoint list file, directory, or checkpoints "
            "for --eval-mode anchor."
        ),
    )
    parser.add_argument(
        "--eval-labels", "--labels", dest="eval_labels", nargs="+", type=str, default=None
    )
    parser.add_argument(
        "--reference-labels",
        "--eval-reference-labels",
        dest="eval_reference_labels",
        nargs="+",
        type=str,
        default=None,
        help="Optional unique display labels matching --references in anchor mode.",
    )
    parser.add_argument(
        "--anchor-pool",
        choices=VALID_ANCHOR_POOLS,
        default=None,
        help=(
            "Named fixed anchor pool ('v2': frozen g1 [4], rwakc2 [3], medium mnrc1t01 [3] + "
            "scripted cut_off [1], corpse_vulture [2], wall_pincher [2], ambusher [1]; "
            "'v2_nog1': replaces g1 [4] with mnrc1t01 [+2 -> 5], coiler [1], head_evader [1]; "
            "matched by SHA-256 against --references)."
        ),
    )
    parser.add_argument(
        "--anchor-seed-bank",
        choices=VALID_ANCHOR_SEED_BANKS,
        default=None,
        help=(
            "Named anchor seed bank ('dev' = 20261112; 'heldout' = 20270101 — "
            "use only for final confirmation, never for tuning)."
        ),
    )
    parser.add_argument(
        "--anchor-scripted",
        "--eval-scripted-opponents",
        "--scripted-opponents",
        dest="anchor_scripted",
        type=str,
        default=None,
        help=(
            "Comma-separated scripted opponent policies for --eval-mode anchor "
            "(default: cut_off,head_evader; pass 'none' for neural-only reference pool)."
        ),
    )
    parser.add_argument(
        "--anchor-worlds",
        type=int,
        default=None,
        help="Parallel world count for --eval-mode anchor (default: 24).",
    )
    parser.add_argument(
        "--anchor-learner-slots",
        type=int,
        default=None,
        help="Candidate seats per world (1..24) for --eval-mode anchor (default: 8).",
    )
    parser.add_argument(
        "--anchor-seed",
        type=int,
        default=None,
        help=f"Evaluation seed for --eval-mode anchor (default: {DEFAULT_EVAL_SEED}).",
    )
    anchor_temp_group = parser.add_mutually_exclusive_group()
    anchor_temp_group.add_argument(
        "--anchor-temperature",
        type=float,
        default=None,
        help="Candidate action temperature for --eval-mode anchor (default: 1.0; 0 = greedy).",
    )
    anchor_temp_group.add_argument(
        "--anchor-temperatures",
        type=str,
        default=None,
        help="Comma-separated candidate temperatures to evaluate in --eval-mode anchor.",
    )
    parser.add_argument(
        "--anchor-reference-temperature",
        type=float,
        default=None,
        help="Reference policy action temperature for --eval-mode anchor (default: 1.0).",
    )
    parser.add_argument(
        "--anchor-headline-metric",
        choices=("window", "final"),
        default=None,
        help="Headline metric and sort key for --eval-mode anchor (default: window).",
    )
    parser.add_argument(
        "--eval-mode-options",
        type=str,
        default=None,
        help=(
            "JSON options for --eval-mode search-probe (horizon, period, candidates, "
            "world_slice, search_start_tick, with_control, plan_world_chunk, search_seats) or "
            "--eval-mode intruder (seat_counts, top1_hold_ticks)."
        ),
    )
    parser.add_argument(
        "--anchor-telemetry",
        action="store_true",
        help=(
            "Enable per-candidate death-cause and behaviour telemetry in --eval-mode anchor "
            "(default: off)."
        ),
    )
    parser.add_argument(
        "--eval-burnin-ticks", "--burnin-ticks", dest="eval_burnin_ticks", type=int, default=None
    )
    parser.add_argument(
        "--eval-window-ticks", "--window-ticks", dest="eval_window_ticks", type=int, default=None
    )
    parser.add_argument("--eval-mass-bin-ticks", type=int, default=DEFAULT_H2H_MASS_BIN_TICKS)
    parser.add_argument("--eval-world-age-bins", type=int, default=DEFAULT_LONG_GAME_WORLD_AGE_BINS)
    parser.add_argument("--eval-seed", "--seed", dest="eval_seed", type=int, default=None)
    parser.add_argument("--eval-greedy", "--greedy", dest="eval_greedy", action="store_true")
    eval_batch_group = parser.add_mutually_exclusive_group()
    eval_batch_group.add_argument(
        "--eval-batched-pairs",
        "--batched-pairs",
        dest="eval_sequential_pairs",
        action="store_false",
        default=False,
        help="Run round-robin pairs side-by-side in one batched simulator (default).",
    )
    eval_batch_group.add_argument(
        "--eval-sequential-pairs",
        "--sequential-pairs",
        dest="eval_sequential_pairs",
        action="store_true",
        help="Fallback: run round-robin pairs sequentially one pair at a time.",
    )
    parser.add_argument(
        "--eval-max-pairs-per-batch",
        "--max-pairs-per-batch",
        dest="eval_max_pairs_per_batch",
        type=int,
        default=None,
        help="Optional cap on pairs per batched simulator run for --mode eval round-robin.",
    )
    parser.add_argument(
        "--assume-ms-per-tick",
        type=float,
        default=None,
        help=(
            "Explicit ms/tick assumption for --mode eval when no bound canary "
            "eval_canary_smoke.ms_per_tick measurement is available."
        ),
    )
    parser.add_argument("--eval-session-minutes", type=float, default=EVAL_DEFAULT_SESSION_MINUTES)
    parser.add_argument(
        "--eval-weights-only",
        choices=("auto", "true", "false"),
        default="true",
        help=(
            "Stage policy-only eval files (weights + eval/recipe config + provenance): "
            "true (default), auto, or false."
        ),
    )
    parser.add_argument(
        "--eval-trunk-bf16",
        dest="eval_trunk_bf16",
        action="store_true",
        help=(
            "Opt-in: stage each policy's trunk Conv2d/Linear tensors as bf16 (about half the "
            "bundle). Exact only under CUDA bf16 autocast eval (amp on), which the loader "
            "enforces; norms and the policy head stay float32. Needs weights-only staging."
        ),
    )


def _add_continuation_args(parser: argparse.ArgumentParser) -> None:
    """Add output/prior/canary-receipt, config/recipe, measurement and attempt flags."""
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--prior-output-dir", type=Path, default=None)
    parser.add_argument("--prior-kind", choices=PRIOR_KINDS, default="auto")
    parser.add_argument("--canary-receipt", type=Path, default=None)
    parser.add_argument("--allow-missing-canary-receipt", action="store_true")
    parser.add_argument(
        "--retained-canary-handoff",
        action="store_true",
        help=(
            "Opt-in: bind a live COMPLETED_SESSION_RETAINED canary receipt for an active "
            "same-session Broker handoff (default: off)."
        ),
    )
    parser.add_argument(
        "--validate-options-only",
        action="store_true",
        help=(
            "Opt-in: validate CLI flags, commit, prior artifacts, layout, and VRAM offline "
            "without writing packet files (default: off)."
        ),
    )
    parser.add_argument("--ppo-config-json", type=str, default=None)
    parser.add_argument(
        "--recipe-json",
        type=str,
        default=None,
        help=(
            "Inline JSON object or path to JSON file overriding allow-listed recipe fields "
            f"({', '.join(RECIPE_OVERRIDE_KEYS)}) for --mode train."
        ),
    )
    parser.add_argument(
        "--allow-recipe-change",
        action="store_true",
        help=(
            "Permit changing ONLY allow-listed recipe fields on a checkpoint continuation, "
            "logging V3_PPO_RECIPE_CHANGE at resume and recording recipe_change_history."
        ),
    )
    parser.add_argument("--measured-packed-bytes-per-world", type=int, default=None)
    parser.add_argument("--measured-checkpoint-bytes", type=int, default=None)
    parser.add_argument(
        "--historical-pool",
        nargs="+",
        type=Path,
        default=None,
        help=(
            "Checkpoint file(s), directory, or .txt/.json list staged into "
            "historical_pool.bundle.pt for opponent league training."
        ),
    )
    parser.add_argument(
        "--prior-weights-only",
        dest="prior_weights_only",
        action="store_true",
        help=(
            "Opt-in warm start (canary/train, LIGHT --prior-output-dir checkpoint; train also "
            "needs --allow-recipe-change): stage only the prior's network weights (float32) with "
            "a fresh optimizer, update counter 0 and no league/world-reset state. Recorded in "
            "recipe_change_history, the ledger and the V3_PPO_RECIPE log line. Refused for a "
            "FULL prior and for a prior that already descends from a weights-only warm start "
            "(later sessions resume their own LIGHT checkpoints without this flag)."
        ),
    )
    parser.add_argument(
        "--historical-pool-trunk-bf16",
        dest="historical_pool_trunk_bf16",
        action="store_true",
        help=(
            "Opt-in: stage the historical pool's trunk Conv2d/Linear tensors as bf16 (about half "
            "the pool bundle), as --eval-trunk-bf16 does for eval bundles. Exact only because "
            "frozen opponents run under CUDA bf16 autocast in training rollouts (amp on), which "
            "the loader enforces; refused with amp off."
        ),
    )
    parser.add_argument(
        "--log-update-times",
        action="store_true",
        help="Emit per-update upd_s/collect_s/learn_s timings on V3_PPO_PROGRESS lines.",
    )
    parser.add_argument("--attempt", type=str, default="attempt-01")
    parser.add_argument("--allow-unmerged-commit", action="store_true")

    ttv_group = parser.add_mutually_exclusive_group()
    ttv_group.add_argument(
        "--obs-ttv-channels", dest="obs_ttv_channels", action="store_true", default=None
    )
    ttv_group.add_argument("--no-obs-ttv-channels", dest="obs_ttv_channels", action="store_false")
    parser.add_argument("--obs-ttv-horizon", type=int, default=None)

    cor_group = parser.add_mutually_exclusive_group()
    cor_group.add_argument(
        "--obs-s16-corpse-lut-fix",
        dest="obs_s16_corpse_lut_fix",
        action="store_true",
        default=None,
    )
    cor_group.add_argument(
        "--no-obs-s16-corpse-lut-fix",
        dest="obs_s16_corpse_lut_fix",
        action="store_false",
    )

    hvis_group = parser.add_mutually_exclusive_group()
    hvis_group.add_argument(
        "--obs-enemy-head-visibility",
        dest="obs_enemy_head_visibility",
        action="store_true",
        default=None,
    )
    hvis_group.add_argument(
        "--no-obs-enemy-head-visibility",
        dest="obs_enemy_head_visibility",
        action="store_false",
    )

    ws_group = parser.add_mutually_exclusive_group()
    ws_group.add_argument(
        "--obs-warm-start-adapter",
        dest="obs_warm_start_adapter",
        action="store_true",
        default=None,
    )
    ws_group.add_argument(
        "--no-obs-warm-start-adapter",
        dest="obs_warm_start_adapter",
        action="store_false",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI parser for ``python -m research.v3_ppo.prepare``.

    Returns:
        The parser; flags are added in the historical order so ``--help`` is unchanged.
    """
    parser = argparse.ArgumentParser(description=PREPARE_DESCRIPTION)
    _add_core_args(parser)
    _add_runtime_and_train_args(parser)
    _add_eval_args(parser)
    _add_continuation_args(parser)
    return parser


def _load_ppo_config_json(raw_source: str) -> tuple[V3PPOConfig, bool, bool]:
    """Parse ``--ppo-config-json`` (inline JSON object or path to a JSON file).

    Args:
        raw_source: The flag value.

    Returns:
        ``(config, explicit_total_updates, explicit_eval_estimated_seconds)``.

    Raises:
        ValueError: Not a JSON object, or it sets ``full_exports``.
    """
    if raw_source.lstrip().startswith("{"):
        raw_dict = json.loads(raw_source)
    else:
        raw_dict = json.loads(Path(raw_source).read_text(encoding="utf-8"))
    if not isinstance(raw_dict, dict):
        raise ValueError("--ppo-config-json root must be a JSON object")
    if "full_exports" in raw_dict:
        raise ValueError(
            "--ppo-config-json cannot set 'full_exports'; simulator FULL export mode is "
            "selected only on the command line via --full-exports {none,final,periodic} "
            "(or --max-periodic-full-exports)."
        )
    return (
        V3PPOConfig.from_dict(raw_dict),
        "total_updates" in raw_dict,
        "eval_estimated_seconds" in raw_dict,
    )


def options_from_cli_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> PreparePacketOptions:
    """Construct ``PreparePacketOptions`` from parsed CLI ``args``.

    Args:
        args: Namespace from ``build_arg_parser().parse_args``.
        parser: When given, a missing canary receipt is reported via ``parser.error``
            (exit code 2) instead of ``ValueError``.

    Returns:
        The packet options.
    """
    if args.mode in ("ruler", "train", "eval") and args.canary_receipt is None:
        if not args.allow_missing_canary_receipt and not args.validate_options_only:
            msg = (
                f"--mode {args.mode} requires --canary-receipt <path/to/receipt.json> "
                "(pass --allow-missing-canary-receipt only for offline schema inspection)"
            )
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)

    try:
        resolve_anchor_seed(
            seed=args.eval_seed,
            anchor_seed=args.anchor_seed,
            seed_bank=args.anchor_seed_bank,
        )
    except ValueError as exc:
        if parser is not None:
            parser.error(str(exc))
        raise

    ppo_cfg: V3PPOConfig | None = None
    explicit_total_updates = False
    explicit_eval_estimated_seconds = False
    if args.ppo_config_json is not None:
        ppo_cfg, explicit_total_updates, explicit_eval_estimated_seconds = _load_ppo_config_json(
            args.ppo_config_json
        )

    return PreparePacketOptions(
        packet_dir=Path(args.packet),
        commit=args.commit,
        mode=args.mode,
        gpu=args.gpu,
        hours=args.hours,
        expected_steps_per_sec=args.expected_steps_per_sec,
        net_size=args.net_size,
        num_envs=args.num_envs,
        num_snakes=args.num_snakes,
        arena_radius=args.arena_radius,
        learner_slots=args.learner_slots,
        opponent_policy=args.opponent_policy,
        rollout_len=args.rollout_len,
        ruler_envs=args.ruler_envs,
        ruler_nets=args.ruler_nets,
        ruler_learners=args.ruler_learners,
        ruler_rollout_len=args.ruler_rollout_len,
        ruler_warmup_updates=args.ruler_warmup_updates,
        ruler_timed_updates=args.ruler_timed_updates,
        ruler_base_minutes=args.ruler_base_minutes,
        amp=args.amp,
        use_channels_last=args.use_channels_last,
        fast_learner_ops=args.fast_learner_ops,
        include_fp32=bool(args.include_fp32),
        compile_model=args.compile,
        full_exports=args.full_exports,
        max_periodic_full_exports=args.max_periodic_full_exports,
        light_resume_margin_minutes=args.light_resume_margin_minutes,
        eval_estimated_seconds=args.eval_estimated_seconds,
        eval_every_minutes=args.eval_every_minutes,
        eval_every_updates=args.eval_every_updates,
        eval_envs=args.eval_envs,
        eval_ticks=args.eval_ticks,
        eval_opponents=args.eval_opponents,
        eval_mode=args.eval_mode,
        eval_policies=tuple(args.eval_policies or ()),
        eval_round_robin=tuple(args.eval_round_robin or ()),
        eval_candidates=tuple(args.eval_candidates or ()),
        eval_references=tuple(args.eval_references or ()),
        eval_labels=tuple(args.eval_labels) if args.eval_labels is not None else None,
        eval_reference_labels=(
            tuple(args.eval_reference_labels) if args.eval_reference_labels is not None else None
        ),
        anchor_pool=args.anchor_pool,
        anchor_seed_bank=args.anchor_seed_bank,
        anchor_scripted=args.anchor_scripted,
        anchor_worlds=args.anchor_worlds,
        anchor_learner_slots=args.anchor_learner_slots,
        anchor_seed=args.anchor_seed,
        anchor_temperature=args.anchor_temperature,
        anchor_temperatures=args.anchor_temperatures,
        anchor_reference_temperature=args.anchor_reference_temperature,
        anchor_headline_metric=args.anchor_headline_metric,
        anchor_telemetry=bool(args.anchor_telemetry),
        eval_mode_options=args.eval_mode_options,
        eval_burnin_ticks=args.eval_burnin_ticks,
        eval_window_ticks=args.eval_window_ticks,
        eval_mass_bin_ticks=args.eval_mass_bin_ticks,
        eval_world_age_bins=args.eval_world_age_bins,
        eval_seed=args.eval_seed,
        eval_greedy=bool(args.eval_greedy),
        eval_sequential_pairs=bool(args.eval_sequential_pairs),
        eval_max_pairs_per_batch=args.eval_max_pairs_per_batch,
        assume_ms_per_tick=args.assume_ms_per_tick,
        eval_session_minutes=args.eval_session_minutes,
        eval_weights_only=args.eval_weights_only,
        eval_trunk_bf16=bool(args.eval_trunk_bf16),
        output_dir=args.output_dir,
        prior_output_dir=args.prior_output_dir,
        prior_kind=args.prior_kind,
        canary_receipt=args.canary_receipt,
        allow_missing_canary_receipt=bool(args.allow_missing_canary_receipt),
        retained_canary_handoff=bool(args.retained_canary_handoff),
        validate_options_only=bool(args.validate_options_only),
        ppo_config=ppo_cfg,
        recipe_json=args.recipe_json,
        allow_recipe_change=bool(args.allow_recipe_change),
        explicit_total_updates=explicit_total_updates,
        explicit_eval_estimated_seconds=explicit_eval_estimated_seconds,
        measured_packed_bytes_per_world=args.measured_packed_bytes_per_world,
        measured_checkpoint_bytes=args.measured_checkpoint_bytes,
        historical_pool=tuple(args.historical_pool or ()),
        historical_pool_trunk_bf16=bool(args.historical_pool_trunk_bf16),
        prior_weights_only=bool(args.prior_weights_only),
        log_update_times=bool(args.log_update_times),
        attempt=args.attempt,
        allow_unmerged_commit=bool(args.allow_unmerged_commit),
        obs_ttv_channels=args.obs_ttv_channels,
        obs_ttv_horizon=args.obs_ttv_horizon,
        obs_s16_corpse_lut_fix=args.obs_s16_corpse_lut_fix,
        obs_enemy_head_visibility=args.obs_enemy_head_visibility,
        obs_warm_start_adapter=args.obs_warm_start_adapter,
    )
