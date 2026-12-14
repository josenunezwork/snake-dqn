"""Standalone multi-policy evaluator for Game V3.1 PPO policies: CLI entry point and facade.

Run as ``python -m research.v3_ppo.arena_eval``. Supports head-to-head (2..6 policies),
round-robin (Bradley-Terry Elo over all pairs), mature long-game, and anchor (fixed-opponent)
evaluation.

Reuses the exact observation builder (:func:`research.game_v3.obs.build_obs`), action mask, and
policy architecture (:class:`research.v3_ppo.net.EgoMultiScaleNet`) from training so every loaded
policy observes and acts identically to :class:`research.v3_ppo.trainer.V3PPOTrainer`.

The implementation lives in sibling modules. Every public and private name historically defined
here is re-exported, so existing ``from research.v3_ppo.arena_eval import X`` imports keep working:

- :mod:`research.v3_ppo.arena_eval_common`: schema ids, horizon defaults, :class:`LoadedEvalPolicy`.
- :mod:`research.v3_ppo.arena_eval_bundle`: LIGHT/weights-only checkpoint payloads and the
  single-file multi-policy eval bundle format.
- :mod:`research.v3_ppo.arena_eval_policies`: policy loading, labels, checkpoint discovery, and
  staged Colab ledger inputs.
- :mod:`research.v3_ppo.arena_eval_match`: memory/batch planning, pair reuse keys, action
  selection, seat rotation, and death classification shared by all modes.
- :mod:`research.v3_ppo.arena_eval_stats`: bootstrap confidence intervals and Bradley-Terry Elo.
- :mod:`research.v3_ppo.arena_eval_h2h`: head-to-head and round-robin evaluation.
- :mod:`research.v3_ppo.arena_eval_long_game`: mature long-game evaluation.
- :mod:`research.v3_ppo.arena_eval_report`: markdown summary rendering.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from research.arena_ppo.runtime import SignalStopFlag, ensure_cuda_initialized, normalize_device
from research.v3_ppo.arena_eval_bundle import (  # noqa: F401
    _BUNDLE_TORCH_DTYPES,
    _EVAL_POLICY_BUNDLE_COMPRESSION,
    _EVAL_POLICY_BUNDLE_MAGIC,
    _FORBIDDEN_POLICY_ONLY_KEYS,
    _TORCH_DTYPE_TO_BUNDLE_NAME,
    _VALUE_HEAD_PREFIX,
    _canonical_json_bytes,
    _decode_tensor_from_bundle,
    _encode_tensor_for_bundle,
    _is_eval_policy_bundle_file,
    _load_checkpoint_payload,
    _policy_bundle_identity_doc,
    _PreparedPolicyBundleRecord,
    _unpack_and_verify_eval_policy_bundle,
    extract_eval_policy_bundle_record,
    pack_eval_policy_bundle_records,
    write_eval_policy_bundle,
    write_policy_only_checkpoint,
    write_weights_only_eval_bundle,
)
from research.v3_ppo.arena_eval_common import (  # noqa: F401
    DEATH_CAUSE_NAMES,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BT_PRIOR_WINS,
    DEFAULT_EVAL_SEED,
    DEFAULT_H2H_BURNIN_TICKS,
    DEFAULT_H2H_MASS_BIN_TICKS,
    DEFAULT_H2H_NUM_ENVS,
    DEFAULT_H2H_WINDOW_TICKS,
    DEFAULT_LIFE_AGE_EDGES,
    DEFAULT_LONG_GAME_BURNIN_TICKS,
    DEFAULT_LONG_GAME_NUM_ENVS,
    DEFAULT_LONG_GAME_WINDOW_TICKS,
    DEFAULT_LONG_GAME_WORLD_AGE_BINS,
    DEFAULT_VICTIM_LENGTH_EDGES,
    EVAL_MODES,
    EVAL_REQUIRED_EXPORTS,
    PAIR_REUSE_KEY_FIELDS,
    ROOT,
    STUCK_MIN_LIFE_AGE_TICKS,
    STUCK_SPAWN_LENGTH_TOLERANCE,
    TURN_LEVEL_NAMES,
    V3_ARENA_EVAL_PAIR_SCHEMA,
    V3_ARENA_EVAL_SCHEMA,
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    V3_POLICY_ONLY_CHECKPOINT_SCHEMA,
    V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
    LoadedEvalPolicy,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_h2h import (  # noqa: F401
    _evaluate_pairs_batched,
    _finalize_head_to_head_result,
    evaluate_head_to_head,
    evaluate_round_robin,
)
from research.v3_ppo.arena_eval_long_game import (  # noqa: F401
    _format_bin_Row,
    evaluate_long_game,
)
from research.v3_ppo.arena_eval_match import (  # noqa: F401
    _batched_policy_logits_and_probs,
    _make_action_generator,
    _sample_actions_from_probs_chunked,
    act_policy_chunked,
    build_pair_reuse_key,
    build_rotated_learner_mask,
    build_rotated_seat_assignment,
    classify_step_deaths,
    estimate_eval_memory,
    extract_pair_reuse_key,
    select_pairs_per_batch,
    validate_pair_unit_reuse,
)
from research.v3_ppo.arena_eval_policies import (  # noqa: F401
    _default_policy_label,
    _instantiate_loaded_eval_policy_from_record,
    _resolve_verified_candidate_units,
    _resolve_verified_pair_units,
    discover_eval_checkpoints,
    discover_round_robin_checkpoints,
    load_eval_policy,
    load_eval_policy_bundle,
    load_staged_ledger_anchor_inputs,
    load_staged_ledger_policies,
    relabel_policies,
    resolve_staged_ledger_inputs,
    resolve_unique_labels,
)
from research.v3_ppo.arena_eval_report import (  # noqa: F401
    _format_measured_spread_bullet,
    format_eval_markdown,
)
from research.v3_ppo.arena_eval_stats import (  # noqa: F401
    _bootstrap_ratio_and_diff_ci,
    fit_bradley_terry_elo,
)
from research.v3_ppo.config import (
    VALID_OPPONENT_POLICIES,
    parse_env_bool,
    verify_cuda_device_support,
)
from research.v3_ppo.exports import write_create_only_artifact, write_create_only_json


def _parse_positive_int_csv(raw: str, flag_name: str) -> tuple[int, ...]:
    """Parse a comma-separated list of strictly increasing positive ints.

    Args:
        raw: Raw flag value, e.g. ``"100,250,500"``.
        flag_name: Flag name used in error messages.

    Returns:
        The parsed values.

    Raises:
        ValueError: If the list is empty, not strictly increasing, or has a non-positive value.
    """
    parts = [x.strip() for x in raw.split(",") if x.strip()]
    if not parts:
        raise ValueError(f"{flag_name} must be a non-empty comma-separated list of integers")
    vals = tuple(int(p) for p in parts)
    if any(v <= 0 for v in vals) or list(vals) != sorted(set(vals)):
        raise ValueError(f"{flag_name} must contain strictly increasing positive ints, got {vals}")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``python -m research.v3_ppo.arena_eval``."""
    parser = argparse.ArgumentParser(
        prog="python -m research.v3_ppo.arena_eval",
        description=(
            "Standalone Game V3.1 policy evaluation: 2..6 policy head-to-head, "
            "all-pairs round-robin with Bradley-Terry Elo, anchor evaluation against a fixed "
            "reference pool, and mature long-game diagnostics."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=EVAL_MODES,
        default=None,
        help=(
            "Evaluation mode (auto-inferred from --candidates / --policies / --round-robin / "
            "--long-game if omitted)."
        ),
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        type=Path,
        default=None,
        help="2 to 6 LIGHT checkpoints for head-to-head (or >=2 for round-robin, 1 for long-game).",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Single LIGHT checkpoint for --long-game.",
    )
    parser.add_argument(
        "--round-robin",
        nargs="+",
        type=Path,
        default=None,
        metavar="DIR_OR_LIST",
        help=(
            "Directory, .txt/.json checkpoint list, or checkpoint paths for all-pairs round-robin."
        ),
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        type=Path,
        default=None,
        metavar="DIR_OR_LIST",
        help="Directory, .txt/.json checkpoint list, or checkpoint paths for --mode anchor.",
    )
    parser.add_argument(
        "--references",
        nargs="*",
        type=Path,
        default=None,
        metavar="DIR_OR_LIST",
        help=(
            "Directory, .txt/.json checkpoint list, or checkpoint paths for frozen anchor "
            "references."
        ),
    )
    parser.add_argument(
        "--reference-labels",
        nargs="+",
        type=str,
        default=None,
        help="Optional unique display labels matching --references in anchor mode.",
    )
    parser.add_argument(
        "--anchor-pool",
        choices=("v1", "v2", "v2_nog1"),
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
        choices=("dev", "heldout"),
        default=None,
        help=(
            "Named anchor seed bank ('dev' = 20261112; 'heldout' = 20270101 — "
            "use only for final confirmation, never for tuning)."
        ),
    )
    parser.add_argument(
        "--anchor-scripted",
        "--scripted-opponents",
        dest="anchor_scripted",
        type=str,
        default=None,
        help=(
            "Comma-separated scripted opponent policies for anchor mode "
            "(default: cut_off,head_evader; pass 'none' for neural-only reference pool)."
        ),
    )
    parser.add_argument(
        "--anchor-worlds",
        type=int,
        default=None,
        help=f"Number of parallel worlds for --mode anchor (default: {DEFAULT_H2H_NUM_ENVS}).",
    )
    parser.add_argument(
        "--anchor-learner-slots",
        type=int,
        default=None,
        help="Number of candidate seats per world (1..24) for --mode anchor (default: 8).",
    )
    parser.add_argument(
        "--anchor-seed",
        type=int,
        default=None,
        help=f"Deterministic evaluation seed for --mode anchor (default: {DEFAULT_EVAL_SEED}).",
    )
    anchor_temp_group = parser.add_mutually_exclusive_group()
    anchor_temp_group.add_argument(
        "--anchor-temperature",
        type=float,
        default=None,
        help="Candidate action temperature for --mode anchor (default: 1.0; 0 = greedy argmax).",
    )
    anchor_temp_group.add_argument(
        "--anchor-temperatures",
        type=str,
        default=None,
        help=(
            "Comma-separated candidate temperatures to evaluate in --mode anchor "
            "(e.g. 1.0,0.25,0)."
        ),
    )
    parser.add_argument(
        "--anchor-reference-temperature",
        type=float,
        default=None,
        help="Reference policy action temperature for --mode anchor (default: 1.0).",
    )
    parser.add_argument(
        "--anchor-headline-metric",
        choices=("window", "final"),
        default=None,
        help="Headline mass-share metric and sort key in --mode anchor (default: window).",
    )
    parser.add_argument(
        "--anchor-telemetry",
        action="store_true",
        help=(
            "Enable per-candidate death-cause and behaviour telemetry in --mode anchor "
            "(default: off)."
        ),
    )
    parser.add_argument(
        "--long-game",
        action="store_true",
        help="Run single-policy mature long-game evaluation.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        type=str,
        default=None,
        help="Optional unique display labels matching the supplied policies (or --candidates).",
    )
    parser.add_argument(
        "--latest-per-run",
        action="store_true",
        help="When scanning a checkpoint folder, pick only the latest light_u*.pt.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help=(
            f"Number of parallel worlds (default: {DEFAULT_H2H_NUM_ENVS} for "
            "head-to-head/round-robin/anchor, "
            f"{DEFAULT_LONG_GAME_NUM_ENVS} for long-game)."
        ),
    )
    parser.add_argument(
        "--burnin-ticks",
        type=int,
        default=None,
        help=(
            f"World maturation burn-in ticks before measurement window "
            f"(default: {DEFAULT_H2H_BURNIN_TICKS} for head-to-head/round-robin, "
            f"1500 for anchor, {DEFAULT_LONG_GAME_BURNIN_TICKS} for long-game)."
        ),
    )
    parser.add_argument(
        "--window-ticks",
        type=int,
        default=None,
        help=(
            f"Post-burn-in measurement window ticks "
            f"(default: {DEFAULT_H2H_WINDOW_TICKS} for head-to-head/round-robin, "
            f"6000 for anchor, {DEFAULT_LONG_GAME_WINDOW_TICKS} for long-game)."
        ),
    )
    parser.add_argument(
        "--mass-bin-ticks",
        type=int,
        default=DEFAULT_H2H_MASS_BIN_TICKS,
        help=(
            "Tick bin width for arena mass share over time in head-to-head (default: "
            f"{DEFAULT_H2H_MASS_BIN_TICKS})."
        ),
    )
    parser.add_argument(
        "--learner-slots",
        type=int,
        default=None,
        help=(
            "Number of candidate/learner seats (1..24): defaults to 8 in anchor and 24 in "
            "long-game."
        ),
    )
    parser.add_argument(
        "--arena-radius",
        type=float,
        default=None,
        help=(
            "Eval-world arena radius (anchor, intruder, head-to-head, round-robin, long-game). "
            "Unset: the checkpoints' own world, which must then be identical. Set (alone or with "
            "--num-snakes): checkpoints may differ in world size only."
        ),
    )
    parser.add_argument(
        "--num-snakes",
        type=int,
        default=None,
        help=(
            "Eval-world snakes per world (anchor, head-to-head, round-robin, long-game); same "
            "rules as --arena-radius."
        ),
    )
    parser.add_argument(
        "--opponent-policy",
        choices=VALID_OPPONENT_POLICIES,
        default="food_seeking",
        help="Scripted opponent when --learner-slots < 24 in long-game (default: food_seeking).",
    )
    parser.add_argument(
        "--num-world-age-bins",
        type=int,
        default=DEFAULT_LONG_GAME_WORLD_AGE_BINS,
        help=(
            "Number of post-burn-in world-age bins in long-game, >= 6 (default: "
            f"{DEFAULT_LONG_GAME_WORLD_AGE_BINS})."
        ),
    )
    parser.add_argument(
        "--life-age-edges",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LIFE_AGE_EDGES),
        help=(
            "Comma-separated interior life-age bin edges in ticks (default: "
            "100,250,500,1000,2000,4000)."
        ),
    )
    parser.add_argument(
        "--victim-length-edges",
        type=str,
        default=",".join(str(x) for x in DEFAULT_VICTIM_LENGTH_EDGES),
        help="Comma-separated interior victim-length bin edges (default: 15,30,60,120,250).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use deterministic argmax actions instead of default categorical policy sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Deterministic evaluation seed (default: {DEFAULT_EVAL_SEED}).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=(
            f"Bootstrap resamples over worlds for 95%% CIs (default: {DEFAULT_BOOTSTRAP_SAMPLES})."
        ),
    )
    parser.add_argument(
        "--bt-prior",
        type=float,
        default=DEFAULT_BT_PRIOR_WINS,
        help=(
            "Symmetric pseudo-win prior per pair for Bradley-Terry Elo (default: "
            f"{DEFAULT_BT_PRIOR_WINS})."
        ),
    )
    rr_batch_group = parser.add_mutually_exclusive_group()
    rr_batch_group.add_argument(
        "--batched-pairs",
        dest="batched_pairs",
        action="store_true",
        default=True,
        help="Run round-robin pairs side-by-side in one batched simulator (default).",
    )
    rr_batch_group.add_argument(
        "--sequential-pairs",
        dest="batched_pairs",
        action="store_false",
        help="Fallback: run round-robin pairs sequentially one pair at a time.",
    )
    parser.add_argument(
        "--max-pairs-per-batch",
        type=int,
        default=None,
        help="Optional upper bound on pairs per batched round-robin simulator run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device: cpu (default), cuda, cuda:0, mps, or auto.",
    )
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", default=None)
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")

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

    compile_group = parser.add_mutually_exclusive_group()
    compile_group.add_argument(
        "--compile",
        dest="compile",
        action="store_true",
        default=None,
        help="Enable torch.compile on loaded policy networks.",
    )
    compile_group.add_argument(
        "--no-compile",
        dest="compile",
        action="store_false",
        help="Disable torch.compile on loaded policy networks.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Colab CLI staged input directory (used with --ledger).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Colab CLI verified-ledger.json binding staged checkpoints and completed units.",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=None,
        help="Cooperative wall-clock runaway guard in seconds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Create-only directory for eval_result.json, summary.md (and pairs/ or "
            "candidates/*.json)."
        ),
    )
    parser.add_argument(
        "--mode-options-json",
        type=str,
        default=None,
        help=(
            "JSON options for --mode search-probe (horizon, period, candidates, world_slice, "
            "search_start_tick, with_control, ...) or --mode intruder (seat_counts, "
            "top1_hold_ticks)."
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional create-only single JSON output file path.",
    )
    return parser


def _run_probe_mode(
    args: argparse.Namespace,
    *,
    mode: str,
    dev: torch.device,
    eff_compile: bool,
    ledger_paths: Sequence[Path],
    eff_seed: int,
) -> dict[str, Any]:
    """Run ``--mode search-probe`` (one policy) or ``--mode intruder`` (candidates vs a field).

    Policies come from the staged ledger when one is given (intruder reuses the anchor ledger
    spec: candidate/reference bundle indices and scripted opponents), else from
    ``--policies``/``--policy`` or ``--candidates``/``--references``.
    """
    load_kw: dict[str, Any] = {
        "device": dev,
        "amp": args.amp,
        "use_channels_last": args.use_channels_last,
        "fast_learner_ops": args.fast_learner_ops,
        "compile_model": eff_compile,
    }
    started = time.perf_counter()
    with SignalStopFlag() as stop_flag:

        def _stop() -> bool:
            if stop_flag.stopped:
                return True
            if args.max_wall_seconds is not None:
                return (time.perf_counter() - started) >= float(args.max_wall_seconds)
            return False

        if mode == "search-probe":
            from research.v3_ppo.search_probe import (
                DEFAULT_SEARCH_BURNIN_TICKS,
                DEFAULT_SEARCH_NUM_ENVS,
                DEFAULT_SEARCH_WINDOW_TICKS,
                parse_search_options,
                run_search_probe_mode,
            )

            s_opts = parse_search_options(args.mode_options_json)
            if args.policy is not None or args.policies is not None:
                srcs = [args.policy] if args.policy is not None else list(args.policies)
                if len(srcs) != 1:
                    raise ValueError(f"search-probe takes exactly 1 policy, got {len(srcs)}")
                pol = load_eval_policy(Path(srcs[0]).resolve(), label=None, **load_kw)
                pol = relabel_policies([pol], args.labels)[0]
            elif len(ledger_paths) == 1:
                assert args.input_dir is not None and args.ledger is not None
                pols, _ = load_staged_ledger_policies(
                    args.input_dir, args.ledger, explicit_labels=args.labels, **load_kw
                )
                pol = pols[0]
            else:
                raise ValueError("search-probe needs exactly 1 policy (--policy or a ledger)")
            return run_search_probe_mode(
                pol,
                s_opts,
                num_envs=DEFAULT_SEARCH_NUM_ENVS if args.num_envs is None else int(args.num_envs),
                burnin_ticks=(
                    DEFAULT_SEARCH_BURNIN_TICKS
                    if args.burnin_ticks is None
                    else int(args.burnin_ticks)
                ),
                window_ticks=(
                    DEFAULT_SEARCH_WINDOW_TICKS
                    if args.window_ticks is None
                    else int(args.window_ticks)
                ),
                seed=int(eff_seed),
                bootstrap_samples=int(args.bootstrap_samples),
                should_stop=_stop,
            )

        from research.v3_ppo.anchor_eval import parse_anchor_scripted_opponents
        from research.v3_ppo.intruder_eval import (
            DEFAULT_INTRUDER_BURNIN_TICKS,
            DEFAULT_INTRUDER_LEARNER_SLOTS,
            DEFAULT_INTRUDER_NUM_ENVS,
            DEFAULT_INTRUDER_WINDOW_TICKS,
            parse_intruder_options,
            run_intruder_mode,
        )

        i_opts = parse_intruder_options(args.mode_options_json)
        ledger_ls: int | None = None
        verified_units: dict[str, Path] = {}
        if args.ledger is not None and args.candidates is None and args.references is None:
            assert args.input_dir is not None
            cands, refs, scripted, ledger_ls, verified_units = load_staged_ledger_anchor_inputs(
                args.input_dir,
                args.ledger,
                explicit_candidate_labels=args.labels,
                explicit_reference_labels=args.reference_labels,
                **load_kw,
            )
            spec = json.loads(Path(args.ledger).read_text(encoding="utf-8")).get("anchor_eval", {})
            led_counts = spec.get("opponent_seat_counts")
            if led_counts is not None and [int(c) for c in led_counts] != i_opts["seat_counts"]:
                raise ValueError(
                    f"intruder seat_counts {i_opts['seat_counts']} differ from the ledger's "
                    f"opponent_seat_counts {list(led_counts)}"
                )
            if args.anchor_scripted is not None:
                scripted = parse_anchor_scripted_opponents(args.anchor_scripted)
        else:
            if args.candidates is None:
                raise ValueError("intruder needs --candidates (or a staged anchor-style ledger)")
            c_paths = discover_eval_checkpoints(args.candidates, min_checkpoints=1)
            r_paths = (
                discover_eval_checkpoints(args.references, min_checkpoints=0)
                if args.references
                else []
            )
            cands = relabel_policies(
                [load_eval_policy(p, label=None, **load_kw) for p in c_paths], args.labels
            )
            refs = relabel_policies(
                [load_eval_policy(p, label=None, **load_kw) for p in r_paths],
                args.reference_labels,
            )
            if args.anchor_scripted is None:
                raise ValueError("intruder needs an explicit --anchor-scripted list (or 'none')")
            scripted = parse_anchor_scripted_opponents(args.anchor_scripted)
        slots = (
            int(args.learner_slots)
            if args.learner_slots is not None
            else (int(ledger_ls) if ledger_ls is not None else DEFAULT_INTRUDER_LEARNER_SLOTS)
        )
        if i_opts.get("version") == 2:
            from research.v3_ppo.intruder_v2 import run_intruder_v2_mode

            # v2 options own worlds and ticks; the packet's num-envs (one world block) and
            # standard-leg ticks must agree with them when passed.
            for flag, val, want in (
                ("--num-envs", args.num_envs, i_opts["world_block"]),
                ("--burnin-ticks", args.burnin_ticks, i_opts["burnin_ticks"]),
                ("--window-ticks", args.window_ticks, i_opts["window_ticks"]),
            ):
                if val is not None and int(val) != int(want):
                    raise ValueError(f"intruder v2: {flag} {val} differs from options ({want})")
            return run_intruder_v2_mode(
                cands,
                refs,
                list(scripted),
                i_opts,
                learner_slots=slots,
                seed=int(eff_seed),
                bootstrap_samples=int(args.bootstrap_samples),
                output_dir=args.output_dir,
                verified_units=verified_units,
                should_stop=_stop,
                arena_radius=args.arena_radius,
            )
        return run_intruder_mode(
            cands,
            refs,
            list(scripted),
            i_opts,
            num_envs=DEFAULT_INTRUDER_NUM_ENVS if args.num_envs is None else int(args.num_envs),
            learner_slots=slots,
            burnin_ticks=(
                DEFAULT_INTRUDER_BURNIN_TICKS
                if args.burnin_ticks is None
                else int(args.burnin_ticks)
            ),
            window_ticks=(
                DEFAULT_INTRUDER_WINDOW_TICKS
                if args.window_ticks is None
                else int(args.window_ticks)
            ),
            seed=int(eff_seed),
            bootstrap_samples=int(args.bootstrap_samples),
            should_stop=_stop,
            arena_radius=args.arena_radius,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m research.v3_ppo.arena_eval``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    verified_pairs: dict[str, Path] = {}
    ledger_paths: list[Path] = []
    ledger_labels: list[str] | None = None
    ledger_has_anchor = False
    if args.ledger is not None:
        if args.input_dir is None:
            parser.error("--ledger requires --input-dir")
        ledger_raw = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
        ledger_has_anchor = isinstance(ledger_raw, Mapping) and isinstance(
            ledger_raw.get("anchor_eval"), Mapping
        )
        ledger_paths, ledger_labels, verified_pairs = resolve_staged_ledger_inputs(
            args.input_dir, args.ledger
        )

    # Infer mode and checkpoint paths cleanly
    mode = args.mode
    if mode is None:
        if args.candidates is not None or ledger_has_anchor:
            mode = "anchor"
        elif args.round_robin is not None:
            mode = "round-robin"
        elif args.long_game or args.policy is not None:
            mode = "long-game"
        elif args.policies is not None:
            mode = "long-game" if len(args.policies) == 1 else "head-to-head"
        elif ledger_paths:
            if len(ledger_paths) == 1:
                mode = "long-game"
            elif len(ledger_paths) > 6 or bool(verified_pairs):
                mode = "round-robin"
            else:
                mode = "head-to-head"
        else:
            parser.error(
                "Specify --candidates LIST [--references LIST], --policies A.pt B.pt [...], "
                "--round-robin DIR_OR_LIST, or --long-game --policy A.pt"
            )

    if (
        args.anchor_seed is not None
        and args.seed is not None
        and int(args.anchor_seed) != int(args.seed)
    ):
        parser.error("Conflicting --seed and --anchor-seed values supplied")
    eff_seed = (
        int(args.anchor_seed)
        if args.anchor_seed is not None
        else (int(args.seed) if args.seed is not None else int(DEFAULT_EVAL_SEED))
    )

    if mode != "anchor":
        if (
            args.anchor_pool is not None
            or args.anchor_seed_bank is not None
            or args.anchor_worlds is not None
            or args.anchor_learner_slots is not None
            or args.anchor_seed is not None
            or args.anchor_temperature is not None
            or args.anchor_temperatures is not None
            or args.anchor_reference_temperature is not None
            or args.anchor_headline_metric is not None
            or bool(args.anchor_telemetry)
        ):
            parser.error("--anchor-* flags are only supported in --mode anchor")

    dev = normalize_device(args.device)
    ensure_cuda_initialized(dev)
    verify_cuda_device_support(dev)
    eff_compile = (
        bool(args.compile)
        if args.compile is not None
        else bool(parse_env_bool("V3_PPO_COMPILE", os.environ.get("V3_PPO_COMPILE")) or False)
    )

    if args.mode_options_json is not None and mode not in ("search-probe", "intruder"):
        parser.error("--mode-options-json is only supported in --mode search-probe/intruder")
    if mode == "search-probe" and (args.arena_radius is not None or args.num_snakes is not None):
        parser.error("--arena-radius/--num-snakes are not supported in --mode search-probe")
    if mode == "intruder" and args.num_snakes is not None:
        parser.error("--num-snakes is not supported in --mode intruder")

    if mode in ("search-probe", "intruder"):
        try:
            result = _run_probe_mode(
                args,
                mode=mode,
                dev=dev,
                eff_compile=eff_compile,
                ledger_paths=ledger_paths,
                eff_seed=eff_seed,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif mode == "anchor":
        from research.v3_ppo.anchor_eval import (
            DEFAULT_ANCHOR_BURNIN_TICKS,
            DEFAULT_ANCHOR_HEADLINE_METRIC,
            DEFAULT_ANCHOR_LEARNER_SLOTS,
            DEFAULT_ANCHOR_NUM_ENVS,
            DEFAULT_ANCHOR_WINDOW_TICKS,
            evaluate_anchor,
            get_anchor_pool_spec,
            normalize_anchor_pool,
            normalize_anchor_seed_bank,
            parse_anchor_scripted_opponents,
            parse_anchor_temperatures,
            resolve_anchor_pool_items,
            resolve_anchor_seed,
            validate_anchor_temperature,
        )

        if (
            args.anchor_worlds is not None
            and args.num_envs is not None
            and int(args.anchor_worlds) != int(args.num_envs)
        ):
            parser.error("Conflicting --num-envs and --anchor-worlds values supplied")
        if (
            args.anchor_learner_slots is not None
            and args.learner_slots is not None
            and int(args.anchor_learner_slots) != int(args.learner_slots)
        ):
            parser.error("Conflicting --learner-slots and --anchor-learner-slots values supplied")
        if args.anchor_temperature is not None and args.anchor_temperatures is not None:
            parser.error("Specify either --anchor-temperature or --anchor-temperatures, not both")
        if args.greedy and (
            args.anchor_temperature is not None
            or args.anchor_temperatures is not None
            or args.anchor_reference_temperature is not None
        ):
            parser.error(
                "Cannot combine --greedy with --anchor-temperature(s) or "
                "--anchor-reference-temperature; use --anchor-temperature 0 instead"
            )
        try:
            parse_anchor_temperatures(
                temperature=args.anchor_temperature,
                temperatures=args.anchor_temperatures,
            )
            if args.anchor_reference_temperature is not None:
                validate_anchor_temperature(
                    args.anchor_reference_temperature,
                    field_name="anchor_reference_temperature",
                )
        except ValueError as exc:
            parser.error(str(exc))

        verified_candidates: dict[str, Path] = {}
        ledger_ls: int | None = None
        ledger_temps: Sequence[float | int | str] | None = None
        ledger_ref_temp: float | None = None
        ledger_headline: str | None = None
        ledger_telemetry: bool = False
        ledger_pool: str | None = None
        ledger_seed_bank: str | None = None
        ledger_seat_counts: Sequence[int] | None = None
        if args.ledger is not None and args.candidates is None and args.references is None:
            assert args.input_dir is not None
            ledger_doc = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
            anchor_spec_doc = (
                ledger_doc.get("anchor_eval")
                if isinstance(ledger_doc, Mapping)
                and isinstance(ledger_doc.get("anchor_eval"), Mapping)
                else {}
            )
            if isinstance(anchor_spec_doc.get("temperatures"), Sequence) and not isinstance(
                anchor_spec_doc.get("temperatures"), (str, bytes)
            ):
                ledger_temps = [float(x) for x in anchor_spec_doc["temperatures"]]
            if anchor_spec_doc.get("reference_temperature") is not None:
                ledger_ref_temp = float(anchor_spec_doc["reference_temperature"])
            if anchor_spec_doc.get("headline_metric") is not None:
                ledger_headline = str(anchor_spec_doc["headline_metric"])
            ledger_telemetry = bool(anchor_spec_doc.get("telemetry", False))
            if anchor_spec_doc.get("anchor_pool") is not None:
                ledger_pool = str(anchor_spec_doc["anchor_pool"])
            if anchor_spec_doc.get("seed_bank") is not None:
                ledger_seed_bank = str(anchor_spec_doc["seed_bank"])
            if isinstance(anchor_spec_doc.get("opponent_seat_counts"), Sequence) and not isinstance(
                anchor_spec_doc.get("opponent_seat_counts"), (str, bytes)
            ):
                ledger_seat_counts = [int(x) for x in anchor_spec_doc["opponent_seat_counts"]]
            if (
                args.anchor_pool is not None
                and ledger_pool is not None
                and normalize_anchor_pool(args.anchor_pool) != normalize_anchor_pool(ledger_pool)
            ):
                parser.error(
                    f"Conflicting --anchor-pool={args.anchor_pool!r} and ledger "
                    f"anchor_pool={ledger_pool!r}"
                )
            if (
                args.anchor_seed_bank is not None
                and ledger_seed_bank is not None
                and normalize_anchor_seed_bank(args.anchor_seed_bank)
                != normalize_anchor_seed_bank(ledger_seed_bank)
            ):
                parser.error(
                    f"Conflicting --anchor-seed-bank={args.anchor_seed_bank!r} and ledger "
                    f"seed_bank={ledger_seed_bank!r}"
                )
            eff_pool = normalize_anchor_pool(args.anchor_pool or ledger_pool)
            if eff_pool is not None and args.reference_labels is not None:
                parser.error(
                    "Cannot combine --anchor-pool with --reference-labels; "
                    "named anchor pools reorder references by SHA-256 and use pool labels."
                )
            (
                anchor_cands,
                anchor_refs,
                anchor_scripted,
                ledger_ls,
                verified_candidates,
            ) = load_staged_ledger_anchor_inputs(
                args.input_dir,
                args.ledger,
                device=dev,
                explicit_candidate_labels=args.labels,
                explicit_reference_labels=args.reference_labels,
                amp=args.amp,
                use_channels_last=args.use_channels_last,
                fast_learner_ops=args.fast_learner_ops,
                compile_model=eff_compile,
            )
            eff_seat_counts: Sequence[int] | None = ledger_seat_counts
            if eff_pool is not None:
                pool_spec = get_anchor_pool_spec(eff_pool)
                if args.anchor_scripted is not None:
                    req_scr = parse_anchor_scripted_opponents(args.anchor_scripted)
                    if req_scr != pool_spec["scripted_opponents"]:
                        parser.error(
                            f"Conflicting --anchor-scripted={args.anchor_scripted!r} for "
                            f"--anchor-pool {eff_pool}"
                        )
                anchor_scripted = pool_spec["scripted_opponents"]
                eff_seat_counts = pool_spec["opponent_seat_counts"]
            elif args.anchor_scripted is not None:
                anchor_scripted = parse_anchor_scripted_opponents(args.anchor_scripted)
        else:
            eff_pool = normalize_anchor_pool(args.anchor_pool)
            if eff_pool is not None and args.reference_labels is not None:
                parser.error(
                    "Cannot combine --anchor-pool with --reference-labels; "
                    "named anchor pools reorder references by SHA-256 and use pool labels."
                )
            eff_seat_counts = None
            cand_sources = args.candidates if args.candidates is not None else args.policies
            if not cand_sources:
                parser.error("--mode anchor requires --candidates DIR_OR_LIST")
            cand_paths = discover_eval_checkpoints(
                cand_sources, latest_per_run=bool(args.latest_per_run), min_checkpoints=1
            )
            ref_paths = (
                discover_eval_checkpoints(
                    args.references, latest_per_run=bool(args.latest_per_run), min_checkpoints=0
                )
                if args.references
                else []
            )
            if eff_pool is not None and not ref_paths:
                parser.error(
                    f"--anchor-pool {eff_pool} requires --references supplying checkpoint paths "
                    "matching the pool's committed SHA-256s"
                )
            if args.labels is not None:
                resolve_unique_labels(cand_paths, args.labels)
            if eff_pool is None and args.reference_labels is not None and ref_paths:
                resolve_unique_labels(ref_paths, args.reference_labels)

            loaded_by_resolved: dict[Path, LoadedEvalPolicy] = {}
            for p_cand in [*cand_paths, *ref_paths]:
                rp = Path(p_cand).resolve()
                if rp not in loaded_by_resolved:
                    loaded_by_resolved[rp] = load_eval_policy(
                        rp,
                        device=dev,
                        label=None,
                        amp=args.amp,
                        use_channels_last=args.use_channels_last,
                        fast_learner_ops=args.fast_learner_ops,
                        compile_model=eff_compile,
                    )
            raw_cands = [loaded_by_resolved[Path(p).resolve()] for p in cand_paths]
            anchor_cands = relabel_policies(raw_cands, args.labels)

            raw_refs_all = [loaded_by_resolved[Path(p).resolve()] for p in ref_paths]
            if eff_pool is not None:
                pool_spec = get_anchor_pool_spec(eff_pool)
                if args.anchor_scripted is not None:
                    req_scr = parse_anchor_scripted_opponents(args.anchor_scripted)
                    if req_scr != pool_spec["scripted_opponents"]:
                        parser.error(
                            f"Conflicting --anchor-scripted={args.anchor_scripted!r} for "
                            f"--anchor-pool {eff_pool}"
                        )
                try:
                    raw_refs = resolve_anchor_pool_items(
                        eff_pool,
                        [*raw_refs_all, *raw_cands],
                        get_sha256=lambda pol: pol.source_checkpoint_sha256,
                        source_label="--references",
                    )
                except ValueError as exc:
                    parser.error(str(exc))
                anchor_refs = relabel_policies(raw_refs, args.reference_labels)
                anchor_scripted = pool_spec["scripted_opponents"]
                eff_seat_counts = pool_spec["opponent_seat_counts"]
            else:
                anchor_refs = (
                    relabel_policies(raw_refs_all, args.reference_labels) if raw_refs_all else []
                )
                anchor_scripted = parse_anchor_scripted_opponents(args.anchor_scripted)

        try:
            eff_anchor_seed, eff_seed_bank = resolve_anchor_seed(
                seed=args.seed,
                anchor_seed=args.anchor_seed,
                seed_bank=(args.anchor_seed_bank or ledger_seed_bank),
            )
        except ValueError as exc:
            parser.error(str(exc))

        req_ls = (
            args.anchor_learner_slots
            if args.anchor_learner_slots is not None
            else args.learner_slots
        )
        eff_anchor_ls = (
            int(req_ls)
            if req_ls is not None
            else (int(ledger_ls) if ledger_ls is not None else int(DEFAULT_ANCHOR_LEARNER_SLOTS))
        )
        req_envs = args.anchor_worlds if args.anchor_worlds is not None else args.num_envs
        eff_anchor_envs = DEFAULT_ANCHOR_NUM_ENVS if req_envs is None else int(req_envs)
        eff_temperatures = (
            args.anchor_temperatures
            if args.anchor_temperatures is not None
            else (None if args.anchor_temperature is not None else ledger_temps)
        )
        eff_ref_temp = (
            args.anchor_reference_temperature
            if args.anchor_reference_temperature is not None
            else ledger_ref_temp
        )
        eff_headline = (
            args.anchor_headline_metric
            if args.anchor_headline_metric is not None
            else (ledger_headline or DEFAULT_ANCHOR_HEADLINE_METRIC)
        )
        eff_telemetry = bool(args.anchor_telemetry) or bool(ledger_telemetry)
        with SignalStopFlag() as stop_flag:
            result = evaluate_anchor(
                anchor_cands,
                anchor_refs,
                scripted_opponents=(None if eff_pool else anchor_scripted),
                opponent_seat_counts=eff_seat_counts,
                anchor_pool=eff_pool,
                seed_bank=eff_seed_bank,
                num_envs=eff_anchor_envs,
                learner_slots=eff_anchor_ls,
                burnin_ticks=(
                    DEFAULT_ANCHOR_BURNIN_TICKS
                    if args.burnin_ticks is None
                    else int(args.burnin_ticks)
                ),
                window_ticks=(
                    DEFAULT_ANCHOR_WINDOW_TICKS
                    if args.window_ticks is None
                    else int(args.window_ticks)
                ),
                greedy=bool(args.greedy),
                temperature=args.anchor_temperature,
                temperatures=eff_temperatures,
                reference_temperature=eff_ref_temp,
                headline_metric=eff_headline,
                telemetry=eff_telemetry,
                seed=eff_anchor_seed,
                bootstrap_samples=int(args.bootstrap_samples),
                arena_radius=args.arena_radius,
                num_snakes=args.num_snakes,
                output_dir=args.output_dir,
                verified_candidate_paths=verified_candidates,
                max_wall_seconds=args.max_wall_seconds,
                should_stop=lambda: stop_flag.stopped,
            )
    else:
        if mode == "round-robin":
            if args.round_robin is not None:
                ckpt_paths = discover_round_robin_checkpoints(
                    args.round_robin, latest_per_run=bool(args.latest_per_run)
                )
            elif args.policies is not None:
                ckpt_paths = discover_round_robin_checkpoints(
                    args.policies, latest_per_run=bool(args.latest_per_run)
                )
            elif ledger_paths:
                ckpt_paths = ledger_paths
            else:
                parser.error("--mode round-robin requires --round-robin or --policies")
        elif mode == "long-game":
            if args.policy is not None and args.policies is not None:
                parser.error("Pass either --policy or --policies (not both) for long-game")
            if args.policy is not None:
                ckpt_paths = [Path(args.policy).resolve()]
            elif args.policies is not None:
                if len(args.policies) != 1:
                    parser.error(f"long-game expects exactly 1 policy, got {len(args.policies)}")
                ckpt_paths = [Path(args.policies[0]).resolve()]
            elif len(ledger_paths) == 1:
                ckpt_paths = ledger_paths
            else:
                parser.error("long-game requires --policy PATH.pt")
        else:
            raw_pols = args.policies if args.policies is not None else ledger_paths
            if not raw_pols or not (2 <= len(raw_pols) <= 6):
                parser.error(
                    "head-to-head requires 2 to 6 checkpoints via --policies, got "
                    f"{0 if not raw_pols else len(raw_pols)}"
                )
            ckpt_paths = [Path(p).resolve() for p in raw_pols]

        explicit_labels = args.labels if args.labels is not None else ledger_labels
        if explicit_labels is not None:
            resolve_unique_labels(ckpt_paths, explicit_labels)

        use_ledger_policies = (
            args.ledger is not None
            and args.round_robin is None
            and args.policies is None
            and args.policy is None
            and bool(ledger_paths)
        )
        if use_ledger_policies:
            assert args.input_dir is not None and args.ledger is not None
            loaded_policies, verified_pairs = load_staged_ledger_policies(
                args.input_dir,
                args.ledger,
                device=dev,
                explicit_labels=args.labels,
                amp=args.amp,
                use_channels_last=args.use_channels_last,
                fast_learner_ops=args.fast_learner_ops,
                compile_model=eff_compile,
            )
        elif len(ckpt_paths) == 1 and _is_eval_policy_bundle_file(ckpt_paths[0]):
            raw_policies = load_eval_policy_bundle(
                ckpt_paths[0],
                device=dev,
                amp=args.amp,
                use_channels_last=args.use_channels_last,
                fast_learner_ops=args.fast_learner_ops,
                compile_model=eff_compile,
            )
            loaded_policies = relabel_policies(raw_policies, explicit_labels)
        else:
            raw_policies = [
                load_eval_policy(
                    p,
                    device=dev,
                    label=None,
                    amp=args.amp,
                    use_channels_last=args.use_channels_last,
                    fast_learner_ops=args.fast_learner_ops,
                    compile_model=eff_compile,
                )
                for p in ckpt_paths
            ]
            loaded_policies = relabel_policies(raw_policies, explicit_labels)

        main_started = time.perf_counter()
        with SignalStopFlag() as stop_flag:

            def _coop_stop() -> bool:
                """Return True on a stop signal or once ``--max-wall-seconds`` has elapsed."""
                if stop_flag.stopped:
                    return True
                if args.max_wall_seconds is not None:
                    return (time.perf_counter() - main_started) >= float(args.max_wall_seconds)
                return False

            if mode == "head-to-head":
                result = evaluate_head_to_head(
                    loaded_policies,
                    num_envs=DEFAULT_H2H_NUM_ENVS if args.num_envs is None else int(args.num_envs),
                    burnin_ticks=(
                        DEFAULT_H2H_BURNIN_TICKS
                        if args.burnin_ticks is None
                        else int(args.burnin_ticks)
                    ),
                    window_ticks=(
                        DEFAULT_H2H_WINDOW_TICKS
                        if args.window_ticks is None
                        else int(args.window_ticks)
                    ),
                    mass_bin_ticks=int(args.mass_bin_ticks),
                    greedy=bool(args.greedy),
                    seed=eff_seed,
                    bootstrap_samples=int(args.bootstrap_samples),
                    should_stop=_coop_stop,
                    arena_radius=args.arena_radius,
                    num_snakes=args.num_snakes,
                )
            elif mode == "round-robin":
                result = evaluate_round_robin(
                    loaded_policies,
                    num_envs=DEFAULT_H2H_NUM_ENVS if args.num_envs is None else int(args.num_envs),
                    burnin_ticks=(
                        DEFAULT_H2H_BURNIN_TICKS
                        if args.burnin_ticks is None
                        else int(args.burnin_ticks)
                    ),
                    window_ticks=(
                        DEFAULT_H2H_WINDOW_TICKS
                        if args.window_ticks is None
                        else int(args.window_ticks)
                    ),
                    mass_bin_ticks=int(args.mass_bin_ticks),
                    greedy=bool(args.greedy),
                    seed=eff_seed,
                    bootstrap_samples=int(args.bootstrap_samples),
                    bt_prior_wins=float(args.bt_prior),
                    batched=bool(args.batched_pairs),
                    max_pairs_per_batch=args.max_pairs_per_batch,
                    output_dir=args.output_dir,
                    verified_pair_paths=verified_pairs,
                    max_wall_seconds=args.max_wall_seconds,
                    should_stop=lambda: stop_flag.stopped,
                    arena_radius=args.arena_radius,
                    num_snakes=args.num_snakes,
                )
            else:
                l_edges = _parse_positive_int_csv(args.life_age_edges, "--life-age-edges")
                v_edges = _parse_positive_int_csv(args.victim_length_edges, "--victim-length-edges")
                result = evaluate_long_game(
                    loaded_policies[0],
                    num_envs=(
                        DEFAULT_LONG_GAME_NUM_ENVS if args.num_envs is None else int(args.num_envs)
                    ),
                    burnin_ticks=(
                        DEFAULT_LONG_GAME_BURNIN_TICKS
                        if args.burnin_ticks is None
                        else int(args.burnin_ticks)
                    ),
                    window_ticks=(
                        DEFAULT_LONG_GAME_WINDOW_TICKS
                        if args.window_ticks is None
                        else int(args.window_ticks)
                    ),
                    learner_slots=args.learner_slots,
                    opponent_policy=args.opponent_policy,
                    num_world_age_bins=int(args.num_world_age_bins),
                    life_age_edges=l_edges,
                    victim_length_edges=v_edges,
                    greedy=bool(args.greedy),
                    seed=eff_seed,
                    should_stop=_coop_stop,
                    arena_radius=args.arena_radius,
                    num_snakes=args.num_snakes,
                )

    md_text = format_eval_markdown(result)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_create_only_json(out_dir / "eval_result.json", result)
        write_create_only_artifact(out_dir / "summary.md", md_text.encode("utf-8"))
    if args.json_out is not None:
        write_create_only_json(Path(args.json_out), result)

    print(md_text, end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
