#!/usr/bin/env python3
"""Tier-1 screen (non-authoritative): Apex + v9 K8S vs Apex + released v8(8), via RunPod fan-out.

Pre-registration: ``protocol.md`` beside this file. Arms (paired on every world):

  A  champion + ``free-space-veto/v8-space-and-head(lambda=8.0)`` (released Watch-hero veto).
  B  champion + ``free-space-veto/v9-opponent-forecast(lambda=8.0,k=8,hazard=soft)`` with
     the diagnostic-only reference v8(8) (counts decisions where B differs from A's rule).
  C  A repeated on the first 2 worlds per mix (determinism control, same platform).
  D  B repeated on the first 2 worlds per mix (replay control, same platform).

Amendment 1 (2026-10-04, ``amendment_per_world_platform_2026-10-04.json``, protocol.md):
platform consistency is required per WORLD, not per run. All arms and controls of one
(mix, world_seed) must share one platform (the runner dispatches them as one unit to one
worker); different worlds may come from different platforms (an old pod run plus a
serverless completion). Plan, episodes, seeds, arms, metric and decision rule are unchanged.

Episodes are played by the RunPod fan-out runner (``research/runpod_fanout``, wrapper
``apex-veto-v9-screen-v1`` -> this module's :data:`SPEC`, live engine), whose pod side calls
``dev_screen.run_episode`` exactly as a local screen would. Commands:

  plan          print the pre-registered plan (no side effects)
  export-jobs   preflight (binding, disjointness, roster parity) then write ``episodes.json``
                and ``runpod_job.json`` at a commit the runner can run
  merge-records intake the runner's records (provenance + one platform per world) and
                write ``summary.json`` with the pre-registered decision
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.apex_safety_20260926 import dev_screen  # noqa: E402
from research.apex_veto_v7_lambda_sweep_20261002 import sweep as v7sweep  # noqa: E402
from research.apex_veto_v8_screen_20261002 import screen as v8screen  # noqa: E402
from research.apex_veto_v9_dev_sweep_20261003 import sweep as v9sweep  # noqa: E402
from research.apex_veto_v9_screen_20261003 import fanout_jobs  # noqa: E402

HERE = Path(__file__).resolve().parent
SCREEN_ID = "apex-veto-v9-screen-v1"
SCHEMA = "apex-veto-v9-screen/v1"
EPISODES_SCHEMA = "apex-veto-v9-screen-episodes/v1"
AUTHORITY = "screen (Tier-1, non-authoritative)"
DOMAIN = SCREEN_ID
NAMESPACE = "worlds"
WRAPPER = SCREEN_ID
PAIR_ARMS = ("A", "B")
CONTROLS = {"C": "A", "D": "B"}  # control arm -> the arm it repeats
ALL_ARMS = (*PAIR_ARMS, *CONTROLS)
CONTROL_WORLDS = 2
WORLDS_PER_MIX = 60
HORIZON = dev_screen.HORIZON
ENGINE = "live"
LAMBDA = 8.0
B_CONFIG = (8, "soft")  # (k, hazard): the DEV sweep's SELECTED arm K8S
SWEEP_ARM_OF = {"A": "A", "B": "K8S"}  # this screen's arm -> the DEV sweep's installer
JOB_ID = "v9screen-k8s-v1"
MAX_WALL_MINUTES = 240.0
EXCLUSION_PREFIX = 1000
# Exploratory soft-k mini-sweep domains (built beside this screen): never consumable here.
SOFTK_DOMAINS = ("apex-veto-v9-softk-dev-v1", "apex-veto-v9-softk-dev-smoke-v1")
PACKAGE_FILES = (
    "research/apex_veto_v9_screen_20261003/screen.py",
    "research/apex_veto_v9_screen_20261003/fanout_jobs.py",
    "research/apex_veto_v9_screen_20261003/protocol.md",
    "research/apex_veto_v9_dev_sweep_20261003/sweep.py",
    # Code the decision depends on (statistics, validators, roster/world helpers).
    "research/apex_veto_v8_screen_20261002/screen.py",
    "research/apex_veto_v7_lambda_sweep_20261002/sweep.py",
    "research/apex_safety_20260926/dev_screen.py",
    "src/scripts/eval_stats.py",
    "src/evaluation/strict_promotion.py",
)
# The DEV sweep that selected K8S (protocol.md, "Where K8S came from"), bound by sha256.
SWEEP_SUMMARY = Path(
    "/Users/josenunez/Projects/ml/snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003"
    "/run-v1/merged/summary.json"
)
SWEEP_SUMMARY_SHA256 = "1a8c483edbcb7b82f3781fdc4a80e852bd83f249ff8c1a0f485307446c8eed6c"
DECISION_RULE = (
    "per world and mix d = mass_integral(B) - mass_integral(A) (B = v9 lambda 8 k 8 soft, "
    "A = released v8 lambda 8). Per mix: mean, sd, one-sided 90% bounds mean -/+ t(0.90, n-1) "
    "sd/sqrt(n); a mix LOSS iff its upper bound < 0. Pooled: equal-weight mean of the 3 mix "
    "means, SE^2 = (1/9) sum s_m^2/n_m, Welch-Satterthwaite df, lower bound mean - t(0.90, df) "
    "SE. In order: INVALID_SELF_CHECK_FAILED (incl. provenance, one platform per world "
    "[Amendment 1; was: per run], pairing), "
    "INCOMPLETE, INVALID_NONDETERMINISTIC (C vs A, D vs B); ADVANCE iff pooled mean > 0 AND "
    "pooled lower bound > 0 AND no mix LOSS; else NOT_ADVANCED. (The v8 screen's rule.)"
)

INSTALLERS: Dict[str, Any] = {
    "A": v9sweep.INSTALLERS[SWEEP_ARM_OF["A"]],
    "B": v9sweep.INSTALLERS[SWEEP_ARM_OF["B"]],
}
INSTALLERS.update({control: INSTALLERS[arm] for control, arm in CONTROLS.items()})


def base_arm(arm: str) -> str:
    return CONTROLS.get(arm, arm)


def arm_method(arm: str) -> str:
    return v9sweep.arm_method(SWEEP_ARM_OF[base_arm(arm)])


def expected_descriptor(arm: str) -> Dict[str, Any]:
    return v9sweep.expected_descriptor(SWEEP_ARM_OF[base_arm(arm)])


def earlier_namespaces(prefix: int = EXCLUSION_PREFIX) -> Dict[str, List[int]]:
    """The v9 DEV sweep's extra banks (minus this domain) plus the soft-k mini-sweep's."""
    out = v9sweep.earlier_namespaces(DOMAIN, prefix)
    for name in SOFTK_DOMAINS:
        out[f"{name}/{NAMESPACE}[0:{prefix}]"] = [
            dev_screen.uint32_seed(name, NAMESPACE, i) for i in range(prefix)
        ]
    return out


SPEC = dev_screen.ScreenSpec(
    name=SCREEN_ID,
    schema=SCHEMA,
    authority=AUTHORITY,
    domain=DOMAIN,
    namespace=NAMESPACE,
    protocol=HERE / "protocol.md",
    arm_vetoes=dict(INSTALLERS),
    extra_namespaces=earlier_namespaces(),
    require_slot_locks=True,
    require_ac_power=True,
    owner="Apex safety lane",
    max_wall_seconds=MAX_WALL_MINUTES * 60,
)


# ---------------------------------------------------------------- binding and plan


def check_sweep_binding(path: Path = SWEEP_SUMMARY, sha256: str = SWEEP_SUMMARY_SHA256) -> Dict:
    """The DEV sweep summary must still have its bytes and say SELECTED = K8S."""
    if not Path(path).is_file():
        return {"ok": False, "reason": f"missing {path}"}
    actual = dev_screen.sha256_file(Path(path))
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    selection = doc.get("selection") or {}
    ok = (
        actual == sha256
        and doc.get("smoke") is False
        and selection.get("status") == "SELECTED"
        and selection.get("passes") is True
        and selection.get("selected_arm") == SWEEP_ARM_OF["B"]
        and selection.get("selected_config")
        == {"forecast_frames": B_CONFIG[0], "hazard": B_CONFIG[1]}
    )
    return {"ok": ok, "path": str(path), "sha256": actual, "selection": selection}


def screen_seeds(count: int = WORLDS_PER_MIX) -> List[int]:
    return dev_screen.screen_seeds(count, DOMAIN, NAMESPACE)


def plan(seeds: Sequence[int]) -> List[Tuple[str, Mapping[str, Any]]]:
    """All episodes: A then B per (world, mix) in (world index, mix) order, then controls."""
    rows = dev_screen._design_rows(seeds)
    index = {int(seed): i for i, seed in enumerate(seeds)}
    order = {mix: i for i, mix in enumerate(dev_screen.MIXES)}
    ordered = sorted(rows, key=lambda row: (index[int(row["world_seed"])], order[row["mix"]]))
    out: List[Tuple[str, Mapping[str, Any]]] = [(arm, row) for row in ordered for arm in PAIR_ARMS]
    for control in CONTROLS:
        for mix in dev_screen.MIXES:
            first = [row for row in rows if row["mix"] == mix][:CONTROL_WORLDS]
            out.extend((control, row) for row in first)
    return out


def plan_keys(seeds: Sequence[int]) -> List[List[Any]]:
    return [[arm, row["mix"], int(row["world_seed"])] for arm, row in plan(seeds)]


def episode_specs(seeds: Sequence[int], commit: str) -> List[Dict[str, Any]]:
    index = {int(seed): i for i, seed in enumerate(seeds)}
    sources = fanout_jobs.source_sha256s(v9sweep.VETO_SOURCES + v9sweep.SIMD_SOURCES, commit)
    identity = {arm: v9sweep.arm_identity(SWEEP_ARM_OF[arm], sources) for arm in PAIR_ARMS}
    return [
        {
            "screen_id": SCREEN_ID,
            "arm": arm,
            "repeats": CONTROLS.get(arm),
            "arm_identity": identity[base_arm(arm)],
            "mix": row["mix"],
            "world_seed": int(row["world_seed"]),
            "world_index": index[int(row["world_seed"])],
            "horizon": HORIZON,
            "engine": ENGINE,
            "roster_member_sha256s": [slot["member_sha256"] for slot in row["slots"]],
        }
        for arm, row in plan(seeds)
    ]


def disjointness(seeds: Sequence[int], pilot_output: Path | None) -> Dict[str, Any]:
    """The v9 DEV sweep's fail-closed check for this domain plus the soft-k banks."""
    base = v9sweep.disjointness(seeds, DOMAIN, pilot_output)
    mine = {int(s) for s in seeds}
    softk = {
        name: sorted(mine & set(values))
        for name, values in earlier_namespaces().items()
        if any(name.startswith(d) for d in SOFTK_DOMAINS)
    }
    base["softk_overlaps"] = {k: v for k, v in softk.items() if v}
    base["disjoint"] = bool(base["disjoint"]) and not base["softk_overlaps"]
    return base


# ---------------------------------------------------------------- self-check


def check_entry(entry: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Gating failures and reported warnings for one screen entry."""
    from src.evaluation.strict_promotion import (
        StrictPromotionArtifactError,
        _expected_world_identity,
        _validate_candidate_wrapper_probe,
    )

    arm = entry.get("arm")
    if arm not in INSTALLERS:
        return {"failures": [f"unknown arm {arm!r}"], "warnings": []}
    failures: List[str] = []
    warnings: List[str] = []
    if entry.get("schema_version") != SCHEMA or entry.get("authority") != AUTHORITY:
        failures.append("entry schema/authority is not this screen's")
    if entry.get("screen") != SCREEN_ID or entry.get("hero_sha256") != dev_screen.CHAMPION[1]:
        failures.append("entry screen id or hero sha256 differs")
    if entry.get("safety_veto") is not True or entry.get("safety_veto_method") != arm_method(arm):
        failures.append(f"entry veto flag/method is not arm {arm}'s")
    record = entry.get("record") if isinstance(entry.get("record"), Mapping) else {}
    probe = (record.get("probes") or {}).get("safety_veto")
    try:
        _validate_candidate_wrapper_probe(probe, expected_descriptor(arm))
    except (StrictPromotionArtifactError, TypeError, KeyError) as exc:
        failures.append(f"safety_veto probe is not arm {arm}'s veto: {exc}")
    if record.get("seed") != entry.get("world_seed"):
        failures.append("record seed differs from the entry's world seed")
    mass = record.get("mass_integral")
    if not isinstance(mass, (int, float)) or isinstance(mass, bool) or not math.isfinite(mass):
        failures.append("mass_integral is not a finite number")
    counters = (probe.get("counters") or {}) if isinstance(probe, Mapping) else {}
    if record.get("evaluation_profile_digest") != dev_screen.PROFILE_DIGEST:
        failures.append("evaluation_profile_digest is not promotion-v2-watch-rect")
    row = {
        "world_seed": entry.get("world_seed"),
        "mix": entry.get("mix"),
        "slots": [{"member_sha256": s} for s in entry.get("roster_member_sha256s") or []],
    }
    if record.get("world_identity") != _expected_world_identity(row):
        failures.append("world_identity does not match the materialized roster")
    denominators = record.get("denominators") or {}
    if denominators.get("scored_frames") != HORIZON:
        failures.append("denominators.scored_frames is not the H5000 horizon")
    if counters.get("decisions") != denominators.get("decision_frames"):
        failures.append("veto decisions differ from denominators.decision_frames")
    diagnostics = entry.get("veto_diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, Mapping) else {}
    if base_arm(arm) == "A":
        if "head_checks" not in diagnostics:
            warnings.append(f"arm {arm} v8 counters missing")
    elif (
        "action_differs_from_reference" not in diagnostics
        or diagnostics.get("reference_lambda") != LAMBDA
        or diagnostics.get("reference_decisions") != counters.get("decisions")
        or diagnostics.get("forecast_frames") != B_CONFIG[0]
        or diagnostics.get("hazard") != B_CONFIG[1]
    ):
        failures.append(f"arm {arm} v9 diagnostics missing or not K8S with reference 8")
    elif not v9sweep.v9_identities_hold(diagnostics, counters):
        warnings.append(f"arm {arm} v9 counters disagree with the probe's v2 counters")
    return {"failures": failures, "warnings": warnings}


def self_check(entries: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    planned = {int(seed) for seed in seeds}
    failures: List[str] = []
    warnings: List[str] = []
    seen = set()
    for entry in entries:
        name = f"{entry.get('arm')}-{entry.get('mix')}-{entry.get('world_seed')}"
        result = check_entry(entry)
        if entry.get("world_seed") not in planned:
            result["failures"].append("world seed is not a planned seed")
        if name in seen:
            result["failures"].append("duplicate episode")
        seen.add(name)
        failures.extend(f"{name}: {m}" for m in result["failures"])
        warnings.extend(f"{name}: {m}" for m in result["warnings"])
    return {
        "entries": len(entries),
        "failures": failures,
        "warnings": warnings,
        "passes": not failures and bool(entries),
    }


# ---------------------------------------------------------------- analysis

V9_REPORTED = (
    "decisions",
    "no_spacious",
    "no_spacious_forecast_only",
    "rescue_decisions",
    "rescue_switches",
    "spacious_tightened",
    "landing_tightened",
    "rerank_changes",
    "head_risky_vetoes",
    "action_differs_from_reference",
    "forecast_builds",
    "apply_seconds_total",
)
ENCLOSURE_CAUSES = ("self", "enemy_body")


def _cause(record: Mapping[str, Any]) -> str:
    cause = (record.get("probes") or {}).get("death_cause")
    return "survived" if cause is None else str(cause)


def paired_table(entries: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    """Per mix: paired deltas with bounds, survival, death causes, B's v9 counters."""
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e for e in entries}
    per_mix: Dict[str, Any] = {}
    for mix in dev_screen.MIXES:
        paired = [s for s in seeds if ("A", mix, s) in by_key and ("B", mix, s) in by_key]
        a = [by_key[("A", mix, s)]["record"] for s in paired]
        b = [by_key[("B", mix, s)]["record"] for s in paired]
        deltas = [rb["mass_integral"] - ra["mass_integral"] for ra, rb in zip(a, b)]
        surv = [rb["survival_fraction"] - ra["survival_fraction"] for ra, rb in zip(a, b)]
        causes = {
            arm: {
                cause: sum(1 for r in records if _cause(r) == cause)
                for cause in sorted({_cause(r) for r in records})
            }
            for arm, records in (("A", a), ("B", b))
        }
        b_diag = [by_key[("B", mix, s)].get("veto_diagnostics") or {} for s in paired]
        counters = {key: sum(float(d.get(key) or 0) for d in b_diag) for key in V9_REPORTED}
        decisions = counters["decisions"]
        per_mix[mix] = {
            "paired_worlds": len(paired),
            "paired_seeds": paired,
            "mass_integral": {
                "mean_A": v7sweep._mean([r["mass_integral"] for r in a]),
                "mean_B": v7sweep._mean([r["mass_integral"] for r in b]),
                "deltas_B_minus_A": deltas,
                **v8screen.mix_bounds(deltas),
                "wins_B": sum(1 for d in deltas if d > 0),
                "losses_B": sum(1 for d in deltas if d < 0),
                "ties": sum(1 for d in deltas if d == 0),
            },
            "survival_fraction": {
                "mean_A": v7sweep._mean([r["survival_fraction"] for r in a]),
                "mean_B": v7sweep._mean([r["survival_fraction"] for r in b]),
                "mean_delta": v7sweep._mean(surv),
                "survived_A": causes["A"].get("survived", 0),
                "survived_B": causes["B"].get("survived", 0),
            },
            "death_causes": causes,
            "head_on_deaths": {arm: causes[arm].get("head_on", 0) for arm in ("A", "B")},
            "enclosure_type_deaths": {
                arm: sum(causes[arm].get(c, 0) for c in ENCLOSURE_CAUSES) for arm in ("A", "B")
            },
            "v9_counters_B": counters,
            "rescue_switch_rate_B": counters["rescue_switches"] / decisions if decisions else None,
            "no_spacious_rate_B": counters["no_spacious"] / decisions if decisions else None,
            "differs_from_A_rule_rate_B": (
                counters["action_differs_from_reference"] / decisions if decisions else None
            ),
            "episodes_B_differs_from_A_rule": sum(
                1 for d in b_diag if (d.get("action_differs_from_reference") or 0) > 0
            ),
        }
    return per_mix


def summarize(
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    *,
    planned_keys: Sequence[Sequence[Any]],
    intake_problems: Sequence[str] = (),
    source: Mapping[str, Any],
) -> Dict[str, Any]:
    """The pre-registered decision (protocol.md) plus reported tables. JSON-safe."""
    check = self_check(entries, seeds)
    extra = list(intake_problems) + v8screen.pairing_failures(entries)
    if extra:
        check["failures"] = list(check["failures"]) + extra
        check["passes"] = False
    per_mix = paired_table(entries, seeds)
    control_planned = sum(1 for key in planned_keys if key[0] in CONTROLS)
    controls = v8screen.control_report(entries, control_planned)
    got = {(e["arm"], e["mix"], int(e["world_seed"])) for e in entries}
    missing = [list(k) for k in planned_keys if (k[0], k[1], int(k[2])) not in got]
    complete = not missing and len(entries) == len(planned_keys)
    deltas = {m: per_mix[m]["mass_integral"]["deltas_B_minus_A"] for m in dev_screen.MIXES}
    pooled = v8screen.pooled_bound(deltas)
    rule = v8screen.decide({m: per_mix[m]["mass_integral"] for m in dev_screen.MIXES}, pooled)
    if not check["passes"]:
        decision = "INVALID_SELF_CHECK_FAILED"
    elif not complete:
        decision = "INCOMPLETE"
    elif not controls["passes"]:
        decision = "INVALID_NONDETERMINISTIC"
    else:
        decision = rule["status"]
    all_deltas = [d for m in dev_screen.MIXES for d in deltas[m]]
    informational: Dict[str, Any] = {}
    if all(len(deltas[m]) >= 2 for m in dev_screen.MIXES):
        informational = dict(
            dev_screen.pooled_summaries(
                deltas, {m: per_mix[m]["paired_seeds"] for m in dev_screen.MIXES}
            )
        )
        informational["role"] = "informational only; the decision uses pooled.lower_90"
    totals: Dict[str, Any] = {}
    for key in ("head_on_deaths", "enclosure_type_deaths"):
        totals[key] = {
            arm: sum(per_mix[m][key][arm] for m in dev_screen.MIXES) for arm in ("A", "B")
        }
    totals["survived"] = {
        arm: sum(per_mix[m]["survival_fraction"][f"survived_{arm}"] for m in dev_screen.MIXES)
        for arm in ("A", "B")
    }
    b_counters = {
        key: sum(per_mix[m]["v9_counters_B"][key] for m in dev_screen.MIXES) for key in V9_REPORTED
    }
    decisions = b_counters["decisions"]
    totals["v9_counters_B"] = b_counters
    totals["rescue_switch_rate_B"] = (
        b_counters["rescue_switches"] / decisions if decisions else None
    )
    totals["no_spacious_rate_B"] = b_counters["no_spacious"] / decisions if decisions else None
    summary = {
        "schema_version": SCHEMA,
        "screen_id": SCREEN_ID,
        "authority": AUTHORITY,
        "promotion_authorized": False,
        "complete": complete,
        "missing_episodes": missing,
        "decision": decision,
        "decision_rule": DECISION_RULE,
        "rule_outcome": rule,
        "arms": {"A": arm_method("A"), "B": arm_method("B")},
        "per_mix": per_mix,
        "pooled": {
            **pooled,
            "pairs": len(all_deltas),
            "wins_B": sum(1 for d in all_deltas if d > 0),
            "losses_B": sum(1 for d in all_deltas if d < 0),
            "ties": sum(1 for d in all_deltas if d == 0),
            "sd_all_pairs": v7sweep._sd(all_deltas),
        },
        "pooled_informational": informational,
        "totals": totals,
        "control": controls,
        "self_check": check,
        "source": dict(source),
    }
    return dev_screen.json_safe(summary)


# ---------------------------------------------------------------- commands


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the pre-registered plan (no side effects)")
    export = sub.add_parser("export-jobs", help="write episodes.json + runpod_job.json")
    export.add_argument("--out-dir", required=True, type=Path, help="new dir (must not exist)")
    export.add_argument("--commit", required=True, help="the commit the runner will archive")
    export.add_argument("--pilot-output", type=Path, default=dev_screen.DEFAULT_PILOT_OUTPUT)
    merge = sub.add_parser("merge-records", help="intake runner records -> summary.json")
    merge.add_argument("--records-root", required=True, type=Path)
    merge.add_argument("--episodes", required=True, type=Path)
    merge.add_argument("--out", required=True, type=Path, help="new dir (must not exist)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        seeds = screen_seeds()
        keys = plan_keys(seeds)
        counts: Dict[str, int] = {}
        for key in keys:
            counts[key[0]] = counts.get(key[0], 0) + 1
        print(
            json.dumps(
                {
                    "screen_id": SCREEN_ID,
                    "arms": {arm: arm_method(arm) for arm in ALL_ARMS},
                    "episodes": len(keys),
                    "per_arm": counts,
                    "seeds_head": seeds[:3],
                },
                indent=1,
            )
        )
        return 0
    if args.command == "export-jobs":
        return export_main(args)
    return merge_records_main(args)


def export_main(args: argparse.Namespace) -> int:
    out = Path(args.out_dir).resolve()
    if out.exists():
        print(f"--out-dir {out} exists", file=sys.stderr)
        return 2
    binding = check_sweep_binding()
    if not binding["ok"]:
        print(json.dumps({"sweep_binding_refusal": binding}), file=sys.stderr)
        return 2
    try:
        commit = fanout_jobs.resolve_commit(args.commit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    refusal = fanout_jobs.export_refusal(commit)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    problems = fanout_jobs.runner_problems(commit, WRAPPER, PACKAGE_FILES)
    if problems:
        print(json.dumps({"runner_not_ready": problems}), file=sys.stderr)
        return 2
    seeds = screen_seeds()
    disjoint = disjointness(seeds, args.pilot_output)
    parity = dev_screen.roster_parity_report(args.pilot_output)
    failures = dev_screen.preflight_failures(disjoint, parity, False)
    if failures:
        print(json.dumps({"preflight_failures": failures}), file=sys.stderr)
        return 2
    try:
        specs = episode_specs(seeds, commit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    from src.evaluation.strict_promotion import scripted_agent

    job = fanout_jobs.build_job(
        WRAPPER,
        specs,
        job_id=JOB_ID,
        commit=commit,
        purpose=f"{SCREEN_ID}: Tier-1 screen v9 K8S vs v8(8), 60 worlds/mix H5000",
        max_wall_minutes=MAX_WALL_MINUTES,
        hero_sha256=dev_screen.CHAMPION[1],
        scripted_sha256s=[scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")],
    )
    fanout_jobs.validate_with_runner(job)
    doc = {
        "schema": EPISODES_SCHEMA,
        "screen_id": SCREEN_ID,
        "authority": AUTHORITY,
        "repo_commit": commit,
        "package_sha256s": fanout_jobs.source_sha256s(PACKAGE_FILES, commit),
        "sweep_binding": binding,
        "domain": DOMAIN,
        "namespace": NAMESPACE,
        "seeds": seeds,
        "engine": ENGINE,
        "horizon": HORIZON,
        "profile": {"name": dev_screen.PROFILE_NAME, "digest": dev_screen.PROFILE_DIGEST},
        "config_sha256": dev_screen.CONFIG_SHA256,
        "decision_rule": DECISION_RULE,
        "disjointness": disjoint,
        "roster_parity": parity,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "episodes": specs,
    }
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "episodes.json", dev_screen.json_safe(doc))
    dev_screen.write_new_json(out / "runpod_job.json", job)
    print(json.dumps({"episodes": len(specs), "out_dir": str(out), "repo_commit": commit}))
    return 0


def merge_refusal(doc: Mapping[str, Any]) -> str | None:
    if doc.get("schema") != EPISODES_SCHEMA or doc.get("screen_id") != SCREEN_ID:
        return "episodes file is not this screen's"
    if doc.get("seeds") != screen_seeds() or doc.get("engine") != ENGINE:
        return "episodes file does not hold this screen's worlds/engine"
    if doc.get("episodes") != episode_specs(doc["seeds"], doc["repo_commit"]):
        return "episodes file differs from the pre-registered plan (recomputed specs)"
    # The job commit's package bytes, or exactly Amendment 1's re-pinned files.
    return fanout_jobs.package_refusal(PACKAGE_FILES, doc)


def merge_records_main(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if out.exists():
        print(f"--out {out} exists", file=sys.stderr)
        return 2
    try:
        doc = json.loads(Path(args.episodes).read_text(encoding="utf-8"))
        records = fanout_jobs.load_records(args.records_root, SCREEN_ID)
        refusal = merge_refusal(doc)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot read the inputs: {exc}", file=sys.stderr)
        return 2
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    entries, problems, provenance = fanout_jobs.intake(records, doc, WRAPPER)
    if any("not in the plan" in p or "fanout stamp" in p for p in problems):
        print(json.dumps({"intake_refusal": problems[:20]}), file=sys.stderr)
        return 2
    summary = summarize(
        entries,
        doc["seeds"],
        planned_keys=[[e["arm"], e["mix"], int(e["world_seed"])] for e in doc["episodes"]],
        intake_problems=problems,
        source={
            "commit": doc["repo_commit"],
            "provenance": provenance,
            "merge_source": fanout_jobs.tree_state(),
            "amendment": fanout_jobs.applied_amendment(PACKAGE_FILES, doc),
        },
    )
    summary["decision_rule_exported"] = doc.get("decision_rule")
    summary["episodes_file_sha256"] = dev_screen.sha256_file(Path(args.episodes))
    summary["records_root"] = str(Path(args.records_root).resolve())
    summary["merged_utc"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "summary.json", dev_screen.json_safe(summary))
    print(json.dumps({"decision": summary["decision"], "complete": summary["complete"]}))
    return 0 if summary["self_check"]["passes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
