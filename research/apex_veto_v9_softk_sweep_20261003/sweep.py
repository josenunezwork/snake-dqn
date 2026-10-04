#!/usr/bin/env python3
"""EXPLORATORY soft-k mini-sweep (Tier-1 dev, non-authoritative): v9 soft at k = 4 / 12 / 16.

Pre-declaration: ``protocol.md`` beside this file. It is labelled exploratory: it reports
paired deltas against the released v8(8) and can never change the v9 screen's
pre-registered arm (K8S, ``research/apex_veto_v9_screen_20261003``). Arms (paired):

  A      champion + released ``free-space-veto/v8-space-and-head(lambda=8.0)``.
  K4S    champion + v9 ``lambda=8, k=4, hazard=soft`` (reference v8(8)).
  K12S   champion + v9 ``lambda=8, k=12, hazard=soft`` (reference v8(8)).
  K16S   champion + v9 ``lambda=8, k=16, hazard=soft`` (reference v8(8)).
  R      K12S repeated on the first world of each mix (replay control, same platform).

Amendment 1 (2026-10-04, shared with the v9 screen): the platform rule is per WORLD (all
arms of one mix/world_seed on one platform), not per run; nothing else changes.

Played by the RunPod fan-out runner (wrapper ``apex-veto-v9-softk-dev-v1`` -> :data:`SPEC`,
live engine). Commands: ``plan``, ``export-jobs``, ``merge-records`` (as the v9 screen's).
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
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.apex_safety_20260926 import dev_screen  # noqa: E402
from research.apex_veto_v7_lambda_sweep_20261002 import sweep as v7sweep  # noqa: E402
from research.apex_veto_v9_dev_sweep_20261003 import sweep as v9sweep  # noqa: E402
from research.apex_veto_v9_screen_20261003 import fanout_jobs  # noqa: E402
from research.apex_veto_v9_screen_20261003 import screen as v9screen  # noqa: E402

HERE = Path(__file__).resolve().parent
SWEEP_ID = "apex-veto-v9-softk-dev-v1"
SCHEMA = "apex-veto-v9-softk-sweep/v1"
EPISODES_SCHEMA = "apex-veto-v9-softk-episodes/v1"
AUTHORITY = "EXPLORATORY development sweep (Tier-1 dev, non-authoritative)"
DOMAIN = SWEEP_ID
NAMESPACE = "worlds"
WRAPPER = SWEEP_ID
LAMBDA = 8.0
REFERENCE_LAMBDA = 8.0
ARMS: Dict[str, Tuple[int, str] | None] = {
    "A": None,
    "K4S": (4, "soft"),
    "K12S": (12, "soft"),
    "K16S": (16, "soft"),
}
SWEEP_ARMS = tuple(ARMS)
V9_ARMS = tuple(arm for arm, cfg in ARMS.items() if cfg is not None)
REPLAY_ARM, REPLAY_OF, REPLAY_WORLDS = "R", "K12S", 1
ALL_ARMS = (*SWEEP_ARMS, REPLAY_ARM)
WORLDS_PER_MIX = 8
HORIZON = dev_screen.HORIZON
ENGINE = "live"
JOB_ID = "v9softk-dev-v1"
MAX_WALL_MINUTES = 120.0
EXCLUSION_PREFIX = 1000
PACKAGE_FILES = (
    "research/apex_veto_v9_softk_sweep_20261003/sweep.py",
    "research/apex_veto_v9_softk_sweep_20261003/protocol.md",
    "research/apex_veto_v9_screen_20261003/fanout_jobs.py",
    "research/apex_veto_v9_screen_20261003/screen.py",
    "research/apex_veto_v9_dev_sweep_20261003/sweep.py",
    "research/apex_veto_v8_screen_20261002/screen.py",
    "research/apex_veto_v7_lambda_sweep_20261002/sweep.py",
    "research/apex_safety_20260926/dev_screen.py",
    "src/scripts/eval_stats.py",
    "src/evaluation/strict_promotion.py",
)
STATUS = "EXPLORATORY_NO_SELECTION"
REPORT_RULE = (
    "exploratory: per v9 soft arm the paired mass_integral delta (arm - A, A = released v8 "
    "lambda 8) per world and mix, per-mix mean/sd/one-sided 90% upper bound and pooled "
    "mean; no arm is selected and nothing here can change the v9 screen's pre-registered "
    "arm (K8S). Status: INVALID_SELF_CHECK_FAILED, INCOMPLETE, INVALID_NONDETERMINISTIC "
    "(R vs K12S), else EXPLORATORY_NO_SELECTION."
)


def arm_config(arm: str) -> Tuple[int, str] | None:
    return ARMS[REPLAY_OF if arm == REPLAY_ARM else arm]


def make_veto(arm: str, with_reference: bool = True) -> Any:
    from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
    from src.evaluation.safety_veto_v9 import OpponentForecastVeto

    cfg = arm_config(arm)
    if cfg is None:
        return SpaceAndHeadVeto(LAMBDA)
    reference = REFERENCE_LAMBDA if with_reference else None
    return OpponentForecastVeto(LAMBDA, cfg[0], cfg[1], reference_lambda=reference)


def install(hero: Any, arm: str) -> Any:
    if not hasattr(hero, "safety_veto"):
        raise TypeError("safety veto can only be installed on an AISnake")
    veto = make_veto(arm)
    hero.safety_veto = veto
    return veto


INSTALLERS: Dict[str, Any] = {arm: partial(install, arm=arm) for arm in SWEEP_ARMS}
INSTALLERS[REPLAY_ARM] = INSTALLERS[REPLAY_OF]


def arm_method(arm: str) -> str:
    return make_veto(arm, with_reference=False).method


def expected_descriptor(arm: str) -> Dict[str, Any]:
    return make_veto(arm, with_reference=False).descriptor()


def earlier_namespaces(prefix: int = EXCLUSION_PREFIX) -> Dict[str, List[int]]:
    """The v9 DEV sweep's extra banks (incl. the screen and its smoke) minus this domain."""
    out = v9sweep.earlier_namespaces(DOMAIN, prefix)
    for name in (v9screen.DOMAIN, "apex-veto-v9-softk-dev-smoke-v1"):
        out[f"{name}/{NAMESPACE}[0:{prefix}]"] = [
            dev_screen.uint32_seed(name, NAMESPACE, i) for i in range(prefix)
        ]
    return out


SPEC = dev_screen.ScreenSpec(
    name=SWEEP_ID,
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


def sweep_seeds(count: int = WORLDS_PER_MIX) -> List[int]:
    return dev_screen.screen_seeds(count, DOMAIN, NAMESPACE)


def plan(seeds: Sequence[int]) -> List[Tuple[str, Mapping[str, Any]]]:
    rows = dev_screen._design_rows(seeds)
    index = {int(seed): i for i, seed in enumerate(seeds)}
    order = {mix: i for i, mix in enumerate(dev_screen.MIXES)}
    ordered = sorted(rows, key=lambda row: (index[int(row["world_seed"])], order[row["mix"]]))
    out: List[Tuple[str, Mapping[str, Any]]] = [(arm, row) for row in ordered for arm in SWEEP_ARMS]
    for mix in dev_screen.MIXES:
        first = [row for row in rows if row["mix"] == mix][:REPLAY_WORLDS]
        out.extend((REPLAY_ARM, row) for row in first)
    return out


def plan_keys(seeds: Sequence[int]) -> List[List[Any]]:
    return [[arm, row["mix"], int(row["world_seed"])] for arm, row in plan(seeds)]


def arm_identity(arm: str, sources: Mapping[str, str]) -> Dict[str, Any]:
    cfg = arm_config(arm)
    return {
        "arm": arm,
        "replay_of": REPLAY_OF if arm == REPLAY_ARM else None,
        "veto": "v8" if cfg is None else "v9",
        "method": arm_method(arm),
        "lambda": LAMBDA,
        "forecast_frames": None if cfg is None else cfg[0],
        "hazard": None if cfg is None else cfg[1],
        "reference_lambda": None if cfg is None else REFERENCE_LAMBDA,
        "hero": {"name": dev_screen.CHAMPION[0], "sha256": dev_screen.CHAMPION[1]},
        "source_sha256s": dict(sources),
    }


def episode_specs(seeds: Sequence[int], commit: str) -> List[Dict[str, Any]]:
    index = {int(seed): i for i, seed in enumerate(seeds)}
    sources = fanout_jobs.source_sha256s(v9sweep.VETO_SOURCES + v9sweep.SIMD_SOURCES, commit)
    identity = {arm: arm_identity(arm, sources) for arm in ALL_ARMS}
    return [
        {
            "sweep_id": SWEEP_ID,
            "arm": arm,
            "arm_identity": identity[arm],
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
    base = v9sweep.disjointness(seeds, DOMAIN, pilot_output)
    mine = {int(s) for s in seeds}
    extra = {
        name: sorted(mine & set(values))
        for name, values in earlier_namespaces().items()
        if name.startswith((v9screen.DOMAIN, "apex-veto-v9-softk-dev-smoke-v1"))
    }
    base["extra_overlaps"] = {k: v for k, v in extra.items() if v}
    base["disjoint"] = bool(base["disjoint"]) and not base["extra_overlaps"]
    return base


# ---------------------------------------------------------------- self-check and report


def check_entry(entry: Mapping[str, Any]) -> Dict[str, List[str]]:
    from src.evaluation.strict_promotion import (
        StrictPromotionArtifactError,
        _expected_world_identity,
        _validate_candidate_wrapper_probe,
    )

    arm = entry.get("arm")
    if arm not in INSTALLERS:
        return {"failures": [f"unknown arm {arm!r}"], "warnings": []}
    failures: List[str] = []
    if entry.get("schema_version") != SCHEMA or entry.get("authority") != AUTHORITY:
        failures.append("entry schema/authority is not this sweep's")
    if entry.get("screen") != SWEEP_ID or entry.get("hero_sha256") != dev_screen.CHAMPION[1]:
        failures.append("entry sweep id or hero sha256 differs")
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
    cfg = arm_config(arm)
    if cfg is not None and (
        diagnostics.get("reference_lambda") != REFERENCE_LAMBDA
        or diagnostics.get("reference_decisions") != counters.get("decisions")
        or (diagnostics.get("forecast_frames"), diagnostics.get("hazard")) != cfg
    ):
        failures.append(f"arm {arm} v9 diagnostics missing or not this arm's configuration")
    return {"failures": failures, "warnings": []}


def arm_table(entries: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e for e in entries}
    table: Dict[str, Any] = {}
    for arm in V9_ARMS:
        per_mix: Dict[str, Any] = {}
        pooled: List[float] = []
        for mix in dev_screen.MIXES:
            paired = [s for s in seeds if ("A", mix, s) in by_key and (arm, mix, s) in by_key]
            deltas = [
                by_key[(arm, mix, s)]["record"]["mass_integral"]
                - by_key[("A", mix, s)]["record"]["mass_integral"]
                for s in paired
            ]
            pooled.extend(deltas)
            per_mix[mix] = {
                "paired_worlds": len(paired),
                "deltas": deltas,
                "mean_delta": v7sweep._mean(deltas),
                "sd_delta": v7sweep._sd(deltas),
                "upper_bound_90_one_sided": v7sweep._upper_bound_90(deltas),
                "wins": sum(1 for d in deltas if d > 0),
                "losses": sum(1 for d in deltas if d < 0),
                "ties": sum(1 for d in deltas if d == 0),
            }
        diags = [by_key[k].get("veto_diagnostics") or {} for k in by_key if k[0] == arm]
        decisions = sum(int(d.get("decisions") or 0) for d in diags)
        table[arm] = {
            "forecast_frames": ARMS[arm][0],
            "hazard": ARMS[arm][1],
            "per_mix": per_mix,
            "pooled_pairs": len(pooled),
            "pooled_mean_delta": v7sweep._mean(pooled),
            "pooled_sd_delta": v7sweep._sd(pooled),
            "differs_from_A_rule_rate": (
                sum(int(d.get("action_differs_from_reference") or 0) for d in diags) / decisions
                if decisions
                else None
            ),
            "rescue_switch_rate": (
                sum(int(d.get("rescue_switches") or 0) for d in diags) / decisions
                if decisions
                else None
            ),
        }
    return table


def summarize(
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    *,
    planned_keys: Sequence[Sequence[Any]],
    intake_problems: Sequence[str] = (),
    source: Mapping[str, Any],
) -> Dict[str, Any]:
    failures = list(intake_problems)
    seen = set()
    for entry in entries:
        name = f"{entry.get('arm')}-{entry.get('mix')}-{entry.get('world_seed')}"
        failures.extend(f"{name}: {m}" for m in check_entry(entry)["failures"])
        if name in seen:
            failures.append(f"{name}: duplicate episode")
        seen.add(name)
    got = {(e["arm"], e["mix"], int(e["world_seed"])) for e in entries}
    missing = [list(k) for k in planned_keys if (k[0], k[1], int(k[2])) not in got]
    complete = not missing and len(entries) == len(planned_keys)
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e["record"] for e in entries}
    replays = [k for k in planned_keys if k[0] == REPLAY_ARM]
    mismatches = [
        k
        for k in replays
        if (REPLAY_ARM, k[1], int(k[2])) not in by_key
        or (REPLAY_OF, k[1], int(k[2])) not in by_key
        or dev_screen.canonical_json(by_key[(REPLAY_ARM, k[1], int(k[2]))])
        != dev_screen.canonical_json(by_key[(REPLAY_OF, k[1], int(k[2]))])
    ]
    if failures or not entries:
        status = "INVALID_SELF_CHECK_FAILED"
    elif not complete:
        status = "INCOMPLETE"
    elif mismatches:
        status = "INVALID_NONDETERMINISTIC"
    else:
        status = STATUS
    causes = v7sweep.death_causes(entries)
    return dev_screen.json_safe(
        {
            "schema_version": SCHEMA,
            "sweep_id": SWEEP_ID,
            "authority": AUTHORITY,
            "exploratory": True,
            "can_change_screen_arm": False,
            "promotion_authorized": False,
            "status": status,
            "rule": REPORT_RULE,
            "complete": complete,
            "missing_episodes": missing,
            "replay_control": {"planned": len(replays), "mismatches": mismatches},
            "self_check": {"failures": failures, "passes": not failures and bool(entries)},
            "arms": arm_table(entries, seeds),
            "death_causes": causes,
            "source": dict(source),
        }
    )


# ---------------------------------------------------------------- commands


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    export = sub.add_parser("export-jobs")
    export.add_argument("--out-dir", required=True, type=Path)
    export.add_argument("--commit", required=True)
    export.add_argument("--pilot-output", type=Path, default=dev_screen.DEFAULT_PILOT_OUTPUT)
    merge = sub.add_parser("merge-records")
    merge.add_argument("--records-root", required=True, type=Path)
    merge.add_argument("--episodes", required=True, type=Path)
    merge.add_argument("--out", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        keys = plan_keys(sweep_seeds())
        print(
            json.dumps(
                {
                    "sweep_id": SWEEP_ID,
                    "exploratory": True,
                    "arms": {arm: arm_method(arm) for arm in ALL_ARMS},
                    "episodes": len(keys),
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
    seeds = sweep_seeds()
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
        purpose=f"{SWEEP_ID}: EXPLORATORY v9 soft-k mini-sweep vs v8(8), 8 worlds/mix",
        max_wall_minutes=MAX_WALL_MINUTES,
        hero_sha256=dev_screen.CHAMPION[1],
        scripted_sha256s=[scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")],
    )
    fanout_jobs.validate_with_runner(job)
    doc = {
        "schema": EPISODES_SCHEMA,
        "sweep_id": SWEEP_ID,
        "authority": AUTHORITY,
        "exploratory": True,
        "repo_commit": commit,
        "package_sha256s": fanout_jobs.source_sha256s(PACKAGE_FILES, commit),
        "domain": DOMAIN,
        "namespace": NAMESPACE,
        "seeds": seeds,
        "engine": ENGINE,
        "horizon": HORIZON,
        "profile": {"name": dev_screen.PROFILE_NAME, "digest": dev_screen.PROFILE_DIGEST},
        "rule": REPORT_RULE,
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
    if doc.get("schema") != EPISODES_SCHEMA or doc.get("sweep_id") != SWEEP_ID:
        return "episodes file is not this sweep's"
    if doc.get("seeds") != sweep_seeds() or doc.get("engine") != ENGINE:
        return "episodes file does not hold this sweep's worlds/engine"
    if doc.get("episodes") != episode_specs(doc["seeds"], doc["repo_commit"]):
        return "episodes file differs from the pre-declared plan (recomputed specs)"
    # The job commit's package bytes, or exactly Amendment 1's re-pinned files.
    return fanout_jobs.package_refusal(PACKAGE_FILES, doc)


def merge_records_main(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if out.exists():
        print(f"--out {out} exists", file=sys.stderr)
        return 2
    try:
        doc = json.loads(Path(args.episodes).read_text(encoding="utf-8"))
        records = fanout_jobs.load_records(args.records_root, SWEEP_ID)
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
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "complete": summary["complete"]}))
    return 0 if summary["self_check"]["passes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
