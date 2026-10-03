#!/usr/bin/env python3
"""Tier-1 DEV sweep (non-authoritative): v9 opponent-aware forecasting vs the released v8(8).

Pre-declaration: ``protocol.md`` beside this file. Arms (paired on every world):

  A      champion + ``free-space-veto/v8-space-and-head(lambda=8.0)`` (the released veto).
  K4H    champion + v9 at ``lambda=8, k=4, hazard=hard``.
  K8H    champion + v9 at ``lambda=8, k=8, hazard=hard``.
  K16H   champion + v9 at ``lambda=8, k=16, hazard=hard``.
  K8S    champion + v9 at ``lambda=8, k=8, hazard=soft``.
  R      K8H repeated on the first world of each mix, in ANOTHER shard (replay control).

Every v9 arm carries the diagnostic-only reference v8 at ``lambda = 8`` (arm A's rule), so
``action_differs_from_reference`` counts decisions where the arm differs from arm A.

Built on ``research/apex_safety_20260926/dev_screen.py`` (seed recipe, roster-parity
preflight, strict balanced rosters, checkpoint snapshots, ``run_episode``, slot locks with
``--slot-pool 3``, the ``--thermal-guard`` admission gate) and the v7 sweep's statistics
helpers, unchanged. Disjointness adds the v8 death census's fail-closed check (the v8
serving lane's seed report, i.e. every earlier bank, plus the census's own banks).

Commands (see protocol.md for the full operator sequence):

  plan          print the pre-declared plan (no output, no lock, no episode)
  export-jobs   write the episode list (``episodes.json``) and a RunPod fan-out job file
  run           play one local shard (live engine; 3 slots + thermal guard + AC + lid)
  merge         combine the 3 local shard dirs into ``summary.json``
  merge-records combine fan-out records (``<root>/<group>/<arm>-<mix>-<seed>.json``)
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.apex_safety_20260926 import dev_screen  # noqa: E402
from research.apex_veto_v7_lambda_sweep_20261002 import sweep as v7sweep  # noqa: E402

HERE = Path(__file__).resolve().parent
SWEEP_ID = "apex-veto-v9-dev-v1"
SCHEMA = "apex-veto-v9-dev-sweep/v1"
SHARD_SCHEMA = "apex-veto-v9-dev-sweep-shard/v1"
EPISODES_SCHEMA = "apex-veto-v9-dev-episodes/v1"
AUTHORITY = "development sweep (Tier-1 dev, non-authoritative)"
DOMAIN = SWEEP_ID
SMOKE_DOMAIN = "apex-veto-v9-dev-smoke-v1"
NAMESPACE = "worlds"
LAMBDA = 8.0  # every arm (A is the released v8(8)); not varied by this sweep
REFERENCE_LAMBDA = 8.0
# arm -> (forecast frames k, hazard); A is v8 (None).
ARMS: Dict[str, Tuple[int, str] | None] = {
    "A": None,
    "K4H": (4, "hard"),
    "K8H": (8, "hard"),
    "K16H": (16, "hard"),
    "K8S": (8, "soft"),
}
SWEEP_ARMS = tuple(ARMS)
V9_ARMS = tuple(arm for arm, cfg in ARMS.items() if cfg is not None)
REPLAY_ARM, REPLAY_OF, REPLAY_WORLDS = "R", "K8H", 1
ALL_ARMS = (*SWEEP_ARMS, REPLAY_ARM)
SMOKE_ARMS = ("A", "K8H")
WORLDS_PER_MIX = 8
SHARDS = 3
HORIZON = dev_screen.HORIZON
ENGINES = ("live", "simd")
ACTIVE_MIN_EPISODES_PER_MIX = 1
ACTIVE_MIN_NONZERO_DELTAS_PER_MIX = 1
ACTIVE_MIN_CHANGE_RATE = 1e-4
MAX_WALL_SECONDS = 3 * 3600
EXCLUSION_PREFIX = 1000
SLOT_POOL = 3
THERMAL_KEY = "shard"
ARTIFACTS_DIRNAME = "snake-dqn-artifacts"  # real runs only; smokes stay outside
# Reserved now so the sweep can never consume them: a future v9 screen and its smoke.
SCREEN_DOMAINS = ("apex-veto-v9-screen-v1", "apex-veto-v9-screen-smoke-v1")
# Beyond the census's check: the v8 DEV sweep (also in the v8 serving report), the growth
# ceiling study, this sweep's smoke (or main) domain and the reserved screen domains.
EXTRA_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "apex-veto-v8-dev-v1": (NAMESPACE,),
    "apex-veto-v8-dev-smoke-v1": (NAMESPACE,),
    "apex-growth-ceiling-v1": (NAMESPACE,),
    "apex-growth-ceiling-smoke-v1": (NAMESPACE,),
    **{name: (NAMESPACE,) for name in SCREEN_DOMAINS},
    DOMAIN: (NAMESPACE,),
    SMOKE_DOMAIN: (NAMESPACE,),
}
# Source files whose bytes define an arm (recorded in the episode list and the intent).
VETO_SOURCES = tuple(
    f"src/evaluation/{name}"
    for name in (
        "safety_veto.py",
        "safety_veto_v3.py",
        "safety_veto_v5.py",
        "safety_veto_v6.py",
        "safety_veto_v7.py",
        "safety_veto_v8.py",
        "safety_veto_v9.py",
    )
)
SIMD_SOURCES = ("src/simd_env/vector61_policy.py", "src/simd_env/eval_engine.py")
STATUS_SELECTED = "SELECTED"
STATUS_NONE_ACTIVE = "NONE_ACTIVE"
STATUS_NONE_QUALIFIES = "NONE_QUALIFIES"
STATUS_NONE_POSITIVE = "NONE_POSITIVE"
SELECTION_RULE = (
    "per v9 arm: paired mass_integral delta (arm - A) per world and mix, A = released "
    f"v8 lambda {LAMBDA:g}. ACTIVE iff in EACH mix >= {ACTIVE_MIN_EPISODES_PER_MIX} episode "
    f"has action_differs_from_reference > 0 and >= {ACTIVE_MIN_NONZERO_DELTAS_PER_MIX} world "
    "has a nonzero delta, and the pooled action_differs_from_reference/decisions >= "
    f"{ACTIVE_MIN_CHANGE_RATE:g}; a CLEAR LOSER in a mix iff mean + t(0.90, n-1) * sd / "
    "sqrt(n) < 0 there; QUALIFIES iff active and a clear loser in no mix. The best "
    "qualifying arm has the highest pooled mean delta (ties: arm order K4H, K8H, K16H, "
    "K8S); SELECTED iff its pooled mean delta > 0, else NONE_POSITIVE (stop); "
    "NONE_ACTIVE if no arm is active, else NONE_QUALIFIES if none qualifies (stop). Before "
    "that: SMOKE_NO_SELECTION, INVALID_SELF_CHECK_FAILED, INCOMPLETE, "
    "INVALID_NONDETERMINISTIC (R vs K8H), in order."
)


# ---------------------------------------------------------------- arms


def arm_config(arm: str) -> Tuple[int, str] | None:
    """``(k, hazard)`` of a v9 arm (R is K8H's), ``None`` for arm A."""
    return ARMS[REPLAY_OF if arm == REPLAY_ARM else arm]


def make_veto(arm: str, with_reference: bool = True) -> Any:
    """A fresh veto hook object for ``arm`` (the installer's object)."""
    from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
    from src.evaluation.safety_veto_v9 import OpponentForecastVeto

    cfg = arm_config(arm)
    if cfg is None:
        return SpaceAndHeadVeto(LAMBDA)
    k, hazard = cfg
    reference = REFERENCE_LAMBDA if with_reference else None
    return OpponentForecastVeto(LAMBDA, k, hazard, reference_lambda=reference)


def install(hero: Any, arm: str) -> Any:
    """``dev_screen`` installer: attach the arm's veto to the hero AISnake."""
    if not hasattr(hero, "safety_veto"):
        raise TypeError("safety veto can only be installed on an AISnake")
    veto = make_veto(arm)
    hero.safety_veto = veto
    return veto


INSTALLERS: Dict[str, Any] = {arm: partial(install, arm=arm) for arm in SWEEP_ARMS}
INSTALLERS[REPLAY_ARM] = INSTALLERS[REPLAY_OF]  # the same object: R repeats K8H


def arm_method(arm: str) -> str:
    return make_veto(arm, with_reference=False).method


def expected_descriptor(arm: str) -> Dict[str, Any]:
    """The probe identity each arm's records must carry (writer: ``veto.record()``)."""
    return make_veto(arm, with_reference=False).descriptor()


def simd_kwargs(arm: str) -> Dict[str, Any]:
    """``run_simd_eval`` veto keyword arguments for ``arm`` (engine ``simd``)."""
    cfg = arm_config(arm)
    if cfg is None:
        return {"hero_safety_veto": "v8", "hero_safety_veto_lambda": LAMBDA}
    k, hazard = cfg
    return {
        "hero_safety_veto": "v9",
        "hero_safety_veto_lambda": LAMBDA,
        "hero_safety_veto_reference_lambda": REFERENCE_LAMBDA,
        "hero_safety_veto_forecast_frames": k,
        "hero_safety_veto_hazard": hazard,
    }


def source_sha256s(
    paths: Sequence[str] = VETO_SOURCES + SIMD_SOURCES, commit: str | None = None
) -> Dict[str, str]:
    """sha256 of each source file in the working tree, or as committed at ``commit``."""
    if commit is None:
        return {path: dev_screen.sha256_file(REPO / path) for path in paths}
    import hashlib

    out = {}
    for path in paths:
        blob = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, check=True
        ).stdout
        out[path] = hashlib.sha256(blob).hexdigest()
    return out


def arm_identity(arm: str, sources: Mapping[str, str] | None = None) -> Dict[str, Any]:
    """Everything that defines an arm: veto, parameters, hero and source bytes."""
    cfg = arm_config(arm)
    sources = dict(sources if sources is not None else source_sha256s())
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
        "source_sha256s": sources,
        "simd_kwargs": simd_kwargs(arm),
    }


def _spec(domain: str) -> dev_screen.ScreenSpec:
    return dev_screen.ScreenSpec(
        name=SWEEP_ID,
        schema=SCHEMA,
        authority=AUTHORITY,
        domain=domain,
        namespace=NAMESPACE,
        protocol=HERE / "protocol.md",
        arm_vetoes=dict(INSTALLERS),
        extra_namespaces=earlier_namespaces(domain),
        require_slot_locks=True,
        require_ac_power=True,
        owner="Apex safety lane",
        max_wall_seconds=MAX_WALL_SECONDS,
    )


def earlier_namespaces(domain: str, prefix: int = EXCLUSION_PREFIX) -> Dict[str, List[int]]:
    """``EXTRA_DOMAINS`` (minus ``domain``) as ``name/purpose[0:prefix]`` -> seeds."""
    return {
        f"{name}/{purpose}[0:{prefix}]": [
            dev_screen.uint32_seed(name, purpose, index) for index in range(prefix)
        ]
        for name, purposes in EXTRA_DOMAINS.items()
        if name != domain
        for purpose in purposes
    }


SPEC = _spec(DOMAIN)
SMOKE_SPEC = _spec(SMOKE_DOMAIN)


# ---------------------------------------------------------------- plan


def sweep_seeds(domain: str = DOMAIN, count: int = WORLDS_PER_MIX) -> List[int]:
    return dev_screen.screen_seeds(count, domain, NAMESPACE)


def shard_plan(
    rows: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    mixes: Sequence[str],
    shard: int,
    shards: int,
    smoke: bool,
) -> List[Tuple[str, Mapping[str, Any]]]:
    """One shard's episodes (protocol.md, "Shards"); the v8 sweep's rule with these arms."""
    if smoke:
        return [(arm, row) for row in rows for arm in SMOKE_ARMS]
    index = {int(seed): i for i, seed in enumerate(seeds)}
    order = {mix: i for i, mix in enumerate(mixes)}
    mine = [row for j, row in enumerate(rows) if j % shards == shard]
    mine.sort(key=lambda row: (index[int(row["world_seed"])], order[row["mix"]]))
    plan: List[Tuple[str, Mapping[str, Any]]] = [(arm, row) for row in mine for arm in SWEEP_ARMS]
    for mix in mixes:
        first = [(j, row) for j, row in enumerate(rows) if row["mix"] == mix][:REPLAY_WORLDS]
        plan.extend((REPLAY_ARM, row) for j, row in first if (j + 1) % shards == shard)
    return plan


def full_plan(
    seeds: Sequence[int], mixes: Sequence[str] = dev_screen.MIXES
) -> List[Tuple[int, str, Mapping[str, Any]]]:
    """``[(shard, arm, row), ...]`` over all shards, in shard then play order."""
    rows = [row for row in dev_screen._design_rows(seeds) if row["mix"] in mixes]
    return [
        (shard, arm, row)
        for shard in range(SHARDS)
        for arm, row in shard_plan(rows, seeds, mixes, shard, SHARDS, False)
    ]


def plan_keys(plan: Sequence[Tuple[str, Mapping[str, Any]]]) -> List[List[Any]]:
    return [[arm, row["mix"], int(row["world_seed"])] for arm, row in plan]


def episode_specs(
    seeds: Sequence[int], engine: str, horizon: int = HORIZON, commit: str | None = None
) -> List[Dict]:
    """The episode list: one self-describing spec per planned episode (stable order).

    Source hashes are the working tree's, or ``commit``'s when given (the job's commit).
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    index = {int(seed): i for i, seed in enumerate(seeds)}
    sources = source_sha256s(commit=commit)
    identities = {arm: arm_identity(arm, sources) for arm in ALL_ARMS}
    out = []
    for shard, arm, row in full_plan(seeds):
        out.append(
            {
                "sweep_id": SWEEP_ID,
                "arm": arm,
                "arm_identity": identities[arm],
                "mix": row["mix"],
                "world_seed": int(row["world_seed"]),
                "world_index": index[int(row["world_seed"])],
                "horizon": int(horizon),
                "engine": engine,
                "local_shard": shard,
                "roster_member_sha256s": [slot["member_sha256"] for slot in row["slots"]],
            }
        )
    return out


RUNNER_KEYS = ("arm", "mix", "world_seed", "world_index", "horizon", "engine")
RUNNER_FILES = (
    "research/runpod_fanout/episode.py",
    "research/runpod_fanout/jobspec.py",
    "research/runpod_fanout/wrappers.py",
)


def runner_episode(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """One job-file episode (exactly the runner's keys) for an episode spec."""
    return {
        "wrapper": SWEEP_ID,
        **{k: spec[k] for k in RUNNER_KEYS},
        "roster_member_sha256s": list(spec["roster_member_sha256s"]),
    }


def runner_spec_sha256(spec: Mapping[str, Any]) -> str:
    """The runner's ``fanout.spec_sha256`` of an episode (``research/runpod_fanout``)."""
    import hashlib

    payload = json.dumps(runner_episode(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def runner_problems(commit: str) -> List[str]:
    """Why the fan-out runner would refuse a job at ``commit`` (empty = it can run it).

    The runner archives the job's commit, so that commit must hold the runner's pod code
    and a wrapper registry that names :data:`SWEEP_ID`, as well as this package.
    """
    problems = []
    for path in (*RUNNER_FILES, "research/apex_veto_v9_dev_sweep_20261003/sweep.py"):
        found = subprocess.run(
            ["git", "-C", str(REPO), "cat-file", "-e", f"{commit}:{path}"], capture_output=True
        )
        if found.returncode != 0:
            problems.append(f"commit {commit[:12]} lacks {path}")
    if not problems:
        registry = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{commit}:{RUNNER_FILES[2]}"],
            capture_output=True,
            text=True,
        ).stdout
        if f'"{SWEEP_ID}"' not in registry:
            problems.append(f"{RUNNER_FILES[2]} at {commit[:12]} does not register {SWEEP_ID}")
    return problems


def runpod_job(
    specs: Sequence[Mapping[str, Any]], job_id: str, commit: str, max_wall_minutes: float
) -> Dict[str, Any]:
    """The ``runpod-fanout-job/v1`` file (research/runpod_fanout/jobspec.py's schema).

    Its episodes keep only the runner's keys; the wrapper id is :data:`SWEEP_ID`, whose
    registry entry (module ``research.apex_veto_v9_dev_sweep_20261003.sweep``, spec
    ``SPEC``, arms :data:`ALL_ARMS`) the runner must hold before it accepts the job.
    """
    episodes = [runner_episode(spec) for spec in specs]
    from src.evaluation.strict_promotion import scripted_agent

    scripted = {scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")}
    used = {dev_screen.CHAMPION[1]}
    for spec in specs:
        used.update(s for s in spec["roster_member_sha256s"] if s not in scripted)
    return {
        "schema": "runpod-fanout-job/v1",
        "job_id": job_id,
        "tier": "tier1",
        "purpose": f"{SWEEP_ID}: v9 opponent-forecast DEV sweep (Tier-1, non-authoritative)",
        "repo_commit": commit,
        "max_wall_minutes": max_wall_minutes,
        "checkpoints": sorted(used),
        "episodes": episodes,
    }


# ---------------------------------------------------------------- disjointness


def disjointness(seeds: Sequence[int], domain: str, pilot_output: Path | None) -> Dict:
    """dev_screen's report (+ :data:`EXTRA_DOMAINS`) AND the v8 census's fail-closed check."""
    from research.death_census_v8_20261003 import census

    screen = dev_screen.disjointness_report(
        seeds, pilot_output, screen_domain=domain, extra_namespaces=earlier_namespaces(domain)
    )
    v8_census = census.disjointness(seeds, domain)
    return {
        "dev_screen": screen,
        "v8_census_check": v8_census,
        "disjoint": bool(screen["disjoint"]) and bool(v8_census["disjoint"]),
        # dev_screen.preflight_failures reads these two keys.
        "strict_pilot_observed": screen.get("strict_pilot_observed"),
        "recipe_reproduces_pilot": screen.get("recipe_reproduces_pilot"),
    }


# ---------------------------------------------------------------- self-check (gating)


def _diagnostics(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    diagnostics = entry.get("veto_diagnostics")
    return diagnostics if isinstance(diagnostics, Mapping) else {}


def check_entry(entry: Mapping[str, Any], smoke: bool) -> Dict[str, List[str]]:
    """Gating failures and reported warnings for one sweep entry."""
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
    if not smoke:
        if record.get("evaluation_profile_digest") != dev_screen.PROFILE_DIGEST:
            failures.append("evaluation_profile_digest is not promotion-v2-watch-rect")
        if entry.get("engine", "live") == "live":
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
    diagnostics = _diagnostics(entry)
    if arm == "A":
        if "head_checks" not in diagnostics:
            warnings.append("arm A v8 counters missing")
    elif (
        "action_differs_from_reference" not in diagnostics
        or diagnostics.get("reference_lambda") != REFERENCE_LAMBDA
        or diagnostics.get("reference_decisions") != counters.get("decisions")
        or diagnostics.get("forecast_frames") != arm_config(arm)[0]
        or diagnostics.get("hazard") != arm_config(arm)[1]
    ):
        failures.append(f"arm {arm} v9 diagnostics missing or not this arm's configuration")
    elif not v9_identities_hold(diagnostics, counters):
        warnings.append(f"arm {arm} v9 counters disagree with the probe's v2 counters")
    return {"failures": failures, "warnings": warnings}


def v9_identities_hold(diagnostics: Mapping[str, Any], counters: Mapping[str, Any]) -> bool:
    """``ForecastCounters`` identities against the probe's v2 counters (reported)."""

    def get(key: str) -> int:
        return int(diagnostics.get(key) or 0)

    return (
        counters.get("decisions") == get("decisions")
        and counters.get("kept_base") == get("kept")
        and counters.get("vetoes_applied") == get("vetoes_applied")
        and counters.get("fallback_no_spacious") == get("no_spacious")
        and get("rescue_switches") <= get("rescue_decisions") <= get("no_spacious")
        and get("head_risky_decisions")
        == get("head_risky_vetoes") + get("head_risky_kept_no_alternative")
    )


def self_check(entries: Sequence[Mapping[str, Any]], seeds: Sequence[int], smoke: bool) -> Dict:
    """Check every entry; ``passes`` iff there are entries and no gating failure."""
    planned = {int(seed) for seed in seeds}
    failures: List[str] = []
    warnings: List[str] = []
    seen = set()
    engines = {entry.get("engine", "live") for entry in entries}
    if len(engines) > 1:
        failures.append(f"entries mix engines {sorted(map(str, engines))}")
    for entry in entries:
        name = f"{entry.get('arm')}-{entry.get('mix')}-{entry.get('world_seed')}"
        result = check_entry(entry, smoke)
        if entry.get("world_seed") not in planned:
            result["failures"].append("world seed is not a planned seed")
        if name in seen:
            result["failures"].append("duplicate episode")
        seen.add(name)
        failures.extend(f"{name}: {message}" for message in result["failures"])
        warnings.extend(f"{name}: {message}" for message in result["warnings"])
    return {
        "entries": len(entries),
        "failures": failures,
        "warnings": warnings,
        "passes": not failures and bool(entries),
    }


# ---------------------------------------------------------------- analysis


def arm_table(
    entries: Sequence[Mapping[str, Any]], seeds: Sequence[int], mixes: Sequence[str]
) -> Dict[str, Any]:
    """Per v9 arm: per-mix and pooled paired mass deltas against arm A, plus activity."""
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e["record"] for e in entries}
    diag = {(e["arm"], e["mix"], int(e["world_seed"])): _diagnostics(e) for e in entries}
    table: Dict[str, Any] = {}
    for arm in V9_ARMS:
        per_mix: Dict[str, Any] = {}
        pooled: List[float] = []
        changes = decisions = 0
        for mix in mixes:
            paired = [s for s in seeds if ("A", mix, s) in by_key and (arm, mix, s) in by_key]
            deltas = [
                by_key[(arm, mix, s)]["mass_integral"] - by_key[("A", mix, s)]["mass_integral"]
                for s in paired
            ]
            pooled.extend(deltas)
            arm_diags = [diag[(arm, mix, s)] for s in seeds if (arm, mix, s) in diag]
            episode_changes = [int(d.get("action_differs_from_reference") or 0) for d in arm_diags]
            changes += sum(episode_changes)
            decisions += sum(int(d.get("decisions") or 0) for d in arm_diags)
            upper = v7sweep._upper_bound_90(deltas)
            per_mix[mix] = {
                "paired_worlds": len(paired),
                "paired_seeds": paired,
                "deltas": deltas,
                "mean_delta": v7sweep._mean(deltas),
                "sd_delta": v7sweep._sd(deltas),
                "mean_A": v7sweep._mean([by_key[("A", mix, s)]["mass_integral"] for s in paired]),
                "mean_arm": v7sweep._mean([by_key[(arm, mix, s)]["mass_integral"] for s in paired]),
                "wins": sum(1 for d in deltas if d > 0),
                "losses": sum(1 for d in deltas if d < 0),
                "ties": sum(1 for d in deltas if d == 0),
                "episodes_with_changes_vs_A": sum(1 for c in episode_changes if c > 0),
                "changes_vs_A": sum(episode_changes),
                "rescue_switches": sum(int(d.get("rescue_switches") or 0) for d in arm_diags),
                "nonzero_deltas": sum(1 for d in deltas if d != 0),
                "upper_bound_90_one_sided": upper,
                "clear_loser": upper is not None and upper < 0,
            }
        rate = changes / decisions if decisions else 0.0
        active = rate >= ACTIVE_MIN_CHANGE_RATE and all(
            row["episodes_with_changes_vs_A"] >= ACTIVE_MIN_EPISODES_PER_MIX
            and row["nonzero_deltas"] >= ACTIVE_MIN_NONZERO_DELTAS_PER_MIX
            for row in per_mix.values()
        )
        clear_loser = any(row["clear_loser"] for row in per_mix.values())
        k, hazard = ARMS[arm]
        table[arm] = {
            "forecast_frames": k,
            "hazard": hazard,
            "per_mix": per_mix,
            "pooled_pairs": len(pooled),
            "pooled_mean_delta": v7sweep._mean(pooled),
            "pooled_sd_delta": v7sweep._sd(pooled),
            "changes_vs_A": changes,
            "decisions": decisions,
            "change_rate_vs_A_per_decision": rate,
            "active": active,
            "clear_loser_in_some_mix": clear_loser,
            "qualifies": active and not clear_loser and bool(per_mix),
        }
    return table


def select_arm(table: Mapping[str, Any]) -> Tuple[str, str | None, List[str]]:
    """``(status, arm, qualifying)`` by the pre-declared rule (ties: arm order)."""
    if not any(table[arm]["active"] for arm in V9_ARMS):
        return STATUS_NONE_ACTIVE, None, []
    qualifying = [arm for arm in V9_ARMS if table[arm]["qualifies"]]
    if not qualifying:
        return STATUS_NONE_QUALIFIES, None, []
    best = max(qualifying, key=lambda arm: (table[arm]["pooled_mean_delta"], -V9_ARMS.index(arm)))
    if not table[best]["pooled_mean_delta"] > 0:
        return STATUS_NONE_POSITIVE, None, qualifying
    return STATUS_SELECTED, best, qualifying


V9_SUMMED = (
    "decisions",
    "no_spacious",
    "no_spacious_forecast_only",
    "forecast_builds",
    "spacious_tightened",
    "landing_tightened",
    "rescue_decisions",
    "rescue_switches",
    "rerank_changes",
    "head_risky_vetoes",
    "action_differs_from_reference",
    "apply_seconds_total",
    "forecast_seconds_total",
    "reference_seconds_total",
)


def counter_report(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Reported only: summed v9 counters, survival and wall time per arm."""
    out: Dict[str, Any] = {}
    for arm in ALL_ARMS:
        rows = [e for e in entries if e.get("arm") == arm]
        if not rows:
            continue
        wall = [float(e.get("wall_seconds", 0.0)) for e in rows]
        survived = [
            ((e.get("record") or {}).get("probes") or {}).get("death_cause") is None for e in rows
        ]
        row: Dict[str, Any] = {
            "episodes": len(rows),
            "survived": sum(survived),
            "mean_episode_wall_seconds": v7sweep._mean(wall),
            "mean_mass_integral": v7sweep._mean([e["record"]["mass_integral"] for e in rows]),
        }
        if arm != "A":
            totals = {key: 0.0 for key in V9_SUMMED}
            peak = 0.0
            for entry in rows:
                d = _diagnostics(entry)
                for key in V9_SUMMED:
                    totals[key] += d.get(key) or 0
                peak = max(peak, float(d.get("apply_seconds_max") or 0.0))
            decisions = totals["decisions"]
            row.update(totals)
            row["mean_apply_seconds_per_decision"] = (
                totals["apply_seconds_total"] / decisions if decisions else None
            )
            row["rescue_switch_rate_per_decision"] = (
                totals["rescue_switches"] / decisions if decisions else None
            )
            row["no_spacious_rate_per_decision"] = (
                totals["no_spacious"] / decisions if decisions else None
            )
            row["max_apply_seconds"] = peak
        out[arm] = row
    return {"by_arm": out, "gating": False}


def replay_report(entries: Sequence[Mapping[str, Any]], planned: int) -> Dict[str, Any]:
    """R vs K8H: every R record must equal its K8H record (canonical JSON)."""
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e["record"] for e in entries}
    replays = [e for e in entries if e["arm"] == REPLAY_ARM]
    mismatches = [
        {"mix": e["mix"], "world_seed": e["world_seed"]}
        for e in replays
        if (REPLAY_OF, e["mix"], int(e["world_seed"])) not in by_key
        or dev_screen.canonical_json(by_key[(REPLAY_OF, e["mix"], int(e["world_seed"]))])
        != dev_screen.canonical_json(e["record"])
    ]
    return {
        "arm": f"{REPLAY_ARM} repeats {REPLAY_OF} (in another shard process)",
        "planned": planned,
        "compared": len(replays),
        "mismatches": mismatches,
        "passes": len(replays) == planned and not mismatches,
    }


def summarize(
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    mixes: Sequence[str],
    *,
    smoke: bool,
    planned_keys: Sequence[Sequence[Any]],
    source: Mapping[str, Any],
) -> Dict[str, Any]:
    """The pre-declared selection (protocol.md) plus reported tables. JSON-safe."""
    check = self_check(entries, seeds, smoke)
    table = arm_table(entries, seeds, mixes)
    replay_planned = sum(1 for key in planned_keys if key[0] == REPLAY_ARM)
    replay = replay_report(entries, replay_planned)
    got = {(e["arm"], e["mix"], int(e["world_seed"])) for e in entries}
    missing = [list(k) for k in planned_keys if (k[0], k[1], int(k[2])) not in got]
    complete = not missing and len(entries) == len(planned_keys)
    selected, qualifying = None, []
    if smoke:
        status = "SMOKE_NO_SELECTION"
    elif not check["passes"]:
        status = "INVALID_SELF_CHECK_FAILED"
    elif not complete:
        status = "INCOMPLETE"
    elif not replay["passes"]:
        status = "INVALID_NONDETERMINISTIC"
    else:
        status, selected, qualifying = select_arm(table)
    summary = {
        "schema_version": SCHEMA,
        "sweep_id": SWEEP_ID,
        "authority": AUTHORITY,
        "promotion_authorized": False,
        "smoke": smoke,
        "complete": complete,
        "missing_episodes": missing,
        "selection": {
            "status": status,
            "passes": status == STATUS_SELECTED,
            "selected_arm": selected,
            "selected_config": (
                None
                if selected is None
                else dict(zip(("forecast_frames", "hazard"), ARMS[selected]))
            ),
            "qualifying_arms": qualifying,
            "arm_a": f"released v8 lambda {LAMBDA:g}",
            "activity_gate": {
                "min_episodes_with_changes_per_mix": ACTIVE_MIN_EPISODES_PER_MIX,
                "min_nonzero_deltas_per_mix": ACTIVE_MIN_NONZERO_DELTAS_PER_MIX,
                "min_pooled_change_rate": ACTIVE_MIN_CHANGE_RATE,
            },
            "rule": SELECTION_RULE,
        },
        "source": {"commit": source.get("commit"), "dirty_paths": source.get("dirty_paths")},
        "arms": table,
        "replay_control": replay,
        "self_check": check,
        "reported": {
            "counters": counter_report(entries),
            "death_causes": v7sweep.death_causes(entries),
        },
    }
    return dev_screen.json_safe(summary)


# ---------------------------------------------------------------- safety (AC + lid)


def parse_clamshell(text: str) -> bool | None:
    """``True`` iff every ``AppleClamshellState`` line says ``No`` (lid open)."""
    states = []
    for line in text.splitlines():
        if "AppleClamshellState" in line and "=" in line:
            value = line.split("=", 1)[1].strip()
            if value not in ("Yes", "No"):
                return None
            states.append(value == "No")
    return all(states) if states else None


def lid_open() -> bool:
    """The lid is open per ``ioreg`` (fails closed)."""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return parse_clamshell(out) is True


def power_safe() -> bool:
    """AC power AND the lid open (the thermal guard's ``ac_reader``)."""
    return bool(dev_screen.on_ac_power()) and lid_open()


# ---------------------------------------------------------------- arguments


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the pre-declared plan (no side effects)")
    export = sub.add_parser("export-jobs", help="write episodes.json and a RunPod job file")
    export.add_argument("--out-dir", required=True, type=Path, help="new dir (must not exist)")
    export.add_argument("--engine", choices=ENGINES, default="live")
    export.add_argument("--job-id", default="v9dev-v1")
    export.add_argument("--commit", default="HEAD")
    export.add_argument("--max-wall-minutes", type=float, default=180.0)
    export.add_argument("--pilot-output", type=Path, default=dev_screen.DEFAULT_PILOT_OUTPUT)
    export.add_argument(
        "--draft",
        action="store_true",
        help="commit lacks the runner or its v9 wrapper: write runpod_job.DRAFT.json anyway",
    )
    run = sub.add_parser("run", help="play one local shard (needs the slot/guard flags)")
    run.add_argument("--out", required=True, type=Path, help="new output dir (must not exist)")
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--shards", type=int, default=SHARDS)
    run.add_argument("--worlds-per-mix", type=int, default=WORLDS_PER_MIX)
    run.add_argument("--deadline-utc", required=True, type=dev_screen._utc)
    run.add_argument("--config", type=Path, default=dev_screen.DEFAULT_CONFIG)
    run.add_argument("--checkpoint-dir", type=Path, default=dev_screen.DEFAULT_CHECKPOINT_DIR)
    run.add_argument("--pilot-output", type=Path, default=dev_screen.DEFAULT_PILOT_OUTPUT)
    run.add_argument("--min-episode-budget-seconds", type=float, default=60.0)
    run.add_argument("--smoke-frames", type=int, default=None)
    run.add_argument("--smoke-mixes", default="scripted")
    run.add_argument("--use-slot-locks", action="store_true", help="required")
    run.add_argument("--slot-pool", type=int, choices=sorted(dev_screen.SLOT_POOLS), default=2)
    run.add_argument("--thermal-guard", action="store_true", help="required")
    run.add_argument("--require-ac-power", action="store_true", help="always enforced")
    run.add_argument("--slot-lock-root", type=Path, default=dev_screen.DEFAULT_SLOT_LOCK_ROOT)
    run.add_argument("--slot-timeout-seconds", type=float, default=180.0)
    run.add_argument("--thermal-backoff-seconds", type=float, default=60.0)
    run.add_argument("--thermal-max-backoffs", type=int, default=5)
    merge = sub.add_parser("merge", help="combine the 3 local shard dirs into summary.json")
    merge.add_argument("--shard-dirs", required=True, nargs="+", type=Path)
    merge.add_argument("--out", required=True, type=Path, help="new output dir (must not exist)")
    records = sub.add_parser("merge-records", help="summarize fan-out records for the plan")
    records.add_argument("--records-root", required=True, type=Path)
    records.add_argument("--episodes", required=True, type=Path, help="the exported episodes.json")
    records.add_argument("--out", required=True, type=Path, help="new output dir (must not exist)")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.thermal_backoff_seconds <= 0 or args.thermal_max_backoffs < 0:
            parser.error("need --thermal-backoff-seconds > 0 and --thermal-max-backoffs >= 0")
        if args.smoke_frames is not None:
            args.mixes = tuple(m for m in args.smoke_mixes.split(",") if m)
            episodes = len(args.mixes) * args.worlds_per_mix * len(SMOKE_ARMS)
            if (
                not 0 < args.smoke_frames <= 500
                or not 0 < episodes <= 2
                or not set(args.mixes) <= set(dev_screen.MIXES)
            ):
                parser.error("smoke is limited to <= 500 frames and <= 2 episodes on known mixes")
        else:
            args.mixes = dev_screen.MIXES
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        return plan_main()
    if args.command == "export-jobs":
        return export_main(args)
    if args.command == "merge":
        return merge_main(args)
    if args.command == "merge-records":
        return merge_records_main(args)
    return run_main(args, argv)


def plan_main() -> int:
    seeds = sweep_seeds()
    plan = full_plan(seeds)
    per_shard = {k: sum(1 for s, _a, _r in plan if s == k) for k in range(SHARDS)}
    print(
        json.dumps(
            {
                "sweep_id": SWEEP_ID,
                "domain": DOMAIN,
                "seeds": seeds,
                "arms": {arm: arm_method(arm) for arm in ALL_ARMS},
                "episodes": len(plan),
                "per_shard": per_shard,
            },
            indent=1,
        )
    )
    return 0


def export_main(args: argparse.Namespace) -> int:
    """Write ``episodes.json`` (self-describing) and ``runpod_job.json`` (runner schema)."""
    out = Path(args.out_dir).resolve()
    if out.exists() or dev_screen.FORBIDDEN_OUTPUT_ROOT in out.parts:
        print(f"--out-dir {out} exists or is inside a forbidden root", file=sys.stderr)
        return 2
    seeds = sweep_seeds()
    disjoint = disjointness(seeds, DOMAIN, args.pilot_output)
    parity = dev_screen.roster_parity_report(args.pilot_output)
    failures = dev_screen.preflight_failures(disjoint, parity, False)
    if failures:
        print(json.dumps({"preflight_failures": failures}), file=sys.stderr)
        return 2
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", args.commit],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    problems = runner_problems(commit)
    if problems and not args.draft:
        print(json.dumps({"runner_not_ready": problems}), file=sys.stderr)
        return 2
    specs = episode_specs(seeds, args.engine, commit=commit)
    doc = {
        "schema": EPISODES_SCHEMA,
        "sweep_id": SWEEP_ID,
        "authority": AUTHORITY,
        "protocol_sha256": dev_screen.sha256_file(HERE / "protocol.md"),
        "repo_commit": commit,
        "domain": DOMAIN,
        "namespace": NAMESPACE,
        "seeds": seeds,
        "engine": args.engine,
        "horizon": HORIZON,
        "profile": {"name": dev_screen.PROFILE_NAME, "digest": dev_screen.PROFILE_DIGEST},
        "config_sha256": dev_screen.CONFIG_SHA256,
        "selection_rule": SELECTION_RULE,
        "disjointness_passed": True,
        "runner_ready": not problems,
        "runner_problems": problems,
        "episodes": specs,
    }
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "episodes.json", dev_screen.json_safe(doc))
    job = runpod_job(specs, args.job_id, commit, args.max_wall_minutes)
    name = "runpod_job.json" if not problems else "runpod_job.DRAFT.json"
    dev_screen.write_new_json(out / name, job)
    print(
        json.dumps(
            {
                "episodes": len(specs),
                "out_dir": str(out),
                "job_file": name,
                "repo_commit": commit,
                "runner_problems": problems,
            }
        )
    )
    return 0


def run_refusal(args: argparse.Namespace, now: datetime) -> str | None:
    """Why this ``run`` must not start (checked before any lock, output or episode)."""
    smoke = args.smoke_frames is not None
    if not args.use_slot_locks or args.slot_pool != SLOT_POOL or not args.thermal_guard:
        return "this sweep requires --use-slot-locks --slot-pool 3 --thermal-guard"
    if smoke and (args.shards != 1 or args.shard != 0):
        return "a smoke runs as one shard: --shard 0 --shards 1"
    if not smoke and args.shards != SHARDS:
        return f"refusing --shards {args.shards}; the pre-declared run is {SHARDS} shards"
    if not 0 <= args.shard < args.shards:
        return f"--shard must be in 0..{args.shards - 1}"
    if not smoke and args.worlds_per_mix != WORLDS_PER_MIX:
        return (
            f"refusing a non-smoke run with {args.worlds_per_mix} worlds per mix; the "
            f"pre-declared size is {WORLDS_PER_MIX}"
        )
    if args.deadline_utc <= now:
        return "deadline already passed"
    if not smoke and (args.deadline_utc - now).total_seconds() > MAX_WALL_SECONDS:
        return f"--deadline-utc exceeds the {MAX_WALL_SECONDS} s wall-time cap"
    out = Path(args.out).resolve()
    if out.exists() or dev_screen.FORBIDDEN_OUTPUT_ROOT in out.parts:
        return f"--out {out} exists or is inside a forbidden root"
    if smoke and ARTIFACTS_DIRNAME in out.parts:
        return f"a smoke must write outside {ARTIFACTS_DIRNAME}"
    if not smoke:
        dirty = v7sweep.tracked_modifications(dev_screen._git_state().get("dirty_paths"))
        if dirty:
            return f"refusing a non-smoke sweep with tracked modifications: {dirty}"
    return None


def run_main(args: argparse.Namespace, argv: Sequence[str] | None) -> int:
    """Play one shard: refusals, preflight, AC + lid, one pool-3 slot, then the loop."""
    refusal = run_refusal(args, datetime.now(timezone.utc))
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    smoke = args.smoke_frames is not None
    spec = SMOKE_SPEC if smoke else SPEC
    out = Path(args.out).resolve()

    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    dev_screen._configure_torch()
    if dev_screen.sha256_file(args.config) != dev_screen.CONFIG_SHA256:
        print("config bytes differ from the pinned deployment config", file=sys.stderr)
        return 2
    load_and_initialize_config(str(args.config))
    profile = evaluation_profile_for_name(dev_screen.PROFILE_NAME, HORIZON)
    if profile.digest != dev_screen.PROFILE_DIGEST:
        print("resolved profile differs from the strict pilot's profile", file=sys.stderr)
        return 2
    seeds = sweep_seeds(spec.domain, args.worlds_per_mix)
    disjoint = disjointness(seeds, spec.domain, args.pilot_output)
    parity = dev_screen.roster_parity_report(args.pilot_output)
    failures = dev_screen.preflight_failures(disjoint, parity, smoke)
    if failures:
        print(json.dumps({"preflight_failures": failures}), file=sys.stderr)
        return 2
    if not power_safe():
        print("refusing to start: not on AC power or the lid is closed", file=sys.stderr)
        return 2
    try:
        slots = dev_screen.acquire_cpu_slots(
            args.slot_lock_root, 1, args.slot_timeout_seconds, pool=SLOT_POOL
        )
    except (OSError, TimeoutError, ValueError) as exc:
        print(f"CPU slot lock not acquired: {exc}", file=sys.stderr)
        return 2
    try:
        held = Path(slots[0].name).name
        return _run_shard(args, argv, spec, out, seeds, disjoint, parity, profile, smoke, held)
    finally:
        dev_screen.release_cpu_slots(slots)


def _run_shard(
    args: argparse.Namespace,
    argv: Sequence[str] | None,
    spec: dev_screen.ScreenSpec,
    out: Path,
    seeds: Sequence[int],
    disjoint: Mapping[str, Any],
    parity: Mapping[str, Any],
    profile: Any,
    smoke: bool,
    slot_held: str,
    runner: Callable[..., Dict[str, Any]] | None = None,
) -> int:
    """The shard body (``run_main`` holds the slot lock around it)."""
    from research.compute.thermal_guard import admit_next_episode

    out.mkdir(parents=True)
    records_dir = out / "records"
    records_dir.mkdir()
    snapshots = dev_screen.snapshot_checkpoints(args.checkpoint_dir, out)
    lookup = dev_screen.agent_lookup(snapshots)
    rows = [row for row in dev_screen._design_rows(seeds) if row["mix"] in args.mixes]
    plan = shard_plan(rows, seeds, args.mixes, args.shard, args.shards, smoke)
    guard = dev_screen.make_thermal_guard(power_safe)
    git = dev_screen._git_state()
    sources = source_sha256s()
    intent = {
        "schema_version": SCHEMA,
        "sweep_id": SWEEP_ID,
        "authority": AUTHORITY,
        "promotion_authorized": False,
        "protocol": str(Path(spec.protocol).resolve()),
        "protocol_sha256": dev_screen.sha256_file(Path(spec.protocol)),
        "selection_rule": SELECTION_RULE,
        "argv": list(sys.argv if argv is None else argv),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git": git,
        "config": {"path": str(Path(args.config).resolve()), "sha256": dev_screen.CONFIG_SHA256},
        "profile": {
            "name": dev_screen.PROFILE_NAME,
            "digest": dev_screen.PROFILE_DIGEST,
            "horizon": HORIZON,
        },
        "engine": "live",
        "smoke_frames": args.smoke_frames,
        "mixes": list(args.mixes),
        "hero": {"name": dev_screen.CHAMPION[0], "sha256": dev_screen.CHAMPION[1]},
        "checkpoint_pool": [{"name": name, "sha256": sha} for name, sha in dev_screen.POOL],
        "checkpoint_snapshots": snapshots,
        "arms": {arm: arm_identity(arm, sources) for arm in ALL_ARMS},
        "worlds": {"domain": spec.domain, "namespace": spec.namespace, "seeds": list(seeds)},
        "disjointness": disjoint,
        "roster_parity": parity,
        "shard": args.shard,
        "shards": args.shards,
        "plan": plan_keys(plan),
        "planned_episodes": len(plan),
        "compute_cap": {
            "deadline_utc": args.deadline_utc.isoformat(),
            "max_wall_seconds": MAX_WALL_SECONDS,
        },
        "slot_locks": {
            "root": str(args.slot_lock_root),
            "pool": list(dev_screen.SLOT_POOLS[SLOT_POOL]),
            "held": slot_held,
        },
        "thermal_guard": {
            **guard.config(),
            "key": THERMAL_KEY,
            "ac_reader": "pmset AC power AND ioreg lid open",
            "backoff_seconds": args.thermal_backoff_seconds,
            "max_backoffs": args.thermal_max_backoffs,
        },
        "threads": {"torch_intraop": 2, "torch_interop": 1},
    }
    dev_screen.write_new_json(out / "intent.json", dev_screen.json_safe(intent))
    entries, stopped_reason = _play(
        args,
        spec,
        plan,
        seeds,
        lookup,
        profile,
        records_dir,
        guard,
        out,
        runner,
        admit_next_episode,
    )
    for sha, path in snapshots.items():
        if dev_screen.sha256_file(Path(path)) != sha:
            raise RuntimeError(f"checkpoint snapshot {path} changed during the sweep")
    check = self_check(entries, seeds, smoke)
    shard_summary = {
        "schema_version": SHARD_SCHEMA,
        "sweep_id": SWEEP_ID,
        "authority": AUTHORITY,
        "promotion_authorized": False,
        "smoke": smoke,
        "selection": "SMOKE_NO_SELECTION" if smoke else "see merge summary.json",
        "shard": args.shard,
        "shards": args.shards,
        "slot_held": slot_held,
        "started_utc": intent["started_utc"],
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "episodes_run": len(entries),
        "planned_episodes": len(plan),
        "stopped_reason": stopped_reason,
        "self_check": check,
        "source": {"commit": git.get("commit"), "dirty_paths": git.get("dirty_paths")},
        "intent_sha256": dev_screen.sha256_file(out / "intent.json"),
    }
    dev_screen.write_new_json(out / "shard_summary.json", dev_screen.json_safe(shard_summary))
    print(
        json.dumps({"shard": args.shard, "episodes_run": len(entries), "stopped": stopped_reason})
    )
    return 0 if check["passes"] else 3


def _play(
    args: argparse.Namespace,
    spec: dev_screen.ScreenSpec,
    plan: Sequence[Tuple[str, Mapping[str, Any]]],
    seeds: Sequence[int],
    lookup: Mapping[str, tuple],
    profile: Any,
    records_dir: Path,
    guard: Any,
    out: Path,
    runner: Callable[..., Dict[str, Any]] | None,
    admit: Callable[..., Tuple[bool, str | None, Dict[str, int]]],
) -> Tuple[List[Dict[str, Any]], str | None]:
    """The episode loop: deadline budget, then the guard's admission, then one episode."""
    entries: List[Dict[str, Any]] = []
    stopped_reason = None
    world_index = {seed: index for index, seed in enumerate(seeds)}

    def remaining() -> float:
        return (args.deadline_utc - datetime.now(timezone.utc)).total_seconds()

    with (out / "events.jsonl").open("x", encoding="utf-8") as events:

        def log_guard(event: Dict[str, Any]) -> None:
            stamped = dev_screen.json_safe(
                {"utc": datetime.now(timezone.utc).isoformat(), "done": len(entries), **event}
            )
            events.write(dev_screen.canonical_json(stamped) + "\n")
            events.flush()

        for arm, row in plan:
            spent = [e["wall_seconds"] for e in entries]
            budget = max(args.min_episode_budget_seconds, 2 * v7sweep._mean(spent) if spent else 0)
            if remaining() < budget:
                stopped_reason = f"deadline: {remaining():.0f}s left < {budget:.0f}s budget"
                break
            admitted, reason, _ = admit(
                guard,
                backoff_seconds=args.thermal_backoff_seconds,
                max_backoffs=args.thermal_max_backoffs,
                seconds_left=remaining,
                budget_seconds=budget,
                log=log_guard,
                sleep=dev_screen._thermal_sleep,
            )
            if not admitted:
                stopped_reason = reason
                break
            play = runner if runner is not None else dev_screen.run_episode
            entry = play(
                arm,
                row,
                world_index[row["world_seed"]],
                lookup,
                profile,
                records_dir,
                smoke_frames=args.smoke_frames,
                spec=spec,
            )
            entries.append(entry)
            guard.record_episode(THERMAL_KEY, entry["wall_seconds"])
            event = {
                "utc": datetime.now(timezone.utc).isoformat(),
                "shard": args.shard,
                "done": len(entries),
                "planned": len(plan),
                "arm": arm,
                "mix": row["mix"],
                "world_seed": row["world_seed"],
                "wall_seconds": round(entry["wall_seconds"], 3),
                "mass_integral": entry["record"]["mass_integral"],
            }
            events.write(dev_screen.canonical_json(event) + "\n")
            events.flush()
    return entries, stopped_reason


# ---------------------------------------------------------------- merge


def _load_shard(directory: Path) -> Dict[str, Any]:
    directory = Path(directory)
    return {
        "dir": str(directory),
        "intent": json.loads((directory / "intent.json").read_text(encoding="utf-8")),
        "summary": json.loads((directory / "shard_summary.json").read_text(encoding="utf-8")),
        "entries": [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((directory / "records").glob("*.json"))
        ],
    }


def merge_refusal(shards: Sequence[Mapping[str, Any]]) -> str | None:
    """Why these shard dirs cannot be merged into one sweep (structure, not results)."""
    if len(shards) != SHARDS:
        return f"need exactly {SHARDS} shard dirs"
    intents = [s["intent"] for s in shards]
    if any(i.get("schema_version") != SCHEMA or i.get("sweep_id") != SWEEP_ID for i in intents):
        return "a shard is not from this sweep"
    if any(i.get("smoke_frames") is not None for i in intents):
        return "a smoke shard cannot be merged"
    if sorted(int(i.get("shard", -1)) for i in intents) != list(range(SHARDS)):
        return f"shard indices are not 0..{SHARDS - 1}"
    if any(int(i.get("shards", 0)) != SHARDS for i in intents):
        return f"a shard was not planned as one of {SHARDS}"
    for key in ("protocol_sha256", "worlds", "mixes", "arms"):
        if any(i.get(key) != intents[0].get(key) for i in intents):
            return f"shards differ in {key}"
    if any((i.get("git") or {}).get("commit") != intents[0]["git"].get("commit") for i in intents):
        return "shards ran from different commits"
    if intents[0]["worlds"].get("domain") != DOMAIN:
        return "shards did not play this sweep's domain"
    seeds = intents[0]["worlds"]["seeds"]
    rows = dev_screen._design_rows(seeds)
    for intent in intents:
        expected = plan_keys(
            shard_plan(rows, seeds, intent["mixes"], int(intent["shard"]), SHARDS, False)
        )
        if intent.get("plan") != expected:
            return f"shard {intent['shard']} plan differs from the pre-declared shard plan"
    return None


def merge_main(args: argparse.Namespace) -> int:
    """Combine the three shard dirs into ``summary.json``."""
    out = Path(args.out).resolve()
    if out.exists() or dev_screen.FORBIDDEN_OUTPUT_ROOT in out.parts:
        print(f"--out {out} exists or is inside a forbidden root", file=sys.stderr)
        return 2
    try:
        shards = [_load_shard(directory) for directory in args.shard_dirs]
    except (OSError, ValueError) as exc:
        print(f"cannot read the shard dirs: {exc}", file=sys.stderr)
        return 2
    refusal = merge_refusal(shards)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    shards.sort(key=lambda s: int(s["intent"]["shard"]))
    intents = [s["intent"] for s in shards]
    seeds, mixes = intents[0]["worlds"]["seeds"], intents[0]["mixes"]
    entries = [entry for s in shards for entry in s["entries"]]
    planned = [key for i in intents for key in i["plan"]]
    summary = summarize(
        entries, seeds, mixes, smoke=False, planned_keys=planned, source=intents[0]["git"]
    )
    summary.update(
        {
            "shards": [
                {
                    "shard": s["intent"]["shard"],
                    "dir": s["dir"],
                    "slot_held": s["summary"].get("slot_held"),
                    "started_utc": s["summary"].get("started_utc"),
                    "finished_utc": s["summary"].get("finished_utc"),
                    "episodes_run": s["summary"].get("episodes_run"),
                    "planned_episodes": len(s["intent"]["plan"]),
                    "stopped_reason": s["summary"].get("stopped_reason"),
                    "intent_sha256": dev_screen.sha256_file(Path(s["dir"]) / "intent.json"),
                }
                for s in shards
            ],
            "episodes_run": len(entries),
            "planned_episodes": len(planned),
            "merged_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "summary.json", dev_screen.json_safe(summary))
    selection = summary["selection"]
    print(json.dumps({"selection": selection["status"], "arm": selection["selected_arm"]}))
    return 0 if summary["self_check"]["passes"] else 3


FANOUT_STAMPS = ("platform", "fanout")


def load_fanout_records(root: Path) -> List[Dict[str, Any]]:
    """Every ``*.json`` record of this sweep under ``root`` (any depth), stamps kept."""
    out = []
    for path in sorted(Path(root).rglob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(entry, Mapping) and entry.get("screen") == SWEEP_ID:
            out.append(dict(entry))
    return out


def provenance_problems(entries: Sequence[Mapping[str, Any]], doc: Mapping[str, Any]) -> List[str]:
    """Fan-out stamps that do not match the exported plan (commit, wrapper, spec bytes)."""
    specs = {(e["arm"], e["mix"], int(e["world_seed"])): e for e in doc["episodes"]}
    problems = []
    for entry in entries:
        key = (entry.get("arm"), entry.get("mix"), int(entry.get("world_seed", -1)))
        stamp = entry.get("fanout") if isinstance(entry.get("fanout"), Mapping) else None
        name = "-".join(map(str, key))
        if stamp is None:
            problems.append(f"{name}: no fanout stamp")
        elif key not in specs:
            problems.append(f"{name}: not in the plan")
        elif stamp.get("repo_commit") != doc["repo_commit"]:
            problems.append(
                f"{name}: ran at {stamp.get('repo_commit')}, plan is {doc['repo_commit']}"
            )
        elif stamp.get("wrapper") != SWEEP_ID:
            problems.append(f"{name}: wrapper {stamp.get('wrapper')!r}")
        elif stamp.get("spec_sha256") != runner_spec_sha256(specs[key]):
            problems.append(f"{name}: spec_sha256 differs from the exported episode")
    return problems


def merge_records_refusal(doc: Mapping[str, Any]) -> str | None:
    """Why an exported ``episodes.json`` cannot anchor a merge."""
    if doc.get("schema") != EPISODES_SCHEMA or doc.get("sweep_id") != SWEEP_ID:
        return "episodes file is not this sweep's"
    if doc.get("domain") != DOMAIN or doc.get("seeds") != sweep_seeds():
        return "episodes file does not hold this sweep's worlds"
    if doc.get("protocol_sha256") != dev_screen.sha256_file(HERE / "protocol.md"):
        return "protocol.md changed since the episodes were exported"
    expected = [[a, r["mix"], int(r["world_seed"])] for _s, a, r in full_plan(doc["seeds"])]
    got = [[e["arm"], e["mix"], int(e["world_seed"])] for e in doc.get("episodes") or []]
    if got != expected:
        return "episodes file differs from the pre-declared plan"
    return None


def merge_records_main(args: argparse.Namespace) -> int:
    """Summarize fan-out records against an exported plan (``episodes.json``)."""
    out = Path(args.out).resolve()
    if out.exists() or dev_screen.FORBIDDEN_OUTPUT_ROOT in out.parts:
        print(f"--out {out} exists or is inside a forbidden root", file=sys.stderr)
        return 2
    try:
        doc = json.loads(Path(args.episodes).read_text(encoding="utf-8"))
        entries = load_fanout_records(args.records_root)
    except (OSError, ValueError) as exc:
        print(f"cannot read the inputs: {exc}", file=sys.stderr)
        return 2
    refusal = merge_records_refusal(doc)
    if refusal:
        print(refusal, file=sys.stderr)
        return 2
    planned = [[e["arm"], e["mix"], int(e["world_seed"])] for e in doc["episodes"]]
    problems = provenance_problems(entries, doc)
    if problems:
        print(json.dumps({"provenance_refusal": problems[:20], "count": len(problems)}))
        return 2
    entries = [{k: v for k, v in e.items() if k not in FANOUT_STAMPS} for e in entries]
    engines = {e.get("engine", "live") for e in entries}
    if engines and engines != {doc["engine"]}:
        print(f"records ran on {sorted(engines)}, the plan says {doc['engine']}", file=sys.stderr)
        return 2
    summary = summarize(
        entries,
        doc["seeds"],
        list(dev_screen.MIXES),
        smoke=False,
        planned_keys=planned,
        source={"commit": doc["repo_commit"], "dirty_paths": None},
    )
    summary.update(
        {
            "episodes_file_sha256": dev_screen.sha256_file(Path(args.episodes)),
            "records_root": str(Path(args.records_root).resolve()),
            "engine": doc["engine"],
            "episodes_run": len(entries),
            "planned_episodes": len(planned),
            "merged_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    out.mkdir(parents=True)
    dev_screen.write_new_json(out / "summary.json", dev_screen.json_safe(summary))
    selection = summary["selection"]
    print(json.dumps({"selection": selection["status"], "arm": selection["selected_arm"]}))
    return 0 if summary["self_check"]["passes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
