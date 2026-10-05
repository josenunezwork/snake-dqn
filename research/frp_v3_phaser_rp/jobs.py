"""FRP-v3 Phase R as a fan-out runner job: unit <-> episode mapping, world-unit order, the job
export, code identity against the ratified commit, and the Mac-vs-cloud 5x speed rule.

* **One runner episode = one frp-v3 ``evaluate.Unit``** (one hero, one seed, one mix, <= 8
  worlds, nested H10000 with the exact H5000 prefix, or a one-world direct-H5000 prefix
  control). :func:`episode_for_unit` is the single mapping used by the exporter (Mac), the
  worker (``unit_episode``, which recomputes it and refuses any difference) and the intake.
* **World units.** The episode key is ``<arm>-<mix>-<first world>``; every hero's unit of one
  (seed, mix, 8-world batch) has the same first world, and the prefix controls of a (seed,
  mix) use the bank's first world (= batch 0's first world). So the runner's per-world unit
  (``platform_rule.unit_of_key``: wrapper | mix | world_seed) holds every arm AND control of
  those worlds: they run on ONE worker (one CPU model), as the per-world rule requires for
  the paired deltas. :func:`order_units` puts the short controls first inside each world unit.
* **Mac baseline** (``runpod-5x-rule``): frp-v3's own 3-shard split (``evaluate.shard_units``,
  1 slot per shard, tier 1 first) with per-unit seconds fitted to FRP-v2 Phase 2's measured
  unit walls (the same units on this Mac). The cloud side is the runner's serverless planner
  plus everything else the step takes end to end (:func:`speed_check`): the commit's measured
  seeding wall, the probe -> fill second cold start, the billing settle and teardown, the
  intake, and the one-wave tail (a run lasts as long as its slowest job). The 5x rule is
  gated on that tail-aware ("p90") figure; the median-unit figure is reported beside it.
* **Spend accounting** (:func:`prior_spend`): every RunPod run of FRP-v3 Phase R (any job id
  under ``runpod_root()``) counts against ONE real-spend cap; a run's spend is the larger of
  its balance delta and its ledger upper bound (reserved rate x workersMax x endpoint life).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobspec  # noqa: E402
from research.runpod_fanout.wrappers import FRP_V3_PHASE_R as WRAPPER  # noqa: E402
from research.runpod_fanout.wrappers import HERO_SHA256, WRAPPERS  # noqa: E402

# The commit the loop owner ratified and every FRP-v3 training run binds to (read-only here).
RATIFIED_TRAIN_COMMIT = "41a160840231ff059965a6ba47e24f2382a46fc4"
PACKAGE_DIR = "research/frp_v3_20261005"
# frp-v3's pinned decision files: they must stay byte-identical to RATIFIED_TRAIN_COMMIT.
DECISION_FILES = (
    f"{PACKAGE_DIR}/README.md",
    f"{PACKAGE_DIR}/analysis.py",
    f"{PACKAGE_DIR}/evaluate.py",
    f"{PACKAGE_DIR}/spec.py",
)
# Trees an episode imports (study package, engine, deployment world, configs): identical too.
IDENTITY_TREES = (PACKAGE_DIR, "src", "research/apex_safety_20260926", "configs")
# What this adapter branch may change against RATIFIED_TRAIN_COMMIT (nothing an episode reads
# besides the runner's own files and this package).
ALLOWED_CHANGE_PREFIXES = (
    "research/runpod_fanout/",
    "research/frp_v3_phaser_rp/",
    "tests/",
    "docs/",
)
# Code a proof process imports (tracked changes there must be committed before a proof).
PROOF_CODE_PATHS = (
    "research/runpod_fanout",
    "research/frp_v3_phaser_rp",
    PACKAGE_DIR,
    "research/apex_safety_20260926",
    "src",
)
SIDECAR_SCHEMA = "frp-v3-phaser-rp/job-sidecar/v1"
BUNDLE_SCHEMA = "frp-v3-phaser-rp/unit-bundle/v1"
ENGINE = "simd"
ARM_HEROES: Dict[str, str] = dict(WRAPPERS[WRAPPER]["heroes"])  # arm -> frp-v3 hero label
ARM_OF: Dict[str, str] = {label: arm for arm, label in ARM_HEROES.items()}
PURPOSE = "FRP-v3 Phase R (Tier-1 screen, nested H10000 + H5000 prefix controls, v8(8) both arms)"

# ----------------------------------------------------------------- speed rule (Mac vs cloud)
SPEEDUP_RULE = 5.0  # runpod-5x-rule: a step runs on RunPod only if >= 5x faster than the Mac
# Mac seconds of one unit = fixed + per_world_frame x horizon x worlds, fitted to FRP-v2 Phase 2
# (2026-10-05, this Mac, 3 shards x 1 slot, the same nested-H10000 8-world units and direct
# H5000 one-world controls): 120 nested units mean 255.5 s (median 254, max 326), 6 controls
# mean 17.6 s; shard walls 2.82-2.88 h.
MAC_UNIT_SECONDS = {"fixed": 1.74, "per_world_frame": 0.003172}
MAC_BASIS = (
    "FRP-v2 Phase 2 measured unit walls (Mac M5 Pro, 1 slot x 2 threads per shard): nested "
    "8-world H10000 units mean 255.5 s, direct H5000 controls 17.6 s; Mac wall = frp-v3's own "
    "3-shard split (evaluate.shard_units, tier 1 first), i.e. what the Mac-only plan would take"
)
SEED_SECONDS_EST = 480.0  # a commit with no seed receipt: seeder pod boot + archive + checkpoints
INTAKE_SECONDS_EST = 60.0  # local intake + frp-v3 merge
SETTLE_TEARDOWN_SECONDS = 120.0  # the runner's 60 s billing settle + cancel/purge/scale/delete
# One-wave tail: a run lasts as long as its slowest job, i.e. its slowest unit, while the
# planner gives every unit the model's (median-like) time. Measured: SIMD v8 H10000 episodes on
# serverless EPYC 7352 (v8longh-b-r1 sls-run1b, n=47) median 146 s, p90 189 s (1.29x), max
# 209 s (1.43x); the same nested units on this Mac (FRP-v2 Phase 2, n=120) max/mean 1.28.
TAIL_FACTOR = 1.29
TAIL_BASIS = (
    "p90/median of SIMD v8 H10000 episodes on serverless EPYC 7352 (n=47: 189 s / 146 s); "
    "FRP-v2 Phase 2 nested units on the Mac max/mean 326/255.5 = 1.28"
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ----------------------------------------------------------------- frp-v3 plan access
def frp():
    """frp-v3's modules (imported lazily: the worker sets thread env before numpy/torch)."""
    from research.frp_v3_20261005 import analysis, common, evaluate, spec

    return analysis, common, evaluate, spec


@functools.lru_cache(maxsize=8)
def _plan(smoke_frames: Optional[int]) -> Tuple[Tuple[Any, ...], str]:
    _, _, evaluate, _ = frp()
    units = tuple(evaluate.build_units(smoke_frames))
    return units, evaluate.plan_digest(list(units))


def plan_units(smoke_frames: Optional[int] = None) -> List[Any]:
    """frp-v3's full Phase R plan (``evaluate.build_units``; units are frozen dataclasses)."""
    return list(_plan(smoke_frames)[0])


def plan_digest(smoke_frames: Optional[int] = None) -> str:
    return _plan(smoke_frames)[1]


@functools.lru_cache(maxsize=32)
def _rows(seed: int, smoke: bool) -> List[Dict[str, Any]]:
    _, common, evaluate, _ = frp()
    return common.design_rows(evaluate.seed_bank(int(seed), smoke))


def unit_rows(seed: int, smoke_frames: Optional[int]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """``(mix, world_seed) -> strict roster row`` of a seed's bank, exactly as a frp-v3 shard
    builds it (``common.design_rows(evaluate.seed_bank(seed, smoke))``; a deep copy, so no
    caller can change the cached rows)."""
    rows = copy.deepcopy(_rows(int(seed), smoke_frames is not None))
    return {(r["mix"], int(r["world_seed"])): r for r in rows}


def episode_for_unit(
    unit: Any,
    rows: Mapping[Tuple[str, int], Mapping[str, Any]],
    hero_sha256: str,
    digest: str,
    smoke_frames: Optional[int],
) -> Dict[str, Any]:
    """The runner episode of one frp-v3 unit (the single mapping; see the module docstring)."""
    worlds = [int(w) for w in unit.worlds]
    unit_rows_ = [rows[(unit.mix, w)] for w in worlds]
    rosters = [[str(s["member_sha256"]) for s in r["slots"]] for r in unit_rows_]
    indices = [int(r["world_index"]) for r in unit_rows_]
    return {
        "wrapper": WRAPPER,
        "arm": ARM_OF[unit.hero],
        "mix": unit.mix,
        "world_seed": worlds[0],
        "world_index": indices[0],
        "horizon": int(unit.horizon),
        "engine": ENGINE,
        "roster_member_sha256s": list(rosters[0]),
        "unit": {
            "unit_id": unit.unit_id,
            "hero": unit.hero,
            "hero_sha256": str(hero_sha256),
            "seed": int(unit.seed),
            "worlds": worlds,
            "world_indices": indices,
            "rosters": rosters,
            "prefix": None if unit.prefix is None else int(unit.prefix),
            "control": bool(unit.control),
            "tier": int(unit.tier),
            "smoke_frames": None if smoke_frames is None else int(smoke_frames),
            "plan_digest": str(digest),
        },
    }


class EpisodeMismatch(ValueError):
    """A runner episode is not exactly the frp-v3 unit it names."""


def resolve_episode_unit(ep: Mapping[str, Any]) -> Tuple[Any, Dict[Tuple[str, int], Any]]:
    """``(frp-v3 Unit, its seed's roster rows)`` of a runner episode; raises
    :class:`EpisodeMismatch` unless the episode equals :func:`episode_for_unit` of the plan's
    unit with the same id (plan digest, worlds, rosters, indices, horizon, prefix, tier...)."""
    if ep.get("wrapper") != WRAPPER or not isinstance(ep.get("unit"), Mapping):
        raise EpisodeMismatch("not an frp-v3 Phase R unit episode")
    meta = ep["unit"]
    smoke = meta.get("smoke_frames")
    units = {u.unit_id: u for u in plan_units(smoke)}
    unit = units.get(meta.get("unit_id"))
    if unit is None:
        raise EpisodeMismatch(f"unit {meta.get('unit_id')!r} is not in the frp-v3 plan")
    digest = plan_digest(smoke)
    if meta.get("plan_digest") != digest:
        raise EpisodeMismatch(f"plan digest {meta.get('plan_digest')} != frp-v3's {digest}")
    rows = unit_rows(unit.seed, smoke)
    want = episode_for_unit(unit, rows, str(meta.get("hero_sha256")), digest, smoke)
    if json.dumps(want, sort_keys=True) != json.dumps(dict(ep), sort_keys=True):
        diff = sorted(k for k in set(want) | set(ep) if want.get(k) != ep.get(k))
        sub = sorted(k for k in set(want["unit"]) | set(meta) if want["unit"].get(k) != meta.get(k))
        raise EpisodeMismatch(f"episode differs from frp-v3 unit {unit.unit_id}: {diff} {sub}")
    return unit, rows


def order_units(units: Iterable[Any], rows_by_seed: Mapping[int, Mapping]) -> List[Any]:
    """World-unit order: seed, mix, the batch's bank position; inside a world unit the short
    prefix controls first (they free their slots for the long units), then incumbent,
    M3@60000, M3@30000."""
    analysis, _, _, spec = frp()
    heroes = (analysis.INCUMBENT, spec.CELL_PRIMARY, spec.CELL_DESCRIPTIVE)
    units = list(units)
    seeds = sorted({int(u.seed) for u in units})

    def key(u):
        first = rows_by_seed[int(u.seed)][(u.mix, int(u.worlds[0]))]["world_index"]
        return (
            seeds.index(int(u.seed)),
            spec.MIXES.index(u.mix),
            int(first),
            0 if u.control else 1,
            heroes.index(u.hero),
        )

    return sorted(units, key=key)


def select_units(
    tiers: Sequence[int],
    smoke_frames: Optional[int] = None,
    unit_ids: Optional[Sequence[str]] = None,
) -> List[Any]:
    """The plan's units of ``tiers`` (``unit_ids``: exactly these, for proofs)."""
    units = plan_units(smoke_frames)
    if unit_ids is not None:
        known = {u.unit_id: u for u in units}
        missing = [i for i in unit_ids if i not in known]
        if missing:
            raise ValueError(f"unknown frp-v3 unit ids: {missing[:5]}")
        return [known[i] for i in unit_ids]
    return [u for u in units if int(u.tier) in {int(t) for t in tiers}]


def build_job(
    units: Sequence[Any],
    heroes: Mapping[Tuple[str, int], Tuple[str, str]],
    job_id: str,
    commit: str,
    max_wall_minutes: float,
    smoke_frames: Optional[int] = None,
    purpose: str = PURPOSE,
) -> Dict[str, Any]:
    """A runner job (``runpod-fanout-job/v1``) of the given frp-v3 units, world-unit ordered.
    ``heroes`` is ``(hero label, seed) -> (path, sha256)`` (frp-v3 ``resolve_heroes``)."""
    digest = plan_digest(smoke_frames)
    rows = {s: unit_rows(s, smoke_frames) for s in sorted({int(u.seed) for u in units})}
    episodes = [
        episode_for_unit(
            u, rows[int(u.seed)], heroes[(u.hero, int(u.seed))][1], digest, smoke_frames
        )
        for u in order_units(units, rows)
    ]
    used = {HERO_SHA256}
    for ep in episodes:
        used |= jobspec.episode_checkpoints(ep)
    return {
        "schema": jobspec.JOB_SCHEMA,
        "job_id": job_id,
        "tier": "tier1",
        "purpose": purpose,
        "repo_commit": commit,
        "max_wall_minutes": max_wall_minutes,
        "checkpoints": sorted(used),
        "episodes": episodes,
    }


def job_unit_ids(job: Mapping[str, Any]) -> List[str]:
    return [str(ep["unit"]["unit_id"]) for ep in job["episodes"]]


def sidecar_path(job_path: Path) -> Path:
    return Path(str(job_path) + ".frp.json")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_create_only(path: Path, data: bytes) -> None:
    with Path(path).open("xb") as fh:
        fh.write(data)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


# ----------------------------------------------------------------- code identity
def package_hashes_at(commit: str, repo: Path = REPO) -> Dict[str, str]:
    """frp-v3 ``common.package_hashes()`` computed from ``commit``'s blobs (not the checkout):
    the package's top-level ``*.py``, ``README.md`` and ``configs/*.yaml``."""
    done = _git(repo, "ls-tree", "-r", "--name-only", commit, PACKAGE_DIR)
    if done.returncode != 0:
        raise ValueError(f"cannot list {PACKAGE_DIR} at {commit}: {done.stderr.strip()}")
    out: Dict[str, str] = {}
    for rel in sorted(done.stdout.split()):
        p = Path(rel)
        top_py = p.parent == Path(PACKAGE_DIR) and p.suffix == ".py"
        readme = rel == f"{PACKAGE_DIR}/README.md"
        config = p.parent == Path(PACKAGE_DIR) / "configs" and p.suffix == ".yaml"
        if top_py or readme or config:
            blob = blob_bytes(repo, commit, rel)
            if blob is None:
                raise ValueError(f"cannot read {rel} at {commit}")
            out[rel] = hashlib.sha256(blob).hexdigest()
    return out


def blob_bytes(repo: Path, commit: str, rel: str) -> Optional[bytes]:
    done = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{rel}"],
        capture_output=True,
        check=False,
    )
    return done.stdout if done.returncode == 0 else None


def blob_id(repo: Path, commit: str, rel: str) -> Optional[str]:
    done = _git(repo, "rev-parse", f"{commit}:{rel}")
    return done.stdout.strip() if done.returncode == 0 else None


def code_identity(
    commit: str, repo: Path = REPO, base: str = RATIFIED_TRAIN_COMMIT
) -> Dict[str, Any]:
    """Whether ``commit`` runs exactly the ratified commit's episode and decision code: the
    pinned decision files and the trees an episode imports have the same git object ids, and
    every changed path is the runner's or this adapter's (or tests/docs)."""
    if _git(repo, "cat-file", "-e", f"{base}^{{commit}}").returncode != 0:
        return {"ok": False, "problems": [f"ratified commit {base} not in {repo}"]}
    files = {rel: (blob_id(repo, base, rel), blob_id(repo, commit, rel)) for rel in DECISION_FILES}
    trees = {rel: (blob_id(repo, base, rel), blob_id(repo, commit, rel)) for rel in IDENTITY_TREES}
    changed = _git(repo, "diff", "--name-only", base, commit).stdout.split()
    outside = [p for p in changed if not p.startswith(ALLOWED_CHANGE_PREFIXES)]
    problems = [
        f"{rel} differs from {base[:12]}" for rel, (a, b) in files.items() if a != b or not a
    ]
    problems += [f"tree {rel} differs from {base[:12]}" for rel, (a, b) in trees.items() if a != b]
    problems += [f"changed outside the adapter: {p}" for p in outside]
    return {
        "ok": not problems,
        "base": base,
        "commit": commit,
        "decision_files": {
            rel: {"object": a, "identical": a == b} for rel, (a, b) in files.items()
        },
        "trees": {rel: {"object": a, "identical": a == b} for rel, (a, b) in trees.items()},
        "changed_paths": changed,
        "allowed_change_prefixes": list(ALLOWED_CHANGE_PREFIXES),
        "problems": problems,
    }


def checkout_state(repo: Path = REPO) -> Dict[str, Any]:
    """HEAD and whether the checkout is clean (tracked changes anywhere, untracked files in the
    code an episode or this adapter imports)."""
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    tracked = [
        x
        for x in _git(repo, "status", "--porcelain", "--untracked-files=no").stdout.splitlines()
        if x.strip()
    ]
    paths = [
        "src",
        PACKAGE_DIR,
        "research/runpod_fanout",
        "research/frp_v3_phaser_rp",
        "research/apex_safety_20260926",
    ]
    untracked = [
        x
        for x in _git(repo, "status", "--porcelain", "--", *paths).stdout.splitlines()
        if x.strip()
    ]
    dirty = sorted(set(tracked) | set(untracked))
    return {"commit": head, "dirty_paths": dirty, "clean": not dirty}


# ----------------------------------------------------------------- 5x rule
def mac_unit_seconds(unit: Any) -> float:
    return MAC_UNIT_SECONDS["fixed"] + MAC_UNIT_SECONDS["per_world_frame"] * int(
        unit.horizon
    ) * len(unit.worlds)


def mac_wall_seconds(unit_ids: Iterable[str], smoke_frames: Optional[int] = None) -> float:
    """The Mac's wall for these units under frp-v3's own plan: 3 shards x 1 slot
    (``evaluate.shard_units``), each shard running its units serially (tier 1 first)."""
    _, _, evaluate, spec = frp()
    ids = set(unit_ids)
    unknown = ids - {u.unit_id for u in plan_units(smoke_frames)}
    if unknown:
        raise ValueError(f"unknown frp-v3 unit ids: {sorted(unknown)[:3]}")
    split = evaluate.shard_units(plan_units(smoke_frames), spec.EVAL_SHARDS)
    return max(sum(mac_unit_seconds(u) for u in shard if u.unit_id in ids) for shard in split)


def speed_check(
    unit_ids: Sequence[str],
    cloud_run_wall_minutes: Optional[float],
    seed_seconds: float,
    smoke_frames: Optional[int] = None,
    cold_start_seconds: float = 150.0,
    seed_source: str = "estimate",
) -> Dict[str, Any]:
    """The runpod-5x-rule for this step: the Mac's 3-slot wall vs the cloud END TO END:
    seeding (the commit's measured seed wall, else :data:`SEED_SECONDS_EST`) + the planner's
    run wall (one cold start + compute) + the second cold start (the runner fills only after
    its probe job came back, so the other workers cold-start after the probe worker) + the
    billing settle and teardown + the intake. Two figures:

    * ``speed_up_median``: every unit takes the planner's model time;
    * ``speed_up`` / ``speed_up_p90`` (GATED): the compute part x :data:`TAIL_FACTOR` (a
      one-wave run lasts as long as its slowest job; conservative for multi-wave plans).
    """
    unit_ids = list(unit_ids)
    mac = mac_wall_seconds(unit_ids, smoke_frames)
    if cloud_run_wall_minutes is None:
        return {
            "ok": False,
            "speed_up": None,
            "mac_three_slot_hours": round(mac / 3600, 2),
            "reason": "no serverless size fits (see the sizing plan)",
        }
    run = 60.0 * float(cloud_run_wall_minutes)
    cold = float(cold_start_seconds)
    compute = max(0.0, run - cold)
    fixed = float(seed_seconds) + cold + SETTLE_TEARDOWN_SECONDS + INTAKE_SECONDS_EST
    median = run + fixed
    tail = cold + compute * TAIL_FACTOR + fixed
    speed_median, speed_tail = mac / median, mac / tail
    return {
        "ok": speed_tail >= SPEEDUP_RULE,
        "gate": "p90 (tail-aware: a one-wave run lasts as long as its slowest job)",
        "speed_up": round(speed_tail, 2),
        "speed_up_p90": round(speed_tail, 2),
        "speed_up_median": round(speed_median, 2),
        "threshold": SPEEDUP_RULE,
        "mac_three_slot_hours": round(mac / 3600, 2),
        "mac_three_slot_minutes": round(mac / 60, 1),
        "mac_basis": MAC_BASIS,
        "cloud_end_to_end_minutes": round(tail / 60, 1),
        "cloud_end_to_end_minutes_p90": round(tail / 60, 1),
        "cloud_end_to_end_minutes_median": round(median / 60, 1),
        "cloud_run_wall_minutes": round(run / 60, 1),
        "cloud_run_wall_minutes_p90": round((cold + compute * TAIL_FACTOR) / 60, 1),
        "endpoint_life_minutes_p90": round(
            (cold + compute * TAIL_FACTOR + cold + SETTLE_TEARDOWN_SECONDS) / 60, 1
        ),
        "cloud_seeding_minutes": round(float(seed_seconds) / 60, 1),
        "cloud_seeding_source": seed_source,
        "cloud_second_cold_start_minutes": round(cold / 60, 1),
        "cloud_settle_teardown_minutes": round(SETTLE_TEARDOWN_SECONDS / 60, 1),
        "cloud_intake_minutes": round(INTAKE_SECONDS_EST / 60, 1),
        "tail_factor": TAIL_FACTOR,
        "tail_basis": TAIL_BASIS,
        "cloud_basis": "runner serverless planner: cold start + jobs of whole world units on "
        "the chosen workers x vCPU, unit seconds from the wrapper's seconds_model x "
        "episode_time_factor (4.5x the Mac per slot)",
        "units": len(unit_ids),
    }


def seeding_seconds(
    commit: Optional[str], fp: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """The measured seeding wall of ``commit`` (its latest successful ``serverless seed`` run:
    first event -> receipt), else :data:`SEED_SECONDS_EST`. Local files only."""
    est = {"seconds": SEED_SECONDS_EST, "source": "estimate (no seed receipt for the commit)"}
    if not commit:
        return est
    fp = fp or jobspec.load_policy()
    best: Optional[Tuple[str, float, str]] = None
    for d in sorted((Path(fp["artifacts_root"]) / "runpod-fanout").glob("seed-*/seed-*")):
        try:
            job = json.loads((d / "job.json").read_text(encoding="utf-8"))
            receipt = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
            first = json.loads((d / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])
        except (OSError, ValueError, IndexError):
            continue
        if job.get("repo_commit") != commit or receipt.get("exit_code") != 0:
            continue
        try:
            t0 = datetime.fromisoformat(str(first["utc"]))
            t1 = datetime.fromisoformat(str(receipt["finished_utc"]))
        except (KeyError, ValueError):
            continue
        wall = (t1 - t0).total_seconds()
        if wall > 0 and (best is None or str(receipt["finished_utc"]) > best[0]):
            best = (str(receipt["finished_utc"]), wall, str(d))
    if best is None:
        return est
    return {"seconds": best[1], "source": f"seed receipt {best[2]}"}


# ----------------------------------------------------------------- RunPod run dirs and spend
def runpod_root() -> Path:
    """Where every RunPod run of FRP-v3 Phase R lives: ``<PHASE_R_ROOT>/runpod/<job_id>/<run>``."""
    _, _, _, spec = frp()
    return Path(spec.PHASE_R_ROOT) / "runpod"


def job_run_dirs(job_id: str, root: Optional[Path] = None) -> List[Path]:
    """Run dirs of ``job_id`` under ``root`` (a dir holding the runner's ``job.json``)."""
    base = Path(root or runpod_root()) / job_id
    if not base.is_dir():
        return []
    return sorted(d for d in base.iterdir() if d.is_dir() and (d / "job.json").is_file())


def prior_spend(root: Optional[Path] = None) -> Dict[str, Any]:
    """Real spend of every RunPod run of FRP-v3 Phase R so far (any job id under ``root``): per
    run max(balance delta, ledger upper bound) from its receipt (the balance lags billing by
    ~1 h, the upper bound is every worker for the endpoint's whole life at the reserved rate).
    A run dir without a receipt is a problem (still running, or died: verify-cleanup first);
    a run whose spend stop or price check tripped is listed in ``tripped``."""
    root = Path(root or runpod_root())
    runs, problems, tripped = [], [], []
    total = 0.0
    if root.is_dir():
        for job_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for d in job_run_dirs(job_dir.name, root):
                try:
                    r = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    problems.append(f"{d}: no receipt.json (running, or the runner died)")
                    continue
                delta = r.get("actual_cost_usd_balance_delta")
                upper = r.get("ledger_cost_usd_upper_bound")
                spent = max(float(delta or 0.0), float(upper or 0.0))
                if delta is None and upper is None:
                    problems.append(f"{d}: receipt has neither a balance delta nor an upper bound")
                cap = r.get("spend_cap") or {}
                price = r.get("balance_guard") or {}
                why = []
                if cap.get("tripped"):
                    why.append("spend cap tripped")
                if price.get("exceeded"):
                    why.append("price check exceeded (billed above the reserved rate)")
                if why:
                    tripped.append({"run_dir": str(d), "why": why})
                total += spent
                runs.append(
                    {
                        "run_dir": str(d),
                        "job_id": job_dir.name,
                        "exit_code": r.get("exit_code"),
                        "stop_reason": r.get("stop_reason"),
                        "balance_delta_usd": delta,
                        "ledger_upper_bound_usd": upper,
                        "counted_usd": round(spent, 4),
                    }
                )
    return {
        "root": str(root),
        "runs": runs,
        "spent_usd": round(total, 4),
        "problems": problems,
        "tripped": tripped,
        "rule": "per run max(balance delta, ledger upper bound at the reserved rate)",
    }


# ----------------------------------------------------------------- the running decision code
def git_blob_id(data: bytes) -> str:
    """git's blob object id of ``data`` (= ``git hash-object``)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def running_decision_files() -> Dict[str, Path]:
    """The files of frp-v3's decision code THIS process imports (rel -> path on disk)."""
    _, _, _, spec = frp()
    here = Path(spec.HERE).resolve()
    return {rel: here / Path(rel).name for rel in DECISION_FILES}


def decision_code_state(
    repo: Path = REPO,
    files: Optional[Mapping[str, Path]] = None,
    base: str = RATIFIED_TRAIN_COMMIT,
) -> Dict[str, Any]:
    """Whether the decision code this process runs is exactly ``base``'s: every pinned decision
    file it imports has ``base``'s git blob id, it is imported from ``repo`` (not another
    checkout on sys.path), and frp-v3's ``common.package_hashes()`` equals the package at
    ``base``. Plus the checkout (HEAD, clean, ``code_identity(HEAD)``), recorded and, for a
    real intake, required by the caller."""
    _, common, _, _ = frp()
    files = dict(files or running_decision_files())
    problems: List[str] = []
    rows: Dict[str, Any] = {}
    for rel in DECISION_FILES:
        path = Path(files[rel])
        want = blob_id(repo, base, rel)
        try:
            got = git_blob_id(path.read_bytes())
        except OSError as exc:
            got = None
            problems.append(f"{rel}: unreadable ({exc})")
        rows[rel] = {"path": str(path), "blob": got, "base_blob": want, "identical": got == want}
        if got != want:
            problems.append(f"{rel} as imported ({path}) differs from {base[:12]}")
    imported_from = Path(files[DECISION_FILES[0]]).resolve().parents[2]
    if imported_from != Path(repo).resolve():
        problems.append(f"frp-v3 is imported from {imported_from}, not this checkout {repo}")
    package_ok = common.package_hashes() == package_hashes_at(base, repo)
    if not package_ok:
        problems.append("frp-v3 package files as imported differ from the ratified package")
    state = checkout_state(repo)
    identity = code_identity(state["commit"], repo, base) if state["commit"] else {"ok": False}
    return {
        "ok": not problems,
        "problems": problems,
        "decision_files": rows,
        "package_identical": package_ok,
        "imported_from": str(imported_from),
        "checkout": {
            "head": state["commit"],
            "clean": state["clean"],
            "dirty_paths": state["dirty_paths"],
            "code_identity_ok": bool(identity.get("ok")),
            "code_identity_problems": identity.get("problems"),
        },
    }
