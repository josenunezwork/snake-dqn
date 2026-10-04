#!/usr/bin/env python3
"""TIER-0 DIAGNOSTIC: Stage 0 oracle-rescue ceiling probe (champion + released v8, SIMD).

Not a screen and not gate evidence. Design, fidelity gate and the pre-registered decision
rule: ``research/oracle_rescue_20261004/README.md``. Three subcommands:

* ``plan``: read the v8 death census (read only), build the population (69 deaths, 13
  non-fatal ``no_spacious`` runs) and its branch points, attach and check the frozen
  ``open_entry`` points (A2, ``open_entry_points.json``), snapshot the pinned checkpoints,
  assign episodes to shards; writes ``<root>/plan.json`` (create-only).
* ``run --shard k``: one shard on one CPU slot (pool 3, 2 threads). Per episode: base
  replay (F1, snapshots, features), one sampled alternative forked and replayed first (F3),
  keep-v8 forks (F2), every masked-legal alternative as a joint-deepcopy fork, recursive
  rescues (F4), then the descriptive ``open_entry`` branches (A2; a point whose replayed
  decision differs from its frozen record is excluded and reported, not branched).
  Results are written atomically and create-only; ``--resume`` skips finished
  episodes; ``--retry-incomplete`` re-runs capped/incomplete episodes as new attempts. A
  fidelity failure writes ``<root>/INVALID.json``, which stops every shard. Exit codes:
  0 done, 2 refused, 3 INVALID, 4 stopped for safety (resume later).
* ``merge``: every shard's results -> ``merged/summary.json`` and ``merged/decision.json``
  (refused until the run is finished and no episode needs a retry, unless ``--partial`` ->
  ``merged-partial-<n>/``).
* ``pool``: stage 2 of the decision rule (only after a stage-1 RERUN): the stage-1 run and
  its rerun on a fresh census namespace, each merged, pooled into the final decision
  ``<root>/merged-stage2/`` (README section 6).

Usage: README section 11 (one tmux session per shard, under caffeinate).
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
REQUIRED_ENV = {"SNAKE_DQN_DEVICE": "cpu", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.death_census_v8_20261003 import census  # noqa: E402
from research.oracle_rescue_20261004 import analysis as an  # noqa: E402
from research.oracle_rescue_20261004 import engine  # noqa: E402

SCHEMA = "oracle-rescue-probe/v1"
AUTHORITY = "tier-0 development diagnostic (not a screen, not gate evidence)"
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
CENSUS_ROOT = ARTIFACTS / "death-census-v8-20261003" / "run-v1"
DEFAULT_ROOT = ARTIFACTS / "oracle-rescue-20261004" / "run-v1"
SLOT_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
SHARDS = 3
CENSUS_DOMAIN = "apex-veto-v8-census-v1"
CENSUS_SCHEMA = "death-census-v8-simd/v1"
EXPECTED_COUNTS = {"episodes": 180, "fatal": 69, "placebo": 13}
HORIZON = an.HORIZON
BRANCH_CPU_SECONDS = 300.0
EPISODE_CPU_SECONDS = 7200.0
NO_SPACIOUS = census.REASONS.index("no_spacious")
README = Path(__file__).resolve().parent / "README.md"
RULE_BEGIN, RULE_END = "<!-- DECISION-RULE-BEGIN -->", "<!-- DECISION-RULE-END -->"
INVALID_SENTINEL = "INVALID.json"
# A2: the frozen open_entry points (README section 3); built once by build_open_entry.py.
OPEN_ENTRY_FILE = Path(__file__).resolve().parent / "open_entry_points.json"
OPEN_ENTRY_SHA256 = "aa484b5657d2ed99769e7b3970b072b7ec6ec76e4ce226bc72160de1a1a97115"
EXPECTED_OPEN_ENTRY = {"censored": 8, "control": 46, "decisive": 9, "other": 6}
OPEN_ENTRY_RECORD_FIELDS = ("base", "final", "mask", "length", "v2_counts", "q")


class SafetyStop(RuntimeError):
    """AC power, lid or thermal stop: the shard stops cleanly (exit 4); resume later."""


class RunInvalidated(RuntimeError):
    """``<root>/INVALID.json`` exists: a fidelity check failed somewhere; every shard stops."""


# Never swallowed by the per-scope recursion error handler.
PASSTHROUGH = (engine.FidelityError, SafetyStop, RunInvalidated, MemoryError)


class ProbeMonitor(census.SafetyMonitor):
    """The census AC/lid monitor; an over-long pause raises :class:`SafetyStop`."""

    def wait_if_unsafe(self) -> None:
        try:
            super().wait_if_unsafe()
        except SafetyStop:
            raise
        except RuntimeError as exc:
            raise SafetyStop(str(exc)) from exc


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decision_rule_text(readme: Path = README) -> str:
    """The README's pre-registered decision-rule block (between the markers)."""
    text = Path(readme).read_text(encoding="utf-8")
    start, end = text.find(RULE_BEGIN), text.find(RULE_END)
    if start < 0 or end < start:
        raise ValueError("README decision-rule markers missing")
    return text[start + len(RULE_BEGIN) : end].strip()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def write_once_bytes(path: Path, data: bytes) -> None:
    """Create-only, atomic: write a temp file, hard-link it into place, unlink the temp."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp, path)  # FileExistsError when the target exists: never overwritten
    finally:
        tmp.unlink()


def write_once_json(path: Path, value: Any) -> None:
    text = json.dumps(value, sort_keys=True, indent=1, allow_nan=False, default=_json_default)
    write_once_bytes(path, (text + "\n").encode("utf-8"))


def write_once_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    import io

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_once_bytes(path, buffer.getvalue())


class EventLog(census.EventLog):
    pass


def _git() -> Dict[str, Any]:
    return census._git()


def episode_key(spec: Mapping[str, Any]) -> str:
    key = f"{spec['population']}-{spec['mix']}-{int(spec['world_seed'])}"
    if spec["population"] == "placebo":
        key += f"-s{int(spec['s'])}"
    return key


# ---------------------------------------------------------------------------
# Plan (read-only on the census)
# ---------------------------------------------------------------------------
def load_census(root: Path) -> Dict[str, Any]:
    """Shard intents and episode entries of the census run, with provenance checks."""
    from research.apex_safety_20260926 import dev_screen as ds

    shards = sorted(Path(root).glob("shard-*"))
    if not shards:
        raise FileNotFoundError(f"no census shards under {root}")
    intents, episodes, problems = [], [], []
    seeds_seen: List[List[int]] = []
    for shard in shards:
        intent = json.loads((shard / "intent.json").read_text())
        intents.append({"shard": shard.name, "sha256": sha256_file(shard / "intent.json")})
        if intent["schema_version"] != CENSUS_SCHEMA or intent["smoke"]:
            problems.append(f"{shard.name}: not a real census shard")
        if intent["worlds"]["domain"] != CENSUS_DOMAIN:
            problems.append(f"{shard.name}: domain {intent['worlds']['domain']}")
        if intent["config"]["sha256"] != ds.CONFIG_SHA256:
            problems.append(f"{shard.name}: deployment config sha differs")
        if intent["profile"]["digest"] != ds.PROFILE_DIGEST:
            problems.append(f"{shard.name}: profile digest differs")
        if intent["hero"]["sha256"] != ds.CHAMPION[1]:
            problems.append(f"{shard.name}: hero is not the champion")
        if intent["veto"]["variant"] != engine.VARIANT or intent["veto"]["lambda"] != engine.LAMBDA:
            problems.append(f"{shard.name}: veto is not v8(8)")
        if intent["engine"]["vector61_forward"] != engine.VECTOR61_FORWARD:
            problems.append(f"{shard.name}: forward is not rowwise")
        if set(intent["checkpoint_snapshots"]) != {sha for _, sha in ds.POOL}:
            problems.append(f"{shard.name}: checkpoint pool differs")
        if intent["git"]["dirty_paths"]:
            problems.append(f"{shard.name}: census ran from a dirty tree")
        for entry in json.loads((shard / "episodes.json").read_text()):
            entry = dict(entry)
            entry["_shard"] = shard.name
            episodes.append(entry)
        if seeds_seen and intent["worlds"]["seeds"] != seeds_seen[0]:
            problems.append(f"{shard.name}: world seeds differ between shards")
        seeds_seen.append(intent["worlds"]["seeds"])
    seeds = seeds_seen[0]
    commits = {json.loads((s / "intent.json").read_text())["git"]["commit"] for s in shards}
    if len(commits) != 1:
        problems.append(f"census shards ran from different commits {sorted(commits)}")
    merged = Path(root) / "merged" / "summary.json"
    return {
        "root": str(root),
        "intents": intents,
        "episodes": episodes,
        "seeds": [int(s) for s in seeds],
        "commit": sorted(commits)[0],
        "merged_summary_sha256": sha256_file(merged) if merged.is_file() else None,
        "problems": problems,
    }


def census_arrays(root: Path, shard: str, mix: str, seed: int) -> Dict[str, np.ndarray]:
    with np.load(Path(root) / shard / "trajectories" / f"{mix}-{seed}.npz") as data:
        return {k: data[k] for k in data.files}


def build_population(census_info: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Fatal (every census death) and placebo (every non-fatal no_spacious run) episodes."""
    root = Path(census_info["root"])
    population: List[Dict[str, Any]] = []
    for entry in sorted(census_info["episodes"], key=lambda e: (e["mix"], int(e["world_seed"]))):
        mix, seed, shard = entry["mix"], int(entry["world_seed"]), entry["_shard"]
        arrays = census_arrays(root, shard, mix, seed)
        frames, reasons = arrays["dec_frame"], arrays["dec_reason"]
        died = bool(entry["died"])
        npz_sha = sha256_file(root / shard / "trajectories" / f"{mix}-{seed}.npz")
        common = {
            "mix": mix,
            "world_seed": seed,
            "census_shard": shard,
            "census_npz_sha256": npz_sha,
            "original_mi": float(entry["mass_integral"]),
            "episode_died": died,
            "episode_death_t": entry["trajectory"]["death_frame_index"],
        }
        if died:
            d = int(entry["trajectory"]["death_frame_index"])
            if int(frames[-1]) != d + 1:
                raise ValueError(f"{mix}-{seed}: last decision {frames[-1]} != fatal frame {d + 1}")
            s, length, censored = an.streak_start_from_reasons(frames, reasons, NO_SPACIOUS)
            population.append(
                {
                    **common,
                    "population": "fatal",
                    "d": d,
                    "F": d + 1,
                    "s": s,
                    "e": None,
                    "streak_length": length,
                    "streak_censored": censored,
                    "W": min(d + an.REDEATH_WINDOW, HORIZON - 1),
                    "cause": entry["death_cause"],
                    "points": an.branch_points(s, d + 1),
                }
            )
        for s, e in an.nonfatal_runs(frames, reasons, NO_SPACIOUS, died):
            population.append(
                {
                    **common,
                    "population": "placebo",
                    "d": None,
                    "F": None,
                    "s": s,
                    "e": e,
                    "streak_length": e - s + 1,
                    "streak_censored": False,
                    "W": min(e - 1 + an.REDEATH_WINDOW, HORIZON - 1),
                    "cause": None,
                    "points": an.branch_points(s, e),
                }
            )
    for spec in population:
        spec["key"] = episode_key(spec)
    return population


def cost_proxy(spec: Mapping[str, Any]) -> float:
    """Simulated-frame estimate used only to balance shards (deterministic).

    Fatal alternatives mostly die near ``d`` (a rescued one runs on to H5000); placebo
    alternatives mostly survive and run to H5000 (A1). A fatal episode's open_entry point
    (A2) counts as one more point.
    """
    alts = 4.0 * (len(spec["points"]) + int(open_entry_frame(spec) is not None))
    if spec["population"] == "fatal":
        tail = max(0, HORIZON - 1 - int(spec["W"]))
        return int(spec["d"]) + alts * (350.0 + 0.4 * tail) + 0.25 * int(spec["d"])
    return int(spec["W"]) + alts * (50.0 + 0.85 * max(0, HORIZON - int(spec["s"])))


def open_entry_frame(spec: Mapping[str, Any]) -> Optional[int]:
    """The decision frame of a fatal spec's open_entry point (None: no point)."""
    oe = spec.get("open_entry")
    if not oe or oe.get("frame") is None:
        return None
    return int(oe["frame"])


OPEN_ENTRY_SPEC_FIELDS = (
    "class",
    "frame",
    "before_death",
    "decision",
    "areas",
    "cap",
    "open_actions",
    "chosen_area",
    "chosen_open",
    "final_mode",
    "open_action_modes",
    "open_only_in_other_mode",
    "type",
    "src",
    "fatal_length",
    "in_census_window",
)


def load_open_entry(
    path: Path = OPEN_ENTRY_FILE, sha256: str = OPEN_ENTRY_SHA256
) -> Dict[str, Any]:
    """The frozen open_entry points; refuses (ValueError) unless the bytes are the pinned ones."""
    actual = sha256_file(path)
    if actual != sha256:
        raise ValueError(f"{path} has sha256 {actual}, pinned {sha256}")
    return json.loads(Path(path).read_text())


def attach_open_entry(
    population: Sequence[Dict[str, Any]], frozen: Mapping[str, Any], census_root: Path
) -> List[str]:
    """Attach each death's frozen open_entry point to its fatal spec and check it against
    the census (read only; README section 2). Returns the problems (empty: all match)."""
    from research.oracle_rescue_20261004 import build_open_entry as boe

    problems: List[str] = []
    by_key = {row["key"]: row for row in frozen["deaths"]}
    fatal = [spec for spec in population if spec["population"] == "fatal"]
    unknown = sorted(set(by_key) - {spec["key"] for spec in fatal})
    if unknown:
        problems.append(f"open_entry points for deaths outside the population {unknown}")
    for spec in fatal:
        row = by_key.get(spec["key"])
        if row is None:
            problems.append(f"{spec['key']}: no open_entry record")
            spec["open_entry"] = None
            continue
        if int(row["F"]) != int(spec["F"]):
            problems.append(f"{spec['key']}: open_entry F {row['F']} != {spec['F']}")
        if row["censored"]:
            spec["open_entry"] = {"class": "censored", "frame": None}
            continue
        if int(row["frame"]) != int(spec["F"]) - int(row["before_death"]):
            problems.append(f"{spec['key']}: open_entry frame is not F - before_death")
        ident = f"{spec['mix']}-{int(spec['world_seed'])}"
        series = boe.census_series(census_root, spec["census_shard"], ident)
        window = boe.census_window(census_root, spec["census_shard"], ident)
        problems += [f"{spec['key']}: {p}" for p in boe.check_against_census(row, series, window)]
        if bool(row["in_census_window"]) != (int(row["frame"]) in window):
            problems.append(
                f"{spec['key']}: in_census_window flag disagrees with the census window"
            )
        cls = boe.classify(
            row["areas"], int(row["decision"]["final"]), int(row["cap"]), int(row["fatal_length"])
        )["class"]
        if cls != row["class"]:
            problems.append(f"{spec['key']}: class {row['class']} does not follow its areas")
        spec["open_entry"] = {k: row[k] for k in OPEN_ENTRY_SPEC_FIELDS}
    return problems


def assign_shards(population: Sequence[Mapping[str, Any]], shards: int) -> Dict[str, int]:
    """Longest-processing-time greedy assignment by :func:`cost_proxy` (deterministic)."""
    loads = [0.0] * int(shards)
    out: Dict[str, int] = {}
    for spec in sorted(population, key=lambda s: (-cost_proxy(s), s["key"])):
        k = min(range(int(shards)), key=lambda i: (loads[i], i))
        loads[k] += cost_proxy(spec)
        out[spec["key"]] = k + 1
    return out


def plan_main(args: argparse.Namespace) -> int:
    from research.apex_safety_20260926 import dev_screen as ds

    root = Path(args.root).resolve()
    if (root / "plan.json").exists():
        print(f"refusing: {root / 'plan.json'} exists (create-only)", file=sys.stderr)
        return 2
    git = _git()
    if not args.smoke and git["dirty_paths"]:
        print(
            "refusing: working tree is dirty (the real plan is written from the clean commit "
            f"the shards will run): {git['dirty_paths']}",
            file=sys.stderr,
        )
        return 2
    info = load_census(Path(args.census_root))
    population = build_population(info)
    counts = {
        "episodes": len(info["episodes"]),
        "fatal": sum(p["population"] == "fatal" for p in population),
        "placebo": sum(p["population"] == "placebo" for p in population),
    }
    if counts != EXPECTED_COUNTS and not args.smoke:
        info["problems"].append(f"population counts {counts} != {EXPECTED_COUNTS}")
    if info["problems"]:
        print(f"refusing: census provenance {info['problems']}", file=sys.stderr)
        return 2
    try:
        frozen = load_open_entry()
    except (OSError, ValueError) as exc:
        print(f"refusing: open_entry points: {exc}", file=sys.stderr)
        return 2
    oe_problems = attach_open_entry(population, frozen, Path(args.census_root))
    if frozen["counts"] != EXPECTED_OPEN_ENTRY:
        oe_problems.append(f"open_entry counts {frozen['counts']} != {EXPECTED_OPEN_ENTRY}")
    if oe_problems:
        print(f"refusing: open_entry points do not match the census {oe_problems}", file=sys.stderr)
        return 2
    rule = decision_rule_text()
    root.mkdir(parents=True, exist_ok=True)
    snapshots = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, root)
    plan = {
        "schema_version": SCHEMA,
        "authority": AUTHORITY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git,
        "smoke": bool(args.smoke),
        "census": {k: v for k, v in info.items() if k != "episodes"},
        "census_keys": sorted([[e["mix"], int(e["world_seed"])] for e in info["episodes"]]),
        "counts": counts,
        "shards": int(args.shards),
        "assignment": assign_shards(population, int(args.shards)),
        "population": population,
        "checkpoint_snapshots": snapshots,
        "decision_rule": rule,
        "decision_rule_sha256": sha256_bytes(rule.encode("utf-8")),
        "readme_sha256": sha256_file(README),
        "open_entry": {
            "file": str(OPEN_ENTRY_FILE.relative_to(REPO)),
            "sha256": OPEN_ENTRY_SHA256,
            "counts": frozen["counts"],
        },
        "design": design_constants(),
    }
    write_once_json(root / "plan.json", plan)
    print(json.dumps({"plan": str(root / "plan.json"), "counts": counts}, indent=1))
    return 0


def design_constants() -> Dict[str, Any]:
    return {
        "deltas": list(an.DELTAS),
        "streak_stride": an.STREAK_STRIDE,
        "redeath_window": an.REDEATH_WINDOW,
        "max_recursive_rescues": an.MAX_RECURSIVE_RESCUES,
        "recursive_scopes": list(an.RECURSIVE_SCOPES),
        "horizon": HORIZON,
        "branch_cpu_seconds": BRANCH_CPU_SECONDS,
        "episode_cpu_seconds": EPISODE_CPU_SECONDS,
        "veto": {"variant": engine.VARIANT, "lambda": engine.LAMBDA},
        "vector61_forward": engine.VECTOR61_FORWARD,
        "features": list(an.FEATURE_NAMES),
        "v9_vendored_git_blob": "88d9e438af83851ca136c782560c754ce021e572",
        "decision_rule_amendment": "A2 (revised before plan: terminal stage 2)",
        "sd_strict_by_mix": dict(an.SD_STRICT_BY_MIX),
        "go_a_mixes_required": an.GO_A_MIXES_REQUIRED,
        "go_a_in_streak_guard_lower": an.GO_A_GRADIENT_LOWER,
        "go_b_near_labels": list(an.NEAR_LABELS),
        "go_b_far_label": an.FAR_LABEL,
        "gamma_matched_k": "exact expected best of k alternatives over all k-subsets",
        "stop_ratio_upper": an.STOP_RATIO_UPPER,
        "stop_mixes_required": an.STOP_MIXES_REQUIRED,
        "stop_gradient_in_upper": an.STOP_GRADIENT_IN_UPPER,
        "stop_5d_go_b_closed": "G_delta_le_32 < 50 or upper95(Gamma) <= 0",
        "gamma_in_offsets": list(an.GAMMA_IN_OFFSETS),
        "terminal_stage": {
            "stages": list(an.STAGES),
            "rerun_at_most_once": True,
            "stage2": "both namespaces pooled; outcome 6 resolved on the pooled point "
            "estimates: GO-A, else GO-B, else STOP",
            "pool_id_stride": an.POOL_ID_STRIDE,
        },
        "ratio_bootstrap": {"b": an.RATIO_BOOTSTRAP_B, "seed": an.RATIO_BOOTSTRAP_SEED},
        "cluster_bootstrap_resampled_sizes": True,
        "placebo_branches_to_horizon": True,
        "open_entry": {
            "sha256": OPEN_ENTRY_SHA256,
            "expected": dict(EXPECTED_OPEN_ENTRY),
            "bootstrap": {
                "b": an.OPEN_ENTRY_BOOTSTRAP_B,
                "seed": an.OPEN_ENTRY_BOOTSTRAP_SEED,
            },
            "read_by_decision_rule": False,
            "anchor_mismatch": "excluded from the scope and reported (not a fidelity failure)",
            "keep_fork_part_of_F2": True,
        },
    }


# ---------------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------------
def load_runtime(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Initialize the deployment config and return the profile and the agent lookup."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from web.backend import safety_veto_serving as serving

    if serving.VARIANT_RELEASED_DEFAULT != engine.VARIANT or float(serving.V8_LAMBDA) != (
        engine.LAMBDA
    ):
        raise SystemExit("released Watch veto is not v8(lambda=8)")
    if ds.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise SystemExit("deployment config bytes differ from dev_screen.CONFIG_SHA256")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(ds.PROFILE_NAME, ds.HORIZON)
    if profile.digest != ds.PROFILE_DIGEST:
        raise SystemExit("resolved profile digest differs from dev_screen.PROFILE_DIGEST")
    snapshots = dict(plan["checkpoint_snapshots"])
    for sha, path in snapshots.items():
        if ds.sha256_file(Path(path)) != sha:
            raise SystemExit(f"checkpoint snapshot {path} changed")
    lookup = ds.agent_lookup(snapshots)
    rows = ds._design_rows(plan["census"]["seeds"])
    return {"profile": profile, "lookup": lookup, "rows": rows, "hero": lookup[ds.CHAMPION[1]]}


def world_for(spec: Mapping[str, Any], runtime: Mapping[str, Any]) -> engine.WorldSpec:
    from src.evaluation.strict_promotion import _expected_world_identity

    rows = [
        r
        for r in runtime["rows"]
        if r["mix"] == spec["mix"] and int(r["world_seed"]) == int(spec["world_seed"])
    ]
    if len(rows) != 1:
        raise ValueError(f"no unique design row for {spec['key']}")
    row = rows[0]
    roster = tuple(runtime["lookup"][s["member_sha256"]] for s in row["slots"])
    return engine.WorldSpec(
        mix=spec["mix"],
        seed=int(spec["world_seed"]),
        hero=runtime["hero"],
        roster=roster,
        profile=runtime["profile"],
        horizon=HORIZON,
        identity=_expected_world_identity(row),
    )


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------
class Path_:
    """One lineage: the original or a branch (override chain) with its full MA array.

    ``log_frames``/``log_reasons`` are this lineage's own v8 decisions from decision frame
    ``log_from`` on; earlier decisions are the ``parent``'s (:meth:`EpisodeRunner.full_log`).
    """

    def __init__(
        self,
        overrides: Mapping[int, int],
        ma: np.ndarray,
        death_t: Optional[int],
        log_frames: Sequence[int],
        log_reasons: Sequence[int],
        exact: bool,
        parent: Optional["Path_"] = None,
        log_from: int = 0,
    ) -> None:
        self.overrides = dict(sorted((int(k), int(v)) for k, v in overrides.items()))
        self.ma = ma
        self.death_t = death_t
        self.log_frames = np.asarray(log_frames, dtype=np.int32)
        self.log_reasons = np.asarray(log_reasons, dtype=np.int16)
        self.exact = exact
        self.parent = parent
        self.log_from = int(log_from)

    @property
    def key(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(self.overrides.items())

    @property
    def mi(self) -> float:
        return float(self.ma.sum()) / float(HORIZON)


def key_hash(key: Tuple[Tuple[int, int], ...]) -> str:
    return hashlib.sha1(repr(tuple(key)).encode("utf-8")).hexdigest()[:8]


def _span_mismatch(
    a: engine.RunContext, b: engine.RunContext, t0: int, t1: int, digests: bool = True
) -> Optional[str]:
    """First difference between two runs over loop indices ``[t0, t1]`` (None = identical)."""
    for t in range(int(t0), int(t1) + 1):
        ia, ib = t - a.t_start, t - b.t_start
        if not (0 <= ia < len(a.alive) and 0 <= ib < len(b.alive)):
            return f"t={t} not covered"
        if a.alive[ia] != b.alive[ib] or a.mass[ia] != b.mass[ib] or a.head[ia] != b.head[ib]:
            return f"t={t} trajectory"
        if digests and a.digests[ia] != b.digests[ib]:
            return f"t={t} world digest"
    da = _decisions_between(a, t0 + 1, t1 + 1)
    db = _decisions_between(b, t0 + 1, t1 + 1)
    if da != db:
        return "decision series"
    return None


def _decisions_between(ctx: engine.RunContext, f0: int, f1: int) -> List[Tuple[int, ...]]:
    d = ctx.decisions
    return [
        (f, r, bs, fi, ap)
        for f, r, bs, fi, ap in zip(d["frame"], d["reason"], d["base"], d["final"], d["applied"])
        if f0 <= f <= f1
    ]


def _ma_sum(ctx: engine.RunContext, t0: int, t1: int) -> int:
    """Integer sum of alive mass over loop indices ``[t0, t1]`` of ``ctx``."""
    traj = ctx.trajectory()
    i0, i1 = int(t0) - ctx.t_start, int(t1) - ctx.t_start + 1
    return int(np.where(traj["alive"][i0:i1], traj["mass"][i0:i1], 0).sum())


def f2_mismatch(keep: engine.RunContext, base: engine.RunContext, b: int) -> Optional[str]:
    """F2: the keep-v8 fork at ``b`` must equal the base over the whole branch window:
    stop, death frame and cause, trajectory, world digests, decisions and mass integral."""
    if keep.t_stop != base.t_stop or keep.stop_reason != base.stop_reason:
        return f"stop {keep.t_stop}/{keep.stop_reason} vs " f"{base.t_stop}/{base.stop_reason}"
    if (keep.death_t, keep.death_cause) != (base.death_t, base.death_cause):
        return f"death {keep.death_t}/{keep.death_cause} vs " f"{base.death_t}/{base.death_cause}"
    span = _span_mismatch(keep, base, b - 1, keep.t_stop)
    if span is not None:
        return span
    if _ma_sum(keep, b - 1, keep.t_stop) != _ma_sum(base, b - 1, keep.t_stop):
        return "mass integral"
    return None


def legal_alternatives(record: Mapping[str, Any]) -> List[int]:
    return [a for a in range(6) if record["mask"][a] and a != int(record["final"])]


def open_entry_anchor_problems(
    record: Optional[Mapping[str, Any]], frozen: Mapping[str, Any]
) -> List[str]:
    """A2: the replayed decision at an open_entry frame against its frozen record (base and
    final action, mask, length, v2 counts, masked Q as float32). A mismatch excludes that
    death from the descriptive scope (reported); it is not a fidelity failure."""
    if record is None:
        return ["no replayed decision at the frame"]
    problems = []
    for field in OPEN_ENTRY_RECORD_FIELDS:
        live, want = record.get(field), frozen.get(field)
        if field == "q":
            same = live is not None and np.array_equal(
                np.asarray(live, np.float32), np.asarray(want, np.float32)
            )
        elif field == "mask":
            same = live is not None and [bool(x) for x in live] == [bool(x) for x in want]
        elif field == "v2_counts":
            same = live is not None and [int(x) for x in live] == [int(x) for x in want]
        else:
            same = live is not None and int(live) == int(want)
        if not same:
            problems.append(f"{field}: replay {live} != frozen {want}")
    return problems


class EpisodeRunner:
    """Runs one population episode (README sections 2-4).

    ``checkpoint(stage)`` (optional) is called before the base replay, the F3 branch, every
    level-1 branch point and every recursion branch point; the shard uses it for the
    INVALID sentinel and the AC/lid/thermal checks (it raises to stop the shard).
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        world: engine.WorldSpec,
        arrays: Mapping[str, np.ndarray],
        *,
        monitor: Any = None,
        log: Any = None,
        branch_cpu: float = BRANCH_CPU_SECONDS,
        episode_cpu: float = EPISODE_CPU_SECONDS,
        continuation_cap: Optional[int] = None,
        max_recursive: int = an.MAX_RECURSIVE_RESCUES,
        feature_fn: Any = None,
        checkpoint: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.spec, self.world, self.arrays = spec, world, arrays
        self.monitor, self.log = monitor, (log or (lambda event: None))
        self.branch_cpu, self.episode_cpu = float(branch_cpu), float(episode_cpu)
        self.continuation_cap = continuation_cap
        self.max_recursive = int(max_recursive)
        self.feature_fn = feature_fn
        self.checkpoint = checkpoint
        self.fatal = spec["population"] == "fatal"
        self.cpu0 = time.process_time()
        self.wall0 = time.perf_counter()
        self.frames = 0
        self.episode_capped = False
        self.continuation_capped = 0
        self.branch_arrays: Dict[str, np.ndarray] = {}
        self.cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self.paths: Dict[Tuple[Any, ...], Path_] = {}
        self.f4: List[Dict[str, Any]] = []
        self.recursion_errors: List[Dict[str, Any]] = []
        self._reruns: Dict[Tuple[Any, ...], engine.RunContext] = {}
        alive = np.asarray(arrays["alive_post"], dtype=bool)
        mass = np.asarray(arrays["mass_post"], dtype=np.int64)
        self.orig_ma = np.where(alive, mass, 0).astype(np.int64)

    # -- helpers ------------------------------------------------------------
    def _ctx(self, **kwargs: Any) -> engine.RunContext:
        return engine.RunContext(monitor=self.monitor, **kwargs)

    def _check(self, stage: str) -> None:
        if self.checkpoint is not None:
            self.checkpoint(stage)

    def _budget_left(self) -> bool:
        if time.process_time() - self.cpu0 > self.episode_cpu:
            self.episode_capped = True
        return not self.episode_capped

    def _stop_for_alternative(self, window_end: int) -> int:
        """Every alternative (fatal and placebo, A1) runs to H5000 unless the smoke-only
        continuation cap shortens it."""
        if self.continuation_cap is None:
            return HORIZON - 1
        return min(HORIZON - 1, int(window_end) + int(self.continuation_cap))

    def _branch(
        self,
        snapshot: engine.Snapshot,
        frame: int,
        overrides: Mapping[int, int],
        parent: Path_,
        d: Optional[int],
        window_end: int,
        stop_t: int,
        digest: bool = False,
        level: int = 1,
        prefix: str = "L",
    ) -> Tuple[Dict[str, Any], engine.RunContext, Path_]:
        ctx = self._ctx(
            t_start=int(frame) - 1,
            stop_t=int(stop_t),
            overrides=overrides,
            digest=digest,
            cpu_cap=self.branch_cpu,
        )
        engine.fork(snapshot, int(frame), ctx)
        if ctx.forced_applied.get(int(frame)) != int(overrides[int(frame)]):
            raise engine.FidelityError(f"override at {frame} was not applied")
        self.frames += len(ctx.alive)
        traj = ctx.trajectory()
        t0 = int(frame) - 1
        ma = parent.ma.copy()
        ma[t0:] = 0
        ma[t0 : t0 + len(traj["mass"])] = np.where(traj["alive"], traj["mass"], 0)
        exact = ctx.stop_reason == "death" or ctx.t_stop >= HORIZON - 1
        if ctx.stop_reason == "window" and ctx.t_stop < HORIZON - 1:
            self.continuation_capped += 1
        flags = an.classify(ctx.death_t, ctx.t_stop, d, window_end)
        # Exact H5000 delta against the parent lineage (a lower bound when CPU-capped).
        delta = (float(ma.sum()) - float(parent.ma.sum())) / float(HORIZON)
        path = Path_(
            dict(overrides),
            ma,
            ctx.death_t,
            ctx.decisions["frame"],
            ctx.decisions["reason"],
            exact,
            parent=parent,
            log_from=int(frame),
        )
        row = {
            "action": int(overrides[int(frame)]),
            "level": int(level),
            "t_start": t0,
            "t_stop": int(ctx.t_stop),
            "stop_reason": ctx.stop_reason,
            "death_t": ctx.death_t,
            "death_cause": _cause_label(ctx.death_cause),
            "rescued": bool(flags["rescued"]),
            "avoid": flags["avoid"],
            "redeath": flags["redeath"],
            "mi": path.mi,
            "exact": bool(exact),
            "delta_mi": delta,
            "frames": len(ctx.alive),
            "cpu_seconds": ctx.cpu_seconds(),
        }
        tag = f"{prefix}{level}_b{frame}_a{overrides[int(frame)]}_p{key_hash(parent.key)}"
        self.branch_arrays[f"{tag}_mass"] = traj["mass"].astype(np.int32)
        self.branch_arrays[f"{tag}_alive"] = traj["alive"]
        return row, ctx, path

    # -- the episode ----------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        spec = self.spec
        frames = [int(p["frame"]) for p in spec["points"]]
        oe_frame = open_entry_frame(spec) if self.fatal else None
        base_frames = sorted(set(frames) | ({oe_frame} if oe_frame is not None else set()))
        stop_base = int(spec["d"]) if self.fatal else int(spec["W"])
        self._check("base")
        base = self._ctx(
            t_start=0,
            stop_t=stop_base,
            snapshot_frames=base_frames,
            feature_frames=base_frames,
            feature_fn=self.feature_fn,
            digest=True,
        )
        engine.replay(self.world, base)
        self.frames += len(base.alive)
        f1 = self.check_f1(base)
        oe_anchor: Optional[Dict[str, Any]] = None
        if oe_frame is not None:
            # A2 (descriptive): checked against the frozen record, never part of F1.
            anchor = open_entry_anchor_problems(
                base.points.get(oe_frame), spec["open_entry"]["decision"]
            )
            if oe_frame not in base.snapshots:
                anchor.append("no snapshot at the frame")
            oe_anchor = {"frame": oe_frame, "problems": anchor, "reproduced": not anchor}
        result: Dict[str, Any] = {
            "schema_version": SCHEMA,
            "key": spec["key"],
            "population": spec["population"],
            "mix": spec["mix"],
            "world_seed": int(spec["world_seed"]),
            "anchor": {k: spec[k] for k in ("d", "F", "s", "e", "W", "streak_length", "cause")},
            "original_mi": float(spec["original_mi"]),
            "fidelity": {"F1": f1},
            "points": [],
        }
        if not f1["ok"]:
            return self._finish(result, ok=False)
        original = Path_(
            {},
            self.orig_ma,
            spec["d"],
            np.asarray(self.arrays["dec_frame"]),
            np.asarray(self.arrays["dec_reason"]),
            True,
        )
        self.paths[()] = original
        for b in frames:
            if b not in base.points or b not in base.snapshots:
                raise engine.FidelityError(f"base run has no decision/snapshot at {b}")
        jobs = [
            (p, a) for p in spec["points"] for a in legal_alternatives(base.points[int(p["frame"])])
        ]
        f3_i = an.f3_index(spec["population"], spec["mix"], int(spec["world_seed"]), len(jobs))
        f3_job = None if f3_i is None else (int(jobs[f3_i][0]["frame"]), int(jobs[f3_i][1]))
        window_end = int(spec["W"])
        d = spec["d"]
        stop_alt = self._stop_for_alternative(window_end)
        done: Dict[Tuple[int, int], Tuple[Dict[str, Any], engine.RunContext, Path_]] = {}
        # F3 first: the sampled alternative is forked and replayed before anything else, so
        # every episode with an alternative is fork-vs-replay checked within minutes.
        f3_ctx: Optional[engine.RunContext] = None
        if f3_job is not None:
            b3, a3 = f3_job
            self._check(f"f3@{b3}")
            done[f3_job] = self._branch(
                base.snapshots[b3], b3, {b3: a3}, original, d, window_end, stop_alt, digest=True
            )
            f3_ctx = done[f3_job][1]
        result["fidelity"]["F3"] = self.check_f3(base, f3_job, f3_ctx)
        if not result["fidelity"]["F3"]["ok"]:
            return self._finish(result, ok=False)
        f2_fail: List[Dict[str, Any]] = []
        for point in spec["points"]:
            if self.episode_capped:
                break
            b = int(point["frame"])
            self._check(f"point@{b}")
            record = base.points[b]
            snap = base.snapshots[b]
            row = {**point, "decision": record, "branches": []}
            # F2: keep v8's own final action.
            keep_ctx = self._ctx(
                t_start=b - 1,
                stop_t=window_end,
                overrides={b: int(record["final"])},
                digest=True,
                cpu_cap=self.branch_cpu,
            )
            engine.fork(snap, b, keep_ctx)
            self.frames += len(keep_ctx.alive)
            mismatch = f2_mismatch(keep_ctx, base, b)
            row["keep"] = {"t_stop": keep_ctx.t_stop, "identical": mismatch is None}
            if mismatch is not None:
                f2_fail.append({"frame": b, "mismatch": mismatch})
            for action in legal_alternatives(record):
                if (b, action) in done:
                    branch, ctx, path = done[(b, action)]
                else:
                    if not self._budget_left():
                        break
                    branch, ctx, path = self._branch(
                        snap, b, {b: action}, original, d, window_end, stop_alt
                    )
                branch["q"] = float(record["q"][action])
                branch["f3"] = (b, action) == f3_job
                row["branches"].append(branch)
                self.cache[((), b, action)] = branch
                self.paths[path.key] = path
            result["points"].append(row)
            if f2_fail:
                break  # fail fast: the fork is not faithful
        result["fidelity"]["F2"] = {
            "checked": len(result["points"]),
            "open_entry_checked": 0,
            "failures": f2_fail,
            "ok": not f2_fail,
        }
        if f2_fail:
            return self._finish(result, ok=False)
        if self.fatal:
            result["recursion"] = {
                scope: self.recursive_oracle(scope, result["points"], base)
                for scope in an.RECURSIVE_SCOPES
            }
            result["recursion_branches"] = [
                {"parent": [list(x) for x in key[0]], "frame": key[1], **row}
                for key, row in self.cache.items()
                if key[0]
            ]
            oe = spec.get("open_entry")
            if oe is not None:
                if oe_frame is None or oe_anchor is None:
                    result["open_entry"] = {"class": oe.get("class"), "frame": None}
                elif not oe_anchor["reproduced"]:
                    # Excluded and reported (README sections 2-3): no branch, no keep fork.
                    result["open_entry"] = {
                        "class": oe["class"],
                        "frame": oe_frame,
                        "before_death": oe.get("before_death"),
                        "frozen": dict(oe),
                        "replayed_decision": base.points.get(oe_frame),
                        "anchor": oe_anchor,
                        "reproduced": False,
                        "keep": None,
                        "branches": [],
                        "complete": True,
                    }
                else:
                    block, f2_oe = self.run_open_entry(base, result["points"])
                    block["anchor"] = oe_anchor
                    block["reproduced"] = True
                    result["open_entry"] = block
                    result["fidelity"]["F2"]["open_entry_checked"] = int(block["keep"] is not None)
                    if f2_oe is not None:
                        result["fidelity"]["F2"]["failures"].append(f2_oe)
                        result["fidelity"]["F2"]["ok"] = False
                        return self._finish(result, ok=False)
        result["fidelity"]["F4"] = {
            "checked": len(self.f4),
            "failures": [x for x in self.f4 if not x["identical"]],
            "ok": all(x["identical"] for x in self.f4),
        }
        return self._finish(result, ok=result["fidelity"]["F4"]["ok"])

    def run_open_entry(
        self, base: engine.RunContext, points: Sequence[Mapping[str, Any]]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """The descriptive open_entry point (A2, README sections 3-4): every masked-legal
        alternative branched once (no recursion) to H5000 or death, a keep-v8 fork for F2
        unless the frame is a level-1 point (whose branches are then reused). Never touches
        the binding flags; returns ``(block, F2 failure or None)``."""
        spec = self.spec
        oe = spec["open_entry"]
        b = int(oe["frame"])
        record = base.points[b]
        snap = base.snapshots[b]
        d, window_end = spec["d"], int(spec["W"])
        stop_alt = self._stop_for_alternative(window_end)
        shared = [p for p in points if int(p["frame"]) == b]
        open_actions = {int(a) for a in oe["open_actions"]}
        final = int(record["final"])
        expected = legal_alternatives(record)
        block: Dict[str, Any] = {
            "class": oe["class"],
            "frame": b,
            "before_death": oe.get("before_death"),
            "shared_label": shared[0]["label"] if shared else None,
            "frozen": dict(oe),
            "decision": record,
            "keep": None,
            "branches": [],
            "alternatives_expected": len(expected),
            "complete": True,
        }
        self._check(f"open-entry@{b}")
        if not shared:
            keep_ctx = self._ctx(
                t_start=b - 1,
                stop_t=window_end,
                overrides={b: final},
                digest=True,
                cpu_cap=self.branch_cpu,
            )
            engine.fork(snap, b, keep_ctx)
            self.frames += len(keep_ctx.alive)
            mismatch = f2_mismatch(keep_ctx, base, b)
            block["keep"] = {"t_stop": keep_ctx.t_stop, "identical": mismatch is None}
            if mismatch is not None:
                return block, {"frame": b, "mismatch": mismatch, "open_entry": True}
        original = self.paths[()]
        for action in expected:
            cached = self.cache.get(((), b, action))
            if cached is not None:
                row = dict(cached)
                row["shared"] = True
            else:
                if self.episode_capped or time.process_time() - self.cpu0 > self.episode_cpu:
                    block["complete"] = False  # never sets the binding episode flag
                    break
                row, _ctx, _path = self._branch(
                    snap, b, {b: action}, original, d, window_end, stop_alt, prefix="OE"
                )
                row["shared"] = False
                row["q"] = float(record["q"][action])
            row["open"] = action in open_actions
            row["mode"] = an.speed_mode(action)
            row["other_mode"] = an.speed_mode(action) != an.speed_mode(final)
            block["branches"].append(row)
        return block, None

    def _finish(self, result: Dict[str, Any], ok: bool) -> Dict[str, Any]:
        result["fidelity"]["ok"] = bool(ok) and all(
            v.get("ok", False) for k, v in result["fidelity"].items() if k != "ok"
        )
        level1 = [b for p in result["points"] for b in p["branches"] if b["level"] == 1]
        recursion = [row for key, row in self.cache.items() if key[0]]
        oe_block = result.get("open_entry") or {}
        oe_rows = [b for b in oe_block.get("branches", []) if not b.get("shared")]
        result["recursion_errors"] = list(self.recursion_errors)
        result["flags"] = {
            "episode_cpu_capped": self.episode_capped,
            "cpu_capped_branches": sum(b["stop_reason"] == "cpu_cap" for b in level1),
            "recursion_cpu_capped_branches": sum(r["stop_reason"] == "cpu_cap" for r in recursion),
            "continuation_capped_branches": self.continuation_capped,
            "level1_branches": len(level1),
            "recursion_branches": len(recursion),
            "recursion_errors": len(self.recursion_errors),
            # README section 6 (A1): an incomplete episode makes the run INCOMPLETE.
            "incomplete": bool(self.episode_capped or self.recursion_errors),
            # A2 (descriptive scope): never part of "incomplete"; retry-eligible.
            "open_entry_branches": len(oe_block.get("branches", [])),
            "open_entry_cpu_capped_branches": sum(b["stop_reason"] == "cpu_cap" for b in oe_rows),
            "open_entry_incomplete": bool(oe_block)
            and oe_block.get("frame") is not None
            and not oe_block.get("complete", True),
            "open_entry_not_reproduced": oe_block.get("reproduced") is False,
        }
        result["timing"] = {
            "cpu_seconds": time.process_time() - self.cpu0,
            "wall_seconds": time.perf_counter() - self.wall0,
            "frames_simulated": int(self.frames),
            "feature_seconds": float(
                sum(p["decision"].get("features", {}).get("seconds", 0.0) for p in result["points"])
            ),
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }
        return result

    # -- fidelity -------------------------------------------------------------
    def check_f1(self, base: engine.RunContext) -> Dict[str, Any]:
        """The base replay reproduces the census trajectory, decisions and death exactly."""
        a = self.arrays
        t1 = base.t_stop
        problems: List[str] = []
        traj = base.trajectory()
        if not np.array_equal(traj["alive"], np.asarray(a["alive_post"][: t1 + 1], bool)):
            problems.append("alive trajectory")
        if not np.array_equal(traj["mass"], np.asarray(a["mass_post"][: t1 + 1], np.int64)):
            problems.append("mass trajectory")
        cf, cr = np.asarray(a["dec_frame"]), np.asarray(a["dec_reason"])
        keep = cf <= t1 + 1
        if base.decisions["frame"] != cf[keep].tolist():
            problems.append("decision frames")
        elif base.decisions["reason"] != cr[keep].tolist():
            problems.append("decision reasons")
        spec = self.spec
        out: Dict[str, Any] = {"t_stop": t1, "stop_reason": base.stop_reason}
        if self.fatal:
            mi = float(np.where(traj["alive"], traj["mass"], 0).sum()) / float(HORIZON)
            out.update(
                {
                    "death_t": base.death_t,
                    "cause": _cause_label(base.death_cause),
                    "mass_integral": mi,
                    "census_mass_integral": float(spec["original_mi"]),
                }
            )
            if base.death_t != int(spec["d"]):
                problems.append(f"death frame {base.death_t} != {spec['d']}")
            if out["cause"] != spec["cause"]:
                problems.append(f"cause {out['cause']} != {spec['cause']}")
            if abs(mi - float(spec["original_mi"])) > 1e-9:
                problems.append(f"mass integral {mi} != {spec['original_mi']}")
            census_mi = float(self.orig_ma.sum()) / float(HORIZON)
            if abs(census_mi - float(spec["original_mi"])) > 1e-9:
                problems.append("census trajectory and record disagree")
        else:
            expected = spec["episode_death_t"]
            if expected is not None and int(expected) <= t1:
                if base.death_t != int(expected):
                    problems.append("placebo episode death frame")
            elif base.stop_reason != "window":
                problems.append(f"placebo base stopped by {base.stop_reason}")
        out["problems"] = problems
        out["ok"] = not problems
        return out

    def check_f3(
        self,
        base: engine.RunContext,
        job: Optional[Tuple[int, int]],
        fork_ctx: Optional[engine.RunContext],
    ) -> Dict[str, Any]:
        """Replay the sampled alternative from frame 0; it must equal the fork bit for bit."""
        if job is None:
            return {"checked": 0, "ok": True, "note": "no alternative branch in this episode"}
        if fork_ctx is None:
            return {"checked": 0, "ok": False, "note": "the sampled fork was not run"}
        b, action = job
        self._check(f"f3-replay@{b}")
        ctx = self._ctx(t_start=0, stop_t=fork_ctx.t_stop, overrides={b: action}, digest=True)
        engine.replay(self.world, ctx)
        self.frames += len(ctx.alive)
        problems = []
        prefix = _span_mismatch(ctx, base, 0, b - 2) if b >= 2 else None
        if prefix is not None:
            problems.append(f"replay prefix vs base: {prefix}")
        span = _span_mismatch(fork_ctx, ctx, b - 1, fork_ctx.t_stop)
        if span is not None:
            problems.append(f"fork vs replay: {span}")
        if (ctx.t_stop, ctx.stop_reason, ctx.death_t, ctx.death_cause) != (
            fork_ctx.t_stop,
            fork_ctx.stop_reason,
            fork_ctx.death_t,
            fork_ctx.death_cause,
        ) and fork_ctx.stop_reason != "cpu_cap":
            problems.append("outcome")
        if fork_ctx.stop_reason != "cpu_cap" and ctx.final_state_digest != (
            fork_ctx.final_state_digest
        ):
            problems.append("final state digest")
        return {
            "checked": 1,
            "frame": b,
            "action": action,
            "t_stop": ctx.t_stop,
            "fork_stop_reason": fork_ctx.stop_reason,
            "problems": problems,
            "ok": not problems,
        }

    # -- recursion ------------------------------------------------------------
    def full_log(self, path: Path_) -> Tuple[np.ndarray, np.ndarray]:
        """The lineage's whole v8 decision series: the parents' decisions before this
        path's own fork frame, then its own."""
        if path.parent is None:
            return path.log_frames, path.log_reasons
        frames, reasons = self.full_log(path.parent)
        keep = frames < path.log_from
        return (
            np.concatenate([frames[keep], path.log_frames]),
            np.concatenate([reasons[keep], path.log_reasons]),
        )

    def recursion_anchor(self, path: Path_) -> Dict[str, Any]:
        """Where a re-dying path's own streak starts (README section 4).

        ``no_spacious`` is False when the fatal decision was not ``no_spacious`` (the
        recursion then stops for this scope); otherwise ``s``/``streak_length`` come from
        the full lineage log, so a streak that began before the last override is anchored
        at its true start.
        """
        frames, reasons = self.full_log(path)
        d2 = int(path.death_t)
        if not len(frames) or int(frames[-1]) != d2 + 1:
            raise engine.FidelityError("a path's decision log does not end at its death")
        if np.any(np.diff(frames) <= 0):
            raise engine.FidelityError("a path's joined decision log is not increasing")
        last = int(reasons[-1])
        out: Dict[str, Any] = {
            "death_reason": census.REASONS[last] if 0 <= last < len(census.REASONS) else last,
            "no_spacious": an.last_reason_is(reasons, NO_SPACIOUS),
        }
        if out["no_spacious"]:
            s, length, censored = an.streak_start_from_reasons(frames, reasons, NO_SPACIOUS)
            out.update({"s": s, "streak_length": length, "censored": censored})
        return out

    def recursive_oracle(
        self, scope: str, points: Sequence[Mapping[str, Any]], base: engine.RunContext
    ) -> Dict[str, Any]:
        """Greedy best-by-mass oracle in ``scope``: level 1 plus up to ``max_recursive``
        rescues of the selected path after it dies again (README section 4)."""
        original = self.paths[()]
        found = an.best_branch(points, scope)
        chain: List[Dict[str, Any]] = []
        steps: List[Dict[str, Any]] = []
        error: Optional[str] = None
        depths = range(1, 2 + self.max_recursive)

        def pack(path: Path_, stopped: str) -> Dict[str, Any]:
            by_depth = {
                str(k): (
                    max(0.0, float(chain[min(k, len(chain)) - 1]["mi"]) - original.mi)
                    if chain
                    else 0.0
                )
                for k in depths
            }
            return {
                "chain": chain,
                "steps": steps,
                "final_mi": path.mi,
                "gain": max(0.0, path.mi - original.mi),
                "gain_by_depth": by_depth,
                "stopped": stopped,
                "exact": path.exact,
                "error": error,
            }

        if found is None or float(found[1]["mi"]) <= original.mi:
            return pack(original, "no_gain")
        point, branch = found
        path = self.paths[((int(point["frame"]), int(branch["action"])),)]
        chain.append(
            {
                "level": 1,
                "frame": int(point["frame"]),
                "action": int(branch["action"]),
                "mi": path.mi,
                "death_t": path.death_t,
            }
        )
        stopped = "survived" if path.exact else "censored"
        for level in range(2, 2 + self.max_recursive):
            if path.death_t is None:
                stopped = "survived" if path.exact else "censored"
                break
            if not self._budget_left():
                stopped = "episode_cpu_cap"
                break
            try:
                nxt, step = self._recurse_once(path, scope, level, base)
            except PASSTHROUGH:
                raise
            except Exception as exc:  # a bug in one scope's recursion: flag, never crash
                error = f"{type(exc).__name__}: {exc}"
                self.recursion_errors.append({"scope": scope, "level": level, "error": error})
                self.log(
                    {"event": "recursion_error", "scope": scope, "level": level, "error": error}
                )
                stopped = "error"
                break
            steps.append(step)
            if nxt is None:
                stopped = str(step["stop"])
                break
            path, frame, action = nxt
            chain.append(
                {
                    "level": level,
                    "frame": frame,
                    "action": action,
                    "mi": path.mi,
                    "death_t": path.death_t,
                }
            )
        else:
            if path.death_t is not None:
                stopped = "max_recursion"
            else:
                stopped = "survived" if path.exact else "censored"
        return pack(path, stopped)

    def _recurse_once(
        self, path: Path_, scope: str, level: int, base: engine.RunContext
    ) -> Tuple[Optional[Tuple[Path_, int, int]], Dict[str, Any]]:
        d2 = int(path.death_t)
        anchor = self.recursion_anchor(path)
        step: Dict[str, Any] = {"level": int(level), "d": d2, **anchor, "stop": None}
        if not anchor["no_spacious"]:
            step["stop"] = "death_not_in_no_spacious"
            return None, step
        last = max(path.overrides)
        grid = an.branch_points(int(anchor["s"]), d2 + 1)
        all_points = [p for p in grid if int(p["frame"]) > last]
        points = [p for p in all_points if an.in_scope(p, scope)]
        step["points_in_scope"] = sum(an.in_scope(p, scope) for p in grid)
        step["points_after_last_override"] = len(points)
        if not points:
            step["stop"] = "no_points_after_last_override"
            return None, step
        rerun = self._rerun(path, all_points, base)
        window_end = min(d2 + an.REDEATH_WINDOW, HORIZON - 1)
        best: Optional[Tuple[Path_, int, int]] = None
        for point in points:
            b = int(point["frame"])
            self._check(f"recursion-L{level}@{b}")
            record = rerun.points.get(b)
            if record is None or b not in rerun.snapshots:
                raise engine.FidelityError(f"re-run has no decision/snapshot at {b}")
            for action in legal_alternatives(record):
                key = (path.key, b, action)
                if key not in self.cache:
                    if not self._budget_left():
                        continue
                    overrides = {**path.overrides, b: action}
                    row, _ctx, child = self._branch(
                        rerun.snapshots[b],
                        b,
                        overrides,
                        path,
                        d2,
                        window_end,
                        self._stop_for_alternative(window_end),
                        level=level,
                    )
                    self.cache[key] = row
                    self.paths[child.key] = child
                child = self.paths[tuple(sorted({**path.overrides, b: action}.items()))]
                if best is None or child.mi > best[0].mi:
                    best = (child, b, action)
        if best is None or best[0].mi <= path.mi:
            step["stop"] = "no_gain"
            return None, step
        return best, step

    def _rerun(
        self, path: Path_, points: Sequence[Mapping[str, Any]], base: engine.RunContext
    ) -> engine.RunContext:
        """Re-play ``path`` from its first override's snapshot, snapshotting the new points
        (F4: the re-run must reproduce the path's stored trajectory)."""
        cached = self._reruns.get(path.key)
        if cached is not None:
            return cached
        first = min(path.overrides)
        frames = [int(p["frame"]) for p in points]
        ctx = self._ctx(
            t_start=first - 1,
            stop_t=max(frames) - 1,
            overrides=path.overrides,
            snapshot_frames=frames,
            feature_frames=frames,
        )
        engine.fork(base.snapshots[first], first, ctx)
        self.frames += len(ctx.alive)
        traj = ctx.trajectory()
        stored = path.ma[first - 1 : first - 1 + len(traj["mass"])]
        identical = bool(np.array_equal(np.where(traj["alive"], traj["mass"], 0), stored))
        self.f4.append({"path": [list(x) for x in path.key], "identical": identical})
        if not identical:
            raise engine.FidelityError("F4: a re-run diverged from its stored path")
        self._reruns[path.key] = ctx
        return ctx


def _cause_label(code: Optional[int]) -> Optional[str]:
    if code is None:
        return None
    from src.simd_env.eval_engine import _DEATH_CAUSE_LABEL

    return _DEATH_CAUSE_LABEL.get(int(code))


# ---------------------------------------------------------------------------
# Run (one shard per CPU slot)
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="build plan.json from the census (read only)")
    plan.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    plan.add_argument("--census-root", type=Path, default=CENSUS_ROOT)
    plan.add_argument("--shards", type=int, default=SHARDS)
    plan.add_argument("--smoke", action="store_true")
    run = sub.add_parser("run", help="run one shard")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="after the shard finished: re-run its incomplete/capped episodes as new attempts "
        "(caps may only be raised)",
    )
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--only", default=None, help="smoke only: comma-separated episode keys")
    run.add_argument("--continuation-cap", type=int, default=None, help="smoke only")
    run.add_argument("--max-recursive", type=int, default=an.MAX_RECURSIVE_RESCUES)
    run.add_argument("--branch-cpu-seconds", type=float, default=BRANCH_CPU_SECONDS)
    run.add_argument("--episode-cpu-seconds", type=float, default=EPISODE_CPU_SECONDS)
    run.add_argument("--slot-timeout", type=float, default=600.0)
    run.add_argument("--max-pause-seconds", type=float, default=3600.0)
    run.add_argument("--thermal-backoff-seconds", type=float, default=60.0)
    run.add_argument("--thermal-max-backoffs", type=int, default=5)
    merge = sub.add_parser("merge", help="merge shard results into merged/")
    merge.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    merge.add_argument("--smoke", action="store_true")
    merge.add_argument(
        "--partial",
        action="store_true",
        help="merge an unfinished/incomplete run into merged-partial-<n>/ (never merged/)",
    )
    pool = sub.add_parser(
        "pool", help="stage 2: pool a stage-1 RERUN run and its rerun into merged-stage2/"
    )
    pool.add_argument("--root", type=Path, required=True, help="the rerun (stage-2) run root")
    pool.add_argument("--stage1-root", type=Path, default=DEFAULT_ROOT)
    pool.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        return plan_main(args)
    if args.command == "merge":
        return merge_main(args)
    if args.command == "pool":
        return pool_main(args)
    return run_main(args, argv)


def load_plan(root: Path) -> Dict[str, Any]:
    return json.loads((Path(root) / "plan.json").read_text())


def sentinel_path(root: Path) -> Path:
    return Path(root) / INVALID_SENTINEL


def write_sentinel(root: Path, info: Mapping[str, Any]) -> None:
    """Create-only ``<root>/INVALID.json``: every shard and every later run refuses."""
    try:
        write_once_json(sentinel_path(root), dict(info))
    except FileExistsError:
        pass


def failed_episodes(root: Path) -> List[str]:
    """Keys of written episode results (any attempt) whose fidelity failed."""
    out: List[str] = []
    for path in sorted(Path(root).glob("shard-*/episodes/*.json")):
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            out.append(f"{path.name} (unreadable)")
            continue
        if not result.get("fidelity", {}).get("ok", False):
            out.append(str(result.get("key", path.name)))
    return out


def run_refusal(args: argparse.Namespace, plan: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Pre-flight refusals (no side effects)."""
    if plan is None:
        return f"no plan.json under {args.root} (run `plan` first)"
    if bool(plan["smoke"]) != bool(args.smoke):
        return "smoke flag differs from the plan's"
    if not 1 <= int(args.shard) <= int(plan["shards"]):
        return f"--shard must be in 1..{plan['shards']}"
    if args.resume and args.retry_incomplete:
        return "--resume and --retry-incomplete are exclusive"
    if sentinel_path(args.root).exists():
        return f"the run is INVALID ({sentinel_path(args.root)} exists); nothing more to run"
    failed = failed_episodes(args.root)
    if failed:
        return f"the run is INVALID (fidelity failed in {failed}); nothing more to run"
    if not args.smoke:
        if (
            args.only is not None
            or args.continuation_cap is not None
            or args.max_recursive != an.MAX_RECURSIVE_RESCUES
        ):
            return "--only/--continuation-cap/--max-recursive overrides are smoke-only"
        caps = (float(args.branch_cpu_seconds), float(args.episode_cpu_seconds))
        if args.retry_incomplete:
            if caps[0] < BRANCH_CPU_SECONDS or caps[1] < EPISODE_CPU_SECONDS:
                return "--retry-incomplete may only raise the CPU caps"
        elif caps != (BRANCH_CPU_SECONDS, EPISODE_CPU_SECONDS):
            return "CPU-cap overrides need --retry-incomplete (or --smoke)"
        if _git()["dirty_paths"]:
            return "working tree is dirty (real shards run from a clean commit)"
        if plan["git"]["commit"] != _git()["commit"]:
            return "HEAD differs from the commit that wrote plan.json"
    if sha256_bytes(decision_rule_text().encode("utf-8")) != plan["decision_rule_sha256"]:
        return "the README decision rule changed after the plan was written"
    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        return f"environment must have {REQUIRED_ENV}, got {wrong}"
    if not census.on_ac_power():
        return "`pmset -g batt` does not show 'AC Power'"
    if not census.lid_open():
        return "lid is closed (or AppleClamshellState unreadable)"
    return None


def shard_specs(plan: Mapping[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    specs = [p for p in plan["population"] if plan["assignment"][p["key"]] == int(args.shard)]
    if args.only:
        wanted = [k for k in str(args.only).split(",") if k]
        by_key = {p["key"]: p for p in plan["population"]}
        missing = [k for k in wanted if k not in by_key]
        if missing:
            raise SystemExit(f"unknown episode keys {missing}")
        specs = [by_key[k] for k in wanted]
    # Cheapest first: the fidelity gate (F1-F3) is exercised within minutes of launch.
    return sorted(specs, key=lambda p: (cost_proxy(p), p["key"]))


def intent_fields(args: argparse.Namespace, plan: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "plan_sha256": sha256_file(Path(args.root) / "plan.json"),
        "git_commit": _git()["commit"],
        "shard": int(args.shard),
        "shards": int(plan["shards"]),
        "smoke": bool(args.smoke),
        "only": args.only,
        "continuation_cap": args.continuation_cap,
        "max_recursive": int(args.max_recursive),
        "branch_cpu_seconds": float(args.branch_cpu_seconds),
        "episode_cpu_seconds": float(args.episode_cpu_seconds),
    }


def lock_shard(root: Path, shard: int) -> Any:
    """Hold ``<root>/.shard-<k>.lock`` exclusively for this process (None when held)."""
    import fcntl

    handle = (Path(root) / f".shard-{int(shard)}.lock").open("a")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def unlock_shard(handle: Any) -> None:
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def run_main(args: argparse.Namespace, argv: Sequence[str] | None) -> int:
    root = Path(args.root).resolve()
    args.root = root
    plan = load_plan(root) if (root / "plan.json").is_file() else None
    refusal = run_refusal(args, plan)
    if refusal:
        print(f"refusing: {refusal}", file=sys.stderr)
        return 2
    assert plan is not None
    lock = lock_shard(root, int(args.shard))
    if lock is None:
        print(f"refusing: another process is running shard {args.shard}", file=sys.stderr)
        return 2
    try:
        out = root / f"shard-{int(args.shard)}"
        fields = intent_fields(args, plan)
        started = (out / "intent.json").is_file()
        if args.retry_incomplete:
            if not (out / "summary.json").is_file():
                print("refusing: --retry-incomplete needs a finished shard", file=sys.stderr)
                return 2
            first = json.loads((out / "intent.json").read_text())
            pinned = ("plan_sha256", "git_commit", "shard", "smoke", "only", "max_recursive")
            if {k: first[k] for k in pinned} != {k: fields[k] for k in pinned}:
                print("refusing: retry with a different plan/commit/parameters", file=sys.stderr)
                return 2
        elif started:
            if not args.resume:
                print(f"refusing: {out} exists (create-only; pass --resume)", file=sys.stderr)
                return 2
            first = json.loads((out / "intent.json").read_text())
            if {k: first[k] for k in fields} != fields:
                print("refusing: --resume with different plan/commit/parameters", file=sys.stderr)
                return 2
        elif args.resume:
            print(f"refusing: --resume but {out} was never started", file=sys.stderr)
            return 2
        from research.apex_safety_20260926 import dev_screen as ds

        try:
            slots = ds.acquire_cpu_slots(SLOT_ROOT, 1, float(args.slot_timeout), pool=SLOT_POOL)
        except (FileNotFoundError, TimeoutError) as exc:
            print(f"refusing: {exc}", file=sys.stderr)
            return 2
        try:
            return _run_shard(args, plan, out, fields, Path(slots[0].name).name, argv)
        finally:
            ds.release_cpu_slots(slots)
    finally:
        unlock_shard(lock)


# Factories (tests replace them; the real ones touch torch, pmset and ioreg).
def configure_torch() -> Dict[str, int]:
    import torch

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}


def make_monitor(args: argparse.Namespace, log: Any) -> "ProbeMonitor":
    return ProbeMonitor(max_pause=float(args.max_pause_seconds), log=log).start()


def make_guard() -> Any:
    from research.compute.thermal_guard import ThermalGuard

    return ThermalGuard(ac_reader=census.on_ac_power)


def load_episode_inputs(plan: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    root = Path(plan["census"]["root"])
    name = f"{spec['mix']}-{int(spec['world_seed'])}.npz"
    path = root / spec["census_shard"] / "trajectories" / name
    if sha256_file(path) != spec["census_npz_sha256"]:
        raise SystemExit(f"census trajectory of {spec['key']} changed")
    return census_arrays(root, spec["census_shard"], spec["mix"], int(spec["world_seed"]))


def make_runner(
    spec: Mapping[str, Any],
    runtime: Mapping[str, Any],
    arrays: Mapping[str, Any],
    args: argparse.Namespace,
    monitor: Any,
    log: Any,
    checkpoint: Callable[[str], None],
) -> EpisodeRunner:
    from research.oracle_rescue_20261004 import features

    return EpisodeRunner(
        spec,
        world_for(spec, runtime),
        arrays,
        monitor=monitor,
        log=log,
        branch_cpu=float(args.branch_cpu_seconds),
        episode_cpu=float(args.episode_cpu_seconds),
        continuation_cap=args.continuation_cap,
        max_recursive=int(args.max_recursive),
        feature_fn=features.decision_features,
        checkpoint=checkpoint,
    )


def parse_result_name(path: Path) -> Tuple[str, int]:
    """``<key>.json`` is attempt 1; ``<key>.attempt-<n>.json`` is attempt ``n``."""
    stem = path.name[: -len(".json")]
    if ".attempt-" in stem:
        key, n = stem.split(".attempt-", 1)
        return key, int(n)
    return stem, 1


def latest_attempt(episodes: Path, key: str) -> Tuple[int, Optional[Dict[str, Any]]]:
    best_n, best = 0, None
    for path in list(episodes.glob(f"{key}.json")) + list(episodes.glob(f"{key}.attempt-*.json")):
        found, n = parse_result_name(path)
        if found == key and n > best_n:
            best_n, best = n, json.loads(path.read_text())
    return best_n, best


RETRY_FLAGS = (
    "episode_cpu_capped",
    "cpu_capped_branches",
    "recursion_cpu_capped_branches",
    "open_entry_cpu_capped_branches",
    "open_entry_incomplete",
)


def needs_retry(result: Mapping[str, Any]) -> bool:
    """A higher-cap retry would complete this attempt (README section 4).

    CPU caps only: a recursion error is deterministic, so a retry would reproduce it (it
    needs a code fix and a new plan, A2), and a failed fidelity check makes the run INVALID.
    """
    flags = result.get("flags", {})
    return bool(result.get("fidelity", {}).get("ok")) and any(
        bool(flags.get(name)) for name in RETRY_FLAGS
    )


def capped_counts(result: Mapping[str, Any]) -> Dict[str, Any]:
    flags = result.get("flags", {})
    return {name: flags.get(name) for name in RETRY_FLAGS + ("recursion_errors",)}


def level1_capped_share(results: Sequence[Mapping[str, Any]]) -> float:
    """CPU-capped share of the level-1 alternatives (both populations; section 6)."""
    level1 = [
        b
        for r in results
        for p in r.get("points", [])
        for b in p.get("branches", [])
        if not b.get("keep")
    ]
    capped = sum(1 for b in level1 if b.get("stop_reason") == "cpu_cap")
    return capped / len(level1) if level1 else 0.0


def _run_shard(
    args: argparse.Namespace,
    plan: Mapping[str, Any],
    out: Path,
    fields: Mapping[str, Any],
    slot: str,
    argv: Sequence[str] | None,
) -> int:
    from research.compute.thermal_guard import admit_next_episode

    threads = configure_torch()
    resumed = (out / "intent.json").is_file()
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    log = EventLog(out / "events.jsonl")
    monitor = make_monitor(args, log)
    guard = make_guard()
    intent = {
        **fields,
        "schema_version": SCHEMA,
        "authority": AUTHORITY,
        "retry_incomplete": bool(args.retry_incomplete),
        "argv": list(sys.argv if argv is None else argv),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git(),
        "compute": {
            "slot": slot,
            "slot_pool": SLOT_POOL,
            "env": {k: os.environ.get(k) for k in REQUIRED_ENV},
            "torch_intraop": threads["intraop"],
            "torch_interop": threads["interop"],
            "thermal_guard": guard.config(),
            "monitor_poll_seconds": census.MONITOR_POLL_SECONDS,
            "max_pause_seconds": float(args.max_pause_seconds),
        },
    }
    retry_n = 0
    if args.retry_incomplete:
        retry_n = len(list(out.glob("intent-retry-*.json"))) + 1
        write_once_json(out / f"intent-retry-{retry_n}.json", intent)
    elif resumed:
        n = len(list(out.glob("intent-resume-*.json"))) + 1
        write_once_json(out / f"intent-resume-{n}.json", intent)
    else:
        write_once_json(out / "intent.json", intent)
    log({"event": "start", "slot": slot, "resumed": resumed, "retry": retry_n, **monitor.state})
    sentinel = sentinel_path(args.root)

    def gate(stage: str, episode: bool) -> None:
        """INVALID sentinel, AC/lid pause, then pmset thermal (+ slowdown) admission."""
        if sentinel.exists():
            raise RunInvalidated(f"{stage}: {sentinel} exists")
        monitor.wait_if_unsafe()
        if not episode and guard.check()["ok"]:
            return  # quiet per-point check; a not-ok reading goes through the logged path
        ok, reason, _counts = admit_next_episode(
            guard,
            backoff_seconds=float(args.thermal_backoff_seconds),
            max_backoffs=int(args.thermal_max_backoffs),
            seconds_left=lambda: math.inf,
            budget_seconds=0.0,
            log=log,
            sleep=time.sleep,
        )
        if not ok:
            log({"event": "stop", "stage": stage, "reason": reason})
            raise SafetyStop(f"{stage}: {reason}")

    runtime = load_runtime(plan)
    specs = shard_specs(plan, args)
    code = 0
    retried: List[str] = []
    try:
        with engine.hooks_installed():
            for spec in specs:
                key = spec["key"]
                attempt = 1
                if args.retry_incomplete:
                    latest_n, latest = latest_attempt(out / "episodes", key)
                    if latest is None or not needs_retry(latest):
                        continue
                    attempt = latest_n + 1
                    stem = f"{key}.attempt-{attempt}"
                else:
                    stem = key
                    if (out / "episodes" / f"{stem}.json").exists():
                        log({"event": "skip_done", "key": key})
                        continue
                target = out / "episodes" / f"{stem}.json"
                orphan = out / "episodes" / f"{stem}.npz"
                if orphan.exists():  # killed between the two writes: keep it, never overwrite
                    (out / "orphans").mkdir(exist_ok=True)
                    moved = out / "orphans" / f"{stem}.{time.time_ns()}.{os.getpid()}.npz"
                    os.rename(orphan, moved)
                    log({"event": "orphan_moved", "key": key, "to": moved.name})
                gate(key, episode=True)
                arrays = load_episode_inputs(plan, spec)

                def checkpoint(stage: str, key: str = key) -> None:
                    gate(f"{key}:{stage}", episode=False)

                runner = make_runner(spec, runtime, arrays, args, monitor, log, checkpoint)
                try:
                    result = runner.run()
                except engine.FidelityError as exc:
                    result = runner._finish(
                        {
                            "schema_version": SCHEMA,
                            "key": key,
                            "population": spec["population"],
                            "mix": spec["mix"],
                            "world_seed": int(spec["world_seed"]),
                            "points": [],
                            "fidelity": {"engine_error": {"ok": False, "error": str(exc)}},
                        },
                        ok=False,
                    )
                result["attempt"] = attempt
                result["caps"] = {
                    "branch_cpu_seconds": float(args.branch_cpu_seconds),
                    "episode_cpu_seconds": float(args.episode_cpu_seconds),
                }
                frames_k = max(1.0, result["timing"]["frames_simulated"] / 1000.0)
                guard.record_episode(
                    spec["population"], result["timing"]["wall_seconds"] / frames_k
                )
                write_once_npz(out / "episodes" / f"{stem}.npz", runner.branch_arrays)
                write_once_json(target, result)
                retried.append(stem)
                summary_line = {
                    "key": key,
                    "attempt": attempt,
                    "fidelity_ok": result["fidelity"]["ok"],
                    "incomplete": result["flags"]["incomplete"],
                    "branches": result["flags"]["level1_branches"],
                    "frames": result["timing"]["frames_simulated"],
                    "wall": round(result["timing"]["wall_seconds"], 1),
                }
                log({"event": "episode_done", **summary_line})
                print(json.dumps(summary_line), flush=True)
                if not result["fidelity"]["ok"]:
                    write_sentinel(
                        args.root,
                        {
                            "schema_version": SCHEMA,
                            "utc": datetime.now(timezone.utc).isoformat(),
                            "shard": int(args.shard),
                            "key": key,
                            "attempt": attempt,
                            "fidelity": result["fidelity"],
                        },
                    )
                    log({"event": "fidelity_failure", "key": key})
                    print(f"FIDELITY FAILURE in {key}: run is INVALID", file=sys.stderr)
                    code = 3
                    break
    except RunInvalidated as exc:
        log({"event": "stop_invalid", "reason": str(exc)})
        print(f"stopping: the run is INVALID ({exc})", file=sys.stderr)
        code = 3
    except SafetyStop as exc:
        log({"event": "stop_safety", "reason": str(exc)})
        print(f"stopped for safety ({exc}); resume later", file=sys.stderr)
        code = 4
    finally:
        monitor.stop()
    if code == 0:
        if args.retry_incomplete:
            write_once_json(
                out / f"retry-{retry_n}-summary.json",
                {
                    "schema_version": SCHEMA,
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "attempts_written": retried,
                },
            )
        else:
            done = sorted(
                parse_result_name(p)[0]
                for p in (out / "episodes").glob("*.json")
                if parse_result_name(p)[1] == 1
            )
            summary_path = out / "summary.json"
            if not summary_path.exists():
                write_once_json(
                    summary_path,
                    {
                        "schema_version": SCHEMA,
                        "finished_utc": datetime.now(timezone.utc).isoformat(),
                        "episodes_done": done,
                        "expected": sorted(s["key"] for s in specs),
                        "safety_pauses": monitor.pauses,
                        "safety_paused_seconds": monitor.paused_seconds,
                    },
                )
        log({"event": "done"})
    return code


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------
def collect_results(root: Path) -> Dict[str, Any]:
    """Every shard's results: the latest attempt per key, plus every attempt's fidelity."""
    per_key: Dict[str, Dict[int, Tuple[str, Dict[str, Any]]]] = {}
    problems: List[str] = []
    for shard in sorted(Path(root).glob("shard-*")):
        for path in sorted((shard / "episodes").glob("*.json")):
            key, attempt = parse_result_name(path)
            result = json.loads(path.read_text())
            if result.get("key") != key:
                problems.append(f"{shard.name}/{path.name}: key {result.get('key')} != {key}")
            per_key.setdefault(key, {})[attempt] = (shard.name, result)
    results: Dict[str, Dict[str, Any]] = {}
    used: Dict[str, int] = {}
    failed_attempts: List[str] = []
    for key, attempts in sorted(per_key.items()):
        shards = {name for name, _ in attempts.values()}
        if len(shards) > 1:
            problems.append(f"duplicate result {key} in {sorted(shards)}")
        n = max(attempts)
        results[key] = attempts[n][1]
        used[key] = n
        failed_attempts += [
            f"{key}#{k}" for k, (_, r) in sorted(attempts.items()) if not r["fidelity"]["ok"]
        ]
    return {
        "results": results,
        "attempts_used": used,
        "failed_attempts": failed_attempts,
        "problems": problems,
    }


def merge_main(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if not (root / "plan.json").is_file():
        print(f"refusing: no plan.json under {root}", file=sys.stderr)
        return 2
    plan = load_plan(root)
    if bool(plan["smoke"]) != bool(args.smoke):
        print("refusing: smoke flag differs from the plan's", file=sys.stderr)
        return 2
    plan_sha = sha256_file(root / "plan.json")
    intents: List[Dict[str, Any]] = []
    problems: List[str] = []
    for shard in sorted(root.glob("shard-*")):
        names = ["intent.json"] + sorted(
            p.name for p in shard.glob("intent-*.json") if p.name != "intent.json"
        )
        for name in names:
            if not (shard / name).is_file():
                problems.append(f"{shard.name}: {name} missing")
                continue
            intent = json.loads((shard / name).read_text())
            intents.append(intent)
            if intent["plan_sha256"] != plan_sha:
                problems.append(f"{shard.name}/{name}: plan sha differs")
    collected = collect_results(root)
    results = collected["results"]
    problems += collected["problems"]
    commits = {i["git_commit"] for i in intents}
    if len(commits) > 1:
        problems.append(f"shards ran from different commits {sorted(commits)}")
    if not args.smoke and any(i["git"]["dirty_paths"] for i in intents):
        problems.append("a shard ran from a dirty tree")
    if any(bool(i["smoke"]) != bool(args.smoke) for i in intents):
        problems.append("smoke flag mismatch in a shard intent")
    if problems and not args.smoke:
        print(f"refusing: {problems}", file=sys.stderr)
        return 2
    sentinel = sentinel_path(root).exists()
    invalid = sentinel or bool(collected["failed_attempts"])
    expected = [p["key"] for p in plan["population"]]
    missing = [k for k in expected if k not in results]
    unfinished = [
        k
        for k in range(1, int(plan["shards"]) + 1)
        if not (root / f"shard-{k}" / "summary.json").is_file()
    ]
    incomplete = sorted(k for k, r in results.items() if r.get("flags", {}).get("incomplete"))
    retry = sorted(k for k, r in results.items() if needs_retry(r))
    recursion_errors = sorted(
        k for k, r in results.items() if r.get("flags", {}).get("recursion_errors")
    )
    capped_share = level1_capped_share(list(results.values()))
    if (
        not args.smoke
        and not args.partial
        and not invalid
        and (unfinished or missing or incomplete or retry or capped_share > an.MAX_CAPPED_SHARE)
    ):
        print(
            "refusing: the run is not finished "
            f"(shards without summary.json {unfinished}, {len(missing)} missing episodes, "
            f"incomplete episodes {incomplete}, episodes needing a retry {retry}, level-1 "
            f"CPU-capped share {capped_share:.4f}). Resume/retry first, or pass --partial "
            "to write merged-partial-<n>/ (never merged/).",
            file=sys.stderr,
        )
        for key in sorted(set(retry) | set(incomplete)):
            print(f"  {key}: {json.dumps(capped_counts(results[key]))}", file=sys.stderr)
        if recursion_errors:
            print(
                f"  recursion errors in {recursion_errors}: a retry reproduces them "
                "(deterministic); fix the code, commit, and write a new plan under a new "
                "root (README section 4)",
                file=sys.stderr,
            )
        return 2
    if args.partial:
        n = 1
        while (root / f"merged-partial-{n}").exists():
            n += 1
        out = root / f"merged-partial-{n}"
    else:
        out = root / "merged"
        if out.exists():
            print(f"refusing: {out} exists (create-only)", file=sys.stderr)
            return 2
    fatal = [results[k] for k in expected if k in results and k.startswith("fatal-")]
    placebo = [results[k] for k in expected if k in results and k.startswith("placebo-")]
    usable_fatal = [r for r in fatal if r["fidelity"]["ok"]]
    usable_placebo = [r for r in placebo if r["fidelity"]["ok"]]
    keys = [(m, int(s)) for m, s in plan["census_keys"]]
    summary = an.summarize(
        usable_fatal,
        usable_placebo,
        keys,
        fidelity_ok=not invalid,
        provenance_ok=not plan["census"]["problems"] and not problems,
        missing_episodes=len(missing),
    )
    fidelity = {
        name: {
            "episodes": sum(name in r["fidelity"] for r in results.values()),
            "failed": sorted(
                r["key"]
                for r in results.values()
                if name in r["fidelity"] and not r["fidelity"][name]["ok"]
            ),
        }
        for name in ("F1", "F2", "F3", "F4", "engine_error")
    }
    fidelity["F2"]["open_entry_keep_forks_checked"] = sum(
        int(r["fidelity"].get("F2", {}).get("open_entry_checked", 0)) for r in results.values()
    )
    fidelity["failed_attempts"] = collected["failed_attempts"]
    fidelity["invalid_sentinel"] = sentinel
    open_entry_not_reproduced = sorted(
        k for k, r in results.items() if r.get("flags", {}).get("open_entry_not_reproduced")
    )
    timing = {
        "cpu_seconds": sum(r["timing"]["cpu_seconds"] for r in results.values()),
        "wall_seconds": sum(r["timing"]["wall_seconds"] for r in results.values()),
        "frames_simulated": sum(r["timing"]["frames_simulated"] for r in results.values()),
    }
    summary.update(
        {
            "schema_version": SCHEMA,
            "authority": AUTHORITY,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "partial": bool(args.partial),
            "plan_sha256": plan_sha,
            "git_commits": sorted(commits),
            "missing": missing,
            "unfinished_shards": unfinished,
            "incomplete_episodes": incomplete,
            "episodes_needing_retry": {k: capped_counts(results[k]) for k in retry},
            "open_entry_file_sha256": (plan.get("open_entry") or {}).get("sha256"),
            "open_entry_not_reproduced": open_entry_not_reproduced,
            "attempts_used": {k: n for k, n in collected["attempts_used"].items() if n > 1},
            "merge_problems": problems,
            "fidelity": fidelity,
            "timing": timing,
        }
    )
    if int(plan.get("stage", 1)) == 2:
        # The rerun namespace alone: its stage-1-style outcome is not binding; `pool` decides.
        summary["decision"]["binding"] = False
        summary["decision"][
            "note"
        ] = "stage-2 namespace alone; the binding decision is `pool`'s merged-stage2/"
    out.mkdir()
    write_once_json(out / "summary.json", summary)
    write_once_json(out / "decision.json", summary["decision"])
    print(json.dumps({"merged": str(out), **summary["decision"]}, indent=1, default=_json_default))
    return 0


# ---------------------------------------------------------------------------
# Pool (stage 2 of the decision rule; README section 6)
# ---------------------------------------------------------------------------
def pool_refusal(
    stage1: Path, stage2: Path, plans: Sequence[Mapping[str, Any]], smoke: bool
) -> Optional[str]:
    """Pre-flight refusals of ``pool`` (no side effects)."""
    if stage1 == stage2:
        return "--root and --stage1-root are the same run"
    if any(bool(plan["smoke"]) != bool(smoke) for plan in plans):
        return "smoke flag differs from a plan's"
    first = json.loads((stage1 / "merged" / "decision.json").read_text())
    if first.get("outcome") != "RERUN" or int(first.get("stage", 1)) != 1:
        return (
            f"stage 2 exists only after a stage-1 RERUN; {stage1}/merged says "
            f"{first.get('outcome')} (stage {first.get('stage', 1)})"
        )
    rule_sha = sha256_bytes(decision_rule_text().encode("utf-8"))
    if {plan["decision_rule_sha256"] for plan in plans} != {rule_sha}:
        return "the decision rule differs between the stages or from the README"
    census_roots = {str(plan["census"]["root"]) for plan in plans}
    seeds = [sorted(int(x) for x in plan["census"]["seeds"]) for plan in plans]
    if len(census_roots) != 2 or seeds[0] == seeds[1]:
        return "stage 2 needs the rerun on a fresh census namespace (other root and seeds)"
    return None


def pool_main(args: argparse.Namespace) -> int:
    stage1, stage2 = Path(args.stage1_root).resolve(), Path(args.root).resolve()
    for root in (stage1, stage2):
        if not (root / "plan.json").is_file():
            print(f"refusing: no plan.json under {root}", file=sys.stderr)
            return 2
        if not (root / "merged" / "decision.json").is_file():
            print(f"refusing: {root} has no merged/ (run `merge` there first)", file=sys.stderr)
            return 2
    plans = [load_plan(stage1), load_plan(stage2)]
    refusal = pool_refusal(stage1, stage2, plans, bool(args.smoke))
    if refusal:
        print(f"refusing: {refusal}", file=sys.stderr)
        return 2
    out = stage2 / "merged-stage2"
    if out.exists():
        print(f"refusing: {out} exists (create-only)", file=sys.stderr)
        return 2
    namespaces = []
    invalid, missing, problems = False, 0, []
    per_namespace: List[Dict[str, Any]] = []
    for root, plan in ((stage1, plans[0]), (stage2, plans[1])):
        collected = collect_results(root)
        results = collected["results"]
        bad = sentinel_path(root).exists() or bool(collected["failed_attempts"])
        invalid = invalid or bad
        problems += collected["problems"] + list(plan["census"]["problems"])
        expected = [spec["key"] for spec in plan["population"]]
        lost = [k for k in expected if k not in results]
        missing += len(lost)
        usable = [results[k] for k in expected if k in results and results[k]["fidelity"]["ok"]]
        namespaces.append(
            (
                [r for r in usable if r["key"].startswith("fatal-")],
                [r for r in usable if r["key"].startswith("placebo-")],
                [(m, int(seed)) for m, seed in plan["census_keys"]],
            )
        )
        per_namespace.append(
            {
                "root": str(root),
                "plan_sha256": sha256_file(root / "plan.json"),
                "census_root": plan["census"]["root"],
                "census_episodes": len(plan["census_keys"]),
                "invalid": bad,
                "missing": lost,
                "merged_decision": json.loads((root / "merged" / "decision.json").read_text())[
                    "outcome"
                ],
            }
        )
    fatal, placebo, keys = an.pool_namespaces(namespaces)
    summary = an.summarize(
        fatal,
        placebo,
        keys,
        fidelity_ok=not invalid,
        provenance_ok=not problems,
        missing_episodes=missing,
        stage=2,
    )
    summary["decision"]["binding"] = True
    summary.update(
        {
            "schema_version": SCHEMA,
            "authority": AUTHORITY,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": bool(args.smoke),
            "stage": 2,
            "namespaces": per_namespace,
            "merge_problems": problems,
        }
    )
    out.mkdir()
    write_once_json(out / "summary.json", summary)
    write_once_json(out / "decision.json", summary["decision"])
    print(json.dumps({"merged": str(out), **summary["decision"]}, indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
