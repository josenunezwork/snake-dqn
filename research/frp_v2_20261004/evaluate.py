#!/usr/bin/env python3
"""FRP-v2 Phase 1 (selection) and Phase 2 (decision) SIMD screens, v8(8) on both arms.

Tier-1, non-authoritative, Mac only. Engine: ``run_simd_eval(vector61=True,
hero_safety_veto="v8", hero_safety_veto_lambda=8.0, vector61_forward="rowwise")`` on the
promotion-v2-watch-rect deployment world (the LH-1-style SIMD evaluation; SIMD v7/v8 H5000
parity was 24/24 against live). Opponents are the strict balanced rosters
(``dev_screen._design_rows``: frozen / scripted / mixed; checkpoint opponents unvetoed).
The incumbent is champion_a5 + v8(8); a candidate is a seed's checkpoint + v8(8).

* **Phase 1** (H5000; 1,680 episodes): each training seed ``k`` gets its own 16 fresh worlds
  per mix (``apex-frp-v2-phase1-v1/seed<k>``); the incumbent plays all 240 worlds, each of
  the 6 cells (arms C, M x marks 15k / 30k / 60k) plays seed ``k``'s checkpoint on seed
  ``k``'s worlds. Best cell by pooled delta; < +5 -> KILL_FUTILITY; "destructive" label if
  C@60k's one-sided 90% upper bound < 0.
* **Phase 2** (nested H10000 with the H5000 metrics read from the exact prefix; 960
  episodes + 6 prefix-identity controls): the selected cell only, on fresh worlds (32 per
  mix per seed, ``apex-frp-v2-phase2-v1/seed<k>``). GO-H5000: pooled delta >= +15, one-sided
  90% HK lower bound > 0, every mix's survival delta >= -0.02. GO-L: H10000 delta >= +30
  with lower bound > 0 and the H5000 prefix lower bound > -15. EXTEND_ONCE: delta in
  [+10, +15) and the Phase 1 learning-curve slope lower bound > 0. Otherwise KILL.
* **ext**: the one extension re-test (cell ``<arm>@120000``, fresh
  ``apex-frp-v2-extension-v1`` worlds, Phase 2 rules without a further extension). The
  label is kept for the plan's continuity; the cell is a ``spec.EXTENSION_SEMANTICS`` and
  every ext intent and summary says so (``cell_semantics``).

The H5000 prefix of an H10000 episode is computed by a ``frame_observer`` that feeds an
``EvaluationMetricsAccumulator(5000)`` exactly as ``run_simd_eval`` feeds its own; the
controls replay the first world of each mix of seed 0 directly at H5000 for both heroes
and every metric must be identical (else INVALID_PREFIX).

Each shard holds one shared CPU slot (pool 3) at 2 threads; AC power, lid and pmset thermal
state gate every unit (bounded backoff, then stop). Outputs are create-only. A real shard
needs the loop owner's ratification for this clean checkout (``ratify.py``); its deadline is
capped at the Stage 0 time box, and a deadline that leaves less than one unit's budget is
refused before anything is written.

Usage (3 shards, then merge)::

    ./venv/bin/python -m research.frp_v2_20261004.evaluate run --phase 1 --shard K \\
        --out <root>/phase1/run-v1/shard-K --deadline-utc <ISO, +4 h>       # K = 0, 1, 2
    ./venv/bin/python -m research.frp_v2_20261004.evaluate merge --phase 1 \\
        --shard-dirs <root>/phase1/run-v1/shard-{0,1,2} --out <root>/phase1/run-v1/merged
    ./venv/bin/python -m research.frp_v2_20261004.evaluate run --phase 2 --cell <best> \\
        --phase1-summary <root>/phase1/run-v1/merged/summary.json --shard K ...
"""

from __future__ import annotations

import os

THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
}
os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
if __name__ == "__main__":  # a shard: cap BLAS/OpenMP threads before numpy/torch load
    os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import analysis, common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/screen/v1"
RECORD_SCHEMA = f"{spec.SCHEMA_PREFIX}/screen-record/v1"
BATCH_WORLDS = 8
SMOKE_SEEDS = (0, 1)
SMOKE_WORLDS_PER_MIX = 2
SMOKE_MAX_FRAMES = 500
GUARD_BACKOFF_SECONDS = 60.0
GUARD_MAX_BACKOFFS = 5
SLOT_TIMEOUT_SECONDS = 600.0
MIN_UNIT_BUDGET_SECONDS = {spec.H5000: 240.0, spec.H10000: 480.0}
PREFIX_KEYS = (
    "mass_integral",
    "max_mass",
    "mean_mass_alive",
    "survival_fraction",
    "kills",
    "deaths",
    "probes",
    "probe_unavailable_reasons",
    "denominators",
)


# ----------------------------------------------------------------- plan
@dataclass(frozen=True)
class Unit:
    """One ``run_simd_eval`` batch: one hero, one seed, one mix, <= 8 worlds."""

    unit_id: str
    hero: str
    seed: int
    mix: str
    worlds: Tuple[int, ...]
    horizon: int
    prefix: Optional[int] = None
    control: bool = False

    def cost(self) -> int:
        return int(self.horizon) * len(self.worlds)


def phase_settings(phase: str, smoke_frames: Optional[int] = None) -> Dict[str, Any]:
    """Horizon, prefix and world counts of a phase (``smoke_frames`` = plumbing smoke)."""
    if phase not in ("1", "2", "ext"):
        raise ValueError(f"unknown phase {phase!r}")
    if smoke_frames is not None:
        if not 0 < int(smoke_frames) <= SMOKE_MAX_FRAMES:
            raise ValueError(f"smoke frames must be in 1..{SMOKE_MAX_FRAMES}")
        nested = phase != "1"
        return {
            "horizon": int(smoke_frames) * (2 if nested else 1),
            "prefix": int(smoke_frames) if nested else None,
            "control_horizon": int(smoke_frames) if nested else None,
            "seeds": SMOKE_SEEDS,
            "worlds_per_mix": SMOKE_WORLDS_PER_MIX,
        }
    if phase == "1":
        return {
            "horizon": spec.H5000,
            "prefix": None,
            "control_horizon": None,
            "seeds": spec.SEEDS,
            "worlds_per_mix": spec.PHASE1_WORLDS_PER_MIX,
        }
    return {
        "horizon": spec.H10000,
        "prefix": spec.H5000,
        "control_horizon": spec.H5000,
        "seeds": spec.SEEDS,
        "worlds_per_mix": (
            spec.PHASE2_WORLDS_PER_MIX if phase == "2" else spec.EXTENSION_WORLDS_PER_MIX
        ),
    }


def seed_bank(phase: str, seed: int, smoke: bool) -> List[int]:
    from research.frp_v2_20261004.namespaces import bank, phase_bank

    if smoke:
        return bank(spec.SMOKE_DOMAIN, f"phase{phase}/seed{int(seed)}", SMOKE_WORLDS_PER_MIX)
    return phase_bank({"1": 1, "2": 2, "ext": 3}[phase], seed)


def phase_cells(phase: str, cell: Optional[str]) -> List[str]:
    """Candidate hero labels: Phase 1 all six cells; Phase 2 / ext the given cell."""
    if phase == "1":
        if cell is not None:
            raise ValueError("Phase 1 screens all six cells (no --cell)")
        return [spec.cell_label(a, m) for a, m in spec.CELL_ORDER]
    if cell is None:
        raise ValueError(f"phase {phase} needs --cell")
    arm, _, mark = cell.partition("@")
    if phase == "2":
        spec.parse_cell(cell)
    elif arm not in spec.ARMS or int(mark) != spec.EXTENSION_UPDATES:
        raise ValueError(f"the extension cell must be <arm>@{spec.EXTENSION_UPDATES}")
    return [cell]


def build_units(
    phase: str, cell: Optional[str] = None, smoke_frames: Optional[int] = None
) -> List[Unit]:
    """The phase's full, deterministic unit list (every shard recomputes the same plan)."""
    settings = phase_settings(phase, smoke_frames)
    heroes = [analysis.INCUMBENT, *phase_cells(phase, cell)]
    units: List[Unit] = []
    for seed in settings["seeds"]:
        worlds = seed_bank(phase, seed, smoke_frames is not None)
        for hero in heroes:
            for mix in spec.MIXES:
                for start in range(0, len(worlds), BATCH_WORLDS):
                    batch = tuple(int(w) for w in worlds[start : start + BATCH_WORLDS])
                    units.append(
                        Unit(
                            unit_id=f"{hero}|s{seed}|{mix}|{start}",
                            hero=hero,
                            seed=int(seed),
                            mix=mix,
                            worlds=batch,
                            horizon=settings["horizon"],
                            prefix=settings["prefix"],
                        )
                    )
    if settings["control_horizon"] is not None:
        seed = settings["seeds"][0]
        first = seed_bank(phase, seed, smoke_frames is not None)[0]
        for hero in heroes:
            for mix in spec.MIXES:
                units.append(
                    Unit(
                        unit_id=f"control|{hero}|s{seed}|{mix}",
                        hero=hero,
                        seed=int(seed),
                        mix=mix,
                        worlds=(int(first),),
                        horizon=settings["control_horizon"],
                        control=True,
                    )
                )
    return units


def shard_units(units: Sequence[Unit], shards: int) -> List[List[Unit]]:
    """Deterministic greedy balance by cost (largest first, then unit id)."""
    loads = [0] * int(shards)
    out: List[List[Unit]] = [[] for _ in range(int(shards))]
    for unit in sorted(units, key=lambda u: (-u.cost(), u.unit_id)):
        k = loads.index(min(loads))
        out[k].append(unit)
        loads[k] += unit.cost()
    for rows in out:
        rows.sort(key=lambda u: u.unit_id)
    return out


def plan_digest(units: Sequence[Unit]) -> str:
    import hashlib

    payload = json.dumps([dataclasses.asdict(u) for u in units], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- heroes
def resolve_heroes(
    phase: str,
    cells: Sequence[str],
    seeds: Sequence[int],
    smoke_candidate: Optional[Path] = None,
    train_root: Optional[Path] = None,
) -> Dict[Tuple[str, int], Tuple[str, str]]:
    """``(hero label, seed) -> (checkpoint path, sha256)``, verified (fail closed)."""
    from research.frp_v2_20261004.train_driver import (
        completed_attempt_dir,
        completed_run_dir,
        extension_dir,
    )

    out: Dict[Tuple[str, int], Tuple[str, str]] = {}
    champion = spec.CHECKPOINT_DIR / spec.PARENT[0]
    for seed in seeds:
        out[(analysis.INCUMBENT, int(seed))] = (str(champion), spec.PARENT[1])
        for label in cells:
            if smoke_candidate is not None:
                out[(label, int(seed))] = (
                    str(smoke_candidate),
                    common.sha256_file(smoke_candidate),
                )
                continue
            arm, mark = label.split("@")
            if phase == "ext":
                run = completed_attempt_dir(extension_dir(arm, seed, train_root))
                key = str(spec.EXTENSION_UPDATES - spec.MAX_UPDATES)
            else:
                run = completed_run_dir(arm, seed, train_root)
                key = str(int(mark))
            result = common.read_json(run / "result.json")
            if result.get("status") != "ok":
                raise ValueError(f"{run} is not a completed run")
            row = result["marks"][key]
            out[(label, int(seed))] = (row["path"], row["sha256"])
    for (label, seed), (path, sha) in out.items():
        if common.sha256_file(path) != sha:
            raise ValueError(f"{label}/seed{seed} checkpoint {path} does not hash to {sha}")
    return out


def snapshot(paths: Mapping[str, str], out: Path) -> Dict[str, str]:
    """Copy each ``sha -> path`` checkpoint to ``out/checkpoints/<sha>.pth`` and re-verify."""
    target = out / "checkpoints"
    target.mkdir(exist_ok=True)
    result: Dict[str, str] = {}
    for sha, path in sorted(paths.items()):
        copy = target / f"{sha}.pth"
        if not copy.exists():
            if common.sha256_file(path) != sha:
                raise ValueError(f"{path} does not hash to {sha}")
            shutil.copyfile(path, copy)
        if common.sha256_file(copy) != sha:
            raise ValueError(f"snapshot {copy} does not hash to {sha}")
        result[sha] = str(copy)
    return result


# ----------------------------------------------------------------- frame observer
class FrameStats:
    """``frame_observer``: big-body hazard counters and (opt-in) an exact H5000 prefix.

    Hazard: per env, alive decision frames and deaths by decision mass band (``lt500`` /
    ``ge500``) x period (``pre5000`` / ``post5000``), the death frame, mass and cause.
    Prefix: an ``EvaluationMetricsAccumulator(prefix)`` per env fed with exactly the
    arguments ``run_simd_eval`` gives its own accumulator, for frames ``< prefix``.
    """

    def __init__(self, n_envs: int, prefix: Optional[int] = None, big_mass: int = spec.BIG_MASS):
        from src.evaluation.metrics import EvaluationMetricsAccumulator

        self.n = int(n_envs)
        self.prefix = None if prefix is None else int(prefix)
        self.big_mass = int(big_mass)
        self.accumulators = (
            [EvaluationMetricsAccumulator(self.prefix) for _ in range(self.n)]
            if self.prefix is not None
            else None
        )
        self.prev_alive: Optional[List[bool]] = None
        self.frames = [
            {b: {"pre5000": 0, "post5000": 0} for b in ("lt500", "ge500")} for _ in range(self.n)
        ]
        self.deaths = [
            {b: {"pre5000": 0, "post5000": 0} for b in ("lt500", "ge500")} for _ in range(self.n)
        ]
        self.death = [None] * self.n

    def __call__(self, payload: Mapping[str, Any]) -> None:
        from src.evaluation.metrics import PostStepState, StepEvents
        from src.simd_env.eval_engine import _DEATH_CAUSE_LABEL, DEATH_NONE

        frame = int(payload["frame"])
        pre, post = payload["pre"], payload["post"]
        if self.prev_alive is None:
            self.prev_alive = [bool(v) for v in pre["alive"]]
        period = "pre5000" if frame < spec.H5000 else "post5000"
        for e in range(self.n):
            valid = bool(post["transition_valid"][e])
            died = bool(post["done"][e]) if valid else False
            cause = int(post["death_cause"][e]) if valid else DEATH_NONE
            if bool(pre["alive"][e]):
                band = "ge500" if int(pre["logical_mass"][e]) >= self.big_mass else "lt500"
                self.frames[e][band][period] += 1
                if died:
                    self.deaths[e][band][period] += 1
                    self.death[e] = {
                        "frame": frame + 1,
                        "mass": int(pre["logical_mass"][e]),
                        "cause": _DEATH_CAUSE_LABEL.get(cause),
                    }
            if self.accumulators is not None and frame < self.prefix:
                self.accumulators[e].observe(
                    pre_alive=bool(self.prev_alive[e]),
                    post=PostStepState(
                        alive=bool(post["alive"][e]), logical_mass=float(post["logical_mass"][e])
                    ),
                    events=StepEvents(
                        food_eaten=int(post["food_ate"][e]) if valid else 0,
                        boost_executed=bool(post["boosted"][e]) if valid else False,
                        kills=int(post["kills"][e]) if valid else 0,
                        death=died,
                        death_cause=_DEATH_CAUSE_LABEL.get(cause) if died else None,
                    ),
                    acted=valid,
                )
        self.prev_alive = [bool(v) for v in post["alive"]]

    def stats(self, env: int) -> Dict[str, Any]:
        return {
            "big_mass": self.big_mass,
            "frames": self.frames[env],
            "deaths": self.deaths[env],
            "death": self.death[env],
        }

    def prefix_result(self, env: int) -> Optional[Dict[str, Any]]:
        if self.accumulators is None:
            return None
        return self.accumulators[env].result()


def run_unit(
    unit: Unit,
    hero_spec: Tuple[str, str],
    rows: Mapping[Tuple[str, int], Mapping[str, Any]],
    lookup: Mapping[str, Tuple[str, str]],
    base_profile: Any,
    simd: Optional[Callable[..., List[Dict[str, Any]]]] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Play one unit; returns its entries (without wall time) and the unit wall seconds."""
    from src.evaluation.strict_promotion import _expected_world_identity

    if simd is None:
        from src.simd_env.eval_engine import run_simd_eval as simd
    profile = (
        base_profile
        if unit.horizon == base_profile.scored_horizon
        else dataclasses.replace(base_profile, scored_horizon=int(unit.horizon))
    )
    seeds = list(unit.worlds)
    unit_rows = {s: rows[(unit.mix, s)] for s in seeds}
    rosters = {
        s: [lookup[slot["member_sha256"]] for slot in r["slots"]] for s, r in unit_rows.items()
    }
    identities = {s: _expected_world_identity(r) for s, r in unit_rows.items()}
    observer = FrameStats(len(seeds), unit.prefix)
    started = time.monotonic()
    records = simd(
        hero_spec,
        rosters[seeds[0]],
        int(unit.horizon),
        seeds,
        profile=profile,
        opponent_specs_by_world=rosters,
        world_identities=identities,
        mix_id=unit.mix,
        frame_observer=observer,
        vector61=True,
        hero_safety_veto=spec.VETO,
        vector61_forward=spec.VECTOR61_FORWARD,
        hero_safety_veto_lambda=spec.VETO_LAMBDA,
    )
    wall = time.monotonic() - started
    entries = []
    for i, seed in enumerate(seeds):
        row = unit_rows[seed]
        entries.append(
            {
                "schema": RECORD_SCHEMA,
                "unit_id": unit.unit_id,
                "hero": unit.hero,
                "seed": unit.seed,
                "mix": unit.mix,
                "world_seed": int(seed),
                "world_index": int(row["world_index"]),
                "roster_member_sha256s": [s["member_sha256"] for s in row["slots"]],
                "horizon": int(unit.horizon),
                "control": bool(unit.control),
                "record": json.loads(json.dumps(records[i])),
                "frame_stats": observer.stats(i),
                "prefix_h5000": observer.prefix_result(i),
                "unit_worlds": len(seeds),
            }
        )
    return entries, wall


def record_name(entry: Mapping[str, Any]) -> str:
    hero = str(entry["hero"]).replace("@", "-u")
    kind = "control-" if entry.get("control") else ""
    return f"{kind}{hero}-s{entry['seed']}-{entry['mix']}-{entry['world_seed']}.json"


def unit_record_names(unit: Unit) -> List[str]:
    return [
        record_name(
            {
                "hero": unit.hero,
                "control": unit.control,
                "seed": unit.seed,
                "mix": unit.mix,
                "world_seed": w,
            }
        )
        for w in unit.worlds
    ]


# ----------------------------------------------------------------- run (one shard)
def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("--deadline-utc needs an explicit UTC offset")
    return parsed.astimezone(timezone.utc)


def check_phase_inputs(args: argparse.Namespace) -> Dict[str, Any]:
    """Phase 2 / ext must follow the recorded earlier decision (fail closed)."""
    if args.phase == "1" or args.smoke_frames is not None:
        return {}
    if args.phase == "2":
        if args.phase1_summary is None:
            raise ValueError("Phase 2 needs --phase1-summary")
        summary = common.read_json(args.phase1_summary)
        decision = summary.get("decision") or {}
        if decision.get("status") != "ADVANCE" or decision.get("cell") != args.cell:
            raise ValueError(
                f"Phase 1 decision {decision.get('status')!r} selected {decision.get('cell')!r}, "
                f"not {args.cell!r}"
            )
        return {
            "phase1_summary": {
                "path": str(args.phase1_summary),
                "sha256": common.sha256_file(args.phase1_summary),
            }
        }
    if args.phase2_summary is None:
        raise ValueError("the extension re-test needs --phase2-summary")
    summary = common.read_json(args.phase2_summary)
    decision = summary.get("decision") or {}
    if (
        decision.get("status") != "EXTEND_ONCE"
        or args.cell.split("@")[0] != str(decision.get("cell", "")).split("@")[0]
    ):
        raise ValueError(f"Phase 2 decision {decision.get('status')!r} does not allow {args.cell}")
    return {
        "phase2_summary": {
            "path": str(args.phase2_summary),
            "sha256": common.sha256_file(args.phase2_summary),
        }
    }


def admit(log: Callable[[Dict[str, Any]], None], sleep: Callable[[float], None] = time.sleep):
    """Bounded backoff while the guard is not ok; ``None`` to run, else the stop reason."""
    for attempt in range(GUARD_MAX_BACKOFFS + 1):
        state = common.guard_state()
        log({"event": "guard_check", "attempt": attempt, **state})
        if state["ok"]:
            return None
        if attempt < GUARD_MAX_BACKOFFS:
            sleep(GUARD_BACKOFF_SECONDS)
    return f"guard: still not ok after {GUARD_MAX_BACKOFFS} backoffs: {state}"


def first_unit_budget(units: Sequence[Unit]) -> float:
    """The smallest per-unit time budget of ``units`` (seconds; 0 when there are none)."""
    budgets = [
        MIN_UNIT_BUDGET_SECONDS.get(u.horizon, 240.0) * len(u.worlds) / BATCH_WORLDS for u in units
    ]
    return min(budgets) if budgets else 0.0


def effective_deadline(
    requested: Optional[datetime], smoke: bool, now: Optional[datetime] = None
) -> Tuple[Optional[datetime], Optional[str]]:
    """``(deadline, refusal)``: a real shard's deadline capped at the time box end."""
    if smoke:
        return requested, None
    if requested is None:
        return None, "a real run needs --deadline-utc"
    refusal = common.time_box_refusal(now)
    if refusal:
        return None, refusal
    return min(requested, spec.time_box_end()), None


def run_shard(args: argparse.Namespace) -> int:
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    smoke = args.smoke_frames is not None
    deadline, refusal = effective_deadline(args.deadline_utc, smoke)
    if refusal:
        return common.die(f"refusing: {refusal}")
    phase_inputs = check_phase_inputs(args)
    if not smoke:
        from research.frp_v2_20261004.ratify import (
            RatificationError,
            load_ratification,
            ratification_record,
        )

        try:
            phase_inputs["ratification"] = ratification_record(load_ratification())
        except RatificationError as exc:
            return common.die(f"refusing: {exc}")
    if args.phase == "ext":
        phase_inputs["cell_semantics"] = spec.EXTENSION_SEMANTICS
    units = build_units(args.phase, args.cell, args.smoke_frames)
    digest = plan_digest(units)
    mine = shard_units(units, args.shards)[args.shard]
    if deadline is not None and mine:
        left = (deadline - datetime.now(timezone.utc)).total_seconds()
        if left < first_unit_budget(mine):
            return common.die(
                f"refusing: the deadline {deadline.isoformat()} leaves {left:.0f} s, less than "
                f"one unit's budget ({first_unit_budget(mine):.0f} s); pass a fresh "
                "--deadline-utc (nothing was written)"
            )
    settings = phase_settings(args.phase, args.smoke_frames)
    cells = phase_cells(args.phase, args.cell)
    if not smoke:
        from research.frp_v2_20261004.namespaces import load_namespace_report

        report = load_namespace_report()
        for seed in settings["seeds"]:
            name = {"1": "phase1", "2": "phase2", "ext": "extension"}[args.phase]
            if report["banks"][f"{name}/seed{seed}"] != seed_bank(args.phase, seed, False):
                return common.die(f"bank {name}/seed{seed} differs from the namespace report")
    heroes = resolve_heroes(
        args.phase, cells, settings["seeds"], args.smoke_candidate, args.train_root
    )
    out = Path(args.out).resolve()
    if out.exists() and not args.resume:
        return common.die(f"refusing: {out} exists (create-only; --resume continues it)")
    if not out.exists() and args.resume:
        return common.die(f"--resume: {out} does not exist")
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        return common.die(f"refusing to start: {refusal}")
    common.configure_torch(2)
    if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        return common.die("deployment config bytes differ from the pinned config")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
    if profile.digest != spec.PROFILE_DIGEST:
        return common.die("profile digest differs from the pinned promotion-v2 digest")
    slots = common.acquire_slots(1, SLOT_TIMEOUT_SECONDS)
    try:
        return _run_shard_body(
            args, out, units, mine, digest, heroes, profile, phase_inputs, state, deadline
        )
    finally:
        common.release_slots(slots)


def _run_shard_body(
    args, out, units, mine, digest, heroes, profile, phase_inputs, state, deadline
) -> int:
    from research.apex_safety_20260926 import dev_screen as ds

    pool = {sha: str(spec.CHECKPOINT_DIR / name) for name, sha in ds.POOL}
    needed = dict(pool)
    for unit in mine:
        path, sha = heroes[(unit.hero, unit.seed)]
        needed[sha] = path
    intent = {
        "schema": SCHEMA,
        "authority": spec.AUTHORITY,
        "phase": args.phase,
        "cell": args.cell,
        "smoke_frames": args.smoke_frames,
        "shard": args.shard,
        "shards": args.shards,
        "plan_digest": digest,
        "planned_units": len(units),
        "my_units": [u.unit_id for u in mine],
        "heroes": {f"{h}|s{s}": {"path": p, "sha256": sha} for (h, s), (p, sha) in heroes.items()},
        "engine": {
            "engine": "simd",
            "vector61_forward": spec.VECTOR61_FORWARD,
            "veto": spec.VETO,
            "veto_lambda": spec.VETO_LAMBDA,
            "both_arms_vetoed": True,
        },
        "profile": {"name": spec.PROFILE_NAME, "h5000_digest": spec.PROFILE_DIGEST},
        "rules": spec.summary_rules(),
        **phase_inputs,
    }
    if args.resume:
        previous = common.read_json(out / "intent.json")
        if previous.get("plan_digest") != digest or previous.get("my_units") != intent["my_units"]:
            return common.die("--resume: the plan differs from the shard's intent")
    else:
        out.mkdir(parents=True)
        (out / "records").mkdir()
        common.write_new_json(
            out / "intent.json",
            {
                **intent,
                "created_utc": common.utc_now(),
                "git": common.git_state(),
                "package": common.package_hashes(),
                "guard_at_start": state,
                "argv": sys.argv,
                "deadline_utc": None if deadline is None else deadline.isoformat(),
                "threads": {"torch_intraop": 2, "torch_interop": 1},
                "slots": {"root": str(spec.SLOT_LOCK_ROOT), "held": 1, "pool": spec.SLOT_POOL},
            },
        )
    snapshots = snapshot(needed, out)
    lookup = ds.agent_lookup(snapshots)
    rows_by_seed: Dict[int, Dict[Tuple[str, int], Any]] = {}
    smoke = args.smoke_frames is not None
    done, stopped = 0, None
    walls: List[float] = []
    with (out / "events.jsonl").open("a", encoding="utf-8") as events:

        def log(event: Dict[str, Any]) -> None:
            events.write(
                common.canonical(common.json_safe({"utc": common.utc_now(), **event})) + "\n"
            )
            events.flush()

        for unit in mine:
            names = unit_record_names(unit)
            present = [(out / "records" / n).exists() for n in names]
            if all(present):
                done += 1
                continue
            if any(present):
                stopped = f"unit {unit.unit_id} is partially written; inspect before resuming"
                break
            if deadline is not None:
                budget = max(
                    MIN_UNIT_BUDGET_SECONDS.get(unit.horizon, 240.0) * len(unit.worlds) / 8,
                    2 * max(walls) if walls else 0.0,
                )
                left = (deadline - datetime.now(timezone.utc)).total_seconds()
                if left < budget:
                    stopped = f"deadline: {left:.0f} s left < {budget:.0f} s unit budget"
                    break
            reason = admit(log)
            if reason is not None:
                stopped = reason
                break
            if unit.seed not in rows_by_seed:
                rows_by_seed[unit.seed] = {
                    (r["mix"], int(r["world_seed"])): r
                    for r in common.design_rows(seed_bank(args.phase, unit.seed, smoke))
                }
            path, sha = heroes[(unit.hero, unit.seed)]
            entries, wall = run_unit(
                unit, ("checkpoint", snapshots[sha]), rows_by_seed[unit.seed], lookup, profile
            )
            walls.append(wall)
            for entry in entries:
                entry.update({"hero_sha256": sha, "unit_wall_seconds": wall})
                common.write_new_json(out / "records" / record_name(entry), entry)
            done += 1
            log(
                {
                    "event": "unit_done",
                    "unit": unit.unit_id,
                    "wall_seconds": round(wall, 3),
                    "done": done,
                    "planned": len(mine),
                }
            )
    for sha, path in snapshots.items():
        if common.sha256_file(path) != sha:
            raise RuntimeError(f"snapshot {path} changed during the shard")
    attempt = len(list(out.glob("shard-summary-*.json"))) + 1
    common.write_new_json(
        out / f"shard-summary-{attempt}.json",
        {
            "finished_utc": common.utc_now(),
            "units_done": done,
            "units_planned": len(mine),
            "complete": done == len(mine),
            "stopped_reason": stopped,
            "unit_walls": walls,
        },
    )
    print(json.dumps({"shard": args.shard, "done": done, "planned": len(mine), "stopped": stopped}))
    return 0 if done == len(mine) else 3


# ----------------------------------------------------------------- merge
def load_entries(shard_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    entries = []
    for directory in shard_dirs:
        for path in sorted((Path(directory) / "records").glob("*.json")):
            entries.append(common.read_json(path))
    return entries


def prefix_identity(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Each control (direct H5000) vs the nested episode's ``prefix_h5000`` block."""
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control") and e.get("prefix_h5000") is not None
    }
    rows = []
    for control in (e for e in entries if e.get("control")):
        key = (control["hero"], control["seed"], control["mix"], control["world_seed"])
        partner = nested.get(key)
        direct = control["record"]
        prefix = None if partner is None else partner["prefix_h5000"]
        differences = []
        if prefix is None:
            differences.append("no nested partner")
        else:
            for field in PREFIX_KEYS:
                a = direct.get(field)
                b = prefix.get(field)
                if field == "probes" and isinstance(a, dict):
                    a = {k: v for k, v in a.items() if k != "safety_veto"}
                if common.canonical(a) != common.canonical(b):
                    differences.append(field)
        rows.append({"key": list(key), "identical": not differences, "differences": differences})
    return {
        "compared": len(rows),
        "identical": sum(r["identical"] for r in rows),
        "rows": rows,
        "pass": bool(rows) and all(r["identical"] for r in rows),
    }


def worlds_by_seed(
    phase: str, seeds: Sequence[int], smoke: bool
) -> Dict[int, Dict[str, List[int]]]:
    return {int(s): {m: seed_bank(phase, s, smoke) for m in spec.MIXES} for s in seeds}


def analyze(
    phase: str,
    cells: Sequence[str],
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    smoke: bool,
    phase1_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Statistics and the pre-declared decision of one phase."""
    from src.evaluation.screen_stats import learning_curve_contrast, stratified_mean_of_means

    index = analysis.index_entries(e for e in entries if not e.get("control"))
    worlds = worlds_by_seed(phase, seeds, smoke)
    out: Dict[str, Any] = {"cells": {}}
    if phase == "1":
        for label in cells:
            summary = analysis.cell_summary(
                index, {s: label for s in seeds}, worlds, "mi5", "surv5"
            )
            summary["hazard_ge500"] = analysis.hazard_ratio(index, label, worlds)
            out["cells"][label] = summary
        out["decision"] = analysis.phase1_decision(out["cells"])
        curves: Dict[str, Any] = {}
        for arm in spec.ARMS:
            by_mark = {
                m: [r["effect"] for r in out["cells"][spec.cell_label(arm, m)]["per_seed"]]
                for m in spec.MARKS
            }
            matrix = [[by_mark[m][i] for m in spec.MARKS] for i in range(len(seeds))]
            curves[arm] = {
                "effects_by_mark": {str(m): v for m, v in by_mark.items()},
                "slope": analysis.learning_slope(by_mark),
                "contrast": learning_curve_contrast(
                    matrix, positions=list(spec.MARKS), confidence=0.80
                ),
            }
        out["learning_curves"] = curves
        m_matrix = [
            [out["cells"][spec.cell_label("M", m)]["per_seed"][i]["effect"] for m in spec.MARKS]
            for i in range(len(seeds))
        ]
        c_matrix = [
            [out["cells"][spec.cell_label("C", m)]["per_seed"][i]["effect"] for m in spec.MARKS]
            for i in range(len(seeds))
        ]
        out["m_minus_c"] = learning_curve_contrast(
            m_matrix, c_matrix, positions=list(spec.MARKS), confidence=0.80, paired=True
        )
        selected = out["decision"].get("cell")
        out["selected_arm_slope"] = (
            None if selected is None else curves[selected.split("@")[0]]["slope"]
        )
        return out
    label = cells[0]
    hero_by_seed = {s: label for s in seeds}
    mi5 = analysis.cell_summary(index, hero_by_seed, worlds, "mi5", "surv5")
    mi10 = analysis.cell_summary(index, hero_by_seed, worlds, "mi10", "surv10")
    out["cells"][label] = {"h5000_prefix": mi5, "h10000": mi10}
    out["hazard_ge500"] = analysis.hazard_ratio(index, label, worlds)
    lh1: Dict[str, Any] = {}
    for name, metric_name in (("c1_h5000_prefix", "mi5"), ("c2_mi10", "mi10")):
        by_mix = {
            m: [
                d
                for s in seeds
                for d in analysis.paired_deltas(index, label, s, m, worlds[s][m], metric_name)
            ]
            for m in spec.MIXES
        }
        lh1[name] = stratified_mean_of_means(by_mix, confidence=0.90)
    out["lh1_style"] = {**lh1, "role": "descriptive (LH-1 C1/C2 shapes, pooled over seeds)"}
    slope = None
    if phase1_summary is not None:
        slope = phase1_summary.get("analysis", {}).get("selected_arm_slope")
    out["phase1_slope"] = slope
    out["decision"] = analysis.phase2_decision(
        mi5["pooled"],
        mi10["pooled"],
        mi5["survival_by_mix"],
        slope,
        allow_extension=phase == "2",
    )
    out["decision"]["cell"] = label
    return out


def training_exploration(train_root: Optional[Path] = None) -> Dict[str, Any]:
    """Descriptive: each completed training run's exploration filter and per-actor effective
    non-greedy rates (from its ``result.json``), so the screen summary carries the measured
    exploration its decision is scoped to (``spec.KILL_SCOPE``)."""
    from research.frp_v2_20261004.train_driver import completed_run_dir

    runs: Dict[str, Any] = {}
    for arm, seed in spec.RUN_ORDER:
        try:
            result = common.read_json(completed_run_dir(arm, seed, train_root) / "result.json")
        except (OSError, ValueError) as exc:
            runs[f"{arm}{seed}"] = {"available": False, "reason": repr(exc)}
            continue
        actors = result.get("exploration_by_actor") or []
        runs[f"{arm}{seed}"] = {
            "available": True,
            "exploration_filter": result.get("exploration_filter"),
            "nominal_epsilon": [r.get("nominal_epsilon") for r in actors],
            "effective_nongreedy_rate": [r.get("effective_nongreedy_rate") for r in actors],
            "retained_fraction": (result.get("exploration_merged") or {}).get("retained_fraction"),
        }
    return {"role": "descriptive (decision scope)", "runs": runs}


def merge(args: argparse.Namespace) -> int:
    smoke = args.smoke_frames is not None
    units = build_units(args.phase, args.cell, args.smoke_frames)
    settings = phase_settings(args.phase, args.smoke_frames)
    cells = phase_cells(args.phase, args.cell)
    out = Path(args.out).resolve()
    if out.exists():
        return common.die(f"refusing: {out} exists (create-only)")
    intents = [common.read_json(Path(d) / "intent.json") for d in args.shard_dirs]
    digest = plan_digest(units)
    problems = [str(d) for d, i in zip(args.shard_dirs, intents) if i.get("plan_digest") != digest]
    entries = load_entries(args.shard_dirs)
    expected = {n for u in units for n in unit_record_names(u)}
    found = [record_name(e) for e in entries]
    missing = sorted(expected - set(found))
    duplicates = sorted({n for n in found if found.count(n) > 1})
    hero_shas: Dict[str, set] = {}
    for intent in intents:
        for key, row in intent.get("heroes", {}).items():
            hero_shas.setdefault(key, set()).add(row["sha256"])
    sha_problems = sorted(k for k, v in hero_shas.items() if len(v) != 1)
    for entry in entries:
        key = f"{entry['hero']}|s{entry['seed']}"
        if hero_shas.get(key) != {entry.get("hero_sha256")}:
            sha_problems.append(f"{record_name(entry)}: hero sha differs from the intents")
    phase1_summary = None
    inputs: Dict[str, Any] = {}
    if args.phase == "2" and not smoke:
        if args.phase1_summary is None:
            return common.die("Phase 2 merge needs --phase1-summary (the pre-registered slope)")
        try:
            check_phase_inputs(args)
        except ValueError as exc:
            return common.die(f"refusing: {exc}")
        phase1_summary = common.read_json(args.phase1_summary)
        inputs["phase1_summary_sha256"] = common.sha256_file(args.phase1_summary)
    complete = not missing and not duplicates and not problems and not sha_problems
    summary: Dict[str, Any] = {
        "schema": SCHEMA,
        "authority": spec.AUTHORITY,
        "promotion_authorized": False,
        "phase": args.phase,
        "cell": args.cell,
        "cell_semantics": spec.EXTENSION_SEMANTICS if args.phase == "ext" else None,
        "smoke": smoke,
        "created_utc": common.utc_now(),
        "plan_digest": digest,
        "planned_records": len(expected),
        "records": len(entries),
        "missing": missing[:50],
        "missing_count": len(missing),
        "duplicates": duplicates,
        "plan_mismatch_shards": problems,
        "hero_sha_problems": sha_problems[:50],
        "rules": spec.summary_rules(),
        "shard_dirs": [str(d) for d in args.shard_dirs],
        **inputs,
    }
    if settings["control_horizon"] is not None:
        summary["prefix_identity"] = prefix_identity(entries)
    if args.phase == "1" and not smoke:
        summary["training_exploration"] = training_exploration(args.train_root)
    if complete:
        try:
            summary["analysis"] = analyze(
                args.phase, cells, entries, settings["seeds"], smoke, phase1_summary
            )
        except (ValueError, KeyError) as exc:
            summary["analysis"] = {"error": repr(exc)}
    if smoke:
        decision = {"status": "SMOKE_NO_DECISION"}
    elif not complete:
        decision = {"status": "INCOMPLETE"}
    elif settings["control_horizon"] is not None and not summary["prefix_identity"]["pass"]:
        decision = {"status": "INVALID_PREFIX"}
    elif "decision" not in summary.get("analysis", {}):
        decision = {"status": "INVALID_ANALYSIS"}
    else:
        decision = summary["analysis"]["decision"]
    summary["decision"] = decision
    out.mkdir(parents=True)
    common.write_new_json(out / "summary.json", summary)
    print(json.dumps({"decision": decision, "summary": str(out / "summary.json")}))
    return 0


# ----------------------------------------------------------------- CLI
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--phase", choices=("1", "2", "ext"), required=True)
        p.add_argument("--cell", default=None, help="Phase 2 / ext: the cell, e.g. M@60000")
        p.add_argument("--phase1-summary", type=Path, default=None)
        p.add_argument("--phase2-summary", type=Path, default=None)
        p.add_argument("--smoke-frames", type=int, default=None)
        p.add_argument("--smoke-candidate", type=Path, default=None)
        p.add_argument("--train-root", type=Path, default=None)
        if name == "run":
            p.add_argument("--shard", type=int, required=True)
            p.add_argument("--shards", type=int, default=spec.EVAL_SHARDS)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--deadline-utc", type=_utc, default=None)
            p.add_argument("--resume", action="store_true", help="continue this shard's dir")
        if name == "merge":
            p.add_argument("--shard-dirs", type=Path, nargs="+", required=True)
            p.add_argument("--out", type=Path, required=True)
        if name == "plan":
            p.add_argument("--shards", type=int, default=spec.EVAL_SHARDS)
    args = parser.parse_args(argv)
    if (args.smoke_frames is None) != (args.smoke_candidate is None):
        parser.error("--smoke-frames and --smoke-candidate go together (plumbing smoke)")
    if args.command == "run" and not 0 <= args.shard < args.shards:
        parser.error("--shard must be in [0, --shards)")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        units = build_units(args.phase, args.cell, args.smoke_frames)
        shards = shard_units(units, args.shards)
        print(
            json.dumps(
                {
                    "phase": args.phase,
                    "cell": args.cell,
                    "units": len(units),
                    "episodes": sum(len(u.worlds) for u in units),
                    "plan_digest": plan_digest(units),
                    "shards": [
                        {
                            "units": len(s),
                            "episodes": sum(len(u.worlds) for u in s),
                            "frame_cost": sum(u.cost() for u in s),
                        }
                        for s in shards
                    ],
                },
                indent=1,
            )
        )
        return 0
    if args.command == "run":
        return run_shard(args)
    return merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
