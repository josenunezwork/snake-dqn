#!/usr/bin/env python3
"""FRP-v3 Phase R: replication-style SIMD screen of the 30k / 60k checkpoints, v8(8) both sides.

Tier-1, non-authoritative, Mac only. Engine: ``run_simd_eval(vector61=True,
hero_safety_veto="v8", hero_safety_veto_lambda=8.0, vector61_forward="rowwise")`` on the
promotion-v2-watch-rect deployment world (the engine FRP-v2's Phase 1/2 used; SIMD v7/v8 H5000
parity was 24/24 against live). Opponents are the strict balanced rosters
(``dev_screen._design_rows``: frozen / scripted / mixed, checkpoint opponents unvetoed). The
incumbent is champion_a5 + v8(8); a candidate is a seed's checkpoint + v8(8).

* **Worlds.** Training seed ``k`` (10..14) gets its own 32 fresh worlds
  (``apex-frp-v3-eval-v1/seed<k>``), each played in all three mixes. The incumbent plays all
  480 (world, mix) episodes once; each candidate cell plays only its own seed's 96. Seeds'
  effects are independent.
* **Nested H10000 with the exact H5000 prefix.** Every episode is 10,000 frames; the H5000
  metrics are read from the exact prefix by a frame observer feeding an
  ``EvaluationMetricsAccumulator(5000)`` exactly as ``run_simd_eval`` feeds its own. Prefix
  controls replay a direct H5000 episode of the first world of each mix (incumbent and M3@30000
  on the first seed, M3@60000 on every seed's own first world); every metric must equal the nested
  episode's prefix block (else clause (5) fails).
* **Tiers.** Tier 1 = the incumbent and M3@60000 and their controls (the decision); tier 2 = the
  descriptive M3@30000 cell and its control. Shards process tier 1 first; the decision needs a
  complete tier 1; tier 2 is reported when complete.
* **Decision.** ``analysis.phase_r_decision`` (README's pre-registered rule: GO-R / KILL-v3 /
  PARTIAL) and the pre-declared candidate selection; big-body hazard ratios (MH, mass >= 300 and
  >= 500) and survival by mix are reported.

Each shard holds one shared CPU slot (pool 3) at 2 threads; AC power, lid and pmset thermal state
gate every unit (bounded backoff, then stop). Outputs are create-only. A real shard needs the loop
owner's ratification for this clean checkout (``ratify.py``); its deadline is capped at the time
box, and a deadline that leaves less than one unit's budget is refused before anything is written.

Usage (3 shards, then merge)::

    ./venv/bin/python -m research.frp_v3_20261005.evaluate run --shard K \\
        --out <root>/phaseR/run-v1/shard-K --deadline-utc <ISO, +5 h>       # K = 0, 1, 2
    ./venv/bin/python -m research.frp_v3_20261005.evaluate merge \\
        --shard-dirs <root>/phaseR/run-v1/shard-{0,1,2} --out <root>/phaseR/run-v1/merged
    ./venv/bin/python -m research.frp_v3_20261005.evaluate plan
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

from research.frp_v3_20261005 import analysis, common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/screen/v1"
RECORD_SCHEMA = f"{spec.SCHEMA_PREFIX}/screen-record/v1"
BATCH_WORLDS = 8
SMOKE_SEEDS = spec.SEEDS[:2]
SMOKE_WORLDS_PER_MIX = 2
SMOKE_MAX_FRAMES = 500
GUARD_BACKOFF_SECONDS = 60.0
GUARD_MAX_BACKOFFS = 5
SLOT_TIMEOUT_SECONDS = 600.0
MIN_UNIT_BUDGET_SECONDS = {spec.H5000: 240.0, spec.H10000: 480.0}
# The decision's heroes (tier 1): clause (5)'s prefix controls are theirs; the descriptive
# M3@30000 control is reported on its own.
DECISION_HEROES = (analysis.INCUMBENT, spec.CELL_PRIMARY)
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
    tier: int = 1

    def cost(self) -> int:
        return int(self.horizon) * len(self.worlds)


def phase_settings(smoke_frames: Optional[int] = None) -> Dict[str, Any]:
    """Horizon, prefix and world counts (``smoke_frames`` = plumbing smoke)."""
    if smoke_frames is not None:
        if not 0 < int(smoke_frames) <= SMOKE_MAX_FRAMES:
            raise ValueError(f"smoke frames must be in 1..{SMOKE_MAX_FRAMES}")
        return {
            "horizon": int(smoke_frames) * 2,
            "prefix": int(smoke_frames),
            "control_horizon": int(smoke_frames),
            "seeds": SMOKE_SEEDS,
            "worlds_per_mix": SMOKE_WORLDS_PER_MIX,
        }
    return {
        "horizon": spec.H10000,
        "prefix": spec.H5000,
        "control_horizon": spec.H5000,
        "seeds": spec.SEEDS,
        "worlds_per_mix": spec.EVAL_WORLDS_PER_MIX,
    }


def seed_bank(seed: int, smoke: bool) -> List[int]:
    from research.frp_v3_20261005.namespaces import bank, eval_bank

    if smoke:
        return bank(spec.SMOKE_DOMAIN, f"R/seed{int(seed)}", SMOKE_WORLDS_PER_MIX)
    return eval_bank(seed)


def build_units(smoke_frames: Optional[int] = None) -> List[Unit]:
    """The full, deterministic unit list (every shard recomputes the same plan).

    Tier 1: the incumbent and M3@60000 on every seed's own worlds (nested), plus direct-H5000
    prefix controls (incumbent on the first seed; M3@60000 on every seed's first world of each
    mix). Tier 2: M3@30000 on every seed's worlds plus its control on the first seed.
    """
    settings = phase_settings(smoke_frames)
    smoke = smoke_frames is not None
    heroes = ((analysis.INCUMBENT, 1), (spec.CELL_PRIMARY, 1), (spec.CELL_DESCRIPTIVE, 2))
    units: List[Unit] = []
    for seed in settings["seeds"]:
        worlds = seed_bank(seed, smoke)
        for hero, tier in heroes:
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
                            tier=tier,
                        )
                    )
    first_seed = settings["seeds"][0]
    controls = [(analysis.INCUMBENT, 1, first_seed), (spec.CELL_DESCRIPTIVE, 2, first_seed)]
    controls += [(spec.CELL_PRIMARY, 1, seed) for seed in settings["seeds"]]
    for hero, tier, seed in controls:
        first_world = seed_bank(seed, smoke)[0]
        for mix in spec.MIXES:
            units.append(
                Unit(
                    unit_id=f"control|{hero}|s{seed}|{mix}",
                    hero=hero,
                    seed=int(seed),
                    mix=mix,
                    worlds=(int(first_world),),
                    horizon=settings["control_horizon"],
                    control=True,
                    tier=tier,
                )
            )
    return units


def shard_units(units: Sequence[Unit], shards: int) -> List[List[Unit]]:
    """Deterministic greedy balance by cost, tier by tier (largest first, then unit id), so every
    shard finishes tier 1 at about the same time; each shard runs tier 1 first."""
    loads = [0] * int(shards)
    out: List[List[Unit]] = [[] for _ in range(int(shards))]
    for tier in sorted({u.tier for u in units}):
        for unit in sorted(
            (u for u in units if u.tier == tier), key=lambda u: (-u.cost(), u.unit_id)
        ):
            k = loads.index(min(loads))
            out[k].append(unit)
            loads[k] += unit.cost()
    for rows in out:
        rows.sort(key=lambda u: (u.tier, u.unit_id))
    return out


def plan_digest(units: Sequence[Unit]) -> str:
    import hashlib

    payload = json.dumps(
        {"study": spec.STUDY_ID, "units": [dataclasses.asdict(u) for u in units]}, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- heroes
def resolve_heroes(
    seeds: Sequence[int],
    smoke_candidate: Optional[Path] = None,
    train_root: Optional[Path] = None,
) -> Dict[Tuple[str, int], Tuple[str, str]]:
    """``(hero label, seed) -> (checkpoint path, sha256)``, verified (fail closed)."""
    from research.frp_v3_20261005.train_driver import completed_run_dir

    out: Dict[Tuple[str, int], Tuple[str, str]] = {}
    champion = spec.CHECKPOINT_DIR / spec.PARENT[0]
    for seed in seeds:
        out[(analysis.INCUMBENT, int(seed))] = (str(champion), spec.PARENT[1])
        for label in spec.CELL_ORDER:
            if smoke_candidate is not None:
                out[(label, int(seed))] = (
                    str(smoke_candidate),
                    common.sha256_file(smoke_candidate),
                )
                continue
            mark = spec.parse_cell(label)
            run = completed_run_dir(seed, train_root)
            result = common.read_json(run / "result.json")
            if result.get("status") != "ok":
                raise ValueError(f"{run} is not a completed run")
            row = result["marks"][str(int(mark))]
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
def band_of(mass: float) -> str:
    """LH-1's band label of a hero mass (``0-300`` ... ``1500+``)."""
    label = spec.HAZARD_BANDS[0]
    for edge, name in zip(spec.HAZARD_BAND_EDGES, spec.HAZARD_BANDS):
        if mass >= edge:
            label = name
    return label


def empty_hazard_table() -> Dict[str, Dict[str, Dict[str, int]]]:
    return {
        part: {band: {w: 0 for w in spec.HAZARD_WINDOWS} for band in spec.HAZARD_BANDS}
        for part in ("exposure", "deaths")
    }


class FrameStats:
    """``frame_observer``: the big-body hazard table and (opt-in) an exact H5000 prefix.

    Hazard (LH-1's recorder convention): for every frame a hero starts alive, one frame of
    exposure in the band of its mass at risk (the mass before the frame's transition) and the
    window of the frame (``pre`` = frames 1..5000, ``post`` = the rest); a death is booked in the
    same cell. Prefix: an ``EvaluationMetricsAccumulator(prefix)`` per env fed with exactly the
    arguments ``run_simd_eval`` gives its own accumulator, for frames ``< prefix``.
    """

    def __init__(self, n_envs: int, prefix: Optional[int] = None, split: int = spec.HAZARD_SPLIT):
        from src.evaluation.metrics import EvaluationMetricsAccumulator

        self.n = int(n_envs)
        self.prefix = None if prefix is None else int(prefix)
        self.split = int(split)
        self.accumulators = (
            [EvaluationMetricsAccumulator(self.prefix) for _ in range(self.n)]
            if self.prefix is not None
            else None
        )
        self.prev_alive: Optional[List[bool]] = None
        self.tables = [empty_hazard_table() for _ in range(self.n)]
        self.death: List[Optional[Dict[str, Any]]] = [None] * self.n

    def __call__(self, payload: Mapping[str, Any]) -> None:
        from src.evaluation.metrics import PostStepState, StepEvents
        from src.simd_env.eval_engine import _DEATH_CAUSE_LABEL, DEATH_NONE

        frame = int(payload["frame"])
        pre, post = payload["pre"], payload["post"]
        if self.prev_alive is None:
            self.prev_alive = [bool(v) for v in pre["alive"]]
        window = "pre" if frame < self.split else "post"
        for e in range(self.n):
            valid = bool(post["transition_valid"][e])
            died = bool(post["done"][e]) if valid else False
            cause = int(post["death_cause"][e]) if valid else DEATH_NONE
            if bool(pre["alive"][e]):
                band = band_of(int(pre["logical_mass"][e]))
                self.tables[e]["exposure"][band][window] += 1
                if died:
                    self.tables[e]["deaths"][band][window] += 1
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
            "split_frame": self.split,
            "bands": list(spec.HAZARD_BANDS),
            "hazard": self.tables[env],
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
                "tier": int(unit.tier),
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
    phase_inputs: Dict[str, Any] = {}
    if not smoke:
        from research.frp_v3_20261005.ratify import (
            RatificationError,
            load_ratification,
            ratification_record,
        )

        try:
            phase_inputs["ratification"] = ratification_record(load_ratification())
        except RatificationError as exc:
            return common.die(f"refusing: {exc}")
    units = build_units(args.smoke_frames)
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
    settings = phase_settings(args.smoke_frames)
    if not smoke:
        from research.frp_v3_20261005.namespaces import load_namespace_report

        report = load_namespace_report()
        for seed in settings["seeds"]:
            if report["banks"][f"eval/seed{seed}"] != seed_bank(seed, False):
                return common.die(f"bank eval/seed{seed} differs from the namespace report")
    heroes = resolve_heroes(settings["seeds"], args.smoke_candidate, args.train_root)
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
        "decision_rule_sha256": spec.decision_rule_sha256(),
        **phase_inputs,
    }
    if args.resume:
        previous = common.read_json(out / "intent.json")
        if previous.get("plan_digest") != digest or previous.get("my_units") != intent["my_units"]:
            return common.die("--resume: the plan differs from the shard's intent")
        drift = resume_provenance_problems(
            previous,
            common.git_state()["commit"],
            (phase_inputs.get("ratification") or {}).get("sha256"),
            args.smoke_frames is not None,
        )
        if drift:
            return common.die(f"--resume: the code differs from the shard's intent: {drift}")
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
                    for r in common.design_rows(seed_bank(unit.seed, smoke))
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
                    "tier": unit.tier,
                    "wall_seconds": round(wall, 3),
                    "done": done,
                    "planned": len(mine),
                }
            )
    for sha, path in snapshots.items():
        if common.sha256_file(path) != sha:
            raise RuntimeError(f"snapshot {path} changed during the shard")
    attempt = len(list(out.glob("shard-summary-*.json"))) + 1
    tier1 = [u for u in mine if u.tier == spec.TIER_PRIMARY]
    tier1_done = sum(
        all((out / "records" / n).exists() for n in unit_record_names(u)) for u in tier1
    )
    common.write_new_json(
        out / f"shard-summary-{attempt}.json",
        {
            "finished_utc": common.utc_now(),
            "units_done": done,
            "units_planned": len(mine),
            "tier1_units_done": tier1_done,
            "tier1_units_planned": len(tier1),
            "complete": done == len(mine),
            "tier1_complete": tier1_done == len(tier1),
            "stopped_reason": stopped,
            "unit_walls": walls,
        },
    )
    print(
        json.dumps(
            {
                "shard": args.shard,
                "done": done,
                "planned": len(mine),
                "tier1_complete": tier1_done == len(tier1),
                "stopped": stopped,
            }
        )
    )
    return 0 if done == len(mine) else 3


# ----------------------------------------------------------------- merge
def load_entries(shard_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    entries = []
    for directory in shard_dirs:
        for path in sorted((Path(directory) / "records").glob("*.json")):
            entries.append(common.read_json(path))
    return entries


def resume_provenance_problems(
    previous: Mapping[str, Any],
    commit: Optional[str],
    ratification_sha256: Optional[str],
    smoke: bool,
) -> List[str]:
    """Why a shard's ``--resume`` would mix code: its intent's commit, package hashes and
    ratification (non-smoke) must be this checkout's (empty = the same code)."""
    problems = []
    if (previous.get("git") or {}).get("commit") != commit:
        problems.append(
            f"commit {(previous.get('git') or {}).get('commit')!r} in the intent, {commit!r} now"
        )
    if previous.get("package") != common.package_hashes():
        problems.append("package files differ from the intent's")
    if not smoke and (previous.get("ratification") or {}).get("sha256") != ratification_sha256:
        problems.append("another ratification file than the intent's")
    return problems


def shard_provenance(intents: Sequence[Mapping[str, Any]], smoke: bool) -> Dict[str, Any]:
    """Whether every shard ran the same code under the same ratification.

    The merged records are one experiment only if every shard's intent carries the same git
    commit, ratification file, ratified commit (equal to the git commit), package hashes and
    decision-rule hash (the pinned one). A smoke merge only needs the shards to agree.
    """
    rows = []
    for intent in intents:
        ratification = intent.get("ratification") or {}
        rows.append(
            {
                "commit": (intent.get("git") or {}).get("commit"),
                "ratification_sha256": ratification.get("sha256"),
                "ratified_commit": ratification.get("commit"),
                "package": intent.get("package"),
                "decision_rule_sha256": intent.get("decision_rule_sha256"),
            }
        )
    problems: List[str] = []
    if rows:
        for key in rows[0]:
            if len({common.canonical(row[key]) for row in rows}) > 1:
                problems.append(f"the shards differ in {key}")
    if not smoke:
        for index, row in enumerate(rows):
            if not row["commit"]:
                problems.append(f"shard {index}: no git commit recorded")
            if not row["ratification_sha256"]:
                problems.append(f"shard {index}: no ratification recorded")
            elif row["ratified_commit"] != row["commit"]:
                problems.append(f"shard {index}: ratified commit differs from its git commit")
            if row["decision_rule_sha256"] != spec.DECISION_RULE_SHA256:
                problems.append(f"shard {index}: not the pinned decision rule")
    first = rows[0] if rows else {}
    return {
        "ok": not problems,
        "problems": problems,
        "commit": first.get("commit"),
        "ratification_sha256": first.get("ratification_sha256"),
        "shards": len(rows),
    }


def prefix_identity(
    entries: Sequence[Mapping[str, Any]], heroes: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    """Each control (direct H5000) vs the nested episode's ``prefix_h5000`` block.

    ``heroes`` limits the controls compared (the decision's own: the incumbent and M3@60000,
    tier 1; the descriptive M3@30000 control is reported separately)."""
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control") and e.get("prefix_h5000") is not None
    }
    rows = []
    for control in (
        e for e in entries if e.get("control") and (heroes is None or e["hero"] in heroes)
    ):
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


def worlds_by_seed(seeds: Sequence[int], smoke: bool) -> Dict[int, Dict[str, List[int]]]:
    return {int(s): {m: seed_bank(s, smoke) for m in spec.MIXES} for s in seeds}


def analyze(
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    smoke: bool,
    include_descriptive: bool,
    prefix: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Statistics and the pre-registered decision (M3@60000), descriptive M3@30000 when asked."""
    from src.evaluation.screen_stats import stratified_mean_of_means

    index = analysis.index_entries(e for e in entries if not e.get("control"))
    worlds = worlds_by_seed(seeds, smoke)
    prefix = prefix if prefix is not None else prefix_identity(entries, DECISION_HEROES)

    def cell(label: str) -> Dict[str, Any]:
        hero_by_seed = {s: label for s in seeds}
        mi5 = analysis.cell_summary(index, hero_by_seed, worlds, "mi5", "surv5")
        mi10 = analysis.cell_summary(index, hero_by_seed, worlds, "mi10", "surv10")
        by_mix_5, by_mix_10 = {}, {}
        for m in spec.MIXES:
            by_mix_5[m] = [
                d
                for s in seeds
                for d in analysis.paired_deltas(index, label, s, m, worlds[s][m], "mi5")
            ]
            by_mix_10[m] = [
                d
                for s in seeds
                for d in analysis.paired_deltas(index, label, s, m, worlds[s][m], "mi10")
            ]
        return {
            "h5000_prefix": mi5,
            "h10000": mi10,
            "hazard_ge300": analysis.hazard_ratio(index, hero_by_seed, worlds, spec.BIG_BANDS_300),
            "hazard_ge500": analysis.hazard_ratio(index, hero_by_seed, worlds, spec.BIG_BANDS_500),
            "lh1_style": {
                "c1_h5000_prefix": stratified_mean_of_means(by_mix_5, confidence=0.90),
                "c2_mi10": stratified_mean_of_means(by_mix_10, confidence=0.90),
                "role": "descriptive (LH-1 C1/C2 shapes, pooled over seeds)",
            },
        }

    primary = cell(spec.CELL_PRIMARY)
    decision = analysis.phase_r_decision(
        primary["h5000_prefix"], primary["h10000"], bool(prefix["pass"])
    )
    decision["cell"] = spec.CELL_PRIMARY
    out: Dict[str, Any] = {
        "cells": {spec.CELL_PRIMARY: primary},
        "decision": decision,
        "candidate_selection": analysis.candidate_selection(primary["h5000_prefix"]),
        "descriptive_complete": bool(include_descriptive),
    }
    if include_descriptive:
        descriptive = cell(spec.CELL_DESCRIPTIVE)
        out["cells"][spec.CELL_DESCRIPTIVE] = descriptive
        out["learning_change"] = analysis.learning_change(
            primary["h5000_prefix"], descriptive["h5000_prefix"]
        )
    return out


def training_exploration(train_root: Optional[Path] = None) -> Dict[str, Any]:
    """Descriptive: each completed training run's exploration filter, per-actor effective
    non-greedy rates and per-mix exposure / hazard (from its ``result.json``), so the summary
    carries the measured training conditions its decision is scoped to (``spec.KILL_SCOPE``)."""
    from research.frp_v3_20261005.train_driver import completed_run_dir

    runs: Dict[str, Any] = {}
    for _arm, seed in spec.RUN_ORDER:
        try:
            result = common.read_json(completed_run_dir(seed, train_root) / "result.json")
        except (OSError, ValueError) as exc:
            runs[f"seed{seed}"] = {"available": False, "reason": repr(exc)}
            continue
        actors = result.get("exploration_by_actor") or []
        try:
            intent = common.read_json(completed_run_dir(seed, train_root) / "intent.json")
        except (OSError, ValueError):
            intent = {}
        runs[f"seed{seed}"] = {
            "available": True,
            "train_commit": (intent.get("git") or {}).get("commit"),
            "train_ratification_sha256": (intent.get("ratification") or {}).get("sha256"),
            "exploration_filter": result.get("exploration_filter"),
            "roster_mode": result.get("roster_mode"),
            "nominal_epsilon": [r.get("nominal_epsilon") for r in actors],
            "effective_nongreedy_rate": [r.get("effective_nongreedy_rate") for r in actors],
            "retained_fraction": (result.get("exploration_merged") or {}).get("retained_fraction"),
            "by_mix": result.get("gate_world_by_mix"),
            "hazard": result.get("gate_world_hazard"),
        }
    commits = sorted(
        {
            r.get("train_commit")
            for r in runs.values()
            if r.get("available") and r.get("train_commit")
        }
    )
    return {"role": "descriptive (decision scope)", "train_commits": commits, "runs": runs}


def merge(args: argparse.Namespace) -> int:
    smoke = args.smoke_frames is not None
    units = build_units(args.smoke_frames)
    settings = phase_settings(args.smoke_frames)
    out = Path(args.out).resolve()
    if out.exists():
        return common.die(f"refusing: {out} exists (create-only)")
    intents = [common.read_json(Path(d) / "intent.json") for d in args.shard_dirs]
    digest = plan_digest(units)
    problems = [str(d) for d, i in zip(args.shard_dirs, intents) if i.get("plan_digest") != digest]
    entries = load_entries(args.shard_dirs)
    expected = {1: set(), 2: set()}
    for unit in units:
        expected[unit.tier] |= set(unit_record_names(unit))
    found = [record_name(e) for e in entries]
    missing = {tier: sorted(names - set(found)) for tier, names in expected.items()}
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
    tier1_complete = not missing[1] and not duplicates and not problems and not sha_problems
    tier2_complete = tier1_complete and not missing[2]
    provenance = shard_provenance(intents, smoke)
    prefix = prefix_identity(entries, DECISION_HEROES)
    prefix_descriptive = prefix_identity(entries, (spec.CELL_DESCRIPTIVE,))
    summary: Dict[str, Any] = {
        "schema": SCHEMA,
        "authority": spec.AUTHORITY,
        "promotion_authorized": False,
        "smoke": smoke,
        "created_utc": common.utc_now(),
        "plan_digest": digest,
        "planned_records": len(expected[1]) + len(expected[2]),
        "planned_records_tier1": len(expected[1]),
        "planned_records_tier2": len(expected[2]),
        "records": len(entries),
        "missing_tier1": missing[1][:50],
        "missing_tier1_count": len(missing[1]),
        "missing_tier2_count": len(missing[2]),
        "duplicates": duplicates,
        "plan_mismatch_shards": problems,
        "hero_sha_problems": sha_problems[:50],
        "tier1_complete": tier1_complete,
        "tier2_complete": tier2_complete,
        "prefix_identity": prefix,
        "prefix_identity_descriptive": prefix_descriptive,
        "provenance": provenance,
        "rules": spec.summary_rules(),
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
        "decision_rule_sha256_readme": spec.decision_rule_sha256(),
        "shard_dirs": [str(d) for d in args.shard_dirs],
    }
    if not smoke:
        summary["training_exploration"] = training_exploration(args.train_root)
    if prefix_descriptive["compared"] and not prefix_descriptive["pass"]:
        summary["descriptive_qualifier"] = (
            "DESCRIPTIVE_PREFIX_CONTROL_FAILED: the M3@30000 H5000 numbers rest on an unverified "
            "prefix (the decision's controls are the incumbent's and M3@60000's)"
        )
    if tier1_complete and (provenance["ok"] or smoke):
        try:
            summary["analysis"] = analyze(
                entries, settings["seeds"], smoke, tier2_complete, prefix=prefix
            )
            selection = summary["analysis"]["candidate_selection"]
            for intent in intents:
                row = (intent.get("heroes") or {}).get(f"{selection['cell']}|s{selection['seed']}")
                if row:
                    selection["checkpoint"] = dict(row)
                    break
        except (ValueError, KeyError) as exc:
            summary["analysis"] = {"error": repr(exc)}
    readme_ok = spec.decision_rule_sha256() == spec.DECISION_RULE_SHA256
    if smoke:
        decision: Dict[str, Any] = {"status": "SMOKE_NO_DECISION"}
    elif not readme_ok:
        decision = {"status": "INVALID_ANALYSIS", "reason": "README decision rule changed"}
    elif not provenance["ok"]:
        decision = {
            "status": "INVALID_ANALYSIS",
            "reason": "the shards do not share one code commit and ratification",
            "problems": provenance["problems"],
        }
    elif not tier1_complete:
        decision = {"status": "INCOMPLETE"}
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


def plan_summary(units: Sequence[Unit], shards: int) -> Dict[str, Any]:
    split = shard_units(units, shards)
    tiers = {}
    for tier in sorted({u.tier for u in units}):
        rows = [u for u in units if u.tier == tier]
        tiers[str(tier)] = {
            "units": len(rows),
            "episodes": sum(len(u.worlds) for u in rows if not u.control),
            "control_episodes": sum(len(u.worlds) for u in rows if u.control),
            "frame_cost": sum(u.cost() for u in rows),
        }
    return {
        "units": len(units),
        "episodes": sum(len(u.worlds) for u in units),
        "plan_digest": plan_digest(units),
        "tiers": tiers,
        "shards": [
            {
                "units": len(s),
                "episodes": sum(len(u.worlds) for u in s),
                "frame_cost": sum(u.cost() for u in s),
                "tier1_frame_cost": sum(u.cost() for u in s if u.tier == spec.TIER_PRIMARY),
            }
            for s in split
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        print(json.dumps(plan_summary(build_units(args.smoke_frames), args.shards), indent=1))
        return 0
    if args.command == "run":
        return run_shard(args)
    return merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
