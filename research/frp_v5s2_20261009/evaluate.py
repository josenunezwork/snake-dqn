#!/usr/bin/env python3
"""FRP-v5-S Phase R: replication-style SIMD screen of S@60000 vs C@60000 vs the incumbent.

Tier-1, non-authoritative. Platform per README D7: the Mac (3 shards x 1 slot) unless a pod
addendum is ratified. Engine as FRP-v3/v4/v5-H: ``run_simd_eval(vector61=True,
hero_safety_veto="v8", hero_safety_veto_lambda=8.0, vector61_forward="rowwise")`` on the
promotion-v2-watch-rect world (H10000 digest ``c882e07f...``, H5000 ``d396d3ed...``), strict
balanced rosters (``dev_screen._design_rows``) of 61-D opponents. The incumbent is frp3-s12 +
v8(8). S's 67-D checkpoints run unchanged through the same call: the engine derives the per-row
sight mask from the hero checkpoint's width (``Vector61Runtime`` per-row sight columns); the plan
asserts S cells resolve to 67-D checkpoints and C, I and the champion to 61-D.

* **Worlds.** Seed ``k`` (40..47) gets its own 32 fresh worlds (``apex-frp-v5s2-eval-v1/seed<k>``),
  each played in all three mixes. The incumbent plays all 768 (world, mix) episodes once; S@60000
  and C@60000 of seed k play only seed k's own 96; the champion + v8(8) reference plays seed 40's
  96.
* **Nested H10000 with the exact H5000 prefix**, prefix controls (direct H5000) of the first world
  of each mix: incumbent and champion on seed 40, S@60000 and C@60000 on every seed (tier 1),
  S@30000 and C@30000 on seed 40 (tier 2).
* **Tiers.** 1 = incumbent + S@60000 + C@60000 + champion reference (+ controls): the decision;
  2 = S@30000 and C@30000 (descriptive, optional). The plan (and its digest) always holds both.
* **Shards are world groups**: every hero's unit and every control of one (seed, mix, 8-world
  batch) are in the same shard, so a world's paired episodes run on one machine.
* **Decision.** ``analysis.phase_r_decision`` (README's rule) with the cap 600, the champion
  guard, the S - C Welch contrasts and the pre-declared candidate selection; INVALID_ANALYSIS
  also when the fidelity verdict of the ratified commit is not PASS or any check's, run's or
  shard's horizon switch record differs from the ratified one (``analysis.validity_problems``).

Each shard holds one shared CPU slot at 2 threads; the guard (AC, lid, thermal) gates every unit.
Outputs are create-only. A real shard needs the recorded horizon switch and the loop owner's
ratification of this clean checkout (which binds that switch record).

Usage::

    python -m research.frp_v5s2_20261009.evaluate plan [--shards 3] [--tiers 1]
    python -m research.frp_v5s2_20261009.evaluate run --tiers 1 --shards 3 --shard K \
        --out <root>/phaseR/run-v1/shard-K --deadline-utc <iso>
    python -m research.frp_v5s2_20261009.evaluate merge --run-root <root>/phaseR/run-v1 --out <dir>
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
from typing import (  # noqa: E402
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5s2_20261009 import analysis, common, spec  # noqa: E402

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
# S@30000 / C@30000 controls are reported on their own.
DECISION_HEROES = (
    analysis.INCUMBENT,
    spec.CELL_PRIMARY,
    spec.CELL_CONTROL,
    spec.CELL_CHAMPION,
)
# Per-unit time budgets on a pod (a nested 8-world H10000 unit took ~19 min per cpu3c slot in
# FRP-v3 planning; the Mac numbers above are FRP-v3's).
MIN_UNIT_BUDGET_SECONDS_CLOUD = {spec.H5000: 600.0, spec.H10000: 1500.0}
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
    group: str = ""  # the world group (seed, mix, batch): all of its units share a shard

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
    from research.frp_v5s2_20261009.namespaces import bank, eval_bank

    if smoke:
        return bank(spec.SMOKE_DOMAIN, f"R/seed{int(seed)}", SMOKE_WORLDS_PER_MIX)
    return eval_bank(seed)


# (hero, tier, which seeds it plays): the reference plays only the first seed's worlds.
HEROES = (
    (analysis.INCUMBENT, spec.TIER_PRIMARY, "all"),
    (spec.CELL_PRIMARY, spec.TIER_PRIMARY, "all"),
    (spec.CELL_CONTROL, spec.TIER_PRIMARY, "all"),
    (spec.CELL_CHAMPION, spec.TIER_PRIMARY, "first"),
    (spec.CELL_DESCRIPTIVE, spec.TIER_DESCRIPTIVE, "all"),
    (spec.CELL_CONTROL_DESCRIPTIVE, spec.TIER_DESCRIPTIVE, "all"),
)
# Direct-H5000 prefix controls: (hero, tier, which seeds).
CONTROLS = (
    (analysis.INCUMBENT, spec.TIER_PRIMARY, "first"),
    (spec.CELL_PRIMARY, spec.TIER_PRIMARY, "all"),
    (spec.CELL_CONTROL, spec.TIER_PRIMARY, "all"),
    (spec.CELL_CHAMPION, spec.TIER_PRIMARY, "first"),
    (spec.CELL_DESCRIPTIVE, spec.TIER_DESCRIPTIVE, "first"),
    (spec.CELL_CONTROL_DESCRIPTIVE, spec.TIER_DESCRIPTIVE, "first"),
)
TIERS = (spec.TIER_PRIMARY, spec.TIER_DESCRIPTIVE)


def _group(seed: int, mix: str, start: int) -> str:
    return f"s{int(seed)}|{mix}|{int(start)}"


def build_units(smoke_frames: Optional[int] = None) -> List[Unit]:
    """The full, deterministic unit list of all three tiers (every shard recomputes it)."""
    settings = phase_settings(smoke_frames)
    smoke = smoke_frames is not None
    seeds = list(settings["seeds"])
    first_seed = seeds[0]
    units: List[Unit] = []
    for seed in seeds:
        worlds = seed_bank(seed, smoke)
        for hero, tier, which in HEROES:
            if which == "first" and seed != first_seed:
                continue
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
                            group=_group(seed, mix, start),
                        )
                    )
    for hero, tier, which in CONTROLS:
        for seed in seeds if which == "all" else [first_seed]:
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
                        group=_group(seed, mix, 0),
                    )
                )
    return units


def parse_tiers(value: Any) -> Tuple[int, ...]:
    tiers = tuple(sorted({int(v) for v in str(value).split(",") if str(v).strip()}))
    if not tiers or any(t not in TIERS for t in tiers):
        raise ValueError(f"--tiers must be a subset of {TIERS}, not {value!r}")
    return tiers


def select_tiers(units: Sequence[Unit], tiers: Sequence[int]) -> List[Unit]:
    return [u for u in units if u.tier in set(tiers)]


def shard_units(units: Sequence[Unit], shards: int) -> List[List[Unit]]:
    """World groups balanced greedily by cost (largest first, then group id) over ``shards``;
    a group's units are never split. Inside a shard: tier, then short controls first, then id
    (tier 1 completes first)."""
    groups: Dict[str, List[Unit]] = {}
    for unit in units:
        groups.setdefault(unit.group or unit.unit_id, []).append(unit)
    loads = [0] * int(shards)
    out: List[List[Unit]] = [[] for _ in range(int(shards))]

    def weight(name: str) -> Tuple[int, int, str]:
        rows = groups[name]
        return (min(u.tier for u in rows), -sum(u.cost() for u in rows), name)

    for name in sorted(groups, key=weight):
        k = loads.index(min(loads))
        out[k].extend(groups[name])
        loads[k] += sum(u.cost() for u in groups[name])
    for rows in out:
        rows.sort(key=lambda u: (u.tier, not u.control, u.unit_id))
    return out


def plan_digest(units: Sequence[Unit]) -> str:
    import hashlib

    payload = json.dumps(
        {"study": spec.STUDY_ID, "units": [dataclasses.asdict(u) for u in units]}, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- heroes
def hero_checkpoint(
    label: str,
    seed: int,
    smoke_candidate: Optional[Path] = None,
    train_root: Optional[Path] = None,
) -> Tuple[str, str]:
    """``(path, sha256)`` of one hero (not yet re-hashed)."""
    from research.frp_v5s2_20261009.train_driver import completed_run_dir

    if label == analysis.INCUMBENT:
        return str(spec.incumbent_path()), spec.INCUMBENT_SHA256
    if label == spec.CELL_CHAMPION:
        return str(spec.CHECKPOINT_DIR / spec.CHAMPION[0]), spec.CHAMPION[1]
    if smoke_candidate is not None:
        return str(smoke_candidate), common.sha256_file(smoke_candidate)
    arm, mark = spec.parse_cell(label)
    run = completed_run_dir(seed, train_root, arm=arm)
    result = common.read_json(run / "result.json")
    if result.get("status") != "ok":
        raise ValueError(f"{run} is not a completed run")
    row = result["marks"][str(int(mark))]
    return row["path"], row["sha256"]


def resolve_heroes(
    units: Sequence[Unit],
    smoke_candidate: Optional[Path] = None,
    train_root: Optional[Path] = None,
) -> Dict[Tuple[str, int], Tuple[str, str]]:
    """``(hero label, seed) -> (checkpoint path, sha256)`` for the heroes of ``units``,
    verified (fail closed)."""
    out: Dict[Tuple[str, int], Tuple[str, str]] = {}
    for unit in units:
        key = (unit.hero, int(unit.seed))
        if key not in out:
            out[key] = hero_checkpoint(unit.hero, unit.seed, smoke_candidate, train_root)
    for (label, seed), (path, sha) in out.items():
        if common.sha256_file(path) != sha:
            raise ValueError(f"{label}/seed{seed} checkpoint {path} does not hash to {sha}")
    if smoke_candidate is None:
        problems = hero_width_problems(out)
        if problems:
            raise ValueError(f"hero widths: {problems}")
    return out


def checkpoint_input_size(path: str) -> int:
    """A checkpoint's declared ``input_size`` (top level) and first-layer width (must agree)."""
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    declared = int(blob.get("input_size") or -1)
    weight = (blob.get("dqn_state_dict") or {}).get("feature_layer.0.weight")
    width = -1 if weight is None else int(weight.shape[1])
    if declared != width:
        raise ValueError(f"{path}: input_size {declared} but the first layer is {width} wide")
    return width


def hero_width_problems(
    heroes: Mapping[Tuple[str, int], Tuple[str, str]],
    width_of: Callable[[str], int] = checkpoint_input_size,
) -> List[str]:
    """S cells must resolve to 67-D checkpoints; C cells, the incumbent and the champion to 61-D
    (``spec.HERO_INPUT_SIZES``)."""
    problems = []
    for (label, seed), (path, _sha) in sorted(heroes.items()):
        expected = spec.HERO_INPUT_SIZES[label]
        width = width_of(path)
        if width != expected:
            problems.append(f"{label}/seed{seed}: {path} is {width}-D, expected {expected}-D")
    return problems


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
        if common.podenv.on_cloud():  # a pod stop / deadline does not recover: stop now
            return f"pod guard: {state.get('pod_stop_reasons')}"
        if attempt < GUARD_MAX_BACKOFFS:
            sleep(GUARD_BACKOFF_SECONDS)
    return f"guard: still not ok after {GUARD_MAX_BACKOFFS} backoffs: {state}"


def unit_budget(unit: Unit) -> float:
    table = MIN_UNIT_BUDGET_SECONDS_CLOUD if common.podenv.on_cloud() else MIN_UNIT_BUDGET_SECONDS
    return table.get(unit.horizon, 240.0) * len(unit.worlds) / BATCH_WORLDS


def first_unit_budget(units: Sequence[Unit]) -> float:
    """The smallest per-unit time budget of ``units`` (seconds; 0 when there are none)."""
    budgets = [unit_budget(u) for u in units]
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
        from research.frp_v5s2_20261009.ratify import (
            RatificationError,
            load_ratification,
            ratification_record,
        )
        from research.frp_v5s2_20261009.switch import (
            SwitchError,
            load_switch,
            switch_record,
        )

        try:
            phase_inputs["horizon_switch"] = switch_record(load_switch())
            # load_ratification also refuses a switch record other than the ratified one.
            phase_inputs["ratification"] = ratification_record(load_ratification())
        except (RatificationError, SwitchError) as exc:
            return common.die(f"refusing: {exc}")
    units = build_units(args.smoke_frames)
    digest = plan_digest(units)
    tiers = parse_tiers(args.tiers)
    mine = shard_units(select_tiers(units, tiers), args.shards)[args.shard]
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
        from research.frp_v5s2_20261009.namespaces import load_namespace_report

        report = load_namespace_report()
        for seed in settings["seeds"]:
            if report["banks"][f"eval/seed{seed}"] != seed_bank(seed, False):
                return common.die(f"bank eval/seed{seed} differs from the namespace report")
    try:
        heroes = resolve_heroes(mine, args.smoke_candidate, args.train_root)
    except (OSError, ValueError, KeyError) as exc:
        return common.die(f"refusing: a hero of this shard does not resolve: {exc}")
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
    long_profile = dataclasses.replace(profile, scored_horizon=spec.H10000)
    if long_profile.digest != spec.PROFILE_DIGEST_H10000:
        return common.die("H10000 profile digest differs from LH-1's pinned c882e07f... digest")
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
        "tiers": list(parse_tiers(args.tiers)),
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
            (phase_inputs.get("horizon_switch") or {}).get("sha256"),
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
                "platform": common.podenv.platform_record(),
                "package": common.package_hashes(),
                "guard_at_start": state,
                "argv": sys.argv,
                "deadline_utc": None if deadline is None else deadline.isoformat(),
                "threads": {"torch_intraop": 2, "torch_interop": 1},
                "slots": {
                    "root": os.environ.get(common.podenv.SLOT_ROOT_ENV, str(spec.SLOT_LOCK_ROOT)),
                    "held": 1,
                    "pool": os.environ.get(common.podenv.SLOT_POOL_ENV, spec.SLOT_POOL),
                },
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
                budget = max(unit_budget(unit), 2 * max(walls) if walls else 0.0)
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
                entry.update(
                    {
                        "hero_sha256": sha,
                        "unit_wall_seconds": wall,
                        "platform_cpu": os.environ.get("FRP_V5S2_CPU_MODEL"),
                        "horizon_switch_sha256": (phase_inputs.get("horizon_switch") or {}).get(
                            "sha256"
                        ),
                        "platform_pod": os.environ.get("FRP_V5S2_POD_NAME"),
                    }
                )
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
    switch_sha256: Optional[str] = None,
) -> List[str]:
    """Why a shard's ``--resume`` would mix code: its intent's commit, package hashes,
    ratification and horizon switch record (non-smoke) must be this checkout's (empty = the same
    code)."""
    problems = []
    if (previous.get("git") or {}).get("commit") != commit:
        problems.append(
            f"commit {(previous.get('git') or {}).get('commit')!r} in the intent, {commit!r} now"
        )
    if previous.get("package") != common.package_hashes():
        problems.append("package files differ from the intent's")
    if not smoke and (previous.get("ratification") or {}).get("sha256") != ratification_sha256:
        problems.append("another ratification file than the intent's")
    if not smoke and (previous.get("horizon_switch") or {}).get("sha256") != switch_sha256:
        problems.append("another horizon switch record than the intent's")
    return problems


def shard_provenance(intents: Sequence[Mapping[str, Any]], smoke: bool) -> Dict[str, Any]:
    """Whether every shard ran the same code under the same ratification.

    The merged records are one experiment only if every shard's intent carries the same git
    commit, ratification file, ratified commit (equal to the git commit), package hashes,
    decision-rule hash (the pinned one) and horizon switch record (the ratified one). A smoke
    merge only needs the shards to agree.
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
                "horizon_switch_sha256": (intent.get("horizon_switch") or {}).get("sha256"),
                "ratified_switch_sha256": (
                    (ratification.get("horizon_switch") or {}).get("sha256")
                ),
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
            if not row["horizon_switch_sha256"]:
                problems.append(f"shard {index}: no horizon switch record")
            elif row["horizon_switch_sha256"] != row["ratified_switch_sha256"]:
                problems.append(f"shard {index}: horizon switch record is not the ratified one")
    first = rows[0] if rows else {}
    return {
        "ok": not problems,
        "problems": problems,
        "commit": first.get("commit"),
        "ratification_sha256": first.get("ratification_sha256"),
        "horizon_switch_sha256": first.get("horizon_switch_sha256"),
        "shards": len(rows),
    }


def prefix_identity(
    entries: Sequence[Mapping[str, Any]], heroes: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    """Each control (direct H5000) vs the nested episode's ``prefix_h5000`` block.

    ``heroes`` limits the controls compared (the decision's own: the incumbent, S@60000, C@60000
    and the champion, tier 1; the descriptive S@30000 / C@30000 controls separately)."""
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


# ----------------------------------------------------------------- cap in force (clause 7)
def cap_in_force(intents: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """Clause (7)'s cap: 600 per mix, fixed by the pre-registration (no top-up route)."""
    return {"cap": spec.STRICT_CAP_DEFAULT, "rule": "README clause (7): 600 per mix, fixed"}


# ----------------------------------------------------------------- per-world platform
def per_world_platform(
    entries: Sequence[Mapping[str, Any]], tiers: Sequence[int] = (spec.TIER_PRIMARY,)
) -> Dict[str, Any]:
    """Whether every (seed, mix, world) of ``tiers`` ran on one CPU model (per-world rule)."""
    models: Dict[Tuple[int, str, int], set] = {}
    for e in entries:
        if int(e.get("tier", 0)) in set(tiers):
            key = (int(e["seed"]), str(e["mix"]), int(e["world_seed"]))
            models.setdefault(key, set()).add(str(e.get("platform_cpu")))
    mixed = {f"s{k[0]}|{k[1]}|{k[2]}": sorted(v) for k, v in models.items() if len(v) > 1}
    return {
        "worlds": len(models),
        "cpu_models": sorted({m for v in models.values() for m in v}),
        "worlds_with_several_cpu_models": mixed,
        "pass": not mixed,
    }


# ----------------------------------------------------------------- shard attempts (recovery)
def shard_attempt_dirs(run_root: Path, shard: int, b4: bool = False) -> List[Path]:
    """``shard-K``, ``shard-K.recovery-1``, ... (b4: ``b4-shard-K...``) that exist, in order."""
    base = Path(run_root) / (f"b4-shard-{int(shard)}" if b4 else f"shard-{int(shard)}")
    out = [base] if base.is_dir() else []
    recoveries = []
    for path in Path(run_root).glob(f"{base.name}.recovery-*"):
        tail = path.name.rsplit(".recovery-", 1)[1]
        if path.is_dir() and tail.isdigit():
            recoveries.append((int(tail), path))
    # numeric order; gaps allowed (a failed attempt is pulled to quarantine, not here)
    return out + [path for _n, path in sorted(recoveries)]


def attempt_complete(directory: Path) -> bool:
    """A shard attempt is complete iff its latest shard summary says so and every record of
    its planned units exists (completeness only; outcomes are never looked at)."""
    summaries = sorted(
        Path(directory).glob("shard-summary-*.json"),
        key=lambda p: int(p.stem.rsplit("-", 1)[1]),
    )
    if not summaries or not (Path(directory) / "intent.json").is_file():
        return False
    if not common.read_json(summaries[-1]).get("complete"):
        return False
    intent = common.read_json(Path(directory) / "intent.json")
    units = {u.unit_id: u for u in build_units(intent.get("smoke_frames"))}
    for uid in intent.get("my_units") or []:
        if uid not in units:
            return False
        for name in unit_record_names(units[uid]):
            if not (Path(directory) / "records" / name).is_file():
                return False
    return True


def complete_shard_attempt(run_root: Path, shard: int, b4: bool = False) -> Optional[Path]:
    """Pre-registered recovery rule: the FIRST complete attempt of a shard (original, then
    recovery-1, ...); incomplete attempts are discarded whole (a world group never mixes pods)."""
    for directory in shard_attempt_dirs(run_root, shard, b4):
        if attempt_complete(directory):
            return directory
    return None


def select_shard_dirs(run_root: Path) -> Dict[str, Any]:
    """Every shard index found under ``run_root`` -> its selected attempt (or None)."""
    found: Dict[Tuple[bool, int], None] = {}
    for path in Path(run_root).iterdir() if Path(run_root).is_dir() else []:
        name = path.name.split(".recovery-")[0]
        for prefix, b4 in (("b4-shard-", True), ("shard-", False)):
            if name.startswith(prefix) and name[len(prefix) :].isdigit():
                found[(b4, int(name[len(prefix) :]))] = None
                break
    chosen, missing = [], []
    rows = {}
    for b4, k in sorted(found):
        pick = complete_shard_attempt(run_root, k, b4)
        label = f"{'b4-' if b4 else ''}shard-{k}"
        rows[label] = {
            "attempts": [str(p) for p in shard_attempt_dirs(run_root, k, b4)],
            "selected": None if pick is None else str(pick),
        }
        (chosen if pick is not None else missing).append(str(pick) if pick else label)
    return {"selected": chosen, "without_complete_attempt": missing, "by_shard": rows}


def analyze(
    entries: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    smoke: bool,
    tiers_complete: Mapping[int, bool],
    prefix: Mapping[str, Any],
    cap: int,
) -> Dict[str, Any]:
    """Statistics, the pre-registered decision (S@60000 vs I, S - C contrasts) and the
    descriptive cells."""
    from src.evaluation.screen_stats import stratified_mean_of_means

    index = analysis.index_entries(e for e in entries if not e.get("control"))
    worlds = worlds_by_seed(seeds, smoke)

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
            "hazard_ge1000": analysis.hazard_ratio(
                index, hero_by_seed, worlds, spec.BIG_BANDS_1000
            ),
            "hazard_lt300": analysis.hazard_ratio(index, hero_by_seed, worlds, spec.SMALL_BANDS),
            "early_deaths": analysis.early_deaths(index, hero_by_seed, worlds),
            "early_self_deaths": analysis.early_self_deaths(index, hero_by_seed, worlds),
            "lh1_style": {
                "c1_h5000_prefix": stratified_mean_of_means(by_mix_5, confidence=0.90),
                "c2_mi10": stratified_mean_of_means(by_mix_10, confidence=0.90),
                "role": "descriptive (LH-1 C1/C2 shapes, pooled over seeds)",
            },
        }

    primary = cell(spec.CELL_PRIMARY)
    control = cell(spec.CELL_CONTROL)
    guard = analysis.champion_guard(index, worlds[int(seeds[0])], seed=int(seeds[0]))
    decision = analysis.phase_r_decision(
        primary["h5000_prefix"],
        primary["h10000"],
        bool(prefix["pass"]),
        guard,
        control["h5000_prefix"],
        control["h10000"],
        cap,
    )
    decision["cell"] = spec.CELL_PRIMARY
    decision["control_cell"] = spec.CELL_CONTROL
    if "clauses" in decision:
        decision["clauses"]["c5_prefix_and_mi10"]["controls_of"] = list(DECISION_HEROES)
    out: Dict[str, Any] = {
        "cells": {spec.CELL_PRIMARY: primary, spec.CELL_CONTROL: control},
        "champion_guard": guard,
        "decision": decision,
        "candidate_selection": analysis.candidate_selection(primary["h5000_prefix"]),
        "tiers_complete": {str(k): bool(v) for k, v in tiers_complete.items()},
    }
    if tiers_complete.get(spec.TIER_DESCRIPTIVE):
        descriptive = cell(spec.CELL_DESCRIPTIVE)
        control_descriptive = cell(spec.CELL_CONTROL_DESCRIPTIVE)
        out["cells"][spec.CELL_DESCRIPTIVE] = descriptive
        out["cells"][spec.CELL_CONTROL_DESCRIPTIVE] = control_descriptive
        out["learning_change"] = {
            spec.ARM_S: analysis.learning_change(
                primary["h5000_prefix"], descriptive["h5000_prefix"]
            ),
            spec.ARM_C: analysis.learning_change(
                control["h5000_prefix"], control_descriptive["h5000_prefix"]
            ),
        }
        out["contrasts_at_30000"] = analysis.contrasts(
            descriptive["h5000_prefix"],
            descriptive["h10000"],
            control_descriptive["h5000_prefix"],
            control_descriptive["h10000"],
        )
    return out


def training_exploration(train_root: Optional[Path] = None) -> Dict[str, Any]:
    """Descriptive: each completed training run's exploration, per-mix exposure / hazard and the
    commit it trained at, its runtime horizon contract and TD-target clamp record (both arms)."""
    from research.frp_v5s2_20261009.train_driver import completed_run_dir

    runs: Dict[str, Any] = {}
    for arm, seed in spec.RUN_ORDER:
        key = f"{arm}/seed{seed}"
        try:
            run = completed_run_dir(seed, train_root, arm=arm)
            result = common.read_json(run / "result.json")
        except (OSError, ValueError) as exc:
            runs[key] = {"available": False, "reason": repr(exc)}
            continue
        actors = result.get("exploration_by_actor") or []
        try:
            intent = common.read_json(run / "intent.json")
        except (OSError, ValueError):
            intent = {}
        runs[key] = {
            "available": True,
            "status": result.get("status"),
            "train_commit": (intent.get("git") or {}).get("commit"),
            "train_ratification_sha256": (intent.get("ratification") or {}).get("sha256"),
            "horizon_switch_sha256": (intent.get("horizon_switch") or {}).get("sha256"),
            "marks": {
                k: {"sight_weight_norm_online": (v or {}).get("sight_weight_norm_online")}
                for k, v in (result.get("marks") or {}).items()
            },
            "platform": intent.get("platform"),
            "exploration_filter": result.get("exploration_filter"),
            "roster_mode": result.get("roster_mode"),
            "nominal_epsilon": [r.get("nominal_epsilon") for r in actors],
            "effective_nongreedy_rate": [r.get("effective_nongreedy_rate") for r in actors],
            "retained_fraction": (result.get("exploration_merged") or {}).get("retained_fraction"),
            "by_mix": result.get("gate_world_by_mix"),
            "hazard": result.get("gate_world_hazard"),
            "learner_contract": result.get("learner_contract"),
            "actor_contracts": result.get("actor_contracts"),
            "td_target_clamp_by_mark": {
                k: (v or {}).get("td_target_clamp") for k, v in (result.get("marks") or {}).items()
            },
        }
    commits = sorted(
        {
            r.get("train_commit")
            for r in runs.values()
            if r.get("available") and r.get("train_commit")
        }
    )
    return {
        "role": "descriptive (decision scope); validity reads availability and switch records",
        "train_commits": commits,
        "runs": runs,
        "all_runs_ok": all(r.get("available") and r.get("status") == "ok" for r in runs.values()),
    }


def analysis_validity(
    intents: Sequence[Mapping[str, Any]],
    exploration: Mapping[str, Any],
    fidelity_root: Path = spec.FIDELITY_ROOT,
) -> Dict[str, Any]:
    """README's v5s INVALID_ANALYSIS inputs, read at analysis time (fail closed): the fidelity
    verdict and its match with the ratified inputs, every training run ok, and the horizon switch
    record of every fidelity check, training run and shard against the ratified one (taken from
    the shards' ratification record)."""
    from research.frp_v5s2_20261009.fidelity import fidelity_problems, verdict_snapshot
    from research.frp_v5s2_20261009.namespaces import load_namespace_report
    from research.frp_v5s2_20261009.step0 import load_step0
    from research.frp_v5s2_20261009.switch import load_switch

    ratification = dict((intents[0] if intents else {}).get("ratification") or {})
    ratified_switch = (ratification.get("horizon_switch") or {}).get("sha256")
    shas: Dict[str, Optional[str]] = {}
    for index, intent in enumerate(intents):
        shas[f"shard {index}"] = (intent.get("horizon_switch") or {}).get("sha256")
    for key, run in sorted((exploration.get("runs") or {}).items()):
        shas[f"training run {key}"] = run.get("horizon_switch_sha256")
    try:
        switch_doc = load_switch()
        snapshot = verdict_snapshot(fidelity_root)
        mismatches = fidelity_problems(
            snapshot,
            load_step0(spec.ARM_C, switch_doc),
            load_namespace_report(),
            ratification,
            arm=spec.ARM_S,
            step0_s=load_step0(spec.ARM_S, switch_doc),
            switch_doc=switch_doc,
        )
        status = snapshot["stage0_fidelity"]
        shas["the switch record now"] = switch_doc["sha256"]
    except Exception as exc:  # anything that does not verify makes the analysis invalid
        status, mismatches = None, [f"fidelity / switch inputs do not verify: {exc!r}"]
    problems = analysis.validity_problems(status, mismatches, ratified_switch, shas)
    if not exploration.get("all_runs_ok"):
        problems.append("not every training run is ok")
    return {
        "fidelity_stage0": status,
        "ratified_switch_sha256": ratified_switch,
        "switch_sha256s": shas,
        "problems": problems,
        "ok": not problems,
    }


def merge(args: argparse.Namespace) -> int:
    smoke = args.smoke_frames is not None
    units = build_units(args.smoke_frames)
    settings = phase_settings(args.smoke_frames)
    out = Path(args.out).resolve()
    if out.exists():
        return common.die(f"refusing: {out} exists (create-only)")
    selection = None
    if args.run_root is not None:
        selection = select_shard_dirs(args.run_root)
        args.shard_dirs = [Path(d) for d in selection["selected"]]
    intents = [common.read_json(Path(d) / "intent.json") for d in args.shard_dirs]
    digest = plan_digest(units)
    problems = [str(d) for d, i in zip(args.shard_dirs, intents) if i.get("plan_digest") != digest]
    entries = load_entries(args.shard_dirs)
    expected: Dict[int, set] = {t: set() for t in TIERS}
    for unit in units:
        expected[unit.tier] |= set(unit_record_names(unit))
    found = [record_name(e) for e in entries]
    missing = {tier: sorted(names - set(found)) for tier, names in expected.items()}
    duplicates = sorted({n for n in found if found.count(n) > 1})
    unexpected = sorted(set(found) - set().union(*expected.values()))
    hero_shas: Dict[str, set] = {}
    for intent in intents:
        for key, row in intent.get("heroes", {}).items():
            hero_shas.setdefault(key, set()).add(row["sha256"])
    sha_problems = sorted(k for k, v in hero_shas.items() if len(v) != 1)
    for entry in entries:
        key = f"{entry['hero']}|s{entry['seed']}"
        if hero_shas.get(key) != {entry.get("hero_sha256")}:
            sha_problems.append(f"{record_name(entry)}: hero sha differs from the intents")
    fixed = {f"{analysis.INCUMBENT}|s{s}": spec.INCUMBENT_SHA256 for s in settings["seeds"]} | {
        f"{spec.CELL_CHAMPION}|s{settings['seeds'][0]}": spec.CHAMPION[1]
    }
    for key, sha in fixed.items():
        if key in hero_shas and hero_shas[key] != {sha}:
            sha_problems.append(f"{key}: not the pinned checkpoint {sha[:12]}")
    clean = not duplicates and not problems and not sha_problems and not unexpected
    complete = {t: clean and not missing[t] for t in TIERS}
    complete[spec.TIER_DESCRIPTIVE] = complete[spec.TIER_DESCRIPTIVE] and complete[1]
    provenance = shard_provenance(intents, smoke)
    prefix = prefix_identity(entries, DECISION_HEROES)
    prefix_descriptive = prefix_identity(
        entries, (spec.CELL_DESCRIPTIVE, spec.CELL_CONTROL_DESCRIPTIVE)
    )
    platform_t1 = per_world_platform(entries, (spec.TIER_PRIMARY, spec.TIER_DESCRIPTIVE))
    cap = cap_in_force(intents)
    summary: Dict[str, Any] = {
        "schema": SCHEMA,
        "authority": spec.AUTHORITY,
        "promotion_authorized": False,
        "smoke": smoke,
        "created_utc": common.utc_now(),
        "plan_digest": digest,
        "planned_records_by_tier": {str(t): len(expected[t]) for t in TIERS},
        "records": len(entries),
        "missing_by_tier_count": {str(t): len(missing[t]) for t in TIERS},
        "missing_tier1": missing[1][:50],
        "duplicates": duplicates,
        "unexpected_records": unexpected[:50],
        "plan_mismatch_shards": problems,
        "hero_sha_problems": sha_problems[:50],
        "tiers_complete": {str(t): bool(v) for t, v in complete.items()},
        "tier1_complete": complete[1],
        "prefix_identity": prefix,
        "prefix_identity_descriptive": prefix_descriptive,
        "per_world_platform_tiers_1_2": platform_t1,
        "strict_cap": cap,
        "provenance": provenance,
        "rules": spec.summary_rules(),
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
        "decision_rule_sha256_readme": spec.decision_rule_sha256(),
        "shard_dirs": [str(d) for d in args.shard_dirs],
        "shard_selection": selection,
        "shard_tiers": [i.get("tiers") for i in intents],
        "shard_platforms": [i.get("platform") for i in intents],
    }
    validity: Optional[Dict[str, Any]] = None
    if not smoke:
        summary["training_exploration"] = training_exploration(args.train_root)
        summary["sight_weight_norms"] = analysis.sight_weight_norms(
            summary["training_exploration"]["runs"]
        )
        validity = analysis_validity(intents, summary["training_exploration"])
        summary["validity"] = validity
    if prefix_descriptive["compared"] and not prefix_descriptive["pass"]:
        summary["descriptive_qualifier"] = (
            "DESCRIPTIVE_PREFIX_CONTROL_FAILED: the 30000-mark H5000 numbers rest on an "
            "unverified prefix (the decision's controls are the incumbent's, S@60000's, "
            "C@60000's and the champion reference's)"
        )
    if complete[1] and (provenance["ok"] or smoke):
        try:
            summary["analysis"] = analyze(
                entries, settings["seeds"], smoke, complete, prefix=prefix, cap=int(cap["cap"])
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
    elif validity is not None and not validity["ok"]:
        decision = {
            "status": "INVALID_ANALYSIS",
            "reason": "fidelity verdict / horizon switch / training runs (README validity)",
            "problems": validity["problems"],
        }
    elif not platform_t1["pass"]:
        decision = {
            "status": "INVALID_ANALYSIS",
            "reason": "a tier-1/2 world's paired episodes ran on several CPU models",
            "problems": platform_t1["worlds_with_several_cpu_models"],
        }
    elif not complete[1]:
        decision = {"status": "INCOMPLETE"}
    elif "decision" not in summary.get("analysis", {}):
        decision = {"status": "INVALID_ANALYSIS"}
    else:
        decision = summary["analysis"]["decision"]
    summary["decision"] = decision
    out.mkdir(parents=True)
    common.write_new_json(out / "summary.json", summary)
    print(json.dumps({"decision": decision.get("status"), "summary": str(out / "summary.json")}))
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
        if name in ("run", "plan"):
            p.add_argument("--shards", type=int, default=spec.EVAL_SHARDS)
            p.add_argument("--tiers", default="1")
        if name == "run":
            p.add_argument("--shard", type=int, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--deadline-utc", type=_utc, default=None)
            p.add_argument("--resume", action="store_true", help="continue this shard's dir")
        if name == "merge":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--shard-dirs", type=Path, nargs="+")
            group.add_argument(
                "--run-root",
                type=Path,
                help="select the first complete attempt of every shard under it (recovery rule)",
            )
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.smoke_frames is None) != (args.smoke_candidate is None):
        parser.error("--smoke-frames and --smoke-candidate go together (plumbing smoke)")
    if args.command in ("run", "plan"):
        try:
            parse_tiers(args.tiers)
        except ValueError as exc:
            parser.error(str(exc))
        if args.shards < 1:
            parser.error("--shards must be >= 1")
    if args.command == "run" and not 0 <= args.shard < args.shards:
        parser.error("--shard must be in [0, --shards)")
    return args


def plan_summary(units: Sequence[Unit], shards: int, tiers: Sequence[int]) -> Dict[str, Any]:
    selected = select_tiers(units, tiers)
    split = shard_units(selected, shards)
    by_tier = {}
    for tier in TIERS:
        rows = [u for u in units if u.tier == tier]
        by_tier[str(tier)] = {
            "units": len(rows),
            "episodes": sum(len(u.worlds) for u in rows if not u.control),
            "control_episodes": sum(len(u.worlds) for u in rows if u.control),
            "frame_cost": sum(u.cost() for u in rows),
        }
    return {
        "units": len(units),
        "episodes": sum(len(u.worlds) for u in units),
        "plan_digest": plan_digest(units),
        "tiers": by_tier,
        "selected_tiers": list(tiers),
        "hero_input_sizes": {
            hero: spec.HERO_INPUT_SIZES[hero] for hero in sorted({u.hero for u in units})
        },
        "hero_width_rule": "S cells resolve to 67-D checkpoints, C / incumbent / champion to 61-D "
        "(asserted by every shard before its first unit)",
        "world_groups": len({u.group for u in selected}),
        "shards": [
            {
                "units": len(s),
                "groups": len({u.group for u in s}),
                "episodes": sum(len(u.worlds) for u in s),
                "frame_cost": sum(u.cost() for u in s),
            }
            for s in split
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        units = build_units(args.smoke_frames)
        print(json.dumps(plan_summary(units, args.shards, parse_tiers(args.tiers)), indent=1))
        return 0
    if args.command == "run":
        return run_shard(args)
    return merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
