#!/usr/bin/env python3
"""Read-only paired comparison of the two census arms (frp3-s12+v8 vs champion+v8).

Both arms played the same worlds (domain ``census.DOMAIN``, all three mixes) at H10000. This
reads each arm's shard outputs (episodes, death files, trajectories) and writes
``<root>/compare/compare.json`` (create-only) with, per arm and paired (frp3 - champion):

* mass integral at the exact H5000 prefix and at H10000, survival (alive at 5000 / 10000),
  paired mean deltas with t 95% CIs (descriptive; Tier-1, not gate evidence);
* death cause shares (self / enemy_body / head_on / wall) by horizon window
  (0-5000, 5000-10000) and the v5/v8 census self-death categories and trap classes;
* mass at death, death frame; deaths by body-mass band (hazard per 1000 alive frames in
  bands <300, 300-500, 500-1000, 1000-1500, 1500+), the LH-1 C3 bands;
* mass trajectory (mean mass incl. dead=0 and survivor median at 500-frame checkpoints),
  intake (food per 1000 alive frames), boost fraction, kills, late growth;
* opponent closure (the v8 census ``closure_check`` rule, computed here per arm): self deaths
  whose count-only PNR walk is exact and whose taken action still escaped at ``t`` but had
  no escape at ``t + 1`` in the ``t + 1`` world while the frame-``t`` world still had one;
* no_spacious streak lengths before death (``post_analysis`` rule).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.death_census_frp3_20261006 import census as c  # noqa: E402
from research.trap_horizon_20261001 import diagnose as base  # noqa: E402

ARMS = ("frp3", "champion")
BANDS = ((0, 300), (300, 500), (500, 1000), (1000, 1500), (1500, 10**9))
NO_SPACIOUS = c.REASONS.index("no_spacious")


def t_ci(values: Sequence[float]) -> Optional[Dict[str, float]]:
    vals = np.asarray(list(values), np.float64)
    if vals.size < 2:
        return None
    from src.scripts.eval_stats import t_critical_975

    mean = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(vals.size))
    q = float(t_critical_975(vals.size - 1))
    return {
        "n": int(vals.size),
        "mean": mean,
        "sd": float(vals.std(ddof=1)),
        "lo95": mean - q * se,
        "hi95": mean + q * se,
    }


def load_arm(root: Path, arm: str) -> Dict[str, Any]:
    shards = sorted((root / arm).glob("shard-*"))
    episodes: List[Dict[str, Any]] = []
    deaths: Dict[tuple, Dict[str, Any]] = {}
    traj: Dict[tuple, Dict[str, np.ndarray]] = {}
    windows: Dict[tuple, Path] = {}
    metas: Dict[tuple, Any] = {}
    for shard in shards:
        eps = json.loads((shard / "episodes.json").read_text())
        episodes.extend(eps)
        jobs = json.loads((shard / "jobs.json").read_text())
        meta = jobs[0]["job"][2] if jobs else None
        for path in sorted((shard / "deaths").glob("*.json")):
            d = json.loads(path.read_text())
            key = (d["mix"], int(d["world_seed"]))
            deaths[key] = d
            windows[key] = shard / "windows" / f"{d['mix']}-{d['world_seed']}.npz"
            metas[key] = meta
        for ep in eps:
            key = (ep["mix"], int(ep["world_seed"]))
            with np.load(shard / "trajectories" / f"{ep['mix']}-{ep['world_seed']}.npz") as z:
                traj[key] = {k: z[k] for k in ("alive_post", "mass_post", "alive_pre")}
    return {
        "episodes": episodes,
        "deaths": deaths,
        "traj": traj,
        "windows": windows,
        "metas": metas,
        "shards": [s.name for s in shards],
    }


def closure(death: Mapping[str, Any], window: Path, meta: Any) -> Optional[Dict[str, Any]]:
    walk = death["sensitivity"][base.COUNT_ONLY]["walk"]
    if walk["status"] != "exact" or walk["taken_status"] != base.ESCAPE:
        return None
    with np.load(window) as data:
        snaps = c.unpack_census_window({k: data[k] for k in data.files})
    t = int(walk["pnr_index"])
    world_t, _ = base.world_and_state(snaps[t], meta)
    world_1, state_1 = base.world_and_state(snaps[t + 1], meta)
    res = base.analyze_frame(world_t, state_1, depth=base.DEPTH - 1, criterion=base.COUNT_ONLY)
    need = base.need_for(state_1.length)
    return {
        "escape_in_frame_t_world": any(r.status == base.ESCAPE for r in res.values()),
        "unknown": any(r.status == base.UNKNOWN for r in res.values()),
        "post_move_count_t_world": base.tail_aware_count(world_t, state_1, need),
        "need": need,
        "frames_before_death": walk["frames_before_death"],
    }


def no_spacious_run(window: Path) -> int:
    with np.load(window) as data:
        reasons = np.asarray(data["v8_reason"])
    run = 0
    for code in reasons[::-1]:
        if int(code) != NO_SPACIOUS:
            break
        run += 1
    return run


def band_of(mass: float) -> str:
    for lo, hi in BANDS:
        if lo <= mass < hi:
            return f"{lo}-{hi if hi < 10**9 else 'inf'}"
    return "?"


def arm_summary(data: Mapping[str, Any], horizon: int, with_closure: bool) -> Dict[str, Any]:
    eps = data["episodes"]
    mixes = sorted({e["mix"] for e in eps})

    def by_mix(fn):
        out = {}
        for mix in mixes + ["pooled"]:
            vals = [fn(e) for e in eps if mix == "pooled" or e["mix"] == mix]
            vals = [v for v in vals if v is not None]
            out[mix] = float(np.mean(vals)) if vals else None
        return out

    causes_window: Dict[str, Dict[str, int]] = {"0-5000": {}, "5000-10000": {}, "all": {}}
    for e in eps:
        if not e["died"]:
            continue
        t = e["trajectory"]["death_frame_index"]
        w = "0-5000" if t < c.PREFIX_FRAMES else "5000-10000"
        for key in (w, "all"):
            causes_window[key][e["death_cause"]] = causes_window[key].get(e["death_cause"], 0) + 1
    causes_by_mix: Dict[str, Dict[str, int]] = {}
    for e in eps:
        label = e["death_cause"] if e["died"] else "survived"
        cell = causes_by_mix.setdefault(e["mix"], {})
        cell[label] = cell.get(label, 0) + 1
    # hazard by mass band: alive frames and deaths per band (death attributed to mass at death)
    band_frames: Dict[str, int] = {}
    band_deaths: Dict[str, Dict[str, int]] = {}
    for e in eps:
        tr = data["traj"][(e["mix"], int(e["world_seed"]))]
        alive = tr["alive_post"].astype(bool)
        mass = tr["mass_post"][alive]
        for lo, hi in BANDS:
            key = band_of(lo)
            band_frames[key] = band_frames.get(key, 0) + int(((mass >= lo) & (mass < hi)).sum())
        if e["died"]:
            key = band_of(float(e["mass_at_death"] or 0))
            cell = band_deaths.setdefault(key, {})
            cell[e["death_cause"]] = cell.get(e["death_cause"], 0) + 1
    hazard = {
        key: {
            "alive_frames": frames,
            "deaths": band_deaths.get(key, {}),
            "deaths_per_1000": (
                (1000.0 * sum(band_deaths.get(key, {}).values()) / frames) if frames else None
            ),
            "self_per_1000": (
                (1000.0 * band_deaths.get(key, {}).get("self", 0) / frames) if frames else None
            ),
        }
        for key, frames in band_frames.items()
    }
    # trajectory
    checkpoints = [f for f in c.CHECKPOINT_FRAMES if f <= horizon]
    mean_mass = {}
    survivor_median = {}
    alive_frac = {}
    for f in checkpoints:
        vals = [e["trajectory"]["mass_at"][str(f)] for e in eps]
        mean_mass[str(f)] = float(np.mean(vals))
        live = [v for v in vals if v > 0]
        survivor_median[str(f)] = float(np.median(live)) if live else None
        alive_frac[str(f)] = float(np.mean([v > 0 for v in vals]))
    deaths = [d for d in data["deaths"].values() if "error" not in d]
    self_rows = [d for d in deaths if d["cause"] == "self"]
    out: Dict[str, Any] = {
        "episodes": len(eps),
        "mixes": mixes,
        "mass_integral_h10000": by_mix(lambda e: e["mass_integral"]),
        "mass_integral_h5000_prefix": by_mix(lambda e: e["trajectory"]["mass_integral_prefix"]),
        "alive_at_5000": by_mix(lambda e: float(e["trajectory"]["alive_at_prefix"])),
        "alive_at_10000": by_mix(lambda e: float(not e["died"])),
        "outcomes_by_mix": causes_by_mix,
        "death_causes_by_window": causes_window,
        "mass_at_death": by_mix(lambda e: e["mass_at_death"] if e["died"] else None),
        "mass_at_death_median": (
            float(np.median([e["mass_at_death"] for e in eps if e["died"]]))
            if any(e["died"] for e in eps)
            else None
        ),
        "death_frame_median": (
            float(np.median([e["trajectory"]["death_frame_index"] for e in eps if e["died"]]))
            if any(e["died"] for e in eps)
            else None
        ),
        "hazard_by_mass_band": dict(
            sorted(hazard.items(), key=lambda kv: int(kv[0].split("-")[0]))
        ),
        "mean_mass_incl_dead_at": mean_mass,
        "survivor_median_mass_at": survivor_median,
        "alive_fraction_at": alive_frac,
        "food_per_1000_alive": by_mix(lambda e: e["trajectory"]["food_per_1000_alive"]),
        "net_growth_per_1000_alive": by_mix(lambda e: e["trajectory"]["net_growth_per_1000_alive"]),
        "late_growth_per_frame_survivors": by_mix(
            lambda e: e["trajectory"]["late_growth_per_frame"]
        ),
        "boost_fraction": by_mix(lambda e: e["trajectory"]["boost_fraction"]),
        "mass_lost_while_alive": by_mix(lambda e: e["trajectory"]["mass_lost_while_alive"]),
        "kills": by_mix(lambda e: e["trajectory"]["kills"]),
        "frames_since_food_over_300": by_mix(
            lambda e: e["trajectory"]["frames_since_food_over"]["300"]
        ),
        "veto_changed_per_1000_decisions": by_mix(
            lambda e: (
                1000.0 * e["decision_metrics"]["changed"] / e["decision_metrics"]["decisions"]
                if e["decision_metrics"]["decisions"]
                else None
            )
        ),
        "analysis_errors": [k for k, d in data["deaths"].items() if "error" in d],
        "self": {
            "deaths": len(self_rows),
            "categories": base._tally(d["category"] for d in self_rows),
            "trap_class": base._tally(d["trap_class"] for d in self_rows),
            "enclosed_early": base._tally(d["enclosed_early"] for d in self_rows),
            "fatal_v8_reason": base._tally(d["fatal_v8"]["v8_reason"] for d in self_rows),
            "taken_boost_at_fatal": sum(
                int(d["fatal"]["taken"]) >= base.NUM_DIRECTIONS for d in self_rows
            ),
        },
        "fatal_alternative_avoids_with_escape": {
            cause: sum(
                bool(d["fatal"]["any_legal_alternative_avoids_with_escape"])
                for d in deaths
                if d["cause"] == cause
            )
            for cause in sorted({d["cause"] for d in deaths})
        },
        "fatal_v8_reason_all": base._tally(d["fatal_v8"]["v8_reason"] for d in deaths),
    }
    runs = [no_spacious_run(data["windows"][k]) for k, d in data["deaths"].items()]
    out["no_spacious_run_before_death"] = {
        "median": float(np.median(runs)) if runs else None,
        "share_ge_10": float(np.mean([r >= 10 for r in runs])) if runs else None,
    }
    if with_closure:
        rows = []
        for key, d in data["deaths"].items():
            if "error" in d or d["cause"] != "self":
                continue
            row = closure(d, data["windows"][key], data["metas"][key])
            if row is not None:
                rows.append(row)
        out["closure_check"] = {
            "cases_exact_taken_escape_at_pnr": len(rows),
            "closed_by_world": sum(r["escape_in_frame_t_world"] for r in rows),
            "threshold": sum(
                (not r["escape_in_frame_t_world"]) and r["post_move_count_t_world"] >= r["need"]
                for r in rows
            ),
            "unknown": sum(r["unknown"] for r in rows),
        }
    return out


def paired(a: Mapping[str, Any], b: Mapping[str, Any]) -> Dict[str, Any]:
    ea = {(e["mix"], int(e["world_seed"])): e for e in a["episodes"]}
    eb = {(e["mix"], int(e["world_seed"])): e for e in b["episodes"]}
    if set(ea) != set(eb):
        raise SystemExit("arms do not cover the same worlds")
    keys = sorted(ea)
    mixes = sorted({k[0] for k in keys})
    metrics = {
        "mass_integral_h5000_prefix": lambda e: e["trajectory"]["mass_integral_prefix"],
        "mass_integral_h10000": lambda e: e["mass_integral"],
        "alive_at_5000": lambda e: float(e["trajectory"]["alive_at_prefix"]),
        "alive_at_10000": lambda e: float(not e["died"]),
    }
    out: Dict[str, Any] = {}
    for name, fn in metrics.items():
        out[name] = {
            mix: t_ci([fn(ea[k]) - fn(eb[k]) for k in keys if mix == "pooled" or k[0] == mix])
            for mix in mixes + ["pooled"]
        }
    identical = sum(abs(ea[k]["mass_integral"] - eb[k]["mass_integral"]) < 1e-9 for k in keys)
    out["identical_worlds"] = identical
    # transition table of outcomes (champion -> frp3)
    table: Dict[str, int] = {}
    for k in keys:
        la = ea[k]["death_cause"] if ea[k]["died"] else "survived"
        lb = eb[k]["death_cause"] if eb[k]["died"] else "survived"
        key = f"{lb}->{la}"
        table[key] = table.get(key, 0) + 1
    out["outcome_transitions_champion_to_frp3"] = dict(sorted(table.items()))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else c.DEFAULT_ROOT
    out_path = root / "compare" / "compare.json"
    if out_path.exists():
        print(f"refusing: {out_path} exists", file=sys.stderr)
        return 2
    data = {arm: load_arm(root, arm) for arm in ARMS}
    horizon = int(data["frp3"]["episodes"][0]["trajectory"]["horizon"])
    result = {
        "schema_version": "death-census-frp3/compare/v1",
        "authority": c.AUTHORITY,
        "root": str(root),
        "horizon": horizon,
        "arms": {arm: arm_summary(data[arm], horizon, True) for arm in ARMS},
        "paired_frp3_minus_champion": paired(data["frp3"], data["champion"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=False)
    c.write_new_json(out_path, result)
    print(json.dumps(result["paired_frp3_minus_champion"], indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
