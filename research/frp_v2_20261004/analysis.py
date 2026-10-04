"""FRP-v2 Phase 1 / Phase 2 statistics and pre-declared decision rules (pure functions).

Unit of analysis: the training seed (5 per arm, the single champion parent declared as the
unit). Seed ``k``'s checkpoints play only seed ``k``'s own fresh worlds; the incumbent
(champion + v8(8)) plays the same worlds, so every world gives one paired delta
``candidate - incumbent``. Per seed the effect is the mix-stratified mean of per-mix mean
deltas with variance ``(1/9) sum_m s_m^2 / n_m``; seeds are pooled with DerSimonian-Laird +
Hartung-Knapp (``screen_stats.random_effects_pool``, ``hksj_floor``). One-sided 90% bounds
are the ends of the two-sided 80% interval.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.frp_v2_20261004 import spec

INCUMBENT = "incumbent"
Key = Tuple[str, int, str, int]  # (hero label, seed, mix, world seed)


def index_entries(entries: Iterable[Mapping[str, Any]]) -> Dict[Key, Mapping[str, Any]]:
    """``(hero, seed, mix, world_seed) -> entry``; duplicates raise."""
    out: Dict[Key, Mapping[str, Any]] = {}
    for entry in entries:
        key = (str(entry["hero"]), int(entry["seed"]), str(entry["mix"]), int(entry["world_seed"]))
        if key in out:
            raise ValueError(f"duplicate record {key}")
        out[key] = entry
    return out


def metric(entry: Mapping[str, Any], name: str) -> float:
    """``mi5``/``surv5``: the nested episode's prefix block, else the (H5000) record itself;
    ``mi10``/``surv10``: the full record of a nested episode (one with a prefix block)."""
    if name in ("mi5", "surv5"):
        source = entry.get("prefix_h5000") or entry["record"]
    elif name in ("mi10", "surv10"):
        if entry.get("prefix_h5000") is None:
            raise ValueError("a long-horizon metric needs a nested record (with a prefix block)")
        source = entry["record"]
    else:
        raise ValueError(f"unknown metric {name!r}")
    key = "mass_integral" if name.startswith("mi") else "survival_fraction"
    return float(source[key])


def paired_deltas(
    index: Mapping[Key, Mapping[str, Any]],
    hero: str,
    seed: int,
    mix: str,
    worlds: Sequence[int],
    name: str,
) -> List[float]:
    """``metric(hero) - metric(incumbent)`` per world (missing records raise)."""
    out = []
    for world in worlds:
        cand = index[(hero, int(seed), mix, int(world))]
        base = index[(INCUMBENT, int(seed), mix, int(world))]
        out.append(metric(cand, name) - metric(base, name))
    return out


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values))


def _var(values: Sequence[float]) -> float:
    m = _mean(values)
    return float(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def seed_effect(deltas_by_mix: Mapping[str, Sequence[float]]) -> Tuple[float, float]:
    """Mix-stratified mean of per-mix means and its variance ``(1/M^2) sum s_m^2/n_m``."""
    mixes = list(deltas_by_mix)
    if not mixes or any(len(deltas_by_mix[m]) < 2 for m in mixes):
        raise ValueError("every mix needs >= 2 paired worlds")
    effect = _mean([_mean(deltas_by_mix[m]) for m in mixes])
    variance = sum(_var(deltas_by_mix[m]) / len(deltas_by_mix[m]) for m in mixes) / len(mixes) ** 2
    return effect, variance


def pool_effects(effects: Sequence[float], variances: Sequence[float]) -> Dict[str, Any]:
    """Hartung-Knapp pooled effect with one-sided 90% bounds (``available: False`` if not)."""
    from src.evaluation.screen_stats import random_effects_pool

    base = {"effects": list(effects), "variances": list(variances)}
    try:
        two_80 = random_effects_pool(effects, variances, confidence=1 - 2 * (1 - spec.ONE_SIDED))
        two_90 = random_effects_pool(effects, variances, confidence=0.90)
    except ValueError as exc:
        return {
            **base,
            "available": False,
            "reason": str(exc),
            "mu": _mean(effects) if effects else None,
        }
    return {
        **base,
        "available": True,
        "mu": two_80["mu"],
        "lb90": two_80["ci"][0],
        "ub90": two_80["ci"][1],
        "ci_two_sided_90": two_90["ci"],
        "se": two_80["se"],
        "ci_df": two_80["ci_df"],
        "tau2": two_80["tau2"],
        "i2": two_80["i2"],
        "q": two_80["q"],
        "k": two_80["k"],
        "p_value_two_sided": two_80["p_value"],
        "prediction_interval_80": two_80["prediction_interval"],
    }


def hazard_ratio(
    index: Mapping[Key, Mapping[str, Any]],
    hero: str,
    seeds_worlds: Mapping[int, Mapping[str, Sequence[int]]],
    band: str = "ge500",
) -> Dict[str, Any]:
    """Descriptive big-body hazard: deaths per 1k alive decision frames at mass >= 500."""
    totals = {"cand": [0, 0], "inc": [0, 0]}
    for seed, by_mix in seeds_worlds.items():
        for mix, worlds in by_mix.items():
            for world in worlds:
                for label, who in (("cand", hero), ("inc", INCUMBENT)):
                    stats = index[(who, int(seed), mix, int(world))].get("frame_stats") or {}
                    totals[label][0] += int(sum((stats.get("deaths", {}).get(band) or {}).values()))
                    totals[label][1] += int(sum((stats.get("frames", {}).get(band) or {}).values()))
    (dc, fc), (di, fi) = totals["cand"], totals["inc"]
    out: Dict[str, Any] = {
        "band": band,
        "candidate": {"deaths": dc, "frames": fc, "per_1k": 1000.0 * dc / fc if fc else None},
        "incumbent": {"deaths": di, "frames": fi, "per_1k": 1000.0 * di / fi if fi else None},
        "rate_ratio": None,
        "rate_ratio_ci90": None,
        "role": "descriptive secondary",
    }
    if dc and di and fc and fi:
        ratio = (dc / fc) / (di / fi)
        half = 1.6448536269514722 * math.sqrt(1.0 / dc + 1.0 / di)
        out["rate_ratio"] = ratio
        out["rate_ratio_ci90"] = [ratio * math.exp(-half), ratio * math.exp(half)]
    return out


def cell_summary(
    index: Mapping[Key, Mapping[str, Any]],
    hero_by_seed: Mapping[int, str],
    worlds_by_seed: Mapping[int, Mapping[str, Sequence[int]]],
    mi: str,
    surv: str,
) -> Dict[str, Any]:
    """Per-seed effects, the pooled effect, per-mix survival and paired SDs for one cell."""
    per_seed = []
    effects, variances = [], []
    survival: Dict[str, List[float]] = {}
    all_mass: Dict[str, List[float]] = {}
    for seed in sorted(hero_by_seed):
        hero = hero_by_seed[seed]
        by_mix = {
            mix: paired_deltas(index, hero, seed, mix, worlds, mi)
            for mix, worlds in worlds_by_seed[seed].items()
        }
        effect, variance = seed_effect(by_mix)
        effects.append(effect)
        variances.append(variance)
        per_seed.append(
            {
                "seed": int(seed),
                "hero": hero,
                "effect": effect,
                "variance": variance,
                "per_mix_mean": {m: _mean(d) for m, d in by_mix.items()},
            }
        )
        for mix, worlds in worlds_by_seed[seed].items():
            survival.setdefault(mix, []).extend(paired_deltas(index, hero, seed, mix, worlds, surv))
            all_mass.setdefault(mix, []).extend(by_mix[mix])
    return {
        "metric": mi,
        "per_seed": per_seed,
        "pooled": pool_effects(effects, variances),
        "survival_by_mix": {m: _mean(v) for m, v in survival.items()},
        "paired_sd_by_mix": {m: math.sqrt(_var(v)) for m, v in all_mass.items() if len(v) > 1},
        "mean_delta_by_mix": {m: _mean(v) for m, v in all_mass.items()},
        "n_worlds_by_mix": {m: len(v) for m, v in all_mass.items()},
    }


def learning_slope(effects_by_mark: Mapping[int, Sequence[float]]) -> Dict[str, Any]:
    """Per-seed OLS slope of the seed effect on updates (per 10k updates); one-sided 90% LB.

    ``effects_by_mark[mark][i]`` is seed ``i``'s effect at that mark (same seed order).
    """
    from src.scripts.eval_stats import student_t_isf

    marks = sorted(int(m) for m in effects_by_mark)
    if len(marks) < 2:
        raise ValueError("a slope needs >= 2 marks")
    xs = [m / 10000.0 for m in marks]
    x_mean = _mean(xs)
    sxx = sum((x - x_mean) ** 2 for x in xs)
    n_seeds = len(effects_by_mark[marks[0]])
    slopes = []
    for i in range(n_seeds):
        ys = [float(effects_by_mark[m][i]) for m in marks]
        y_mean = _mean(ys)
        slopes.append(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx)
    mean = _mean(slopes)
    sd = math.sqrt(_var(slopes)) if n_seeds > 1 else float("nan")
    lb = mean - student_t_isf(1.0 - spec.ONE_SIDED, n_seeds - 1) * sd / math.sqrt(n_seeds)
    return {
        "marks": marks,
        "units": "delta mass_integral per 10k learner updates",
        "per_seed_slopes": slopes,
        "mean": mean,
        "sd": sd,
        "lb90": lb,
        "rising": bool(lb > 0.0),
    }


def phase1_decision(cells: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Pre-declared Phase 1 rule: best cell by pooled delta; < +5 -> KILL_FUTILITY."""
    order = [spec.cell_label(a, m) for a, m in spec.CELL_ORDER]
    missing = [label for label in order if label not in cells]
    unavailable = [label for label in order if not cells[label]["pooled"].get("available")]
    destructive = None
    dc = cells.get(spec.cell_label(*spec.DESTRUCTIVE_CELL))
    if dc and dc["pooled"].get("available"):
        destructive = bool(dc["pooled"]["ub90"] < 0.0)
    if missing or unavailable:
        return {
            "status": "INVALID_ANALYSIS",
            "missing_cells": missing,
            "unavailable_cells": unavailable,
            "destructive_label": destructive,
        }
    best = max(order, key=lambda label: (cells[label]["pooled"]["mu"], -order.index(label)))
    mu = cells[best]["pooled"]["mu"]
    return {
        "status": "ADVANCE" if mu >= spec.FUTILITY_DELTA else "KILL_FUTILITY",
        "cell": best,
        "best_pooled_delta": mu,
        "futility_threshold": spec.FUTILITY_DELTA,
        "ranking": sorted(order, key=lambda label: -cells[label]["pooled"]["mu"]),
        "destructive_label": destructive,
        "destructive_rule": "C@60000 one-sided 90% upper bound < 0",
        "scope": spec.KILL_SCOPE,
    }


def phase2_decision(
    mi5: Mapping[str, Any],
    mi10: Mapping[str, Any],
    survival_by_mix: Mapping[str, float],
    slope: Optional[Mapping[str, Any]],
    *,
    allow_extension: bool = True,
) -> Dict[str, Any]:
    """Pre-declared Phase 2 rule: GO-H5000 > GO-L > EXTEND_ONCE > KILL."""
    if not mi5.get("available") or not mi10.get("available"):
        return {"status": "INVALID_ANALYSIS", "reason": "a pooled estimate is unavailable"}
    survival_ok = all(v >= spec.SURVIVAL_FLOOR for v in survival_by_mix.values())
    go_h5000 = bool(mi5["mu"] >= spec.GO_H5000_DELTA and mi5["lb90"] > 0.0 and survival_ok)
    go_l = bool(
        mi10["mu"] >= spec.GO_L_DELTA and mi10["lb90"] > 0.0 and mi5["lb90"] > spec.GO_L_PREFIX_LB
    )
    lo, hi = spec.EXTENSION_BAND
    rising = bool(slope and slope.get("rising"))
    extend = bool(allow_extension and not go_h5000 and not go_l and lo <= mi5["mu"] < hi and rising)
    if go_h5000:
        status = "GO_H5000"
    elif go_l:
        status = "GO_L"
    elif extend:
        status = "EXTEND_ONCE"
    else:
        status = "KILL"
    return {
        "status": status,
        "scope": spec.KILL_SCOPE,
        "go_h5000": go_h5000,
        "go_l": go_l,
        "go_l_note": "GO-L counts only through the reversed (MI10-primary) strict variant (memo B)",
        "extension_eligible": extend,
        "survival_ok": survival_ok,
        "h5000": {"mu": mi5["mu"], "lb90": mi5["lb90"]},
        "h10000": {"mu": mi10["mu"], "lb90": mi10["lb90"]},
        "slope_rising": rising,
    }
