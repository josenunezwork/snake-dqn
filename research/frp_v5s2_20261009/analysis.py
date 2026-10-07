"""FRP-v5-S Phase R statistics and the pre-registered decision rule (pure functions).

Unit of analysis: the training seed (8 per arm, seeds 40-47; the single frp3-s12 parent is the
declared unit). Seed ``k``'s S and C checkpoints play only seed ``k``'s own fresh worlds; the
incumbent (frp3-s12 + v8(8)) plays the same worlds, so every (world, mix) gives one paired delta
``cell - incumbent``. Per seed the effect is the mix-stratified mean of per-mix mean deltas with
variance ``(1/9) sum_m s_m^2 / n_m``; seeds are pooled with DerSimonian-Laird + Hartung-Knapp
(``screen_stats.random_effects_pool``), exactly as FRP-v3/v4/v5-H. One-sided 90% bounds are the
ends of the two-sided 80% interval.

The decision rule is README's (FRP-v5-H's rule with S in place of H5, sha256-pinned in ``spec``;
D6: 8 seeds, ">= 6 of 8"): precedence INCOMPLETE / INVALID_ANALYSIS > GO-S > GO-S_RECIPE > KILL-S >
PARTIAL. GO-S needs S@60000 vs I clauses (1)-(7) (with the champion reference on seed 40) and (8)
attribution (S - C contrast points >= 0 at H5000 and > 0 at MI10). The S - C contrasts are
two-sample (8 S seed effects vs 8 C seed effects, each vs I on its own worlds) with a Welch t
interval; KILL-S uses their one-sided 90% upper bounds (< +25 at H5000 AND < +40 at MI10).
:func:`validity_problems` adds README's INVALID_ANALYSIS conditions (fidelity verdict of the
ratified commit, horizon switch record in every check, run and shard).
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.frp_v5s2_20261009 import spec

INCUMBENT = "incumbent"
Key = Tuple[str, int, str, int]  # (hero label, seed, mix, world seed)


# ----------------------------------------------------------------- records and deltas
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
    """``mi5``/``surv5``: the nested episode's prefix block, else the record of a direct H5000
    episode (a record of any other horizon without a prefix block raises: it would be read at
    the wrong horizon); ``mi10``/``surv10``: the full record of a nested episode (one with a
    prefix block)."""
    if name in ("mi5", "surv5"):
        if entry.get("prefix_h5000") is not None:
            source = entry["prefix_h5000"]
        elif int(entry.get("horizon", 0)) == spec.H5000:
            source = entry["record"]
        else:
            raise ValueError(
                "an H5000 metric needs a nested record's prefix block or a direct H5000 record"
            )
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
    baseline: str = INCUMBENT,
) -> List[float]:
    """``metric(hero) - metric(baseline)`` per world (missing records raise)."""
    out = []
    for world in worlds:
        cand = index[(hero, int(seed), mix, int(world))]
        base = index[(baseline, int(seed), mix, int(world))]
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


def seed_lower_bound(deltas_by_mix: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
    """One seed's pooled-world effect with its one-sided 90% lower bound (the candidate
    selection statistic): ``stratified_mean_of_means`` at two-sided 80% confidence."""
    from src.evaluation.screen_stats import stratified_mean_of_means

    row = stratified_mean_of_means(
        {m: list(v) for m, v in deltas_by_mix.items()}, confidence=spec.SELECTION_CONFIDENCE
    )
    return {
        "mean_of_means": row["mean_of_means"],
        "lb90": row["ci"][0],
        "ci_two_sided_80": row["ci"],
        "df": row["df"],
        "se": row["se"],
    }


# ----------------------------------------------------------------- cell summaries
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
    mix_effects: Dict[str, List[float]] = {}
    mix_variances: Dict[str, List[float]] = {}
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
                "own_world_bound": seed_lower_bound(by_mix),
            }
        )
        for mix, worlds in worlds_by_seed[seed].items():
            survival.setdefault(mix, []).extend(paired_deltas(index, hero, seed, mix, worlds, surv))
            all_mass.setdefault(mix, []).extend(by_mix[mix])
            mix_effects.setdefault(mix, []).append(_mean(by_mix[mix]))
            mix_variances.setdefault(mix, []).append(_var(by_mix[mix]) / len(by_mix[mix]))
    return {
        "metric": mi,
        "per_seed": per_seed,
        "pooled": pool_effects(effects, variances),
        "pooled_by_mix": {
            mix: pool_effects(mix_effects[mix], mix_variances[mix]) for mix in sorted(mix_effects)
        },
        "positive_seeds": sum(1 for row in per_seed if row["effect"] > 0.0),
        "survival_by_mix": {m: _mean(v) for m, v in survival.items()},
        "paired_sd_by_mix": {m: math.sqrt(_var(v)) for m, v in all_mass.items() if len(v) > 1},
        "mean_delta_by_mix": {m: _mean(v) for m, v in all_mass.items()},
        "n_worlds_by_mix": {m: len(v) for m, v in all_mass.items()},
    }


# ----------------------------------------------------------------- big-body hazard (descriptive)
def mh_rate_ratio(strata: Sequence[Sequence[float]], confidence: float = 0.95) -> Dict[str, Any]:
    """Mantel-Haenszel rate ratio (candidate / baseline) of events per unit exposure.

    ``strata`` rows are ``(events_c, exposure_c, events_b, exposure_b)``. With
    ``T = N1 + N0`` (Rothman & Greenland, person-time data)::

        RR_MH = sum a N0 / T  /  sum b N1 / T
        Var(log RR_MH) = sum (a + b) N1 N0 / T^2 / (R S)        (Greenland-Robins 1985)

    ``R`` and ``S`` are the numerator and denominator sums. Only strata with exposure in both arms
    contribute. The CI is the two-sided Wald interval on the log scale. The same formulas as
    ``screen_stats.mh_rate_ratio`` of the LH-1 branch (checked against hand values in the tests).
    """
    r_sum = s_sum = p_sum = 0.0
    a_all = b_all = n1_all = n0_all = 0.0
    a_use = b_use = n1_use = n0_use = 0.0
    usable = informative = 0
    for a, n1, b, n0 in strata:
        a, n1, b, n0 = float(a), float(n1), float(b), float(n0)
        if min(a, n1, b, n0) < 0 or not all(map(math.isfinite, (a, n1, b, n0))):
            raise ValueError("strata must be finite and non-negative")
        a_all, n1_all, b_all, n0_all = a_all + a, n1_all + n1, b_all + b, n0_all + n0
        if n1 > 0.0 and n0 > 0.0:
            total = n1 + n0
            usable += 1
            informative += int(a + b > 0.0)
            r_sum += a * n0 / total
            s_sum += b * n1 / total
            p_sum += (a + b) * n1 * n0 / total**2
            a_use, n1_use, b_use, n0_use = a_use + a, n1_use + n1, b_use + b, n0_use + n0
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    out: Dict[str, Any] = {
        "rate_ratio": None,
        "ci": None,
        "se_log": None,
        "confidence": confidence,
        "estimable": False,
        "reason": None,
        "lower_above_one": False,
        "upper_below_one": False,
        "strata": len(strata),
        "strata_usable": usable,
        "strata_informative": informative,
        "events_candidate": a_use,
        "events_baseline": b_use,
        "exposure_candidate": n1_use,
        "exposure_baseline": n0_use,
        "events_candidate_all": a_all,
        "events_baseline_all": b_all,
        "exposure_candidate_all": n1_all,
        "exposure_baseline_all": n0_all,
        "crude_rate_candidate_per_1k": 1000.0 * a_use / n1_use if n1_use else None,
        "crude_rate_baseline_per_1k": 1000.0 * b_use / n0_use if n0_use else None,
    }
    if r_sum > 0.0 and s_sum > 0.0:
        ratio = r_sum / s_sum
        se = math.sqrt(p_sum / (r_sum * s_sum))
        ci = [math.exp(math.log(ratio) - z * se), math.exp(math.log(ratio) + z * se)]
        out.update(
            {
                "rate_ratio": ratio,
                "se_log": se,
                "ci": ci,
                "estimable": True,
                "lower_above_one": bool(ci[0] > 1.0),
                "upper_below_one": bool(ci[1] < 1.0),
            }
        )
    elif r_sum == 0.0 and s_sum == 0.0:
        out["reason"] = "no events in usable strata"
    elif s_sum == 0.0:
        out["rate_ratio"] = math.inf
        out["reason"] = "baseline has no events in usable strata"
    else:
        out["rate_ratio"] = 0.0
        out["reason"] = "candidate has no events in usable strata"
    return out


def hazard_table(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """An entry's hazard table (``exposure`` / ``deaths`` by band and window)."""
    table = (entry.get("frame_stats") or {}).get("hazard")
    if not table:
        raise ValueError("record has no hazard table (re-run with the v3 frame observer)")
    return table


def paired_strata(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    bands: Sequence[str],
) -> List[Tuple[int, int, int, int]]:
    """One world's strata, one per band x window (``(events_c, exposure_c, events_b, exp_b)``)."""
    rows = []
    for band in bands:
        for window in spec.HAZARD_WINDOWS:
            rows.append(
                (
                    int(candidate["deaths"][band][window]),
                    int(candidate["exposure"][band][window]),
                    int(baseline["deaths"][band][window]),
                    int(baseline["exposure"][band][window]),
                )
            )
    return rows


def hazard_ratio(
    index: Mapping[Key, Mapping[str, Any]],
    hero_by_seed: Mapping[int, str],
    worlds_by_seed: Mapping[int, Mapping[str, Sequence[int]]],
    bands: Sequence[str] = spec.BIG_BANDS_300,
) -> Dict[str, Any]:
    """Descriptive big-body hazard: the MH death-rate ratio candidate / incumbent over strata
    seed x mix x world x band x window, pooled, by mix and by seed (95% Greenland-Robins CIs)."""
    pooled: List[Tuple[int, int, int, int]] = []
    by_mix: Dict[str, List[Tuple[int, int, int, int]]] = {}
    by_seed: Dict[int, List[Tuple[int, int, int, int]]] = {}
    for seed, mixes in worlds_by_seed.items():
        hero = hero_by_seed[seed]
        for mix, worlds in mixes.items():
            for world in worlds:
                cand = hazard_table(index[(hero, int(seed), mix, int(world))])
                base = hazard_table(index[(INCUMBENT, int(seed), mix, int(world))])
                rows = paired_strata(cand, base, bands)
                pooled.extend(rows)
                by_mix.setdefault(mix, []).extend(rows)
                by_seed.setdefault(int(seed), []).extend(rows)
    return {
        "bands": list(bands),
        "windows": list(spec.HAZARD_WINDOWS),
        "split_frame": spec.HAZARD_SPLIT,
        "pooled": mh_rate_ratio(pooled),
        "by_mix": {m: mh_rate_ratio(rows) for m, rows in sorted(by_mix.items())},
        "by_seed": {str(s): mh_rate_ratio(rows) for s, rows in sorted(by_seed.items())},
        "role": "descriptive (LH-1's C3 shape; not part of the decision rule)",
    }


# ----------------------------------------------------------------- clause (6): champion guard
def champion_guard(
    index: Mapping[Key, Mapping[str, Any]],
    worlds: Mapping[str, Sequence[int]],
    hero: str = spec.CELL_PRIMARY,
    seed: int = spec.REFERENCE_SEED,
) -> Dict[str, Any]:
    """S@60000 (seed 40) - champion + v8(8) on seed 40's 96 (world, mix) episodes: the
    mix-stratified H5000 effect (clause 6's "pooled H5000 delta point") and the scripted survival
    delta point (mean over the 32 scripted worlds)."""
    by_mix = {
        m: paired_deltas(index, hero, seed, m, worlds[m], "mi5", baseline=spec.CELL_CHAMPION)
        for m in spec.MIXES
    }
    effect, variance = seed_effect(by_mix)
    survival = {
        m: _mean(
            paired_deltas(index, hero, seed, m, worlds[m], "surv5", baseline=spec.CELL_CHAMPION)
        )
        for m in spec.MIXES
    }
    mi10 = {
        m: paired_deltas(index, hero, seed, m, worlds[m], "mi10", baseline=spec.CELL_CHAMPION)
        for m in spec.MIXES
    }
    return {
        "hero": hero,
        "baseline": spec.CELL_CHAMPION,
        "seed": int(seed),
        "h5000_effect": effect,
        "h5000_variance": variance,
        "per_mix_mean": {m: _mean(v) for m, v in by_mix.items()},
        "survival_by_mix": survival,
        "h10000_effect": seed_effect(mi10)[0],
        "n_worlds_by_mix": {m: len(v) for m, v in by_mix.items()},
    }


# ----------------------------------------------------------------- clause (7): gate feasibility
def _n_need(n: int, sd: float, mde: float) -> float:
    from src.scripts.eval_stats import student_t_isf

    per_mix_alpha = 0.05 / len(spec.MIXES)
    return ((student_t_isf(per_mix_alpha, n - 1) + student_t_isf(1 - 0.90, n - 1)) * sd / mde) ** 2


def n_fixed(sd: float, mde: float, limit: int = 1_000_000) -> Optional[int]:
    """``research/frp3_strict_20261005/preregistration.py::n_fixed`` (smallest n >= 2 with
    ``n >= ((t_{1-0.05/3, n-1} + t_{0.90, n-1}) sd / mde)^2``), by bisection (the condition is
    monotone in n); ``None`` when ``mde <= 0`` or n would exceed ``limit``. A test checks it
    against the strict package's linear search."""
    sd, mde = float(sd), float(mde)
    if not (math.isfinite(sd) and math.isfinite(mde)) or mde <= 0.0 or sd < 0.0:
        return None
    if sd == 0.0 or 2 >= _n_need(2, sd, mde):
        return 2
    lo, hi = 2, 4
    while hi < _n_need(hi, sd, mde):
        lo, hi = hi, hi * 2
        if hi > limit:
            return None
    while hi - lo > 1:  # invariant: lo fails, hi passes
        mid = (lo + hi) // 2
        if mid >= _n_need(mid, sd, mde):
            hi = mid
        else:
            lo = mid
    return hi


def gate_feasibility(mi5: Mapping[str, Any], cap: int) -> Dict[str, Any]:
    """Clause (7): ``SD*`` = max over mixes of the paired per-world H5000 SD (all seeds pooled),
    ``MDE*`` = max(HK one-sided 90% LB, 0.6 x pooled point), ``N_max = ceil(1.02 n_fixed)``."""
    pooled = mi5["pooled"]
    sds = dict(mi5["paired_sd_by_mix"])
    sd_star = max(sds.values()) if sds else float("nan")
    lb, mu = float(pooled["lb90"]), float(pooled["mu"])
    mde_star = max(lb, spec.WINNERS_CURSE_SHRINK * mu)
    nf = n_fixed(sd_star, mde_star)
    n_max = None if nf is None else int(math.ceil(spec.SEQUENTIAL_INFLATION * nf - 1e-9))
    return {
        "sd_by_mix": sds,
        "sd_star": sd_star,
        "binding_mix": max(sds, key=sds.get) if sds else None,
        "mde_star": mde_star,
        "mde_lb_route": lb,
        "mde_shrink_route": spec.WINNERS_CURSE_SHRINK * mu,
        "n_fixed": nf,
        "n_max": n_max,
        "cap": int(cap),
        "pass": bool(n_max is not None and n_max <= int(cap)),
        "rule": "N_max = ceil(1.02 x n_fixed(SD*, MDE*)) <= cap in force; n_fixed = frp3 strict "
        "preregistration's (per-mix one-sided alpha 0.05/3, 90% power, Student t); MDE* <= 0 "
        "is infeasible",
    }


# ----------------------------------------------------------------- S - C contrasts (Welch)
def welch_contrast(first: Sequence[float], second: Sequence[float]) -> Dict[str, Any]:
    """Two-sample contrast ``mean(first) - mean(second)`` with a Welch-Satterthwaite t interval;
    ``lb90`` / ``ub90`` are the ends of the two-sided 80% interval (one-sided 90% bounds)."""
    from src.scripts.eval_stats import student_t_isf

    a, b = [float(v) for v in first], [float(v) for v in second]
    if len(a) < 2 or len(b) < 2:
        return {"available": False, "reason": "each arm needs >= 2 seed effects"}
    va, vb = _var(a) / len(a), _var(b) / len(b)
    point = _mean(a) - _mean(b)
    se = math.sqrt(va + vb)
    out: Dict[str, Any] = {
        "available": True,
        "point": point,
        "mean_first": _mean(a),
        "mean_second": _mean(b),
        "n_first": len(a),
        "n_second": len(b),
        "se": se,
    }
    if se == 0.0:
        out.update({"df": None, "t": None, "lb90": point, "ub90": point})
        return out
    df = (va + vb) ** 2 / (
        (va**2 / (len(a) - 1) if va > 0 else 0.0) + (vb**2 / (len(b) - 1) if vb > 0 else 0.0)
    )
    t = student_t_isf(1.0 - spec.ONE_SIDED, df)
    out.update({"df": df, "t": t, "lb90": point - t * se, "ub90": point + t * se})
    return out


def paired_by_seed_contrast(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> Optional[Dict[str, Any]]:
    """Descriptive only (README): the per-seed difference of two cells' seed effects."""
    a = {int(r["seed"]): float(r["effect"]) for r in first["per_seed"]}
    b = {int(r["seed"]): float(r["effect"]) for r in second["per_seed"]}
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    diffs = [a[s] - b[s] for s in seeds]
    from src.scripts.eval_stats import student_t_isf

    se = math.sqrt(_var(diffs) / len(diffs))
    t = student_t_isf(1.0 - spec.ONE_SIDED, len(diffs) - 1)
    return {
        "per_seed": {str(s): d for s, d in zip(seeds, diffs)},
        "mean": _mean(diffs),
        "se": se,
        "lb90": _mean(diffs) - t * se,
        "ub90": _mean(diffs) + t * se,
        "role": "descriptive only (pairing by seed is not decided on)",
    }


def contrasts(
    mi5_s: Mapping[str, Any],
    mi10_s: Mapping[str, Any],
    mi5_c: Mapping[str, Any],
    mi10_c: Mapping[str, Any],
) -> Dict[str, Any]:
    """The S - C Welch contrasts at H5000 and MI10 (plus the descriptive paired view)."""

    def effects(cell: Mapping[str, Any]) -> List[float]:
        return [float(r["effect"]) for r in sorted(cell["per_seed"], key=lambda r: r["seed"])]

    return {
        "h5000": welch_contrast(effects(mi5_s), effects(mi5_c)),
        "mi10": welch_contrast(effects(mi10_s), effects(mi10_c)),
        "paired_by_seed_h5000": paired_by_seed_contrast(mi5_s, mi5_c),
        "paired_by_seed_mi10": paired_by_seed_contrast(mi10_s, mi10_c),
    }


# ----------------------------------------------------------------- the decision rule
def _survival_ok(delta: float, floor: float = spec.SURVIVAL_FLOOR) -> bool:
    """``delta >= floor`` with ``spec.SURVIVAL_TOLERANCE`` of slack (decimal floors)."""
    return bool(float(delta) >= float(floor) - spec.SURVIVAL_TOLERANCE)


def phase_r_decision(
    mi5: Mapping[str, Any],
    mi10: Mapping[str, Any],
    prefix_identity_pass: bool,
    guard: Mapping[str, Any],
    mi5_c: Mapping[str, Any],
    mi10_c: Mapping[str, Any],
    cap: int = spec.STRICT_CAP_DEFAULT,
) -> Dict[str, Any]:
    """The pre-registered rule (README, sha256-pinned): GO-S / GO-S_RECIPE / KILL-S / PARTIAL.

    ``mi5`` / ``mi10`` are :func:`cell_summary` blocks of S@60000 vs I, ``mi5_c`` / ``mi10_c``
    those of C@60000 vs I, ``guard`` is :func:`champion_guard`'s block (S@60000 seed 40 vs the
    champion reference), ``cap`` the strict cap in force (600 per mix)."""
    pooled5, pooled10 = mi5["pooled"], mi10["pooled"]
    if not pooled5.get("available") or not pooled10.get("available"):
        return {"status": "INVALID_ANALYSIS", "reason": "a pooled estimate is unavailable"}
    if int(cap) not in spec.STRICT_CAPS:
        return {"status": "INVALID_ANALYSIS", "reason": f"cap {cap} is not a pre-registered cap"}
    for name, cell in (
        ("S H5000", mi5),
        ("S MI10", mi10),
        ("C H5000", mi5_c),
        ("C MI10", mi10_c),
    ):
        seeds = sorted(int(r["seed"]) for r in cell["per_seed"])
        if seeds != sorted(spec.SEEDS):
            return {"status": "INVALID_ANALYSIS", "reason": f"{name} seeds {seeds} != {spec.SEEDS}"}
    survival = mi5["survival_by_mix"]
    mean_by_mix = mi5["mean_delta_by_mix"]
    missing = [m for m in spec.MIXES if m not in survival or m not in mean_by_mix]
    if missing:
        return {"status": "INVALID_ANALYSIS", "reason": f"mixes missing: {missing}"}
    contrast = contrasts(mi5, mi10, mi5_c, mi10_c)
    c5, c10 = contrast["h5000"], contrast["mi10"]
    if not c5.get("available") or not c10.get("available"):
        return {"status": "INVALID_ANALYSIS", "reason": "an S - C contrast is unavailable"}
    positive = int(mi5["positive_seeds"])
    seeds = len(mi5["per_seed"])
    feasibility = gate_feasibility(mi5, cap)
    scripted_survival_ok = _survival_ok(survival["scripted"])
    c2_pass = bool(mean_by_mix["scripted"] >= spec.SCRIPTED_MEAN_FLOOR and scripted_survival_ok)
    c3_pass = bool(_survival_ok(survival["frozen"]) and _survival_ok(survival["mixed"]))
    c6_pass = bool(
        guard["h5000_effect"] > spec.CHAMPION_GUARD_DELTA
        and _survival_ok(
            guard["survival_by_mix"]["scripted"], spec.CHAMPION_GUARD_SCRIPTED_SURVIVAL
        )
    )
    clauses = {
        "c1_pooled_h5000": {
            "rule": f"pooled H5000 delta point >= +{spec.GO_POOLED_DELTA:g} AND HK one-sided 90% "
            "lower bound > 0",
            "mu": pooled5["mu"],
            "lb90": pooled5["lb90"],
            "pass": bool(pooled5["mu"] >= spec.GO_POOLED_DELTA and pooled5["lb90"] > 0.0),
        },
        "c2_scripted": {
            "rule": f"scripted H5000 mean delta >= {spec.SCRIPTED_MEAN_FLOOR:g} AND scripted "
            f"survival delta >= {spec.SURVIVAL_FLOOR:g}",
            "mean_delta": mean_by_mix["scripted"],
            "survival_delta": survival["scripted"],
            "pass": c2_pass,
        },
        "c3_frozen_mixed_survival": {
            "rule": f"frozen and mixed survival delta >= {spec.SURVIVAL_FLOOR:g}",
            "frozen": survival["frozen"],
            "mixed": survival["mixed"],
            "pass": c3_pass,
        },
        "c4_positive_seeds": {
            "rule": f">= {spec.MIN_POSITIVE_SEEDS} of {len(spec.SEEDS)} seeds with positive H5000 "
            "effect (README 8-seed mapping of '>= 4 of 5')",
            "positive": positive,
            "seeds": seeds,
            "pass": bool(positive >= spec.MIN_POSITIVE_SEEDS and seeds == len(spec.SEEDS)),
        },
        "c5_prefix_and_mi10": {
            "rule": "all H5000-prefix identity controls pass AND pooled MI10 delta point >= "
            f"+{spec.GO_MI10_DELTA:g}",
            "prefix_identity_pass": bool(prefix_identity_pass),
            "mi10_mu": pooled10["mu"],
            "mi10_lb90": pooled10["lb90"],
            "pass": bool(prefix_identity_pass and pooled10["mu"] >= spec.GO_MI10_DELTA),
        },
        "c6_champion_guard": {
            "rule": "S - champion pooled H5000 delta point > 0 AND scripted survival delta "
            f"point >= {spec.CHAMPION_GUARD_SCRIPTED_SURVIVAL:g} (seed "
            f"{spec.REFERENCE_SEED}'s 96 episodes)",
            "h5000_effect": guard["h5000_effect"],
            "scripted_survival_delta": guard["survival_by_mix"]["scripted"],
            "pass": c6_pass,
        },
        "c7_gate_feasibility": {
            "rule": "N_max (FRP-v4 section 5 formula, SD* and MDE* from this cell) <= 600/mix",
            **feasibility,
        },
        "c8_attribution": {
            "rule": "the S - C contrast points are >= 0 at H5000 AND > 0 at MI10",
            "h5000_point": c5["point"],
            "mi10_point": c10["point"],
            "pass": bool(
                c5["point"] >= spec.ATTRIBUTION_H5000_FLOOR
                and c10["point"] > spec.ATTRIBUTION_MI10_FLOOR
            ),
        },
    }
    failed = [name for name, row in clauses.items() if not row["pass"]]
    recipe = {
        "rule": "not GO-S AND S - C contrast points MI10 >= +20 AND H5000 >= 0, AND S's clauses "
        "(2), (3), (5-controls) and (6) hold",
        "mi10_point": c10["point"],
        "h5000_point": c5["point"],
        "c2": c2_pass,
        "c3": c3_pass,
        "c5_controls": bool(prefix_identity_pass),
        "c6": c6_pass,
        "pass": bool(
            c10["point"] >= spec.RECIPE_MI10_DELTA
            and c5["point"] >= spec.RECIPE_H5000_FLOOR
            and c2_pass
            and c3_pass
            and prefix_identity_pass
            and c6_pass
        ),
    }
    kill = {
        "rule": f"Welch one-sided 90% UPPER bounds of the S - C contrast < "
        f"+{spec.KILL_H5000_UPPER:g} at H5000 AND < +{spec.KILL_MI10_UPPER:g} at MI10",
        "h5000_ub90": c5["ub90"],
        "mi10_ub90": c10["ub90"],
        "pass": bool(c5["ub90"] < spec.KILL_H5000_UPPER and c10["ub90"] < spec.KILL_MI10_UPPER),
    }
    if not failed:
        status = "GO_S"
    elif recipe["pass"]:
        status = "GO_S_RECIPE"
    elif kill["pass"]:
        status = "KILL_S"
    else:
        status = "PARTIAL"
    qualifier = None
    if not prefix_identity_pass:
        qualifier = (
            "PREFIX_CONTROLS_FAILED: the H5000 numbers are read from nested prefixes whose "
            "identity with a direct H5000 run is not established; the status follows the rule "
            "literally and the owner decides"
        )
    actions = {
        "GO_S": "LH-1 vs frp3-s12 + v8 (as ratified 2026-10-05, G3 note), then the strict "
        "sequential gate (band v2 pooled_ni_continue option 1, N_max <= 600; on pods only with a "
        "fresh Mac<->RunPod identity check), then Mac serving qualification (with the README's "
        "serving obs check: served hero states == SIMD runtime states, sight-input latency), "
        "then a checkpoint swap",
        "GO_S_RECIPE": "the six sight inputs become a default input of the next round "
        "(re-screened there); no gate for this study",
        "KILL_S": "closed AT THIS DOSE (60k updates, E0's six inputs, zero-column warm start, "
        "under the recorded horizon switch); other inputs or a longer dose need new evidence",
        "PARTIAL": "no gate; report the failed clauses; the owner decides",
    }
    return {
        "status": status,
        "status_qualifier": qualifier,
        "clauses": clauses,
        "failed_clauses": failed,
        "go_s_recipe": recipe,
        "kill_s": kill,
        "contrasts": contrast,
        "pooled_h5000": {"mu": pooled5["mu"], "lb90": pooled5["lb90"], "ub90": pooled5["ub90"]},
        "pooled_h10000": {"mu": pooled10["mu"], "lb90": pooled10["lb90"]},
        "control_pooled_h5000": {
            k: mi5_c["pooled"].get(k) for k in ("mu", "lb90", "ub90", "available")
        },
        "control_pooled_h10000": {
            k: mi10_c["pooled"].get(k) for k in ("mu", "lb90", "ub90", "available")
        },
        "precedence": "INCOMPLETE / INVALID_ANALYSIS > GO-S > GO-S_RECIPE > KILL-S > PARTIAL",
        "default_action": actions[status],
        "scope": spec.KILL_SCOPE,
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
    }


# ----------------------------------------------------------------- early deaths (descriptive)
def early_deaths(
    index: Mapping[Key, Mapping[str, Any]],
    hero_by_seed: Mapping[int, str],
    worlds_by_seed: Mapping[int, Mapping[str, Sequence[int]]],
    split: int = spec.H5000,
) -> Dict[str, Any]:
    """Hero deaths in frames 1..``split`` by cause, candidate vs incumbent on the same worlds."""

    def tally(hero_of: Any) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for seed, mixes in worlds_by_seed.items():
            for mix, worlds in mixes.items():
                for world in worlds:
                    death = (
                        index[(hero_of(seed), int(seed), mix, int(world))].get("frame_stats") or {}
                    ).get("death")
                    if death and int(death.get("frame") or 0) <= split:
                        cause = str(death.get("cause"))
                        out[cause] = out.get(cause, 0) + 1
        return dict(sorted(out.items()))

    return {
        "split_frame": split,
        "candidate": tally(lambda s: hero_by_seed[s]),
        "incumbent": tally(lambda s: INCUMBENT),
        "role": "descriptive (memo §4: early self deaths)",
    }


def candidate_selection(mi5: Mapping[str, Any]) -> Dict[str, Any]:
    """Pre-declared: the seed whose S@60000 has the highest one-sided 90% lower bound of its own
    pooled-world H5000 effect (ties -> lowest seed index)."""
    rows = [
        {
            "seed": int(row["seed"]),
            "hero": row["hero"],
            "lb90": float(row["own_world_bound"]["lb90"]),
            "effect": float(row["effect"]),
        }
        for row in mi5["per_seed"]
    ]
    best = max(rows, key=lambda r: (r["lb90"], -r["seed"]))
    return {
        "rule": "highest one-sided 90% lower bound (two-sided 80% Welch-Satterthwaite interval of "
        "the seed's mix-stratified H5000 effect over its own worlds), ties -> lowest seed index",
        "seed": best["seed"],
        "cell": best["hero"],
        "lb90": best["lb90"],
        "ranking": sorted(rows, key=lambda r: (-r["lb90"], r["seed"])),
    }


def learning_change(
    primary: Mapping[str, Any], descriptive: Optional[Mapping[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Descriptive: per-seed H5000 effect at 30k vs 60k and their paired difference."""
    if descriptive is None:
        return None
    first = {r["seed"]: r["effect"] for r in descriptive["per_seed"]}
    second = {r["seed"]: r["effect"] for r in primary["per_seed"]}
    diffs = {s: second[s] - first[s] for s in sorted(second) if s in first}
    return {
        "effect_at_30000": {str(s): first[s] for s in sorted(first)},
        "effect_at_60000": {str(s): second[s] for s in sorted(second)},
        "change_60000_minus_30000": {str(s): d for s, d in diffs.items()},
        "mean_change": _mean(list(diffs.values())) if diffs else None,
        "role": "descriptive",
    }


# ----------------------------------------------------------------- v5s reported-only extras
def early_self_deaths(
    index: Mapping[Key, Mapping[str, Any]],
    hero_by_seed: Mapping[int, str],
    worlds_by_seed: Mapping[int, Mapping[str, Sequence[int]]],
    frames: int = spec.EARLY_DEATH_FRAMES,
    band: Tuple[int, int] = spec.EARLY_DEATH_BAND,
) -> Dict[str, Any]:
    """Descriptive (README "Reported"): hero self deaths in the first ``frames`` frames (the
    frame observer's 1-based death frame <= ``frames``, i.e. frame index < 5000), overall and at a
    death-time length in ``band`` (inclusive; E0's marginal band), candidate vs incumbent on the
    same worlds. The records carry the death-time length (``frame_stats.death.mass``, the logical
    mass at risk)."""

    def tally(hero_of: Any) -> Dict[str, int]:
        overall = in_band = episodes = 0
        for seed, mixes in worlds_by_seed.items():
            for mix, worlds in mixes.items():
                for world in worlds:
                    episodes += 1
                    entry = index[(hero_of(seed), int(seed), mix, int(world))]
                    death = (entry.get("frame_stats") or {}).get("death")
                    if not death or str(death.get("cause")) != "self":
                        continue
                    if int(death.get("frame") or 0) > int(frames):
                        continue
                    overall += 1
                    mass = death.get("mass")
                    if mass is not None and int(band[0]) <= int(mass) <= int(band[1]):
                        in_band += 1
        return {"episodes": episodes, "self_deaths": overall, "self_deaths_in_band": in_band}

    return {
        "frames": int(frames),
        "band": list(band),
        "candidate": tally(lambda s: hero_by_seed[s]),
        "incumbent": tally(lambda s: INCUMBENT),
        "role": "descriptive (README: early self deaths overall and at L in [300, 900])",
    }


def sight_weight_norms(runs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Descriptive (README "Reported"): the L2 norm of ``feature_layer.0.weight[:, 61:67]``
    (online) of every S mark, from the training results (``train_driver.verify_run``)."""
    out: Dict[str, Any] = {}
    for key, run in sorted(runs.items()):
        if not str(key).startswith(f"{spec.ARM_S}/") or not run.get("available"):
            continue
        out[key] = {
            str(mark): row.get("sight_weight_norm_online")
            for mark, row in sorted((run.get("marks") or {}).items(), key=lambda kv: int(kv[0]))
        }
    return {"by_run": out, "role": "descriptive (how much S uses the six inputs)"}


def validity_problems(
    fidelity_status: Optional[str],
    fidelity_mismatches: Sequence[str],
    ratified_switch_sha256: Optional[str],
    switch_sha256s: Mapping[str, Optional[str]],
) -> List[str]:
    """README's v5s INVALID_ANALYSIS conditions (empty = valid).

    * every fidelity check of the ratified commit PASSED (the verdict read at analysis time, and
      no mismatch between the checks' recorded inputs and the ratified ones);
    * the horizon switch record's sha256 equals the ratified one in every fidelity check,
      training run and Phase R shard (``switch_sha256s``: ``"<where>" -> recorded sha``; the
      fidelity checks are covered by ``fidelity_mismatches``).
    """
    problems: List[str] = []
    if fidelity_status != "PASS":
        problems.append(f"the fidelity verdict is {fidelity_status!r}, not PASS")
    problems.extend(f"fidelity: {p}" for p in fidelity_mismatches)
    if not ratified_switch_sha256:
        problems.append("the ratification records no horizon switch")
    for where, sha in sorted(switch_sha256s.items()):
        if not ratified_switch_sha256 or sha != ratified_switch_sha256:
            problems.append(f"{where}: horizon switch record {sha!r} is not the ratified one")
    return problems
