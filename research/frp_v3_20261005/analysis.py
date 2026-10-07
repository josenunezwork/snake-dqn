"""FRP-v3 Phase R statistics and the pre-registered decision rule (pure functions).

Unit of analysis: the training seed (5, seeds 10-14; the single champion parent is the declared
unit). Seed ``k``'s checkpoints play only seed ``k``'s own fresh worlds; the incumbent
(champion + v8(8)) plays the same worlds, so every (world, mix) gives one paired delta
``candidate - incumbent``. Per seed the effect is the mix-stratified mean of per-mix mean deltas
with variance ``(1/9) sum_m s_m^2 / n_m``; seeds are pooled with DerSimonian-Laird +
Hartung-Knapp (``screen_stats.random_effects_pool``, ``hksj_floor``), exactly as FRP-v2 Phase 2.
One-sided 90% bounds are the ends of the two-sided 80% interval.

The decision rule is the one pre-registered in ``README.md`` (its block is sha256-pinned in
``spec``): GO-R iff all five clauses, KILL-v3 iff the pooled H5000 delta is below +10, otherwise
PARTIAL; the candidate for the strict gate is the seed whose M3@60000 has the highest one-sided
90% lower bound of its own pooled-world H5000 effect.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.frp_v3_20261005 import spec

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


# ----------------------------------------------------------------- the decision rule
def _survival_ok(delta: float) -> bool:
    """``delta >= SURVIVAL_FLOOR`` with ``spec.SURVIVAL_TOLERANCE`` of slack: the floor is a
    decimal (-0.03) and a delta computed as a difference of means can land a few ulps below it
    when it is exactly at the floor."""
    return bool(float(delta) >= spec.SURVIVAL_FLOOR - spec.SURVIVAL_TOLERANCE)


def phase_r_decision(
    mi5: Mapping[str, Any],
    mi10: Mapping[str, Any],
    prefix_identity_pass: bool,
) -> Dict[str, Any]:
    """The pre-registered rule (README, sha256-pinned): GO-R / KILL-v3 / PARTIAL.

    ``mi5`` / ``mi10`` are :func:`cell_summary` blocks of M3@60000 (H5000 prefix metric with
    survival, H10000 metric). GO-R iff all five clauses hold; KILL-v3 iff the pooled H5000 delta
    is below +10; otherwise PARTIAL with the failed clauses listed.
    """
    pooled5, pooled10 = mi5["pooled"], mi10["pooled"]
    if not pooled5.get("available") or not pooled10.get("available"):
        return {"status": "INVALID_ANALYSIS", "reason": "a pooled estimate is unavailable"}
    survival = mi5["survival_by_mix"]
    mean_by_mix = mi5["mean_delta_by_mix"]
    missing = [m for m in spec.MIXES if m not in survival or m not in mean_by_mix]
    if missing:
        return {"status": "INVALID_ANALYSIS", "reason": f"mixes missing: {missing}"}
    positive = int(mi5["positive_seeds"])
    seeds = len(mi5["per_seed"])
    clauses = {
        "c1_pooled_h5000": {
            "rule": f"pooled H5000 delta >= +{spec.GO_POOLED_DELTA:g} and HK one-sided 90% "
            "lower bound > 0",
            "mu": pooled5["mu"],
            "lb90": pooled5["lb90"],
            "pass": bool(pooled5["mu"] >= spec.GO_POOLED_DELTA and pooled5["lb90"] > 0.0),
        },
        "c2_scripted": {
            "rule": f"scripted mix H5000 mean delta >= {spec.SCRIPTED_MEAN_FLOOR:g} and "
            f"scripted survival delta >= {spec.SURVIVAL_FLOOR:g}",
            "mean_delta": mean_by_mix["scripted"],
            "survival_delta": survival["scripted"],
            "pass": bool(
                mean_by_mix["scripted"] >= spec.SCRIPTED_MEAN_FLOOR
                and _survival_ok(survival["scripted"])
            ),
        },
        "c3_frozen_mixed_survival": {
            "rule": f"frozen and mixed survival delta >= {spec.SURVIVAL_FLOOR:g}",
            "frozen": survival["frozen"],
            "mixed": survival["mixed"],
            "pass": bool(_survival_ok(survival["frozen"]) and _survival_ok(survival["mixed"])),
        },
        "c4_positive_seeds": {
            "rule": f">= {spec.MIN_POSITIVE_SEEDS} of {seeds} seeds with a positive pooled "
            "H5000 delta",
            "positive": positive,
            "seeds": seeds,
            "pass": bool(positive >= spec.MIN_POSITIVE_SEEDS),
        },
        "c5_prefix_and_h10000": {
            "rule": f"H5000-prefix identity controls all pass and pooled H10000 MI10 delta "
            f"point >= +{spec.GO_MI10_DELTA:g}",
            "prefix_identity_pass": bool(prefix_identity_pass),
            "mi10_mu": pooled10["mu"],
            "mi10_lb90": pooled10["lb90"],
            "pass": bool(prefix_identity_pass and pooled10["mu"] >= spec.GO_MI10_DELTA),
        },
    }
    failed = [name for name, row in clauses.items() if not row["pass"]]
    if not failed:
        status = "GO_R"
    elif pooled5["mu"] < spec.KILL_POOLED_DELTA:
        status = "KILL_V3"
    else:
        status = "PARTIAL"
    qualifier = None
    if not prefix_identity_pass:
        qualifier = (
            "PREFIX_CONTROLS_FAILED: the H5000 numbers are read from nested prefixes whose "
            "identity with a direct H5000 run is not established; the status follows the rule "
            "literally and the owner decides"
        )
    return {
        "status": status,
        "status_qualifier": qualifier,
        "clauses": clauses,
        "failed_clauses": failed,
        "pooled_h5000": {"mu": pooled5["mu"], "lb90": pooled5["lb90"]},
        "pooled_h10000": {"mu": pooled10["mu"], "lb90": pooled10["lb90"]},
        "kill_rule": f"KILL-v3 iff pooled H5000 delta < +{spec.KILL_POOLED_DELTA:g} (then the "
        "owner decides the gate question on the FRP-v2 candidates)",
        "scope": spec.KILL_SCOPE,
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
    }


def candidate_selection(mi5: Mapping[str, Any]) -> Dict[str, Any]:
    """Pre-declared: the seed whose M3@60000 has the highest one-sided 90% lower bound of its own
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
