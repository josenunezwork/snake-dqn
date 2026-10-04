#!/usr/bin/env python3
"""Analysis of the v8 reference bank and v8 long-horizon RunPod records (Tier-1, diagnostic).

Reads fan-out run directories (``<run>/records/<wrapper>__h<H>__simd/<arm>-<mix>-<seed>.json``):
resume bases of old pod runs, remainder / resumed serverless runs, or a ``runner.py merge``
tree. Each world unit is taken whole from one directory and platform, duplicates across
directories must be deterministic-equal (:mod:`research.runpod_fanout.intake`), and the
record set must be EXACTLY the pre-registered job's episodes (``--job``; keys, spec hashes,
repo commit) unless ``--allow-incomplete`` (flagged in the stats file). Pure, numpy only.

Usage::

    ./venv/bin/python -m research.v8_refbank_longh_20261003.analyze refbank RUN_DIR... \\
        --job ORIGINAL_JOB.json --out DIR [--reps 100000]
    ./venv/bin/python -m research.v8_refbank_longh_20261003.analyze longh RUN_DIR... \\
        --job ORIGINAL_JOB.json --out DIR
    ./venv/bin/python -m research.v8_refbank_longh_20261003.analyze longh SLS_RUN_DIR \\
        --job SLS_RUN_DIR/job.json --canary [--min-units N]   # check a (live) run, no output

``refbank`` writes ``refbank_stats.json`` and ``deltas_<mix>.json`` (v8 - v7 paired mass
deltas, the input of ``research/sequential_gate_validation_20261002/skew_probe.py --part
resample``, whose check it also runs). ``longh`` writes ``longh_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import intake, platform_rule  # noqa: E402

MIXES = ("frozen", "scripted", "mixed")
REFBANK_WRAPPER = "apex-veto-v8-refbank-v1"
LONGH_WRAPPER = "apex-veto-v8-longh-v1"
V8_ARM, V7_ARM = "B", "A"
POWERS = (0.8, 0.9)
MDE_FRACTIONS = (0.01, 0.02, 0.03, 0.05, 0.10)
N_MAX_GRID = (61, 122, 150, 243, 300)
NI_FRACTION = 0.03  # delta_NI = 0.03 x incumbent scripted mean (v7/v8 strict convention)
ARENA_CELLS = 145 * 83  # 1450 x 830 px at segment 10 (walls not subtracted)
_N = NormalDist()


# ---------------------------------------------------------------- loading


def load_entries(run_dirs: Sequence[Path], wrapper: str) -> Dict[str, Dict[str, Any]]:
    """key -> entry for one wrapper over several run dirs, under the PER-WORLD rule.

    Directories may mix runs, runner eras and backends (resume bases of old pod runs,
    serverless runs, merged trees). A key present in several directories must be
    deterministic-equal; each world unit (wrapper, mix, world_seed: every arm and horizon of
    one world) is taken whole from ONE directory (the one with most of its records, ties to
    the later one, as ``runner.py merge``); a unit whose records would span platform
    signatures is refused. Different worlds may come from different platforms. See
    :mod:`research.runpod_fanout.intake`.
    """
    try:
        return intake.load(run_dirs, wrapper)
    except intake.IntakeError as exc:
        raise SystemExit(str(exc)) from None


def check_coverage(
    entries: Mapping[str, Mapping[str, Any]],
    wrapper: str,
    job: Mapping[str, Any] | None,
    allow_incomplete: bool,
) -> Dict[str, Any]:
    """The analysed records must be EXACTLY the pre-registered job's episodes of ``wrapper``
    (keys, spec hashes, repo commit). A record that is not the job's is always refused;
    missing episodes only with ``allow_incomplete`` (an exploratory partial report, flagged
    in the stats file)."""
    if job is None:
        if not allow_incomplete:
            raise SystemExit(
                "analysis needs the pre-registered job (--job ORIGINAL_JOB.json, e.g. the "
                "resume base's job.json) to check that the records are exactly its episodes; "
                "--allow-incomplete for an exploratory partial report"
            )
        return {"checked": False, "exact": None, "allow_incomplete": True}
    try:
        cov = intake.job_coverage(job, entries, [wrapper])
    except intake.IntakeError as exc:
        raise SystemExit(str(exc)) from None
    if cov["extra_count"] or cov["foreign_count"]:
        raise SystemExit(
            f"records that are not job {cov['job_id']}'s episodes: "
            + "; ".join((cov["extra"] + cov["foreign"])[:5])
        )
    if not cov["exact"] and not allow_incomplete:
        raise SystemExit(
            f"coverage: {cov['found']} of {cov['job_episodes']} episodes of job "
            f"{cov['job_id']} ({cov['missing_units']} of {cov['job_units']} world units missing "
            f"or partial, e.g. {cov['missing_examples'][:2]}); pass every run dir (resume "
            "bases + remainder runs, or their merge tree), or --allow-incomplete for an "
            "exploratory partial report"
        )
    return {"checked": True, "allow_incomplete": allow_incomplete, **cov}


def platform_label(entry: Mapping[str, Any]) -> str:
    """CPU model + backend + numerics of a record (old pod-runner records: no backend)."""
    p = entry.get("platform") or {}
    cpu = p.get("cpu_model") or p.get("platform_id")
    return f"{cpu} [{p.get('backend') or 'old pod runner'}, MKL_CBWR={p.get('mkl_cbwr')}]"


def _horizon_of_key(key: str) -> int:
    return int(key.split("/", 1)[0].split("__h", 1)[1].split("__", 1)[0])


def per_world_summary(entries: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Platform composition: world units per platform, per mix, records per mix x horizon,
    and how often the cross-mix statistics pair one world seed across platforms."""
    units: Dict[str, str] = {}
    labels: Dict[str, str] = {}
    by_group: Dict[str, Dict[str, int]] = {}
    for key, e in entries.items():
        unit = platform_rule.unit_of_key(key)
        units[unit] = str((e.get("platform") or {}).get("platform_id"))
        labels[unit] = platform_label(e)
        group = f"{e['mix']}|H{_horizon_of_key(key)}"
        row = by_group.setdefault(group, {})
        row[labels[unit]] = row.get(labels[unit], 0) + 1
    by: Dict[str, int] = {}
    by_mix: Dict[str, Dict[str, int]] = {}
    seed_label: Dict[str, Dict[int, str]] = {}
    for unit, pid in units.items():
        by[pid] = by.get(pid, 0) + 1
        _w, mix, seed = unit.rsplit("|", 2)
        row = by_mix.setdefault(mix, {})
        row[labels[unit]] = row.get(labels[unit], 0) + 1
        seed_label.setdefault(mix, {})[int(seed)] = labels[unit]
    pairs = {}
    mixes = [m for m in MIXES if m in seed_label]
    for i, m1 in enumerate(mixes):
        for m2 in mixes[i + 1 :]:
            common = set(seed_label[m1]) & set(seed_label[m2])
            cross = sum(1 for s in common if seed_label[m1][s] != seed_label[m2][s])
            pairs[f"{m1}|{m2}"] = {
                "shared_seeds": len(common),
                "same_platform": len(common) - cross,
                "cross_platform": cross,
            }
    return {
        "rule": "one platform signature per world unit (wrapper, mix, world_seed); "
        "different worlds may run on different CPU models",
        "units": len(units),
        "units_by_platform_id": dict(sorted(by.items())),
        "units_by_mix_platform": {m: dict(sorted(r.items())) for m, r in sorted(by_mix.items())},
        "records_by_mix_horizon_platform": {
            g: dict(sorted(r.items())) for g, r in sorted(by_group.items())
        },
        "cross_mix_seed_pairs": pairs,
        "note": "paired comparisons (arms, prefix horizons) are within one world unit, hence "
        "one platform; statistics ACROSS mixes (cross-mix correlations, pooled delta "
        "covariance, pooled survival) also pair worlds that ran on different platforms "
        "(cross_platform above) and may confound platform with mix",
    }


def horizon_of(entry: Mapping[str, Any]) -> int:
    return int(entry["record"]["evaluation_profile"]["scored_horizon"])


def platforms(entries: Iterable[Mapping[str, Any]]) -> List[str]:
    return sorted({(e.get("platform") or {}).get("platform_id", "MISSING") for e in entries})


# ---------------------------------------------------------------- statistics


def moments(values: Sequence[float]) -> Dict[str, Any]:
    """n, mean, sd (n-1), se, adjusted skewness G1, excess kurtosis G2, quantiles."""
    x = np.asarray(values, dtype=float)
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    out: Dict[str, Any] = {"n": n, "mean": mean, "sd": sd, "se": sd / math.sqrt(n) if n else None}
    m2 = float(np.mean((x - mean) ** 2))
    if n > 2 and m2 > 0:
        g1 = float(np.mean((x - mean) ** 3)) / m2**1.5
        out["skew"] = g1 * math.sqrt(n * (n - 1)) / (n - 2)
    else:
        out["skew"] = None
    if n > 3 and m2 > 0:
        g2 = float(np.mean((x - mean) ** 4)) / m2**2 - 3.0
        out["excess_kurtosis"] = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))
    else:
        out["excess_kurtosis"] = None
    q = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    out["quantiles"] = dict(
        zip(("min", "p10", "p25", "median", "p75", "p90", "max"), map(float, q))
    )
    return out


def pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(v.size, float)
        r[order] = np.arange(v.size, dtype=float)
        for value in np.unique(v):  # average ties
            idx = v == value
            r[idx] = r[idx].mean()
        return r

    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.size < 3:
        return None
    return pearson(ranks(x), ranks(y))


def group_sequential_theta(
    plan: Any, power: float, reps: int = 200_000, seed: int = 11
) -> Tuple[float, float]:
    """Drift ``theta = delta sqrt(n_max) / sd`` giving ``power`` under the plan's z boundaries.

    Canonical joint normal: Z_k = (W(t_k) + theta t_k) / sqrt(t_k) at the plan's actual
    fractions; crossing = any Z_k >= c_k. Returns (theta, inflation vs fixed-N).
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(plan.fractions, float)
    c = np.asarray(plan.efficacy_boundaries, float)
    inc = np.diff(np.concatenate([[0.0], t]))
    w = np.cumsum(rng.standard_normal((reps, t.size)) * np.sqrt(inc), axis=1)

    def pw(theta: float) -> float:
        z = (w + theta * t) / np.sqrt(t)
        return float(np.mean(np.any(z >= c, axis=1)))

    lo, hi = 0.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    theta = 0.5 * (lo + hi)
    fixed = _N.inv_cdf(1 - plan.efficacy_alpha_per_mix) + _N.inv_cdf(power)
    return theta, (theta / fixed) ** 2


def bootstrap_power(
    deltas: Sequence[float], shift: float, plan: Any, reps: int, seed: int
) -> float:
    """Any-look efficacy crossing rate of resampled (centred + ``shift``) deltas, t-based."""
    from src.scripts.eval_stats import student_t_isf

    data = np.asarray(deltas, float)
    centred = data - data.mean()
    sizes = plan.look_sizes
    crit = [student_t_isf(p, n - 1) for p, n in zip(plan.efficacy_nominal_p, sizes)]
    rng = np.random.default_rng(seed)
    hits = 0
    chunk = 5000
    done = 0
    while done < reps:
        k = min(chunk, reps - done)
        x = rng.choice(centred, size=(k, plan.n_max), replace=True) + shift
        s1, s2 = np.cumsum(x, axis=1), np.cumsum(x * x, axis=1)
        hit = np.zeros(k, bool)
        for look, n in enumerate(sizes):
            mean = s1[:, n - 1] / n
            sd = np.sqrt(np.maximum(s2[:, n - 1] - n * mean * mean, 0.0) / (n - 1))
            hit |= mean >= crit[look] * sd / math.sqrt(n)
        hits += int(hit.sum())
        done += k
    return hits / reps


RESCUE_RATES = (0.02, 0.05, 0.10, 0.20)


def rescue_only_planning(deltas: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
    """N_max for a one-sided "rescue-only" lever (deltas >= 0) vs the two-sided bank deltas.

    A rescue-only lever leaves most worlds unchanged (delta 0) and gains ``X`` on a fraction
    ``r`` of them. Per world, ``mean = r g`` and ``var = r (s_g^2 + g^2) - r^2 g^2``, so
    ``N_max = theta^2 [(1 + cv_g^2) / r - 1]`` (z approximation, same OBF plan and theta
    as :func:`sequential_planning`). ``g`` and ``cv_g`` are taken from the observed v8 - v7
    GAINS (positive deltas) of each mix. ``positive_part`` is the bank's deltas with every
    loss set to 0 (v8's gains without its losses): its N_max at its own mean shows how much
    of the two-sided N_max is caused by the losses ("churn").
    """
    from src.evaluation.sequential_gate import sequential_gate_plan

    plan = sequential_gate_plan(243, mde=30.0)
    thetas = {p: group_sequential_theta(plan, p)[0] for p in POWERS}
    out: Dict[str, Any] = {
        "rule": "N_max = theta^2 [(1 + cv_g^2) / r - 1] for rescue rate r and gains with the "
        "observed v8 - v7 positive deltas' mean g and CV cv_g; theta from the default OBF plan "
        "(n_max 243, z approximation); positive_part = bank deltas with losses set to 0",
        "per_mix": {},
    }
    for mix, d in deltas.items():
        x = np.asarray(d, float)
        gains = x[x > 0]
        pos = np.maximum(x, 0.0)
        two_cv = float(x.std(ddof=1) / x.mean()) if x.mean() != 0 else None
        row: Dict[str, Any] = {
            "two_sided_bank": {
                "mean": float(x.mean()),
                "sd": float(x.std(ddof=1)),
                "cv": two_cv,
                **{
                    f"n_max_at_observed_mean_power_{p:g}": (
                        int(math.ceil((th * two_cv) ** 2)) if two_cv and two_cv > 0 else None
                    )
                    for p, th in thetas.items()
                },
            },
            "positive_part": {
                "mean": float(pos.mean()),
                "sd": float(pos.std(ddof=1)),
                "skew": moments(pos.tolist())["skew"],
                **{
                    f"n_max_at_its_mean_power_{p:g}": int(
                        math.ceil((th * pos.std(ddof=1) / pos.mean()) ** 2)
                    )
                    for p, th in thetas.items()
                    if pos.mean() > 0
                },
            },
        }
        if gains.size > 1:
            g, sg = float(gains.mean()), float(gains.std(ddof=1))
            cv2 = (sg / g) ** 2
            rates = sorted({*RESCUE_RATES, round(gains.size / x.size, 4)})
            row["gains"] = {"n": int(gains.size), "mean": g, "sd": sg, "cv": sg / g}
            row["by_rescue_rate"] = {
                f"{r:g}": {
                    "mean_delta": r * g,
                    **{
                        f"n_max_power_{p:g}": int(math.ceil(th**2 * ((1 + cv2) / r - 1)))
                        for p, th in thetas.items()
                    },
                }
                for r in rates
            }
        out["per_mix"][mix] = row
    return out


def sequential_planning(
    delta_sd: Mapping[str, float],
    v8_means: Mapping[str, float],
    deltas: Mapping[str, Sequence[float]],
    boot_reps: int,
) -> Dict[str, Any]:
    """N_max per mix for MDE grid and MDE per mix for N_max grid (OBF 4 looks, alpha .05/3)."""
    from src.evaluation.sequential_gate import sequential_gate_plan

    # Boundaries depend (weakly) on n_max through the rounded look fractions: theta per n.
    plans = {n: sequential_gate_plan(n, mde=30.0) for n in sorted({243, *N_MAX_GRID})}
    thetas_n = {n: {p: group_sequential_theta(plans[n], p) for p in POWERS} for n in plans}
    thetas = thetas_n[243]
    out: Dict[str, Any] = {
        "design": "sequential_gate_plan defaults: looks 0.25/0.5/0.75/1, Lan-DeMets OBF, "
        "family alpha 0.05 Bonferroni across 3 mixes (one-sided 0.0167 per mix), "
        "per-mix power for a true paired mean delta = MDE with the observed paired SD; "
        "z (known-SD) approximation, theta computed per n_max",
        "theta_and_inflation": {
            str(n): {
                str(p): {"theta": th, "inflation_vs_fixed_n": inf} for p, (th, inf) in row.items()
            }
            for n, row in thetas_n.items()
        },
        "n_max_for_mde": {},
        "mde_for_n_max": {},
        "bootstrap_power_check": {},
    }
    for mix, sd in delta_sd.items():
        rows = {}
        for frac in MDE_FRACTIONS:
            mde = frac * v8_means[mix]
            rows[f"{frac:.0%}"] = {
                "mde_mass": mde,
                **{
                    f"n_max_power_{p:g}": int(math.ceil((thetas[p][0] * sd / mde) ** 2))
                    for p in POWERS
                },
            }
        out["n_max_for_mde"][mix] = rows
        out["mde_for_n_max"][mix] = {
            str(n): {
                **{f"mde_power_{p:g}": thetas_n[n][p][0] * sd / math.sqrt(n) for p in POWERS},
                "mde_power_0.8_pct_of_v8_mean": 100
                * thetas_n[n][0.8][0]
                * sd
                / math.sqrt(n)
                / v8_means[mix],
            }
            for n in N_MAX_GRID
        }
    # Skew-aware check: resampled deltas at the normal-theory MDE for N_max = 243 (power .8).
    plan = sequential_gate_plan(243, mde=30.0)
    for i, (mix, d) in enumerate(deltas.items()):
        mde = thetas[0.8][0] * delta_sd[mix] / math.sqrt(243)
        out["bootstrap_power_check"][mix] = {
            "n_max": 243,
            "mde": mde,
            "normal_theory_power": 0.8,
            "bootstrap_power": bootstrap_power(d, mde, plan, boot_reps, 100 + i),
            "reps": boot_reps,
        }
    return out


# ---------------------------------------------------------------- reference bank


def refbank(
    run_dirs: Sequence[Path],
    out_dir: Path,
    reps: int,
    job: Mapping[str, Any] | None = None,
    allow_incomplete: bool = False,
) -> Dict[str, Any]:
    entries = load_entries(run_dirs, REFBANK_WRAPPER)
    coverage = check_coverage(entries, REFBANK_WRAPPER, job, allow_incomplete)
    horizons = {horizon_of(e) for e in entries.values()}
    if horizons != {5000}:
        raise SystemExit(f"reference bank must be H5000 only, found {sorted(horizons)}")
    table: Dict[Tuple[str, str], Dict[int, Mapping[str, Any]]] = {}
    for e in entries.values():
        table.setdefault((e["arm"], e["mix"]), {})[int(e["world_seed"])] = e
    empty = [f"{arm}/{mix}" for arm in (V8_ARM, V7_ARM) for mix in MIXES if (arm, mix) not in table]
    if empty:
        raise SystemExit(
            f"reference bank needs records for every arm x mix; none for {empty} "
            "(pass every run dir: resume bases and the remainder runs)"
        )
    report: Dict[str, Any] = {
        "wrapper": REFBANK_WRAPPER,
        "records": len(entries),
        "coverage": coverage,
        "platform_ids": platforms(entries.values()),
        "per_world": per_world_summary(entries),
        "note": "RunPod x86 records: fine for planning; strict gates still run on one "
        "declared platform. Paired v8-v7 deltas are within one world (one platform); "
        "cross_mix_correlation and pooled_delta pair worlds across platforms "
        "(per_world.cross_mix_seed_pairs).",
        "arms": {V8_ARM: "v8 lambda 8 (released)", V7_ARM: "v7 lambda 4"},
        "per_arm": {},
        "paired_v8_minus_v7": {},
        "cross_mix_correlation": {},
        "survival": {},
    }
    for arm in (V8_ARM, V7_ARM):
        report["per_arm"][arm] = {}
        for mix in MIXES:
            rows = table.get((arm, mix), {})
            mass = [r["record"]["mass_integral"] for r in rows.values()]
            report["per_arm"][arm][mix] = {
                "mass_integral": moments(mass),
                "max_mass": moments([r["record"]["max_mass"] for r in rows.values()]),
            }
            surv = [r["record"]["survival_fraction"] for r in rows.values()]
            causes = Counter(
                str(r["record"]["probes"].get("death_cause") or "survived") for r in rows.values()
            )
            report["survival"].setdefault(arm, {})[mix] = {
                "survived_h5000": sum(1 for s in surv if s >= 1.0),
                "n": len(surv),
                "survival_fraction": moments(surv),
                "death_causes": dict(sorted(causes.items())),
                # survival_fraction = alive frames / H, so the death frame is 5000 s + 1.
                "death_frame_quantiles": moments([5000 * s + 1 for s in surv if s < 1.0]).get(
                    "quantiles"
                ),
            }
    deltas: Dict[str, List[float]] = {}
    seeds_by_mix: Dict[str, List[int]] = {}
    for mix in MIXES:
        a, b = table.get((V7_ARM, mix), {}), table.get((V8_ARM, mix), {})
        seeds = sorted(set(a) & set(b), key=lambda s: int(b[s]["world_index"]))
        seeds_by_mix[mix] = seeds
        d = [b[s]["record"]["mass_integral"] - a[s]["record"]["mass_integral"] for s in seeds]
        ds = [
            b[s]["record"]["survival_fraction"] - a[s]["record"]["survival_fraction"] for s in seeds
        ]
        deltas[mix] = d
        ma = [a[s]["record"]["mass_integral"] for s in seeds]
        mb = [b[s]["record"]["mass_integral"] for s in seeds]
        mo = moments(d)
        report["paired_v8_minus_v7"][mix] = {
            "mass_integral_delta": mo,
            "ci95_normal": (
                [mo["mean"] - 1.96 * mo["se"], mo["mean"] + 1.96 * mo["se"]]
                if len(d) > 30
                else None
            ),
            "identical_worlds": int(sum(1 for x in d if x == 0)),
            "tie_fraction": (sum(1 for x in d if x == 0) / len(d)) if d else None,
            "non_tied": moments([x for x in d if x != 0]),
            "gains": moments([x for x in d if x > 0]),
            "losses": moments([x for x in d if x < 0]),
            "arm_correlation_pearson": pearson(ma, mb),
            "variance_reduction_vs_unpaired": (
                (np.var(ma, ddof=1) + np.var(mb, ddof=1)) / np.var(d, ddof=1)
                if len(d) > 1 and np.var(d, ddof=1) > 0
                else None
            ),
            "survival_fraction_delta": moments(ds),
        }
        (out_dir / f"deltas_{mix}.json").write_text(json.dumps(d) + "\n")
    # Cross-mix correlation over shared world seeds (mixes share seeds, rosters differ).
    for label, values in (
        (
            "v8_mass",
            {
                m: {s: e["record"]["mass_integral"] for s, e in table.get((V8_ARM, m), {}).items()}
                for m in MIXES
            },
        ),
        (
            "v7_mass",
            {
                m: {s: e["record"]["mass_integral"] for s, e in table.get((V7_ARM, m), {}).items()}
                for m in MIXES
            },
        ),
        ("delta", {m: dict(zip(seeds_by_mix[m], deltas[m])) for m in MIXES}),
    ):
        rows = {}
        for i, m1 in enumerate(MIXES):
            for m2 in MIXES[i + 1 :]:
                common = sorted(set(values[m1]) & set(values[m2]))
                x = [values[m1][s] for s in common]
                y = [values[m2][s] for s in common]
                rows[f"{m1}|{m2}"] = {
                    "n": len(common),
                    "pearson": pearson(x, y),
                    "spearman": spearman(x, y),
                }
        report["cross_mix_correlation"][label] = rows
    # Pooled (equal-weight) delta and its SE with and without the cross-mix covariance.
    common = sorted(set.intersection(*(set(seeds_by_mix[m]) for m in MIXES)))
    if len(common) > 2:
        mat = np.array(
            [[dict(zip(seeds_by_mix[m], deltas[m]))[s] for m in MIXES] for s in common], float
        )
        cov = np.cov(mat, rowvar=False)
        w = np.full(len(MIXES), 1 / len(MIXES))
        report["pooled_delta"] = {
            "n_worlds_all_mixes": len(common),
            "mean": float(mat.mean(axis=0) @ w),
            "se_with_cross_mix_cov": float(math.sqrt(w @ cov @ w / len(common))),
            "se_assuming_independent_mixes": float(
                math.sqrt(float(np.sum(np.diag(cov))) / 9 / len(common))
            ),
        }
    v8_means = {m: report["per_arm"][V8_ARM][m]["mass_integral"]["mean"] for m in MIXES}
    delta_sd = {m: report["paired_v8_minus_v7"][m]["mass_integral_delta"]["sd"] for m in MIXES}
    report["sequential_planning"] = sequential_planning(delta_sd, v8_means, deltas, reps)
    report["rescue_only_planning"] = rescue_only_planning(deltas)
    # The amendment's pre-registered resampling check on these deltas (skew_probe).
    from research.sequential_gate_validation_20261002 import skew_probe

    delta_ni = NI_FRACTION * v8_means["scripted"]
    report["skew_resample_check"] = {"delta_ni": delta_ni, "per_mix": {}}
    saved = (skew_probe.N_MAX, skew_probe.DELTA_NI)  # part_resample mutates these globals
    try:
        for mix in MIXES:
            for n_max in (243,):
                res = skew_probe.part_resample(
                    str(out_dir / f"deltas_{mix}.json"),
                    reps,
                    n_max,
                    delta_ni,
                    (0.25, 0.5, 0.75, 1.0),
                )
                report["skew_resample_check"]["per_mix"][f"{mix}@{n_max}"] = res
    finally:
        skew_probe.N_MAX, skew_probe.DELTA_NI = saved
    return report


# ---------------------------------------------------------------- long horizon

WINDOW = 1000
DEATH_WINDOWS = ((0, 5000), (5000, 10000), (10000, 15000), (15000, 20000))


def _traj_value(tr: Mapping[str, Any], key: str, frame: int) -> float | None:
    """Sampled value at ``frame`` (a multiple of the stride) or None if not alive then."""
    stride = int(tr["stride"])
    i = frame // stride - 1
    if frame % stride or i < 0 or i >= len(tr["frames"]):
        return None
    return float(tr[key][i])


def longh(
    run_dirs: Sequence[Path],
    out_dir: Path,  # noqa: ARG001
    job: Mapping[str, Any] | None = None,
    allow_incomplete: bool = False,
) -> Dict[str, Any]:
    entries = load_entries(run_dirs, LONGH_WRAPPER)
    coverage = check_coverage(entries, LONGH_WRAPPER, job, allow_incomplete)
    by_h: Dict[int, Dict[Tuple[str, int], Mapping[str, Any]]] = {}
    for e in entries.values():
        by_h.setdefault(horizon_of(e), {})[(e["mix"], int(e["world_seed"]))] = e
    report: Dict[str, Any] = {
        "wrapper": LONGH_WRAPPER,
        "records": len(entries),
        "horizons": {str(h): len(v) for h, v in sorted(by_h.items())},
        "coverage": coverage,
        "platform_ids": platforms(entries.values()),
        "per_world": per_world_summary(entries),
        "note": "RunPod x86 records (Tier-1 diagnostic). Beyond frame 5000 the observation "
        "progress input is clipped at 1 (observation_progress_horizon stays 5000).",
    }
    # Prefix consistency: each shorter-horizon trajectory must equal the longer one's prefix.
    hs = sorted(by_h)
    prefix = {"pairs": 0, "mismatches": []}
    for lo, hi in zip(hs, hs[1:]):
        for key, e_lo in by_h[lo].items():
            e_hi = by_h[hi].get(key)
            if e_hi is None:
                continue
            prefix["pairs"] += 1
            t_lo, t_hi = e_lo["trajectory"], e_hi["trajectory"]
            n = len(t_lo["frames"])
            same = all(
                t_lo[k] == t_hi[k][:n]
                for k in ("mass", "segments", "food", "boost", "kills", "mass_lost", "mass_sum")
            )
            d_lo, d_hi = t_lo["death_frame"], t_hi["death_frame"]
            same &= (d_lo == d_hi) if d_lo is not None else (d_hi is None or d_hi > lo)
            if not same:
                prefix["mismatches"].append(f"H{lo}/H{hi} {key[0]}-{key[1]}")
    report["prefix_consistency"] = prefix
    report["record_checks"] = record_checks(entries.values())
    # One episode per (mix, world): its longest horizon (prefix-check duplicates dropped).
    longest: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for h in hs:
        longest.update(by_h[h])
    eps = list(longest.values())
    H = hs[-1]
    report["horizon_max"] = H
    report["estimator"] = (
        "frame-f statistics use every episode whose horizon >= f (n reported per row); "
        "death frame = trajectory.death_frame (1-based)"
    )
    groups = {"pooled": eps, **{m: [e for e in eps if e["mix"] == m] for m in MIXES}}
    grid = list(range(WINDOW, H + 1, WINDOW))

    def hz(e: Mapping[str, Any]) -> int:
        return horizon_of(e)

    def death(e: Mapping[str, Any]) -> int | None:
        return e["trajectory"]["death_frame"]

    report["survival_curve"] = {}
    report["mass_trajectory"] = {}
    report["window_rates"] = {}
    report["deaths_by_window"] = {}
    for g, rows in groups.items():
        curve, per_f, per_w, per_d = {}, {}, {}, {}
        for f in [0, *grid]:
            elig = [e for e in rows if hz(e) >= f]
            alive_n = sum(1 for e in elig if death(e) is None or death(e) > f)
            curve[str(f)] = {"n": len(elig), "alive_fraction": alive_n / max(len(elig), 1)}
        for f in grid:
            elig = [e for e in rows if hz(e) >= f]
            alive = [
                v for v in (_traj_value(e["trajectory"], "mass", f) for e in elig) if v is not None
            ]
            dead0 = alive + [0.0] * (len(elig) - len(alive))
            per_f[str(f)] = {
                "n": len(elig),
                "n_alive": len(alive),
                "mean_mass_dead_0": float(np.mean(dead0)) if dead0 else None,
                "mean_mass_alive": float(np.mean(alive)) if alive else None,
                "median_mass_alive": float(np.median(alive)) if alive else None,
                "arena_fill_alive_mean": float(np.mean(alive)) / ARENA_CELLS if alive else None,
            }
            start = f - WINDOW
            vals: Dict[str, List[float]] = {
                k: [] for k in ("growth", "food", "boost", "mass_lost", "kills")
            }
            for e in elig:
                tr = e["trajectory"]
                end_mass = _traj_value(tr, "mass", f)
                if end_mass is None:
                    continue
                if start == 0:
                    s_mass = float(tr["initial_mass"])
                    s0 = {k: 0.0 for k in ("food", "boost", "mass_lost", "kills")}
                else:
                    s_mass = _traj_value(tr, "mass", start)
                    s0 = {
                        k: _traj_value(tr, k, start)
                        for k in ("food", "boost", "mass_lost", "kills")
                    }
                vals["growth"].append((end_mass - s_mass) / WINDOW)
                for k in ("food", "boost", "mass_lost", "kills"):
                    vals[k].append((_traj_value(tr, k, f) - s0[k]) / WINDOW)
            per_w[f"{start}-{f}"] = {
                "n_alive_through": len(vals["growth"]),
                **{
                    f"{k}_per_frame_mean": (float(np.mean(v)) if v else None)
                    for k, v in vals.items()
                },
                "growth_per_frame_median": (
                    float(np.median(vals["growth"])) if vals["growth"] else None
                ),
            }
        for lo, hi in DEATH_WINDOWS:
            if hi > H:
                continue
            elig = [e for e in rows if hz(e) >= hi]
            at_risk = [e for e in elig if death(e) is None or death(e) > lo]
            died = [e for e in at_risk if death(e) is not None and death(e) <= hi]
            exposure = sum(min(death(e) or hi, hi) - lo for e in at_risk)
            causes = Counter(str(e["record"]["probes"].get("death_cause")) for e in died)
            per_d[f"{lo}-{hi}"] = {
                "n": len(elig),
                "at_risk": len(at_risk),
                "died": len(died),
                "window_death_probability": (len(died) / len(at_risk)) if at_risk else None,
                "hazard_per_1000_alive_frames": (1000 * len(died) / exposure) if exposure else None,
                "causes": dict(sorted(causes.items())),
                "mass_at_death_mean": (
                    float(np.mean([e["trajectory"]["death_mass"] for e in died])) if died else None
                ),
            }
        report["survival_curve"][g] = curve
        report["mass_trajectory"][g] = per_f
        report["window_rates"][g] = per_w
        report["deaths_by_window"][g] = per_d
    report["final_by_horizon"] = {}
    for h in hs:
        hrows = [e for e in eps if hz(e) == h]
        report["final_by_horizon"][str(h)] = {
            g: {
                "n": len(rows),
                "survived": sum(1 for e in rows if death(e) is None),
                "mass_integral": moments([e["record"]["mass_integral"] for e in rows]),
                "max_mass": moments([e["record"]["max_mass"] for e in rows]),
                "survivors_final_mass": moments(
                    [e["trajectory"]["final_mass"] for e in rows if death(e) is None]
                ),
                "kills": moments([e["trajectory"]["final"]["kills"] for e in rows]),
                "max_frames_since_food": moments(
                    [e["trajectory"]["max_frames_since_food"] for e in rows]
                ),
            }
            for g, rows in {
                "pooled": hrows,
                **{m: [e for e in hrows if e["mix"] == m] for m in MIXES},
            }.items()
        }
    report["hazard_by_mass"] = hazard_by_mass(eps)
    report["deaths"] = death_details(eps)
    return report


MASS_BANDS = (0, 500, 1000, 1500, 2000)
TIME_SPLIT = 5000


def _band(mass: float) -> str:
    edges = list(MASS_BANDS)
    for lo, hi in zip(edges, edges[1:]):
        if mass < hi:
            return f"{lo}-{hi}"
    return f">={edges[-1]}"


def _intervals(e: Mapping[str, Any]) -> List[Tuple[int, int, float, bool]]:
    """(start, end, mass at start, died in interval) per sampled alive interval.

    Intervals run between trajectory samples (``stride`` frames); the first starts at frame
    0 with ``initial_mass``. A death at frame ``d`` closes its interval at ``d``.
    """
    tr = e["trajectory"]
    h = horizon_of(e)
    starts = [0, *tr["frames"]]
    masses = [float(tr["initial_mass"]), *map(float, tr["mass"])]
    d = tr["death_frame"]
    out = []
    for s0, m in zip(starts, masses):
        end = min(s0 + int(tr["stride"]), h)
        if d is not None and d <= end:
            out.append((s0, d, m, True))
            break
        if end > s0:
            out.append((s0, end, m, False))
    return out


def hazard_by_mass(eps: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Deaths per 1000 alive frames by mass band (mass at the interval start), split by time.

    Separates "big body" from "late in the episode": if the hazard depends on mass rather
    than time, a band's hazard is similar before and after frame :data:`TIME_SPLIT`.
    """
    acc: Dict[Tuple[str, str], List[float]] = {}
    for e in eps:
        for s0, end, m, died in _intervals(e):
            when = f"<{TIME_SPLIT}" if s0 < TIME_SPLIT else f">={TIME_SPLIT}"
            for key in ((_band(m), when), (_band(m), "all")):
                row = acc.setdefault(key, [0.0, 0.0])
                row[0] += end - s0
                row[1] += int(died)
    out: Dict[str, Any] = {
        "rule": "mass at the start of each sampled interval; deaths per " "1000 alive frames",
        "bands": {},
    }
    for (band, when), (frames, deaths) in sorted(acc.items()):
        out["bands"].setdefault(band, {})[when] = {
            "alive_frames": int(frames),
            "deaths": int(deaths),
            "hazard_per_1000": 1000 * deaths / frames if frames else None,
        }
    return out


def death_details(eps: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """One row per death: frame, mix, cause, mass, boost frames in the last sampled interval."""
    rows = []
    for e in eps:
        tr = e["trajectory"]
        d = tr["death_frame"]
        if d is None:
            continue
        last_boost = tr["boost"][-1] if tr["boost"] else 0
        last_frame = tr["frames"][-1] if tr["frames"] else 0
        rows.append(
            {
                "mix": e["mix"],
                "world_seed": int(e["world_seed"]),
                "horizon": horizon_of(e),
                "death_frame": d,
                "cause": e["record"]["probes"].get("death_cause"),
                "death_mass": tr["death_mass"],
                "boost_frames_since_last_sample": int(tr["final"]["boost"]) - int(last_boost),
                "frames_since_last_sample": d - last_frame,
                "kills": int(tr["final"]["kills"]),
            }
        )
    return sorted(rows, key=lambda r: r["death_frame"])


def record_checks(entries: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Trajectory totals vs the record's own counters, for every record."""
    bad: List[str] = []
    n = 0
    unexplained = 0
    for e in entries:
        n += 1
        tr, rec = e["trajectory"], e["record"]
        h = horizon_of(e)
        ok = (
            tr["final"]["food"] == rec["probes"]["food_eaten"]
            and tr["final"]["boost"] == rec["denominators"]["boost_executed_frames"]
            and abs(tr["final"]["mass_sum"] / h - rec["mass_integral"]) < 1e-3
            and (tr["death_frame"] is None) == (rec["probes"].get("death_cause") is None)
        )
        unexplained += int(tr["final"].get("unexplained_gain", 0))
        if not ok:
            bad.append(f"H{h} {e['mix']}-{e['world_seed']}")
    return {"checked": n, "mismatches": bad, "unexplained_gain_frames": unexplained}


def canary(
    which: str, run_dirs: Sequence[Path], job: Mapping[str, Any], min_units: int
) -> Dict[str, Any]:
    """Checks for a (possibly still live) serverless run of this study before the next run is
    launched: a subset of ``job``, at least ``min_units`` whole world units, current-runner
    stamps (worker CPU model / ISA flags / id, backend serverless, the episode ran with
    MKL_CBWR and threads as the policy) and the study's own record checks."""
    from research.runpod_fanout import jobspec

    wrapper = REFBANK_WRAPPER if which == "refbank" else LONGH_WRAPPER
    try:
        report, entries = intake.canary(
            job, run_dirs, jobspec.load_policy(), wrapper, min_units, "serverless"
        )
    except intake.IntakeError as exc:
        return {"canary": True, "ok": False, "problems": [str(exc)], "problem_count": 1}
    problems: List[str] = []
    want_h = {5000} if which == "refbank" else {10000, 20000}
    for key, e in entries.items():
        rec = e.get("record") or {}
        h = (rec.get("evaluation_profile") or {}).get("scored_horizon")
        if h not in want_h:
            problems.append(f"{key}: scored_horizon {h} not in {sorted(want_h)}")
        for name in ("mass_integral", "max_mass", "survival_fraction"):
            if not isinstance(rec.get(name), (int, float)):
                problems.append(f"{key}: record.{name} missing")
        if which == "longh" and not (e.get("trajectory") or {}).get("frames"):
            problems.append(f"{key}: no trajectory")
    if which == "longh" and not problems:
        checks = record_checks(entries.values())
        report["record_checks"] = checks
        problems += [f"record_checks mismatch {m}" for m in checks["mismatches"]]
    report["problems"] = (report["problems"] + problems)[:30]
    report["problem_count"] += len(problems)
    report["ok"] = report["ok"] and not problems
    return report


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("which", choices=("refbank", "longh"))
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument(
        "--job",
        type=Path,
        default=None,
        help="the pre-registered job (the resume base's job.json); the records must be "
        "exactly its episodes (--canary: the run's own job.json, a subset is fine)",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--reps", type=int, default=100_000)
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="exploratory partial report: missing episodes allowed (flagged in coverage)",
    )
    p.add_argument("--canary", action="store_true", help="check a serverless run, write nothing")
    p.add_argument("--min-units", type=int, default=1, help="--canary: whole units required")
    a = p.parse_args(argv)
    job = json.loads(a.job.read_text()) if a.job else None
    if a.canary:
        if job is None:
            p.error("--canary needs --job (the run's job.json)")
        report = canary(a.which, a.runs, job, a.min_units)
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if report["ok"] else 1
    if a.out is None:
        p.error("--out is required")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.which == "refbank":
        report = refbank(a.runs, a.out, a.reps, job, a.allow_incomplete)
    else:
        report = longh(a.runs, a.out, job, a.allow_incomplete)
    dest = a.out / f"{a.which}_stats.json"
    with dest.open("x") as fh:
        json.dump(report, fh, indent=1, sort_keys=True, default=float)
        fh.write("\n")
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
