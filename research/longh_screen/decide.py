"""LH-1 decision rules C1-C3, the prefix and parity checks, descriptives and SD outputs (pure).

Rules (decision memo 2026-10-04, section B; pre-registered in ``protocol.md``). Every
effect is ``candidate - reference``; worlds are paired; strata of C1/C2 are the three mixes.

* **C1 (H5000 prefix check)** -- the governance "not a clear loss" check on the H5000
  prefixes of the nested episodes: ``stratified_mean_of_means`` of paired
  ``mass_integral@H5000`` at 90%. Pooled upper bound < 0: BLOCK; any mix's upper bound < 0:
  REASON_REQUIRED. Valid only when every prefix control matched; otherwise C1 is
  ``SEPARATE_CHECK_REQUIRED`` and the outcome is at best INCOMPLETE (the separate 16-world
  H5000 check of governance_tiers runs as today).
* **C2 (long-horizon outcome)** -- the same estimator on paired ``mass_integral@H10000``
  (MI10), 90% Welch CI (one-sided alpha 0.05). Pooled upper bound < 0: BLOCK; any mix's
  upper bound < 0: REASON_REQUIRED.
* **C3 (big-body hazard)** -- Mantel-Haenszel all-cause death-rate ratio at mass >= 500,
  strata = world x mass band (500-1k, 1k-1.5k, >= 1.5k) x window (frames <= 5000, > 5000),
  Greenland-Robins 95% CI. Lower bound > 1: BLOCK only when C2's pooled point estimate is
  <= 0, otherwise REASON_REQUIRED (C3 is conditional on C2). Not estimable (no events in one
  arm's usable strata): REASON_REQUIRED, in both directions -- a candidate without usable
  events (ratio 0, favourable) still needs a written reason, and a reference without usable
  events (ratio inf) can never BLOCK however many events the candidate has (a documented
  asymmetry, rare at N = 48; protocol section 7). A world-cluster bootstrap is reported as a
  cross-check and never decides.

Outcome: BLOCK if any rule blocks; else INCOMPLETE if C1 needs the separate check or the
plan is incomplete; else REASON_REQUIRED if any rule flags; else CLEAR. The label is always
"screen (non-authoritative)".

**Rule set.** C2 and C3 are ``binding`` or ``descriptive`` and C3 has its mass bands
(:data:`REGISTERED_RULES`: both binding, mass >= 500). The shared calibration's G3/G4 may
make C2 or C3 descriptive or move C3 to mass >= 300 (``protocol.md`` section 6); a screen
then applies the rule set the calibration froze (its job's ``rules``). A descriptive rule is
still computed and reported, with verdict ``DROPPED`` and the verdict it would have given;
a descriptive C2's pooled point estimate still gates C3 (C3 BLOCKs only when it is <= 0).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research.longh_screen import hazard

CLEAR = "CLEAR"
REASON_REQUIRED = "REASON_REQUIRED"
BLOCK = "BLOCK"
INCOMPLETE = "INCOMPLETE"
SEPARATE_CHECK_REQUIRED = "SEPARATE_CHECK_REQUIRED"
NOT_ESTIMABLE = "NOT_ESTIMABLE"
DROPPED = "DROPPED"  # a rule the calibration made descriptive-only (G3 / G4)
BINDING, DESCRIPTIVE = "binding", "descriptive"
RULE_MODES = (BINDING, DESCRIPTIVE)
RULE_KEYS = ("c2", "c3", "c3_bands")
# LH-1 as registered (memo B): C2 and C3 both binding, C3 at mass >= 500.
REGISTERED_RULES: Dict[str, Any] = {
    "c2": BINDING,
    "c3": BINDING,
    "c3_bands": list(hazard.C3_BANDS),
}
ALLOWED_C3_BANDS = (list(hazard.C3_BANDS), list(hazard.C3_FALLBACK_BANDS))
C12_CONFIDENCE = 0.90
C3_CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261004
BIG_BODY_TIE_FRACTION = 0.90
BIG_BODY_C2_MEAN = 50.0
SE_SIZES = (16, 32, 48, 63, 125, 187, 249)
ACCUMULATOR_KEYS = (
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
# Record keys only the SIMD engine emits (as research/simd_parity_v7v8_h5000_20261003).
SIMD_ONLY_RECORD_KEYS = (
    "world_runtime_spec",
    "world_runtime_spec_digest",
    "vector61_policy",
    "veto_diagnostics",
)
TRAJECTORY_SERIES = ("mass", "segments", "food", "boost", "kills", "mass_lost", "mass_sum")

Index = Dict[Tuple[str, str, str, int], Mapping[str, Any]]


# ---------------------------------------------------------------- rule sets


def validate_rules(rules: Any) -> List[str]:
    """Problems with an LH-1 rule set (empty = valid)."""
    if not isinstance(rules, Mapping) or set(rules) != set(RULE_KEYS):
        return [f"rules keys must be exactly {list(RULE_KEYS)}"]
    out = []
    for key in ("c2", "c3"):
        if rules[key] not in RULE_MODES:
            out.append(f"rules[{key!r}] must be one of {RULE_MODES}")
    if list(rules["c3_bands"]) not in ALLOWED_C3_BANDS:
        out.append(f"rules['c3_bands'] must be one of {ALLOWED_C3_BANDS}")
    return out


def binding_rules(rules: Mapping[str, Any]) -> List[str]:
    """The long-horizon rules (C2, C3) that still decide under ``rules``."""
    return [key for key in ("c2", "c3") if rules[key] == BINDING]


# ---------------------------------------------------------------- comparison helpers


def strip_timing(value: Any) -> Any:
    """``value`` without wall-clock fields (any key containing ``seconds``, recursively)."""
    if isinstance(value, Mapping):
        return {k: strip_timing(v) for k, v in value.items() if "seconds" not in str(k)}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return type(value).__name__


def diff_paths(left: Any, right: Any, path: str = "") -> List[Tuple[str, Any, Any]]:
    """Every type-strict difference as ``(path, left, right)`` (the parity checks' rule)."""
    out: List[Tuple[str, Any, Any]] = []
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in left:
                out.append((sub, "<missing>", right[key]))
            elif key not in right:
                out.append((sub, left[key], "<missing>"))
            else:
                out.extend(diff_paths(left[key], right[key], sub))
        return out
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            out.append((f"{path}[len]", len(left), len(right)))
        for i, (a, b) in enumerate(zip(left, right)):
            out.extend(diff_paths(a, b, f"{path}[{i}]"))
        return out
    if _kind(left) != _kind(right) or left != right:
        out.append((path, left, right))
    return out


def accumulator_view(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The accumulator-computed part of a record (probes without the veto probe)."""
    out = {key: copy.deepcopy(record.get(key)) for key in ACCUMULATOR_KEYS}
    if isinstance(out.get("probes"), dict):
        out["probes"].pop("safety_veto", None)
    return out


def index_entries(entries: Sequence[Mapping[str, Any]]) -> Index:
    out: Index = {}
    for entry in entries:
        key = (entry["role"], entry["arm"], entry["mix"], int(entry["world_seed"]))
        if key in out:
            raise ValueError(f"duplicate entry {key}")
        out[key] = entry
    return out


# ---------------------------------------------------------------- prefix / parity checks


def prefix_identity(
    main: Mapping[str, Any], control: Mapping[str, Any], prefix_frames: int
) -> List[Tuple[str, Any, Any]]:
    """Differences between an H``P`` control and the first ``P`` frames of its nested run.

    Compared: the accumulator record (tee prefix vs control record), the hero veto probe
    and diagnostics at frame ``P`` (timing stripped), the hazard table, the death frame and
    the trajectory samples up to ``P``. Empty = identical.
    """
    diffs: List[Tuple[str, Any, Any]] = []
    prefix = main.get("prefix") or {}
    if prefix.get("record") is None:
        return [("prefix.record", "<missing>", "control")]
    diffs += diff_paths(accumulator_view(control["record"]), prefix["record"], "record")
    hooks = (main.get("prefix_observer") or {}).get("hooks") or {}
    control_probe = control["record"].get("probes", {}).get("safety_veto")
    if control_probe is not None or hooks.get("safety_veto") is not None:
        diffs += diff_paths(control_probe, hooks.get("safety_veto"), "safety_veto")
    control_diag = control["record"].get("veto_diagnostics")
    if control_diag is not None or hooks.get("veto_diagnostics") is not None:
        diffs += diff_paths(
            strip_timing(control_diag), strip_timing(hooks.get("veto_diagnostics")), "veto_diag"
        )
    diffs += diff_paths(
        control.get("hazard"), (main.get("prefix_observer") or {}).get("hazard"), "hazard"
    )
    main_traj, control_traj = main["trajectory"], control["trajectory"]
    main_death = main_traj["death_frame"]
    if main_death is not None and main_death > prefix_frames:
        main_death = None
    diffs += diff_paths(control_traj["death_frame"], main_death, "death_frame")
    keep = sum(1 for f in main_traj["frames"] if f <= prefix_frames)
    diffs += diff_paths(control_traj["frames"], main_traj["frames"][:keep], "trajectory.frames")
    for name in TRAJECTORY_SERIES:
        diffs += diff_paths(control_traj[name], main_traj[name][:keep], f"trajectory.{name}")
    return diffs


def live_parity(
    live: Mapping[str, Any], simd: Mapping[str, Any]
) -> Dict[str, List[Tuple[str, Any, Any]]]:
    """Differences between a live H``H`` entry and its SIMD twin, by part (empty = same).

    ``record``: the whole record minus :data:`SIMD_ONLY_RECORD_KEYS`; ``veto_diagnostics``:
    the live hook's diagnostics vs the SIMD record's (timing stripped); ``prefix``: the two
    engines' H``P`` prefix records (the tee).
    """
    simd_record = {k: v for k, v in simd["record"].items() if k not in SIMD_ONLY_RECORD_KEYS}
    return {
        "record": diff_paths(live["record"], simd_record, "record"),
        "veto_diagnostics": diff_paths(
            strip_timing(live.get("veto_diagnostics")),
            strip_timing(simd["record"].get("veto_diagnostics")),
            "veto_diagnostics",
        ),
        "prefix": diff_paths(
            (live.get("prefix") or {}).get("record"),
            (simd.get("prefix") or {}).get("record"),
            "prefix.record",
        ),
    }


def prefix_control_report(job: Mapping[str, Any], idx: Index) -> Dict[str, Any]:
    """Every planned prefix control vs its nested ``main`` episode."""
    rows, missing = [], []
    for ep in job["episodes"]:
        if ep["role"] != "prefix_control":
            continue
        key = ("prefix_control", ep["arm"], ep["mix"], int(ep["world_seed"]))
        main_key = ("main", ep["arm"], ep["mix"], int(ep["world_seed"]))
        if key not in idx or main_key not in idx:
            missing.append(list(key))
            continue
        diffs = prefix_identity(idx[main_key], idx[key], int(job["prefix_frames"]))
        rows.append(
            {
                "arm": ep["arm"],
                "mix": ep["mix"],
                "world_seed": int(ep["world_seed"]),
                "identical": not diffs,
                "diffs": [list(d) for d in diffs[:20]],
            }
        )
    return {
        "planned": sum(1 for ep in job["episodes"] if ep["role"] == "prefix_control"),
        "compared": len(rows),
        "identical": sum(1 for r in rows if r["identical"]),
        "missing": missing,
        "rows": rows,
        "verified": bool(rows) and not missing and all(r["identical"] for r in rows),
    }


def live_parity_report(job: Mapping[str, Any], idx: Index) -> Dict[str, Any]:
    rows, missing = [], []
    for ep in job["episodes"]:
        if ep["role"] != "live_parity":
            continue
        key = ("live_parity", ep["arm"], ep["mix"], int(ep["world_seed"]))
        main_key = ("main", ep["arm"], ep["mix"], int(ep["world_seed"]))
        if key not in idx or main_key not in idx:
            missing.append(list(key))
            continue
        live, simd = idx[key], idx[main_key]
        parts = live_parity(live, simd)
        prefix = live.get("prefix") or {}
        # Active (pause-corrected) wall times: a safety pause is not engine cost (K4).
        at_prefix = prefix.get("wall_seconds_at_prefix")
        if isinstance(at_prefix, (int, float)):
            at_prefix = float(at_prefix) - float(prefix.get("paused_seconds_at_prefix") or 0.0)
        rows.append(
            {
                "arm": ep["arm"],
                "mix": ep["mix"],
                "world_seed": int(ep["world_seed"]),
                "identical": not any(parts.values()),
                "record_identical": not parts["record"] and not parts["veto_diagnostics"],
                "prefix_identical": not parts["prefix"],
                "diffs": {name: [list(d) for d in diffs[:20]] for name, diffs in parts.items()},
                "live_wall_seconds": float(live["wall_seconds"])
                - float(live.get("paused_seconds") or 0.0),
                "live_wall_seconds_at_prefix": at_prefix,
                "simd_wall_seconds": float(simd["wall_seconds"]),
            }
        )
    walls = [r["live_wall_seconds"] for r in rows]
    at_prefix = [r["live_wall_seconds_at_prefix"] for r in rows]
    ratio = None
    if rows and all(isinstance(x, (int, float)) and x > 0 for x in at_prefix):
        ratio = sum(walls) / sum(at_prefix)
    return {
        "planned": sum(1 for ep in job["episodes"] if ep["role"] == "live_parity"),
        "compared": len(rows),
        "identical": sum(1 for r in rows if r["identical"]),
        "missing": missing,
        "rows": rows,
        "all_identical": bool(rows) and not missing and all(r["identical"] for r in rows),
        "live_seconds_per_episode": (sum(walls) / len(walls)) if walls else None,
        "live_h_over_prefix_cost_ratio": ratio,
        "live_h_over_prefix_cost_ratio_median": (
            float(np.median([w / p for w, p in zip(walls, at_prefix)])) if ratio else None
        ),
    }


# ---------------------------------------------------------------- contrast data


def _late_mean(mi_h: float, mi_p: float, horizon: int, prefix_frames: int) -> float:
    """Mean mass over frames ``P+1..H`` (dead = 0) from the two mass integrals."""
    return (mi_h * horizon - mi_p * prefix_frames) / (horizon - prefix_frames)


def contrast_rows(
    job: Mapping[str, Any], idx: Index, candidate: str, reference: str
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[List[Any]]]:
    """Per-mix paired world rows (sorted by world index) and the missing pairs."""
    horizon, prefix_frames = int(job["horizon"]), int(job["prefix_frames"])
    out: Dict[str, List[Dict[str, Any]]] = {mix: [] for mix in job["mixes"]}
    missing: List[List[Any]] = []
    for mix in job["mixes"]:
        for index, seed in enumerate(job["seeds"]):
            pair = [idx.get(("main", arm, mix, int(seed))) for arm in (candidate, reference)]
            if any(entry is None for entry in pair):
                missing.append([mix, int(seed)])
                continue
            row: Dict[str, Any] = {"world_seed": int(seed), "world_index": index}
            for tag, entry in zip(("c", "r"), pair):
                mi_h = float(entry["record"]["mass_integral"])
                mi_p = float(entry["prefix"]["record"]["mass_integral"])
                row[f"mi10_{tag}"] = mi_h
                row[f"mi5_{tag}"] = mi_p
                row[f"late_{tag}"] = _late_mean(mi_h, mi_p, horizon, prefix_frames)
                row[f"table_{tag}"] = entry["hazard"]
            row["d5"] = row["mi5_c"] - row["mi5_r"]
            row["d10"] = row["mi10_c"] - row["mi10_r"]
            row["dlate"] = row["late_c"] - row["late_r"]
            out[mix].append(row)
    return out, missing


def _smm(rows: Mapping[str, Sequence[Mapping[str, Any]]], key: str) -> Dict[str, Any]:
    from src.evaluation.screen_stats import stratified_mean_of_means

    return stratified_mean_of_means(
        {mix: [r[key] for r in mix_rows] for mix, mix_rows in rows.items()},
        confidence=C12_CONFIDENCE,
    )


def c3_statistic(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], bands: Sequence[str] = hazard.C3_BANDS
) -> Dict[str, Any]:
    from src.evaluation.screen_stats import cluster_bootstrap_rate_ratio, mh_rate_ratio

    pairs = {
        (mix, r["world_seed"]): (r["table_c"], r["table_r"])
        for mix, mix_rows in rows.items()
        for r in mix_rows
    }
    _keys, clusters = hazard.c3_clusters(pairs, bands)
    mh = mh_rate_ratio([row for rows_ in clusters for row in rows_], confidence=C3_CONFIDENCE)
    boot = (
        cluster_bootstrap_rate_ratio(
            clusters, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, confidence=C3_CONFIDENCE
        )
        if len(clusters) >= 2
        else None
    )
    by_mix = {}
    for mix, mix_rows in rows.items():
        sub = [
            stratum
            for r in mix_rows
            for stratum in hazard.paired_strata(r["table_c"], r["table_r"], bands)
        ]
        by_mix[mix] = mh_rate_ratio(sub, confidence=C3_CONFIDENCE) if sub else None
    return {"bands": list(bands), "mh": mh, "cluster_bootstrap": boot, "by_mix": by_mix}


def paired_sd_report(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """The candidate's paired SDs at H5000 (prefix) and H10000, per mix and pooled."""
    per_mix: Dict[str, Any] = {}
    for mix, mix_rows in rows.items():
        d5 = np.asarray([r["d5"] for r in mix_rows], float)
        d10 = np.asarray([r["d10"] for r in mix_rows], float)
        n = int(d5.size)
        corr = None
        if n >= 3 and d5.std() > 0 and d10.std() > 0:
            corr = float(np.corrcoef(d5, d10)[0, 1])
        per_mix[mix] = {
            "n": n,
            "mean_d5": float(d5.mean()) if n else None,
            "mean_d10": float(d10.mean()) if n else None,
            "sd_d5": float(d5.std(ddof=1)) if n >= 2 else None,
            "sd_d10": float(d10.std(ddof=1)) if n >= 2 else None,
            "corr_d5_d10": corr,
            "tie_fraction_h5000": float(np.mean(d5 == 0.0)) if n else None,
            "tie_fraction_h10000": float(np.mean(d10 == 0.0)) if n else None,
        }
    out: Dict[str, Any] = {"per_mix": per_mix}
    for tag in ("d5", "d10"):
        sds = [row[f"sd_{tag}"] for row in per_mix.values()]
        if sds and all(sd is not None for sd in sds):
            m = len(sds)
            out[f"rms_sd_{tag}"] = math.sqrt(sum(sd * sd for sd in sds) / m)
            out[f"stratified_se_{tag}_at_n"] = {
                str(n): math.sqrt(sum(sd * sd for sd in sds)) / (m * math.sqrt(n)) for n in SE_SIZES
            }
    return out


# ---------------------------------------------------------------- descriptives


def _arm_entries(idx: Index, arm: str) -> List[Mapping[str, Any]]:
    return [e for (role, a, _m, _s), e in sorted(idx.items()) if role == "main" and a == arm]


def arm_descriptives(
    entries: Sequence[Mapping[str, Any]], horizon: int, prefix_frames: int
) -> Dict[str, Any]:
    """Survival curve, hazard by band, causes, max mass and per-window rates of one arm."""
    if not entries:
        return {"episodes": 0}
    n = len(entries)
    deaths = [e["trajectory"]["death_frame"] for e in entries]
    step = max(1, horizon // 10)
    curve = {
        str(f): sum(1 for d in deaths if d is None or d > f) / n
        for f in range(step, horizon + 1, step)
    }
    causes: Dict[str, int] = {}
    for e in entries:
        cause = e["record"].get("probes", {}).get("death_cause")
        if int(e["record"].get("deaths", 0)):
            causes[str(cause)] = causes.get(str(cause), 0) + 1
    table = hazard.sum_tables([e["hazard"] for e in entries])
    windows: Dict[str, Any] = {}
    for window in hazard.WINDOWS:
        alive = sum(table["exposure"][b][window] for b in hazard.BANDS)
        if window == "pre":
            food = sum(e["prefix_observer"]["food"] for e in entries)
            burn = sum(e["prefix_observer"]["mass_lost"] for e in entries)
        else:
            food = sum(
                e["trajectory"]["final"]["food"] - e["prefix_observer"]["food"] for e in entries
            )
            burn = sum(
                e["trajectory"]["final"]["mass_lost"] - e["prefix_observer"]["mass_lost"]
                for e in entries
            )
        windows[window] = {
            "alive_frames": alive,
            "food_per_1000_alive": (1000.0 * food / alive) if alive else None,
            "burn_per_1000_alive": (1000.0 * burn / alive) if alive else None,
            "net_growth_per_1000_alive": (1000.0 * (food - burn) / alive) if alive else None,
        }
    max_mass = [float(e["record"]["max_mass"]) for e in entries]
    return {
        "episodes": n,
        "survival_curve": curve,
        "survival_at_prefix": sum(1 for d in deaths if d is None or d > prefix_frames) / n,
        "survival_at_horizon": sum(1 for d in deaths if d is None) / n,
        "death_causes": causes,
        "hazard_by_band_per_1000": hazard.rates_per_1000(table),
        "max_mass_mean": float(np.mean(max_mass)),
        "max_mass_max": float(np.max(max_mass)),
        "windows": windows,
        "mean_mi10": float(np.mean([e["record"]["mass_integral"] for e in entries])),
        "mean_mi5": float(np.mean([e["prefix"]["record"]["mass_integral"] for e in entries])),
    }


# ---------------------------------------------------------------- the decision


def lh1_decision(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    prefix_verified: bool,
    complete: bool,
    rules: Mapping[str, Any] = REGISTERED_RULES,
) -> Dict[str, Any]:
    """C1-C3 and the outcome for one candidate/reference contrast under ``rules``."""
    problems = validate_rules(rules)
    if problems:
        raise ValueError(f"invalid LH-1 rule set: {problems}")
    rules = {key: (list(v) if key == "c3_bands" else v) for key, v in rules.items()}
    reasons: List[str] = []
    try:
        c2 = _smm(rows, "d10")
        late = _smm(rows, "dlate")
        c1_stats = _smm(rows, "d5")
    except ValueError as exc:  # fewer than 2 worlds in a mix
        return {
            "outcome": INCOMPLETE,
            "reasons": [f"insufficient paired worlds: {exc}"],
            "label": "screen (non-authoritative)",
        }
    # C1
    if not prefix_verified:
        c1 = {"verdict": SEPARATE_CHECK_REQUIRED, "statistic": c1_stats}
        reasons.append("C1: a prefix control did not match; run the separate H5000 check")
    elif c1_stats["upper_below_zero"]:
        c1 = {"verdict": BLOCK, "statistic": c1_stats}
        reasons.append("C1: pooled 90% upper bound of the H5000 prefix delta < 0")
    elif c1_stats["strata_upper_below_zero"]:
        c1 = {"verdict": REASON_REQUIRED, "statistic": c1_stats}
        reasons.append(f"C1: mix upper bound < 0 in {c1_stats['strata_upper_below_zero']}")
    else:
        c1 = {"verdict": CLEAR, "statistic": c1_stats}
    # C2
    c2_reasons: List[str] = []
    if c2["upper_below_zero"]:
        c2_verdict = BLOCK
        c2_reasons.append("C2: pooled 90% upper bound of the H10000 delta < 0")
    elif c2["strata_upper_below_zero"]:
        c2_verdict = REASON_REQUIRED
        c2_reasons.append(f"C2: mix upper bound < 0 in {c2['strata_upper_below_zero']}")
    else:
        c2_verdict = CLEAR
    # C3 (conditional on C2's pooled point estimate, also when C2 is descriptive)
    c3 = c3_statistic(rows, rules["c3_bands"])
    mh = c3["mh"]
    c3_reasons: List[str] = []
    if not mh["estimable"]:
        c3_verdict = REASON_REQUIRED
        c3_reasons.append(f"C3: not estimable ({mh['reason']})")
    elif mh["lower_above_one"]:
        if c2["mean_of_means"] <= 0.0:
            c3_verdict = BLOCK
            c3_reasons.append("C3: big-body death-rate ratio lower bound > 1 and C2 point <= 0")
        else:
            c3_verdict = REASON_REQUIRED
            c3_reasons.append("C3: big-body death-rate ratio lower bound > 1 (C2 point > 0)")
    else:
        c3_verdict = CLEAR
    c2_rule = {"verdict": c2_verdict, "statistic": c2, "mode": rules["c2"]}
    c3_rule = {"verdict": c3_verdict, **c3, "mode": rules["c3"]}
    for rule, rule_reasons in ((c2_rule, c2_reasons), (c3_rule, c3_reasons)):
        if rule["mode"] == DESCRIPTIVE:
            rule["verdict_if_binding"] = rule["verdict"]
            rule["verdict"] = DROPPED
        else:
            reasons.extend(rule_reasons)
    c2_verdict, c3_verdict = c2_rule["verdict"], c3_rule["verdict"]
    verdicts = [c1["verdict"], c2_verdict, c3_verdict]
    if BLOCK in verdicts:
        outcome = BLOCK
    elif c1["verdict"] == SEPARATE_CHECK_REQUIRED or not complete:
        outcome = INCOMPLETE
        if not complete:
            reasons.append("the episode plan is incomplete")
    elif REASON_REQUIRED in verdicts:
        outcome = REASON_REQUIRED
    else:
        outcome = CLEAR
    sds = paired_sd_report(rows)
    d5_all = [r["d5"] for mix_rows in rows.values() for r in mix_rows]
    tie5 = float(np.mean(np.asarray(d5_all) == 0.0)) if d5_all else None
    flags = {
        "front_loading": bool(c1_stats["mean_of_means"] > 0.0 and late["ci"][1] < 0.0),
        "big_body_signature_escalate_template_v3": bool(
            tie5 is not None
            and tie5 > BIG_BODY_TIE_FRACTION
            and c2["mean_of_means"] >= BIG_BODY_C2_MEAN
        ),
    }
    return {
        "label": "screen (non-authoritative)",
        "outcome": outcome,
        "reasons": reasons,
        "rules": rules,
        "c1": c1,
        "c2": c2_rule,
        "c3": c3_rule,
        "late_window_delta": late,
        "tie_fraction_h5000_pooled": tie5,
        "flags": flags,
        "paired_sds": sds,
    }


def contrast_report(
    job: Mapping[str, Any],
    idx: Index,
    contrast: Mapping[str, str],
    *,
    prefix_verified: bool,
    complete: bool,
    rules: Mapping[str, Any] = REGISTERED_RULES,
) -> Dict[str, Any]:
    rows, missing = contrast_rows(job, idx, contrast["candidate"], contrast["reference"])
    decision = lh1_decision(
        rows, prefix_verified=prefix_verified, complete=complete and not missing, rules=rules
    )
    return {
        **dict(contrast),
        "missing_pairs": missing,
        "worlds_per_mix": {mix: len(r) for mix, r in rows.items()},
        "decision": decision,
        "per_world": {
            mix: [{k: v for k, v in r.items() if not k.startswith("table_")} for r in mix_rows]
            for mix, mix_rows in rows.items()
        },
    }


def descriptives(job: Mapping[str, Any], idx: Index) -> Dict[str, Any]:
    return {
        arm: arm_descriptives(
            _arm_entries(idx, arm), int(job["horizon"]), int(job["prefix_frames"])
        )
        for arm in job["arms"]
    }


def informative_deaths(c3: Mapping[str, Any]) -> Optional[float]:
    mh = c3["mh"]
    return min(mh["events_candidate"], mh["events_baseline"])
