"""The shared calibration's report: LH-1 on its two controls, kill rules K1-K6 and G1-G5.

Pre-registered in ``protocol.md`` (section "Shared calibration"), from decision memo B:
gate-1's K1-K6 (they decide whether template v3 is built, and in which mode) plus gate-2's
requirements (the v7 negative control comes out CLEAR, T is BLOCKed) and its kill rules for
LH-1 itself. Contrasts: ``negative_control`` = released v8 (``I``) vs v7 (``V7``);
``positive_control`` = growth-ceiling arm ``T`` vs v8 (``I``). Pure: reads entries only.

Order (pre-registered, protocol section 6):

1. Both contrasts are decided under LH-1 **as registered** (C2 and C3 binding, C3 at mass
   >= 500). K1-K6 and the measurement rules G3 (paired SD10) and G4 (informative deaths,
   with the mass >= 300 fallback) read only measurements, never a verdict.
2. G3/G4 fix the **adopted rule set**: G3 makes C2 descriptive (its pooled point still gates
   C3); G4 moves C3 to mass >= 300 when both contrasts reach 40 informative deaths per arm
   there, else makes C3 descriptive.
3. Both contrasts are decided again under the adopted rule set, and G1 (v8 vs v7 CLEAR on
   every rule that still decides) and G2 (T BLOCKed by a C2 or C3 that still decides) are
   judged on that adopted LH-1. LH-1 is ADOPTABLE only if both hold; with C2 and C3 both
   descriptive, nothing can block T and LH-1 is DEMOTED.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping

from research.longh_screen import decide, hazard

# Gate-1's planning model (SIMD donors, v8 - v7, per mix): K6 compares the measured D10
# means and SDs with these.
MODEL_D10_MEAN = {"frozen": 93.0, "scripted": 20.0, "mixed": 38.0}
MODEL_D10_SD = {"frozen": 268.0, "scripted": 251.0, "mixed": 213.0}
K2_SE_AT_63 = 27.0
K4_MAX_LIVE_RATIO = 2.2
K5_MIN_CORR = 0.9
K6_TOLERANCE = 0.40
G3_MAX_PAIRED_SD10 = 400.0
G4_MIN_INFORMATIVE_DEATHS = 40
FROZEN_LH1_WORLDS_PER_MIX = 48
FROZEN_M10 = 40.0
OC_MIN_PASS_PROBABILITY = 0.75
Z95, Z80 = 1.6448536269514722, 0.8416212335729143
ADOPTABLE, KILLED, DEMOTED = "ADOPTABLE", "KILLED", "DEMOTED"
BUILD, PENDING_OC_RERUN = "BUILD", "PENDING_OC_RERUN"
# Pre-data projections (protocol section 7, from saved records): K6 fires on noise alone.
K6_PROJECTED_FIRE_PROBABILITY_IF_MODEL_TRUE = 0.75


def _per_mix(report: Mapping[str, Any]) -> Dict[str, Any]:
    return report["decision"]["paired_sds"]["per_mix"]


def k_rules(
    neg: Mapping[str, Any],
    prefix: Mapping[str, Any],
    parity: Mapping[str, Any],
) -> Dict[str, Any]:
    """Gate-1's K1-K6 (template v3 viability; computed on the v8 - v7 contrast)."""
    per_mix = _per_mix(neg)
    sds = [row["sd_d10"] for row in per_mix.values()]
    out: Dict[str, Any] = {}
    # K1 prefix identity (SIMD controls and the live prefixes).
    live_prefix_ok = not parity["missing"] and all(
        row["prefix_identical"] for row in parity["rows"]
    )
    k1 = not (prefix["verified"] and live_prefix_ok)
    out["K1_prefix_identity"] = {
        "fires": k1,
        "simd_controls_identical": f"{prefix['identical']}/{prefix['planned']}",
        "live_prefixes_identical": live_prefix_ok,
        "action": (
            "drop the nested design: no template v3; LH-1 keeps the separate H5000 check"
            if k1
            else None
        ),
    }
    # K2 variance (mode L viability).
    se63 = (
        math.sqrt(sum(sd * sd for sd in sds)) / (len(sds) * math.sqrt(63))
        if all(sd is not None for sd in sds)
        else None
    )
    k2 = se63 is None or se63 > K2_SE_AT_63
    out["K2_variance"] = {
        "fires": k2,
        "stratified_se_d10_at_63": se63,
        "threshold": K2_SE_AT_63,
        "action": "mode L dead; template v3 only in mode S" if k2 else None,
    }
    # K3 live vs SIMD parity at H10000.
    k3 = not parity["all_identical"]
    out["K3_parity"] = {
        "fires": k3,
        "identical": f"{parity['identical']}/{parity['planned']}",
        "action": (
            "mode S dead" + ("; with K2 also firing, abandon template v3" if k2 else "")
            if k3
            else None
        ),
    }
    # K4 live cost ratio H10000 / H5000 prefix (pause-corrected wall times).
    ratio = parity["live_h_over_prefix_cost_ratio"]
    k4 = ratio is None or ratio > K4_MAX_LIVE_RATIO
    out["K4_live_cost"] = {
        "fires": k4,
        "ratio": ratio,
        "threshold": K4_MAX_LIVE_RATIO,
        "action": "mode L dead" if k4 else None,
    }

    # K5 redundancy.
    def k5_mix(row: Mapping[str, Any]) -> bool:
        corr, d5, d10 = row["corr_d5_d10"], row["mean_d5"], row["mean_d10"]
        if corr is None or d5 is None or d10 is None or d5 <= 0:
            return False
        return corr >= K5_MIN_CORR and 1.0 <= d10 / d5 <= 3.0

    k5 = all(k5_mix(row) for row in per_mix.values())
    out["K5_redundancy"] = {
        "fires": k5,
        "per_mix": {
            mix: {
                "corr_d5_d10": row["corr_d5_d10"],
                "d10_over_d5": (
                    row["mean_d10"] / row["mean_d5"]
                    if row["mean_d5"] not in (None, 0.0) and row["mean_d10"] is not None
                    else None
                ),
            }
            for mix, row in per_mix.items()
        },
        "action": "no template v3; keep only the nested Tier-1 check" if k5 else None,
    }
    # K6 model miss.
    outside = []
    for mix, row in per_mix.items():
        mean_ok = row["mean_d10"] is not None and abs(row["mean_d10"] - MODEL_D10_MEAN[mix]) <= (
            K6_TOLERANCE * abs(MODEL_D10_MEAN[mix])
        )
        sd_ok = row["sd_d10"] is not None and abs(row["sd_d10"] - MODEL_D10_SD[mix]) <= (
            K6_TOLERANCE * MODEL_D10_SD[mix]
        )
        if not (mean_ok and sd_ok):
            outside.append(mix)
    k6 = len(outside) >= 2
    out["K6_model_miss"] = {
        "fires": k6,
        "mixes_outside_40pct": outside,
        "model_mean_d10": MODEL_D10_MEAN,
        "model_sd_d10": MODEL_D10_SD,
        "projected_fire_probability_if_model_true": K6_PROJECTED_FIRE_PROBABILITY_IF_MODEL_TRUE,
        "note": (
            "at n = 32 the +-40% band on the model means (scripted +-8, mixed +-15) is far "
            "inside the sampling error (SE about 44 / 38), so K6 fires about 75% of the time "
            "even when gate-1's model is exactly right: a K6 fire is not evidence of a model "
            "miss, it only means the OC must be re-run with the measured inputs"
        ),
        "action": (
            "re-run gate-1's operating characteristics with the measured inputs before "
            "freezing M10 and alpha; stop template v3 if P(PASS | benign, D10 = D5 = MDE) < "
            f"{OC_MIN_PASS_PROBABILITY} in the chosen mode"
            if k6
            else None
        ),
    }
    return out


# ---------------------------------------------------------------- gate-2's rules


def g1_rule(neg: Mapping[str, Any]) -> Dict[str, Any]:
    """G1: the v8-vs-v7 promotion comes out CLEAR on every rule that still decides.

    A descriptive (``DROPPED``) rule is not judged; a C1 that needs the separate H5000 check
    (prefix mismatch) is judged by that check (G5), not here.
    """
    dec = neg["decision"]
    verdicts = {name: dec.get(name, {}).get("verdict") for name in ("c1", "c2", "c3")}
    ok = (decide.CLEAR, decide.SEPARATE_CHECK_REQUIRED, decide.DROPPED)
    fires = any(v not in ok for v in verdicts.values()) or bool(neg["missing_pairs"])
    return {
        "fires": fires,
        "outcome": dec["outcome"],
        "rule_verdicts": verdicts,
        "blocked_by_c2_or_c3": decide.BLOCK in (verdicts["c2"], verdicts["c3"]),
        "action": (
            "LH-1 miscalibrated: redesign or drop it (memo B: v7 must come out CLEAR)"
            if fires
            else None
        ),
    }


def g2_rule(pos: Mapping[str, Any]) -> Dict[str, Any]:
    """G2: growth-ceiling T is BLOCKed by a C2 or C3 that still decides (not by C1)."""
    dec = pos["decision"]
    rules = dec.get("rules") or decide.REGISTERED_RULES
    binding = decide.binding_rules(rules)
    blocked_by = [name for name in ("c2", "c3") if dec.get(name, {}).get("verdict") == decide.BLOCK]
    fires = not blocked_by
    if not binding:
        action = (
            "G3/G4 left no binding C2 or C3: LH-1 reduces to C1 (the existing H5000 check); "
            "demote it to descriptive-only"
        )
    else:
        action = "LH-1 has no power against its main threat: demote it to descriptive-only"
    return {
        "fires": fires,
        "outcome": dec["outcome"],
        "binding_long_horizon_rules": binding,
        "blocked_by": blocked_by,
        "c2": dec.get("c2", {}).get("verdict"),
        "c3": dec.get("c3", {}).get("verdict"),
        "action": action if fires else None,
    }


def g3_rule(neg: Mapping[str, Any], pos: Mapping[str, Any]) -> Dict[str, Any]:
    """G3: measured paired SD10 above 400 in >= 2 mixes, in either contrast (a measurement)."""
    over = {}
    for name, report in (("negative_control", neg), ("positive_control", pos)):
        over[name] = [
            mix
            for mix, row in _per_mix(report).items()
            if row["sd_d10"] is not None and row["sd_d10"] > G3_MAX_PAIRED_SD10
        ]
    fires = any(len(mixes) >= 2 for mixes in over.values())
    return {
        "fires": fires,
        "mixes_above_400": over,
        "action": (
            "C2 becomes descriptive (no BLOCK, no flag); its pooled point still gates C3"
            if fires
            else None
        ),
    }


def g4_rule(neg: Mapping[str, Any], pos: Mapping[str, Any]) -> Dict[str, Any]:
    """G4: fewer than 40 informative deaths per arm at mass >= 500 in either contrast."""
    counts = {
        name: decide.informative_deaths(report["decision"]["c3"])
        for name, report in (("negative_control", neg), ("positive_control", pos))
        if "c3" in report["decision"]
    }
    fires = (
        any(v is None or v < G4_MIN_INFORMATIVE_DEATHS for v in counts.values()) or len(counts) < 2
    )
    return {
        "fires": fires,
        "min_informative_deaths_per_arm": counts,
        "threshold": G4_MIN_INFORMATIVE_DEATHS,
    }


def g5_rule(prefix: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "fires": not prefix["verified"],
        "action": "keep the separate H5000 check (not a kill)" if not prefix["verified"] else None,
    }


def g_rules(
    neg: Mapping[str, Any], pos: Mapping[str, Any], prefix: Mapping[str, Any]
) -> Dict[str, Any]:
    """G1-G5 on one pair of contrast reports (no fallback, no rule adjustment)."""
    return {
        "G1_negative_control_clear": g1_rule(neg),
        "G2_positive_control_blocked": g2_rule(pos),
        "G3_paired_sd10": g3_rule(neg, pos),
        "G4_c3_informative_deaths": g4_rule(neg, pos),
        "G5_prefix_control": g5_rule(prefix),
    }


def c3_fallback(job: Mapping[str, Any], idx: decide.Index) -> Dict[str, Any]:
    """G4's pre-declared fallback: informative deaths per arm with C3 at mass >= 300."""
    out = {}
    for contrast in job["contrasts"]:
        rows, _missing = decide.contrast_rows(
            job, idx, contrast["candidate"], contrast["reference"]
        )
        stat = decide.c3_statistic(rows, hazard.C3_FALLBACK_BANDS)
        out[contrast["name"]] = {
            "informative_deaths": decide.informative_deaths(stat),
            "mh": stat["mh"],
        }
    ok = all(
        row["informative_deaths"] is not None
        and row["informative_deaths"] >= G4_MIN_INFORMATIVE_DEATHS
        for row in out.values()
    )
    return {"per_contrast": out, "switch_to_mass_300": ok, "drop_c3": not ok}


def adopted_rules(g3: Mapping[str, Any], g4: Mapping[str, Any]) -> Dict[str, Any]:
    """The LH-1 rule set after G3/G4 (pre-registered; protocol section 6)."""
    rules = {
        key: (list(v) if key == "c3_bands" else v) for key, v in decide.REGISTERED_RULES.items()
    }
    if g3["fires"]:
        rules["c2"] = decide.DESCRIPTIVE
    if g4["fires"]:
        if g4["fallback"]["switch_to_mass_300"]:
            rules["c3_bands"] = list(hazard.C3_FALLBACK_BANDS)
        else:
            rules["c3"] = decide.DESCRIPTIVE
    return rules


def describe_rules(rules: Mapping[str, Any]) -> Dict[str, str]:
    fallback = list(rules["c3_bands"]) == list(hazard.C3_FALLBACK_BANDS)
    c3_band = "mass >= 300" if fallback else "mass >= 500"
    return {
        "c2": (
            "binding"
            if rules["c2"] == decide.BINDING
            else "descriptive (G3): reported, never blocks or flags; its pooled point still "
            "gates C3"
        ),
        "c3": (
            f"binding at {c3_band}"
            if rules["c3"] == decide.BINDING
            else f"descriptive (G4): reported at {c3_band}, never blocks or flags"
        ),
    }


# ---------------------------------------------------------------- freeze and report


def oc_rerun(kills: Mapping[str, Any]) -> Dict[str, Any]:
    """K6's binding follow-up, which no code here computes: PENDING when K6 fires."""
    fires = bool(kills["K6_model_miss"]["fires"])
    return {
        "status": "PENDING" if fires else "NOT_REQUIRED",
        "required_before": "freezing M10 and alpha, and building template v3" if fires else None,
        "stop_rule": (
            f"stop template v3 if P(PASS | benign, D10 = D5 = MDE) < {OC_MIN_PASS_PROBABILITY} "
            "in the chosen mode, with the measured D10 means and SDs as inputs"
        ),
        "note": kills["K6_model_miss"]["note"],
    }


def freeze(
    neg: Mapping[str, Any],
    pos: Mapping[str, Any],
    kills: Mapping[str, Any],
    *,
    lh1_verdict: str,
    rules: Mapping[str, Any],
) -> Dict:
    """Values the amendment freezes after a calibration that does not kill LH-1."""
    rows = {}
    for name, report in (("negative_control", neg), ("positive_control", pos)):
        sds = report["decision"]["paired_sds"]
        se48 = (sds.get("stratified_se_d10_at_n") or {}).get(str(FROZEN_LH1_WORLDS_PER_MIX))
        rows[name] = {
            "paired_sd_d10_per_mix": {mix: row["sd_d10"] for mix, row in sds["per_mix"].items()},
            "paired_sd_d5_per_mix": {mix: row["sd_d5"] for mix, row in sds["per_mix"].items()},
            "c2_se_at_48": se48,
            "c2_deficit_blocked_80pct_at_48": None if se48 is None else (Z95 + Z80) * se48,
            "c3_informative_deaths_per_arm": decide.informative_deaths(report["decision"]["c3"]),
        }
    adopted = lh1_verdict == ADOPTABLE
    k6 = bool(kills["K6_model_miss"]["fires"])
    return {
        "lh1_worlds_per_mix": FROZEN_LH1_WORLDS_PER_MIX if adopted else None,
        "lh1_rules": dict(rules) if adopted else None,
        "lh1_rules_described": describe_rules(rules) if adopted else None,
        "m10": None if k6 else FROZEN_M10,
        "m10_note": (
            "PENDING: re-run the OC with the measured inputs first (K6)"
            if k6
            else "gate-1 margin 40 stands (model within 40% in at least 2 mixes)"
        ),
        "oc_rerun": oc_rerun(kills),
        "measured": rows,
    }


def lh1_verdict(ready: bool, complete: bool, kills: Mapping[str, Any]) -> str:
    if not ready or not complete:
        return "INCOMPLETE"
    if kills["G1_negative_control_clear"]["fires"]:
        return KILLED
    if kills["G2_positive_control_blocked"]["fires"]:
        return DEMOTED
    return ADOPTABLE


def template_v3_verdict(ready: bool, complete: bool, kills: Mapping[str, Any]) -> Dict[str, Any]:
    """Build template v3 only if K1/K5 do not fire and a mode survives (K6: OC re-run first)."""
    if not ready:
        return {"verdict": None, "modes": []}
    modes: List[str] = []
    if not kills["K3_parity"]["fires"]:
        modes.append("S")
    if not (kills["K2_variance"]["fires"] or kills["K4_live_cost"]["fires"]):
        modes.append("L")
    killed = kills["K1_prefix_identity"]["fires"] or kills["K5_redundancy"]["fires"] or not modes
    if not complete:
        verdict = "INCOMPLETE"
    elif killed:
        verdict = KILLED
    elif kills["K6_model_miss"]["fires"]:
        verdict = PENDING_OC_RERUN
    else:
        verdict = BUILD
    return {"verdict": verdict, "modes": [] if killed else modes}


def calibration_report(job: Mapping[str, Any], idx: decide.Index, complete: bool) -> Dict:
    prefix = decide.prefix_control_report(job, idx)
    parity = decide.live_parity_report(job, idx)
    registered_rules = job.get("rules") or decide.REGISTERED_RULES

    def decide_all(rules: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            c["name"]: decide.contrast_report(
                job, idx, c, prefix_verified=prefix["verified"], complete=complete, rules=rules
            )
            for c in job["contrasts"]
        }

    registered = decide_all(registered_rules)
    reports = registered
    ready = all("paired_sds" in r["decision"] for r in registered.values())
    kills: Dict[str, Any] = {}
    rules: Dict[str, Any] = dict(registered_rules)
    as_registered: Dict[str, Any] = {}
    if ready:
        neg_r, pos_r = registered["negative_control"], registered["positive_control"]
        kills.update(k_rules(neg_r, prefix, parity))
        g3 = g3_rule(neg_r, pos_r)
        g4 = g4_rule(neg_r, pos_r)
        if g4["fires"]:
            g4["fallback"] = c3_fallback(job, idx)
        rules = adopted_rules(g3, g4)
        if rules != {k: (list(v) if k == "c3_bands" else v) for k, v in registered_rules.items()}:
            reports = decide_all(rules)
        neg, pos = reports["negative_control"], reports["positive_control"]
        kills.update(
            {
                "G1_negative_control_clear": g1_rule(neg),
                "G2_positive_control_blocked": g2_rule(pos),
                "G3_paired_sd10": g3,
                "G4_c3_informative_deaths": g4,
                "G5_prefix_control": g5_rule(prefix),
            }
        )
        as_registered = {
            "G1_fires": g1_rule(neg_r)["fires"],
            "G2_fires": g2_rule(pos_r)["fires"],
            "note": "G1/G2 under LH-1 as registered; reported only, the verdict uses the "
            "adopted rule set",
        }
    verdict = lh1_verdict(ready, complete, kills) if ready else "INCOMPLETE"
    v3 = template_v3_verdict(ready, complete, kills)
    neg, pos = reports["negative_control"], reports["positive_control"]
    return {
        "complete": complete,
        "ready": ready,
        "prefix_controls": prefix,
        "live_parity": parity,
        "rules_registered": dict(registered_rules),
        "rules_adopted": rules if ready else None,
        "contrasts": reports,
        "contrasts_as_registered": registered if reports is not registered else None,
        "kill_rules": kills,
        "g1_g2_as_registered": as_registered or None,
        "verdicts": {
            "lh1": verdict,
            "lh1_rules": rules if verdict == ADOPTABLE else None,
            "lh1_rules_described": describe_rules(rules) if ready else None,
            "lh1_c2_dropped": bool(ready and rules["c2"] == decide.DESCRIPTIVE),
            "lh1_c3": (
                None
                if not ready
                else (
                    "drop"
                    if rules["c3"] == decide.DESCRIPTIVE
                    else (
                        "switch to mass >= 300"
                        if list(rules["c3_bands"]) == list(hazard.C3_FALLBACK_BANDS)
                        else "keep (mass >= 500)"
                    )
                )
            ),
            "lh1_c1_from_prefix": bool(prefix["verified"]),
            "template_v3": v3["verdict"],
            "template_v3_modes": v3["modes"],
        },
        "freeze": freeze(neg, pos, kills, lh1_verdict=verdict, rules=rules) if ready else None,
    }
