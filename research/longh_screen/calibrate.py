"""The shared calibration's report: LH-1 on its two controls, kill rules K1-K6 and G1-G4.

Pre-registered in ``protocol.md`` (section "Shared calibration"), from decision memo B:
gate-1's K1-K6 (they decide whether template v3 is built, and in which mode) plus gate-2's
requirements (the v7 negative control comes out CLEAR, T is BLOCKed) and its kill rules for
LH-1 itself. Contrasts: ``negative_control`` = released v8 (``I``) vs v7 (``V7``);
``positive_control`` = growth-ceiling arm ``T`` vs v8 (``I``). Pure: reads entries only.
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
Z95, Z80 = 1.6448536269514722, 0.8416212335729143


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
            "drop the nested design: no template v3; LH-1 keeps the separate H5000 " "check"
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
    # K4 live cost ratio H10000 / H5000 prefix.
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
        "action": (
            "re-run gate-1's operating characteristics with the measured inputs before "
            "freezing M10 and alpha; stop if P(PASS | benign, D10 = D5 = MDE) < 0.75"
            if k6
            else None
        ),
    }
    return out


def g_rules(
    neg: Mapping[str, Any], pos: Mapping[str, Any], prefix: Mapping[str, Any]
) -> Dict[str, Any]:
    """Gate-2's requirements and kill rules for LH-1 itself."""
    out: Dict[str, Any] = {}
    neg_dec, pos_dec = neg["decision"], pos["decision"]
    neg_blocked_c23 = (
        neg_dec.get("c2", {}).get("verdict") == decide.BLOCK
        or neg_dec.get("c3", {}).get("verdict") == decide.BLOCK
    )
    # CLEAR on every rule that ran; a C1 that needs the separate H5000 check (prefix
    # mismatch, G5) is judged by that check, not here.
    rule_verdicts = [
        neg_dec.get("c1", {}).get("verdict"),
        neg_dec.get("c2", {}).get("verdict"),
        neg_dec.get("c3", {}).get("verdict"),
    ]
    g1 = any(
        v not in (decide.CLEAR, decide.SEPARATE_CHECK_REQUIRED) for v in rule_verdicts
    ) or bool(neg["missing_pairs"])
    out["G1_negative_control_clear"] = {
        "fires": g1,
        "outcome": neg_dec["outcome"],
        "rule_verdicts": dict(zip(("c1", "c2", "c3"), rule_verdicts)),
        "blocked_by_c2_or_c3": neg_blocked_c23,
        "action": (
            "LH-1 miscalibrated: redesign or drop it (memo B: v7 must come out CLEAR)"
            if g1
            else None
        ),
    }
    pos_blocked = (
        pos_dec.get("c2", {}).get("verdict") == decide.BLOCK
        or pos_dec.get("c3", {}).get("verdict") == decide.BLOCK
    )
    out["G2_positive_control_blocked"] = {
        "fires": not pos_blocked,
        "outcome": pos_dec["outcome"],
        "c2": pos_dec.get("c2", {}).get("verdict"),
        "c3": pos_dec.get("c3", {}).get("verdict"),
        "action": (
            None
            if pos_blocked
            else "LH-1 has no power against its main threat: demote it to descriptive-only"
        ),
    }
    over = {}
    for name, report in (("negative_control", neg), ("positive_control", pos)):
        over[name] = [
            mix
            for mix, row in _per_mix(report).items()
            if row["sd_d10"] is not None and row["sd_d10"] > G3_MAX_PAIRED_SD10
        ]
    g3 = any(len(mixes) >= 2 for mixes in over.values())
    out["G3_paired_sd10"] = {
        "fires": g3,
        "mixes_above_400": over,
        "action": "drop C2; keep C3 and the descriptives" if g3 else None,
    }
    counts = {
        name: decide.informative_deaths(report["decision"]["c3"])
        for name, report in (("negative_control", neg), ("positive_control", pos))
        if "c3" in report["decision"]
    }
    g4 = any(v is None or v < G4_MIN_INFORMATIVE_DEATHS for v in counts.values()) or len(counts) < 2
    out["G4_c3_informative_deaths"] = {
        "fires": g4,
        "min_informative_deaths_per_arm": counts,
        "threshold": G4_MIN_INFORMATIVE_DEATHS,
    }
    out["G5_prefix_control"] = {
        "fires": not prefix["verified"],
        "action": "keep the separate H5000 check (not a kill)" if not prefix["verified"] else None,
    }
    return out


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


def freeze(neg: Mapping[str, Any], pos: Mapping[str, Any], kills: Mapping[str, Any]) -> Dict:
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
        }
    lh1_killed = (
        kills["G1_negative_control_clear"]["fires"] or kills["G2_positive_control_blocked"]["fires"]
    )
    return {
        "lh1_worlds_per_mix": None if lh1_killed else FROZEN_LH1_WORLDS_PER_MIX,
        "m10": None if kills["K6_model_miss"]["fires"] else FROZEN_M10,
        "m10_note": (
            "re-run the OC with the measured inputs first (K6)"
            if kills["K6_model_miss"]["fires"]
            else "gate-1 margin 40 stands (model within 40% in at least 2 mixes)"
        ),
        "measured": rows,
    }


def calibration_report(job: Mapping[str, Any], idx: decide.Index, complete: bool) -> Dict:
    prefix = decide.prefix_control_report(job, idx)
    parity = decide.live_parity_report(job, idx)
    reports = {
        c["name"]: decide.contrast_report(
            job, idx, c, prefix_verified=prefix["verified"], complete=complete
        )
        for c in job["contrasts"]
    }
    neg, pos = reports["negative_control"], reports["positive_control"]
    ready = all("paired_sds" in r["decision"] for r in reports.values())
    kills: Dict[str, Any] = {}
    if ready:
        kills.update(k_rules(neg, prefix, parity))
        kills.update(g_rules(neg, pos, prefix))
        if kills["G4_c3_informative_deaths"]["fires"]:
            kills["G4_c3_informative_deaths"]["fallback"] = c3_fallback(job, idx)
    lh1_killed = bool(
        ready
        and (
            kills["G1_negative_control_clear"]["fires"]
            or kills["G2_positive_control_blocked"]["fires"]
        )
    )
    template_v3_killed = bool(
        ready
        and (
            kills["K1_prefix_identity"]["fires"]
            or kills["K5_redundancy"]["fires"]
            or (kills["K2_variance"]["fires"] and kills["K3_parity"]["fires"])
        )
    )
    modes: List[str] = []
    if ready and not template_v3_killed:
        if not kills["K3_parity"]["fires"]:
            modes.append("S")
        if not (kills["K2_variance"]["fires"] or kills["K4_live_cost"]["fires"]):
            modes.append("L")
    return {
        "complete": complete,
        "ready": ready,
        "prefix_controls": prefix,
        "live_parity": parity,
        "contrasts": reports,
        "kill_rules": kills,
        "verdicts": {
            "lh1": (
                "INCOMPLETE"
                if not ready or not complete
                else ("KILLED" if lh1_killed else "ADOPTABLE")
            ),
            "lh1_c2_dropped": bool(ready and kills["G3_paired_sd10"]["fires"]),
            "lh1_c3": (
                None
                if not ready
                else (
                    "keep (mass >= 500)"
                    if not kills["G4_c3_informative_deaths"]["fires"]
                    else (
                        "switch to mass >= 300"
                        if kills["G4_c3_informative_deaths"]["fallback"]["switch_to_mass_300"]
                        else "drop"
                    )
                )
            ),
            "lh1_c1_from_prefix": bool(prefix["verified"]),
            "template_v3": None if not ready else ("KILLED" if template_v3_killed else "BUILD"),
            "template_v3_modes": modes,
        },
        "freeze": freeze(neg, pos, kills) if ready else None,
    }
