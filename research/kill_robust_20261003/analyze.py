#!/usr/bin/env python3
"""Offline analysis of the kill-opportunity census (C) and opponent-robustness probe (D).

Reads fan-out run directories (``<run>/records/<wrapper>__h<H>__live/<arm>-<mix>-<seed>.json``)
and writes one JSON summary (create-only)::

    ./venv/bin/python -m research.kill_robust_20261003.analyze census RUN_DIR... --out C.json
    ./venv/bin/python -m research.kill_robust_20261003.analyze robust RUN_DIR... --out D.json

Descriptive only (Tier-0 / Tier-1): no decision rule, no gate.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.kill_robust_20261003 import kill_census as kc  # noqa: E402
from research.runpod_fanout import jobspec  # noqa: E402

MIXES = ("scripted", "frozen", "mixed")
CONF = 0.90


def load(run_dirs: Iterable[Path], wrappers: Sequence[str]) -> List[Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for d in run_dirs:
        root = Path(d) / "records" if (Path(d) / "records").is_dir() else Path(d)
        for p in sorted(root.rglob("*.json")):
            if p.name.startswith("."):
                continue
            e = json.loads(p.read_text())
            wid = (e.get("fanout") or {}).get("wrapper")
            if wid not in wrappers:
                continue
            key = str(p.relative_to(root))
            if key in out and jobspec.deterministic_bytes(out[key]) != jobspec.deterministic_bytes(
                e
            ):
                raise SystemExit(f"{key} differs between run dirs")
            out[key] = e
    return list(out.values())


def mean_ci(values: Sequence[float]) -> Dict[str, Any]:
    from src.scripts.eval_stats import student_t_isf

    n = len(values)
    if n == 0:
        return {"n": 0}
    m = st.fmean(values)
    if n < 2:
        return {"n": n, "mean": m}
    sd = st.stdev(values)
    half = student_t_isf((1 - CONF) / 2, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "lo90": m - half, "hi90": m + half}


def pooled(by_mix: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
    """Equal-weight mean of mix means, Welch-Satterthwaite df, 90% two-sided interval."""
    from src.scripts.eval_stats import student_t_isf

    mixes = [m for m in MIXES if len(by_mix.get(m, ())) >= 2]
    if not mixes:
        return {}
    k = len(mixes)
    means = [st.fmean(by_mix[m]) for m in mixes]
    v = [st.variance(by_mix[m]) / len(by_mix[m]) for m in mixes]
    se2 = sum(v) / k**2
    mean = sum(means) / k
    if se2 == 0:
        return {"mean": mean, "se": 0.0, "lo90": mean, "hi90": mean, "mixes": mixes}
    df = se2**2 / sum((vi / k**2) ** 2 / (len(by_mix[m]) - 1) for vi, m in zip(v, mixes))
    half = student_t_isf((1 - CONF) / 2, df) * math.sqrt(se2)
    return {
        "mean": mean,
        "se": math.sqrt(se2),
        "df": df,
        "lo90": mean - half,
        "hi90": mean + half,
        "mixes": mixes,
    }


# --------------------------------------------------------------------------- C: census


def clusters(events: Sequence[Mapping[str, Any]], pred) -> List[List[Mapping[str, Any]]]:
    """Group flagged events per opponent into windows (gap <= DEPTH frames)."""
    out: List[List[Mapping[str, Any]]] = []
    last: Dict[int, List[Mapping[str, Any]]] = {}
    for ev in sorted(events, key=lambda e: (e["sid"], e["t"])):
        if not pred(ev):
            continue
        cur = last.get(ev["sid"])
        if cur is not None and ev["t"] - cur[-1]["t"] <= kc.DEPTH:
            cur.append(ev)
        else:
            cur = [ev]
            out.append(cur)
            last[ev["sid"]] = cur
    return out


def forced_pred(m: int):
    return lambda ev: bool(ev[f"kill{m}"]) and any(
        ev["surv"][a] > m for a in range(6) if ev["surv"][a] >= 0
    )


def replay_pred(m: int):
    return lambda ev: bool(ev.get(f"rkill{m}"))


def space_of(ev: Mapping[str, Any], action: int) -> float:
    return float(ev["space"][action % 3])


def census_episode(e: Mapping[str, Any], horizon: int) -> Dict[str, Any]:
    k = e["veto_diagnostics"]["kill_census"]
    r = e["record"]
    out: Dict[str, Any] = {
        "mix": e["mix"],
        "world_seed": e["world_seed"],
        "mass_integral": r["mass_integral"],
        "survival_fraction": r["survival_fraction"],
        "record_kills": r["kills"],
        "decisions": k["decisions"],
        "frames_with_near": k["frames_with_near_opponent"],
        "events_dropped": k["events_dropped"],
        "analysis_seconds_per_decision": k["analysis_seconds"] / max(1, k["decisions"]),
    }
    counts = k["counts"]
    for name in ("actual_kills", "actual_kills_near", "actual_kills_flagged"):
        out[name] = counts.get(name, 0)
    out["actual_kill_corpse"] = k["corpse"].get("actual_kills", 0)
    # Kills credited in the hero's last observed frame (its fatal frame or the horizon) are
    # read from gs.frame_kills only at a next decision, so the census cannot attribute them.
    out["unattributed_final_frame_kills"] = r["kills"] - out["actual_kills"]
    events = k["events"]
    for m in kc.HORIZONS:
        out[f"forced_pairs_m{m}"] = counts.get(f"forced_opportunity_m{m}", 0)
        out[f"forced_inevitable_pairs_m{m}"] = counts.get(f"forced_inevitable_m{m}", 0)
        out[f"replay_pairs_m{m}"] = counts.get(f"replay_opportunity_m{m}", 0)
        for kind, pred in (("forced", forced_pred(m)), ("replay", replay_pred(m))):
            cl = clusters(events, pred)
            tag = "ftaken" if kind == "forced" else "rtaken"
            taken = [c for c in cl if any(ev.get(f"{tag}{m}") for ev in c)]
            untaken = [c for c in cl if c not in taken]
            out[f"{kind}_windows_m{m}"] = len(cl)
            out[f"{kind}_windows_taken_m{m}"] = len(taken)
            out[f"{kind}_untaken_corpse_m{m}"] = sum(max(ev["corpse"] for ev in c) for c in untaken)
            # Mass-integral headroom upper bound: corpse eaten at once, kept to the horizon.
            out[f"{kind}_untaken_mass_integral_ub_m{m}"] = sum(
                max(ev["corpse"] for ev in c) * max(0, horizon - c[0]["t"]) / horizon
                for c in untaken
            )
            if kind == "forced":
                # Risk: free-space of the best killing action vs v8's action, first frame.
                worse = 0
                for c in untaken:
                    ev = c[0]
                    best = max(space_of(ev, a) for a in ev[f"kill{m}"])
                    worse += int(best < space_of(ev, ev["chosen"]))
                out[f"forced_untaken_space_worse_m{m}"] = worse
            else:
                dies = 0
                for c in untaken:
                    ev = c[0]
                    kills = ev[f"rkill{m}"]
                    if all(ev["replay"][str(a)][1] != kc.ESCAPED for a in kills):
                        dies += 1
                out[f"replay_untaken_hero_line_dies4_m{m}"] = dies
    return out


def summarize_census(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    k_entries = [e for e in entries if e["arm"] == "K"]
    v8 = {(e["mix"], e["world_seed"]): e for e in entries if e["arm"] == "V8"}
    parity = []
    for e in k_entries:
        ref = v8.get((e["mix"], e["world_seed"]))
        if ref is not None:
            same = jobspec.deterministic_bytes({"r": e["record"]}) == jobspec.deterministic_bytes(
                {"r": ref["record"]}
            )
            parity.append({"mix": e["mix"], "world_seed": e["world_seed"], "identical": same})
    horizon = int(k_entries[0]["fanout"]["horizon"]) if k_entries else 5000
    capped = [
        (e["mix"], e["world_seed"])
        for e in k_entries
        if e["veto_diagnostics"]["kill_census"]["events_dropped"] > 0
    ]
    if capped:
        print(f"WARNING: events capped (windows undercounted) in {capped}", file=sys.stderr)
    eps = [census_episode(e, horizon) for e in k_entries]
    keys = [k for k in eps[0] if k not in ("mix", "world_seed")] if eps else []
    by_mix: Dict[str, Any] = {}
    for mix in MIXES:
        rows = [x for x in eps if x["mix"] == mix]
        if rows:
            by_mix[mix] = {key: mean_ci([float(x[key]) for x in rows]) for key in keys}
    totals = {key: sum(float(x[key]) for x in eps) for key in keys}
    return {
        "schema": "kill-opportunity-census-summary/v1",
        "episodes": len(eps),
        "episodes_with_capped_events": capped,
        "horizon": horizon,
        "parity_K_vs_V8": {
            "compared": len(parity),
            "identical": sum(p["identical"] for p in parity),
            "rows": parity,
        },
        "per_mix_per_episode": by_mix,
        "totals": totals,
        "episodes_detail": eps,
    }


# --------------------------------------------------------------------------- D: robustness

CONFIGS = {"opp-robust-base-v1": "base", "opp-robust-oppv8-v1": "oppv8"}
METRICS = ("mass_integral", "survival_fraction", "kills", "deaths", "max_mass")


def summarize_robust(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    table: Dict[tuple, Dict[str, Any]] = {}
    for e in entries:
        cfg = CONFIGS[e["fanout"]["wrapper"]]
        table[(cfg, e["mix"], e["world_seed"], e["arm"])] = e
    cfgs = sorted({k[0] for k in table})
    arms = ("CH", "V7", "V8")
    out: Dict[str, Any] = {"schema": "opponent-robustness-summary/v1", "configs": {}}
    worlds: Dict[tuple, set] = defaultdict(set)
    for cfg, mix, seed, _arm in table:
        worlds[(cfg, mix)].add(seed)

    def val(cfg, mix, seed, arm, metric):
        e = table.get((cfg, mix, seed, arm))
        return None if e is None else float(e["record"][metric])

    for cfg in cfgs:
        block: Dict[str, Any] = {"arms": {}, "gaps": {}}
        for arm in arms:
            block["arms"][arm] = {
                mix: {
                    metric: mean_ci(
                        [
                            v
                            for s in sorted(worlds[(cfg, mix)])
                            if (v := val(cfg, mix, s, arm, metric)) is not None
                        ]
                    )
                    for metric in METRICS
                }
                for mix in MIXES
                if worlds.get((cfg, mix))
            }
        for a, b in (("V8", "V7"), ("V8", "CH"), ("V7", "CH")):
            for metric in ("mass_integral", "survival_fraction", "kills"):
                diffs = {}
                for mix in MIXES:
                    d = []
                    for s in sorted(worlds.get((cfg, mix), ())):
                        x, y = val(cfg, mix, s, a, metric), val(cfg, mix, s, b, metric)
                        if x is not None and y is not None:
                            d.append(x - y)
                    if d:
                        diffs[mix] = d
                block["gaps"][f"{a}-{b}:{metric}"] = {
                    "per_mix": {m: mean_ci(d) for m, d in diffs.items()},
                    "pooled": pooled(diffs),
                }
        out["configs"][cfg] = block
    # Difference in differences (same worlds in both configs).
    if {"base", "oppv8"} <= set(cfgs):
        did: Dict[str, Any] = {}
        for a, b in (
            ("V8", "V7"),
            ("V8", "CH"),
            ("V7", "CH"),
            ("V8", None),
            ("V7", None),
            ("CH", None),
        ):
            for metric in ("mass_integral", "survival_fraction"):
                diffs = {}
                for mix in MIXES:
                    d = []
                    for s in sorted(
                        worlds.get(("base", mix), set()) & worlds.get(("oppv8", mix), set())
                    ):
                        vals = [val(c, mix, s, a, metric) for c in ("oppv8", "base")]
                        if b is not None:
                            vals += [val(c, mix, s, b, metric) for c in ("oppv8", "base")]
                        if any(v is None for v in vals):
                            continue
                        delta = vals[0] - vals[1]
                        if b is not None:
                            delta -= vals[2] - vals[3]
                        d.append(delta)
                    if d:
                        diffs[mix] = d
                name = f"({a}-{b})" if b else a
                # Pool over frozen + mixed only: the scripted mix has no checkpoint opponent,
                # so its DiD is zero by construction (it is the control below).
                did[f"oppv8-base:{name}:{metric}"] = {
                    "per_mix": {m: mean_ci(d) for m, d in diffs.items()},
                    "pooled_frozen_mixed": pooled(
                        {m: d for m, d in diffs.items() if m != "scripted"}
                    ),
                }
        out["difference_in_differences"] = did
        # Scripted-mix control: v8-wrapping touches only checkpoint opponents.
        same = total = 0
        for (cfg, mix, seed, arm), e in table.items():
            if cfg == "oppv8" and mix == "scripted" and ("base", mix, seed, arm) in table:
                total += 1
                ref = table[("base", mix, seed, arm)]["record"]
                fields = ("mass_integral", "kills", "deaths", "survival_fraction", "max_mass")
                same += int(all(e["record"][f] == ref[f] for f in fields))
        out["scripted_control_identical"] = {"compared": total, "identical": same}
    opp = defaultdict(lambda: defaultdict(int))
    for (cfg, mix, _s, arm), e in table.items():
        d = (e.get("veto_diagnostics") or {}).get("opponent_v8")
        if d:
            for key, v in d["counters_total"].items():
                opp[f"{mix}:{arm}"][key] += v
    out["opponent_v8_counters"] = {k: dict(v) for k, v in sorted(opp.items())}
    out["episodes"] = len(table)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("census", "robust"))
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    if a.what == "census":
        summary = summarize_census(load(a.runs, ["kill-census-v8-v1"]))
    else:
        summary = summarize_robust(load(a.runs, list(CONFIGS)))
    with a.out.open("x") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True, allow_nan=False)
        fh.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
