#!/usr/bin/env python3
"""Offline analysis of the kill-opportunity census (C) and opponent-robustness probe (D).

Reads fan-out run directories (``<run>/records/<wrapper>__h<H>__live/<arm>-<mix>-<seed>.json``,
or ``runner.py merge`` output trees) and writes one JSON summary (create-only)::

    ./venv/bin/python -m research.kill_robust_20261003.analyze census RUN_DIR... --out C.json
    ./venv/bin/python -m research.kill_robust_20261003.analyze robust RUN_DIR... --out D.json \
        [--job JOB.json] [--require-complete]

Several run dirs of one study (e.g. an old pod run plus its serverless ``--resume-from``
continuation) are combined under the runner's PER-WORLD rule (see :func:`load_runs`);
local-backend (Mac) records are refused unless ``--allow-local``. D's base-vs-oppv8
comparisons pair two different runner units, so the summary also counts how many of those
pairs ran on different platforms (``cross_config_platform_pairs``, scripted control split).

Descriptive only (Tier-0 / Tier-1): no decision rule, no gate.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.kill_robust_20261003 import kill_census as kc  # noqa: E402
from research.runpod_fanout import jobspec, platform_rule  # noqa: E402
from research.runpod_fanout.runner import spec_sha256  # noqa: E402
from research.runpod_fanout.wrappers import WRAPPERS  # noqa: E402

MIXES = ("scripted", "frozen", "mixed")
CONF = 0.90
PER_WORLD_RULE = (
    "per-world: each (wrapper, mix, world_seed) unit is taken whole from ONE run on ONE "
    "platform (a complete copy first, then the run with most of its records, ties to the "
    "later run dir); duplicate keys must agree deterministically, except that a run's PARTIAL "
    "copy of a unit differing from a copy on another platform is reported "
    "(superseded_divergent) and never used; units missing an arm are excluded"
)


def read_run(d: Path, wrappers: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """key -> record of ``wrappers`` in one run dir (``<d>/records`` or ``<d>`` itself)."""
    root = Path(d) / "records" if (Path(d) / "records").is_dir() else Path(d)
    if not root.is_dir():
        raise SystemExit(f"{d}: not a run dir or records tree")
    out: Dict[str, Dict[str, Any]] = {}
    for p in sorted(root.rglob("*.json")):
        if p.name.startswith("."):
            continue
        e = json.loads(p.read_text())
        if (e.get("fanout") or {}).get("wrapper") in wrappers:
            out[str(p.relative_to(root))] = e
    return out


def expected_units(
    keys: Iterable[str],
    wrappers: Sequence[str],
    job: Optional[Mapping[str, Any]],
    all_arms: bool,
) -> Dict[str, List[str]]:
    """unit -> every key the unit must have: the job's episodes when given; else, with
    ``all_arms`` (a design that plays every arm in every world), each seen unit with every
    arm its wrapper registers; else the union of the unit's keys seen in any run."""
    if job is not None:
        eps = [jobspec.episode_key(ep) for ep in job["episodes"] if ep["wrapper"] in wrappers]
        return platform_rule.group_units(eps)
    if not all_arms:
        return platform_rule.group_units(sorted(set(keys)))
    out: Dict[str, List[str]] = {}
    for key in keys:
        unit = platform_rule.unit_of_key(key)
        if unit in out:
            continue
        group, name = key.split("/", 1)
        _arm, mix, seed = name[: -len(".json")].rsplit("-", 2)
        arms = WRAPPERS[group.split("__h", 1)[0]]["arms"]
        out[unit] = [f"{group}/{arm}-{mix}-{seed}.json" for arm in arms]
    return out


def is_local(entry: Mapping[str, Any]) -> bool:
    """A record from ``runner.py run --backend local`` (this Mac): evidence, not study data."""
    p = entry.get("platform") if isinstance(entry.get("platform"), Mapping) else {}
    return p.get("backend") == "local" or str(p.get("provider") or "").startswith("local:")


def load_runs(
    run_dirs: Sequence[Path],
    wrappers: Sequence[str],
    job: Optional[Mapping[str, Any]] = None,
    require_complete: bool = False,
    all_arms: bool = False,
    allow_local: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Records of complete world units from one or more runs, plus their provenance.

    * records of the local backend (``platform.backend == "local"`` / provider ``local:*``)
      are refused unless ``allow_local``;
    * each unit (all arms of one wrapper/mix/world_seed) comes from ONE run, chosen like
      ``runner.py merge`` (``platform_rule.reconcile_runs``: a complete copy first, then
      most records, ties to the later run dir); its missing keys may come from another run
      only on the same platform signature (so an old partial world never mixes with a
      re-run on another worker);
    * a key present in several runs must agree deterministically (else refuse), except a
      run's PARTIAL copy of a unit that differs from a copy on another platform: that copy
      is never used and the difference is reported (``superseded_divergent``);
    * every used record needs a platform stamp and each unit one platform
      (``platform_rule.check_per_world``), else refuse;
    * units still missing an arm are EXCLUDED (paired gaps and per-arm means then use the
      same worlds) and reported; with ``job``, records must be that job's episodes (key,
      job id, spec hash, repo commit) and units with no record are reported as missing;
      ``require_complete`` refuses instead of excluding. Without a job, a unit must have
      every arm its wrapper registers (``all_arms``, the robustness design) or else every
      key any run has for it.
    """
    runs = [(str(d), read_run(Path(d), wrappers)) for d in run_dirs]
    eps = {jobspec.episode_key(ep): ep for ep in job["episodes"]} if job is not None else {}
    keys: set = set()
    for label, recs in runs:
        for key, e in recs.items():
            keys.add(key)
            if is_local(e) and not allow_local:
                raise SystemExit(
                    f"{label}: {key} is a local-backend record (Mac evidence, not study data); "
                    "pass --allow-local only for a deliberate local analysis"
                )
            if job is None:
                continue
            stamp = e.get("fanout") or {}
            if key not in eps:
                raise SystemExit(f"{key} is not an episode of job {job['job_id']}")
            if stamp.get("job_id") != job["job_id"] or stamp.get("spec_sha256") != spec_sha256(
                eps[key]
            ):
                raise SystemExit(f"{key} was not produced from job {job['job_id']}'s spec")
            if stamp.get("repo_commit") != job.get("repo_commit"):
                raise SystemExit(
                    f"{label}: {key} ran commit {stamp.get('repo_commit')}, "
                    f"job {job['job_id']} pins {job.get('repo_commit')}"
                )
    expected = expected_units(keys, wrappers, job, all_arms)
    rec = platform_rule.reconcile_runs(runs, jobspec.deterministic_bytes, expected)
    if rec["conflicts"]:
        raise SystemExit(f"{rec['conflicts'][0]} differs between run dirs")
    source = rec["source"]
    chosen: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for label, recs in runs:
        for key, e in recs.items():
            if source[platform_rule.unit_of_key(key)] == label:
                chosen[key] = (label, e)
    unit_sig = {
        platform_rule.unit_of_key(k): platform_rule.platform_signature(e)
        for k, (_lb, e) in chosen.items()
    }
    for label, recs in runs:  # fill a unit's gaps from another run: same platform only
        for key, e in recs.items():
            unit = platform_rule.unit_of_key(key)
            if key not in chosen and platform_rule.platform_signature(e) == unit_sig[unit]:
                chosen[key] = (label, e)
    problems = platform_rule.check_per_world({k: e for k, (_lb, e) in chosen.items()})
    if problems:
        raise SystemExit("per-world rule violated: " + "; ".join(problems[:5]))
    have = platform_rule.group_units(chosen)
    incomplete = {
        u: sorted(set(expected.get(u, [])) - set(keys))
        for u, keys in have.items()
        if not set(expected.get(u, [])) <= set(keys)
    }
    missing = sorted(set(expected) - set(have))
    if require_complete and (incomplete or missing):
        raise SystemExit(
            f"--require-complete: {len(incomplete)} incomplete and {len(missing)} missing "
            f"world units, e.g. {(sorted(incomplete) + missing)[:3]}"
        )
    if incomplete:
        print(
            f"WARNING: excluded {len(incomplete)} incomplete world units "
            f"(missing arms): {sorted(incomplete)[:5]}",
            file=sys.stderr,
        )
    used = {k: v for k, v in chosen.items() if platform_rule.unit_of_key(k) not in incomplete}
    per_run = []
    for label, _recs in runs:
        mine = [k for k, (lb, _e) in used.items() if lb == label]
        per_run.append(
            {
                "run": label,
                "records_used": len(mine),
                "units_used": len({platform_rule.unit_of_key(k) for k in mine}),
            }
        )
    provenance = {
        "rule": PER_WORLD_RULE,
        "runs": per_run,
        "records_used": len(used),
        "units_used": len({platform_rule.unit_of_key(k) for k in used}),
        "platform_ids": dict(
            sorted(
                Counter(
                    (e.get("platform") or {}).get("platform_id") for _lb, e in used.values()
                ).items()
            )
        ),
        "repo_commits": sorted(
            {str((e.get("fanout") or {}).get("repo_commit")) for _lb, e in used.values()}
        ),
        "job_ids": sorted({str((e.get("fanout") or {}).get("job_id")) for _lb, e in used.values()}),
        "excluded_incomplete_units": {
            u: [k.split("/", 1)[1] for k in ks] for u, ks in sorted(incomplete.items())
        },
        "job": None if job is None else job["job_id"],
        "missing_units": missing if job is not None else None,
        "units_expected": len(expected) if job is not None else None,
        "superseded_divergent": rec["superseded_divergent"],
        "local_records_allowed": bool(allow_local),
    }
    return [e for _key, (_lb, e) in sorted(used.items())], provenance


def load(run_dirs: Iterable[Path], wrappers: Sequence[str]) -> List[Dict[str, Any]]:
    """Back-compat: the records of :func:`load_runs` (complete units only)."""
    return load_runs(list(run_dirs), wrappers)[0]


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
CROSS_CONFIG_NOTE = (
    "base and oppv8 of one world are DIFFERENT runner units (wrapper is part of the unit), so "
    "the per-world rule pins each config's arms to one platform but never pins the two "
    "configs of a world together. cross_platform pairs compare across CPU model and/or "
    "numerics env (e.g. the old EPYC 9355 pod run without MKL_CBWR vs a serverless resume "
    "with MKL_CBWR=COMPATIBLE/ATEN avx2): the difference in differences of those worlds "
    "relies on cross-platform bit-equality, and the scripted control then also tests "
    "cross-platform determinism - a scripted mismatch cannot tell a v8-hook leak from a "
    "platform divergence. Within-config gaps (V8-V7, V8-CH, V7-CH) are same-platform."
)


def platform_label(entry: Mapping[str, Any]) -> str:
    """CPU model + numerics env of a record (what a cross-platform pair differs in)."""
    p = entry.get("platform") if isinstance(entry.get("platform"), Mapping) else {}
    cpu = p.get("cpu_model") or str(p.get("platform_id") or "?").rsplit("|cpu-", 1)[-1]
    env = p.get("numerics_env") or {}
    tag = ",".join(f"{k}={v}" for k, v in sorted(env.items())) or "no-numerics-env"
    return f"{cpu} [{tag}]"


def cross_config_pairs(
    unit_entry: Mapping[Tuple[str, str, int], Mapping[str, Any]],
) -> Dict[str, Any]:
    """Per mix: worlds that have both configs, split by whether base and oppv8 ran on the
    same platform signature, with the (base -> oppv8) platform labels of the pairs."""
    out: Dict[str, Any] = {}
    for mix in MIXES:
        seeds = sorted(
            s
            for (cfg, m, s) in unit_entry
            if cfg == "base" and m == mix and ("oppv8", mix, s) in unit_entry
        )
        if not seeds:
            continue
        same = 0
        labels: Counter = Counter()
        for s in seeds:
            b, o = unit_entry[("base", mix, s)], unit_entry[("oppv8", mix, s)]
            same += int(platform_rule.platform_signature(b) == platform_rule.platform_signature(o))
            labels[f"{platform_label(b)} -> {platform_label(o)}"] += 1
        out[mix] = {
            "worlds": len(seeds),
            "same_platform": same,
            "cross_platform": len(seeds) - same,
            "base_to_oppv8_platforms": dict(sorted(labels.items())),
            "cross_platform_seeds": [
                s
                for s in seeds
                if platform_rule.platform_signature(unit_entry[("base", mix, s)])
                != platform_rule.platform_signature(unit_entry[("oppv8", mix, s)])
            ],
        }
    return out


def summarize_robust(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    table: Dict[tuple, Dict[str, Any]] = {}
    unit_entry: Dict[Tuple[str, str, int], Mapping[str, Any]] = {}  # one platform per unit
    for e in entries:
        cfg = CONFIGS[e["fanout"]["wrapper"]]
        table[(cfg, e["mix"], e["world_seed"], e["arm"])] = e
        unit_entry.setdefault((cfg, e["mix"], e["world_seed"]), e)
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
        out["cross_config_platform_pairs"] = {
            "per_mix": cross_config_pairs(unit_entry),
            "note": CROSS_CONFIG_NOTE,
        }
        # Scripted-mix control: v8-wrapping touches only checkpoint opponents.
        fields = ("mass_integral", "kills", "deaths", "survival_fraction", "max_mass")
        ctl = {
            "compared": 0,
            "identical": 0,
            "same_platform": {"compared": 0, "identical": 0},
            "cross_platform": {"compared": 0, "identical": 0},
            "mismatches": [],
        }
        for (cfg, mix, seed, arm), e in sorted(table.items()):
            if cfg == "oppv8" and mix == "scripted" and ("base", mix, seed, arm) in table:
                base = table[("base", mix, seed, arm)]
                ok = all(e["record"][f] == base["record"][f] for f in fields)
                cross = platform_rule.platform_signature(e) != platform_rule.platform_signature(
                    base
                )
                bucket = ctl["cross_platform" if cross else "same_platform"]
                for b in (ctl, bucket):
                    b["compared"] += 1
                    b["identical"] += int(ok)
                if not ok:
                    ctl["mismatches"].append(
                        {"world_seed": seed, "arm": arm, "cross_platform": cross}
                    )
        ctl["note"] = (
            "a cross_platform mismatch cannot tell a v8-hook leak from a platform divergence; "
            "a same_platform mismatch is a hook leak"
        )
        out["scripted_control_identical"] = ctl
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
    p.add_argument("runs", nargs="+", type=Path, help="run dirs / merged records trees")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--job", type=Path, default=None, help="job file: completeness + spec check")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="refuse unless every world unit (of --job, else of the records) is complete",
    )
    p.add_argument(
        "--allow-local",
        action="store_true",
        help="accept local-backend (Mac) records; never for the study readout",
    )
    a = p.parse_args(argv)
    job = json.loads(a.job.read_text()) if a.job else None
    wrappers = ["kill-census-v8-v1"] if a.what == "census" else list(CONFIGS)
    # D plays CH/V7/V8 in every world; C plays K everywhere and V8 on a parity subset.
    entries, provenance = load_runs(
        a.runs,
        wrappers,
        job,
        a.require_complete,
        all_arms=a.what == "robust",
        allow_local=a.allow_local,
    )
    if a.what == "census":
        summary = summarize_census(entries)
    else:
        summary = summarize_robust(entries)
    summary["provenance"] = provenance
    with a.out.open("x") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True, allow_nan=False)
        fh.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
