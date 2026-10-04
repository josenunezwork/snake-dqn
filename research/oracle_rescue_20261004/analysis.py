"""Pure analysis of the oracle-rescue probe: selection rules, statistics and the decision.

Every function here reads episode result dicts (``probe.run_episode`` output) and never
plays a frame. The decision rule is the README's pre-registered rule (section 6); the
constants below are its numbers and a test keeps them in sync with the README text.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HORIZON = 5000
DELTAS = (128, 64, 32, 16, 8, 4)
STREAK_STRIDE = 4
REDEATH_WINDOW = 300
MAX_RECURSIVE_RESCUES = 3
RECURSIVE_SCOPES = ("all", "in_streak", "pre_entry", "delta_le_32")
N_GATE = 249
POWER_Z = 0.841621  # z_0.80
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 20261004
AUC_BOOTSTRAP_B = 2_000
GO_A_MIN_GAIN = 20.0
GO_A_MDE_MULTIPLE = 2.0
GO_B_MIN_GAIN = 50.0
STOP_IN_STREAK_UPPER = 10.0
STOP_DELTA32_UPPER = 25.0
REDEATH_LIMIT = 0.50
MAX_CAPPED_SHARE = 0.01
OUTCOMES = ("INVALID", "INCOMPLETE", "GO-A", "GO-B", "STOP", "RERUN")
FEATURE_NAMES = (
    "q",
    "v2_count",
    "v7_area",
    "v9_soft_k4",
    "v9_soft_k8",
    "v9_soft_k16",
    "v6_not_head_risky",
    "door_slack",
)


# ---------------------------------------------------------------------------
# Points, labels, scopes
# ---------------------------------------------------------------------------
def branch_points(
    streak_start: int, last_frame: int, deltas: Sequence[int] = DELTAS, min_frame: int = 2
) -> List[Dict[str, Any]]:
    """Pre-entry points ``s - Delta`` and in-streak points ``s + 4j <= last_frame``.

    Returns point dicts sorted by frame: ``{"frame", "kind", "delta", "offset", "label"}``.
    Pre-entry points below ``min_frame`` are skipped (no snapshot exists before them).
    """
    s, last = int(streak_start), int(last_frame)
    if last < s:
        raise ValueError("the streak ends before it starts")
    points: List[Dict[str, Any]] = []
    for delta in deltas:
        frame = s - int(delta)
        if frame >= int(min_frame):
            points.append(
                {
                    "frame": frame,
                    "kind": "pre",
                    "delta": int(delta),
                    "offset": None,
                    "label": f"delta_{int(delta)}",
                }
            )
    for offset in range(0, last - s + 1, STREAK_STRIDE):
        if s + offset < int(min_frame):
            continue
        points.append(
            {
                "frame": s + offset,
                "kind": "streak",
                "delta": 0 if offset == 0 else None,
                "offset": offset,
                "label": "delta_0" if offset == 0 else f"streak_+{offset}",
            }
        )
    points.sort(key=lambda p: p["frame"])
    frames = [p["frame"] for p in points]
    if len(set(frames)) != len(frames):
        raise ValueError(f"duplicate branch frames {frames}")
    return points


def in_scope(point: Mapping[str, Any], scope: str) -> bool:
    kind, delta, offset = point["kind"], point.get("delta"), point.get("offset")
    if scope == "all":
        return True
    if scope == "in_streak":
        return kind == "streak"
    if scope == "pre_entry":
        return kind == "pre"
    if scope == "delta_le_32":
        return (kind == "pre" and int(delta) <= 32) or (kind == "streak" and offset == 0)
    if scope.startswith("delta_"):
        return point["label"] == scope
    if scope.startswith("streak_+"):
        return point["label"] == scope
    raise ValueError(f"unknown scope {scope!r}")


def level1_scopes() -> List[str]:
    return list(RECURSIVE_SCOPES) + [f"delta_{d}" for d in DELTAS] + ["delta_0"]


def streak_start_from_reasons(
    frames: Sequence[int], reasons: Sequence[int], no_spacious: int
) -> Tuple[int, int, bool]:
    """``(s, length, censored)`` of the ``no_spacious`` run ending at the last decision."""
    if not len(frames) or len(frames) != len(reasons):
        raise ValueError("need a non-empty decision series")
    length = 0
    for code in list(reasons)[::-1]:
        if int(code) != int(no_spacious):
            break
        length += 1
    if length == 0:
        raise ValueError("the last decision is not in no_spacious")
    censored = length == len(reasons)
    return int(frames[len(frames) - length]), length, censored


def nonfatal_runs(
    frames: Sequence[int], reasons: Sequence[int], no_spacious: int, died: bool
) -> List[Tuple[int, int]]:
    """Maximal ``no_spacious`` runs ``(first_frame, last_frame)`` that do not end at a death."""
    out: List[Tuple[int, int]] = []
    n = len(reasons)
    i = 0
    while i < n:
        if int(reasons[i]) == int(no_spacious):
            j = i
            while j + 1 < n and int(reasons[j + 1]) == int(no_spacious):
                j += 1
            if not (died and j == n - 1):
                out.append((int(frames[i]), int(frames[j])))
            i = j + 1
        else:
            i += 1
    return out


def f3_index(population: str, mix: str, seed: int, n: int) -> Optional[int]:
    """Pre-registered F3 replay sample: ``sha256("oracle-rescue-f3|pop|mix|seed") mod n``."""
    if n <= 0:
        return None
    key = f"oracle-rescue-f3|{population}|{mix}|{int(seed)}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest(), 16) % int(n)


# ---------------------------------------------------------------------------
# Branch outcomes
# ---------------------------------------------------------------------------
def classify(
    death_t: Optional[int], stop_t: int, d: Optional[int], window_end: int
) -> Dict[str, Optional[bool]]:
    """Avoid / re-death-within-300 / rescued flags of one branch (fatal ``d``; placebo None).

    ``death_t`` is the loop index of the branch's death (None: alive when it stopped at
    ``stop_t``). Rescued = alive at ``window_end``; avoid = alive after the original fatal
    frame ``d`` (None when the run stopped before ``d`` alive: censored); re-death = avoided
    but died at a loop index in ``(d, d + 300]``.
    """
    if death_t is None:
        rescued = int(stop_t) >= int(window_end)
    else:
        rescued = int(death_t) > int(window_end)
    out: Dict[str, Optional[bool]] = {"rescued": bool(rescued), "avoid": None, "redeath": None}
    if d is not None:
        if death_t is None:
            avoid: Optional[bool] = True if int(stop_t) >= int(d) else None
        else:
            avoid = int(death_t) > int(d)
        out["avoid"] = avoid
        if avoid:
            out["redeath"] = death_t is not None and int(death_t) <= int(d) + REDEATH_WINDOW
    return out


def alternatives(point: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    return [b for b in point.get("branches", []) if not b.get("keep")]


def best_branch(
    points: Sequence[Mapping[str, Any]], scope: str
) -> Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Highest-MI alternative branch in ``scope`` as ``(point, branch)`` (ties: earliest
    frame, then lowest action), or None when the scope has no branch."""
    best: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]] = None
    for point in sorted(points, key=lambda p: p["frame"]):
        if not in_scope(point, scope):
            continue
        for branch in sorted(alternatives(point), key=lambda b: b["action"]):
            if best is None or float(branch["mi"]) > float(best[1]["mi"]):
                best = (point, branch)
    return best


def hq_survivor(
    points: Sequence[Mapping[str, Any]], scope: str, which: str = "first"
) -> Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Highest-Q rescued alternative at the first (or last) scope point that has one."""
    ordered = sorted((p for p in points if in_scope(p, scope)), key=lambda p: p["frame"])
    if which == "last":
        ordered = ordered[::-1]
    elif which != "first":
        raise ValueError("which must be 'first' or 'last'")
    for point in ordered:
        rescued = [b for b in alternatives(point) if b["rescued"]]
        if rescued:
            q = point["decision"]["q"]
            pick = min(rescued, key=lambda b: (-float(q[b["action"]]), b["action"]))
            return point, pick
    return None


def episode_gains(ep: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    """Per scope: level-1 best, recursive best, hq-first and hq-last gains (>= 0 for best)."""
    base = float(ep["original_mi"])
    out: Dict[str, Dict[str, float]] = {}
    for scope in level1_scopes():
        found = best_branch(ep["points"], scope)
        best = max(0.0, float(found[1]["mi"]) - base) if found else 0.0
        row = {"best_l1": best}
        for which in ("first", "last"):
            hq = hq_survivor(ep["points"], scope, which)
            row[f"hq_{which}"] = float(hq[1]["mi"]) - base if hq else 0.0
        rec = ep.get("recursion", {}).get(scope)
        row["best_rec"] = float(rec["gain"]) if rec is not None else best
        out[scope] = row
    return out


def episode_redeath(ep: Mapping[str, Any], scope: str) -> Optional[float]:
    """Fraction of avoiding alternatives in ``scope`` that die within 300 frames (None if
    no alternative avoids the original death)."""
    avoid = [
        b for p in ep["points"] if in_scope(p, scope) for b in alternatives(p) if b.get("avoid")
    ]
    if not avoid:
        return None
    return float(np.mean([bool(b["redeath"]) for b in avoid]))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def cluster_bootstrap_mean(
    values: Mapping[Tuple[str, int], float],
    keys: Sequence[Tuple[str, int]],
    *,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Mean over ``keys`` (missing = 0) and its world-seed cluster bootstrap 95% CI."""
    seeds = sorted({int(s) for _, s in keys})
    index = {s: i for i, s in enumerate(seeds)}
    sums = np.zeros(len(seeds), dtype=np.float64)
    for key in keys:
        sums[index[int(key[1])]] += float(values.get(key, 0.0))
    n = len(keys)
    mean = float(sums.sum() / n) if n else 0.0
    if not len(seeds):
        return {"mean": 0.0, "lower95": 0.0, "upper95": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(seeds), size=(int(b), len(seeds)))
    boot = sums[draws].sum(axis=1) / n
    return {
        "mean": mean,
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
        "n": int(n),
    }


def simple_bootstrap_mean(
    values: Sequence[float], *, b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED
) -> Dict[str, float]:
    vals = np.asarray(list(values), dtype=np.float64)
    if not vals.size:
        return {"mean": None, "lower95": None, "upper95": None, "n": 0}
    rng = np.random.default_rng(seed)
    boot = vals[rng.integers(0, vals.size, size=(int(b), vals.size))].mean(axis=1)
    return {
        "mean": float(vals.mean()),
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
        "n": int(vals.size),
    }


def c_final(n_max: int = N_GATE) -> float:
    """Final efficacy boundary of the sequential strict gate at ``n_max`` per mix."""
    from src.evaluation.sequential_gate import sequential_gate_plan

    return float(sequential_gate_plan(int(n_max), mde=1.0).efficacy_boundaries[-1])


def mde(sd: float, n: int = N_GATE, boundary: Optional[float] = None) -> float:
    """``(c_final + z_0.80) * sd / sqrt(n)``."""
    c = c_final(n) if boundary is None else float(boundary)
    return (c + POWER_Z) * float(sd) / math.sqrt(int(n))


def distribution(values: Sequence[float]) -> Dict[str, Any]:
    vals = np.asarray(list(values), dtype=np.float64)
    if not vals.size:
        return {"n": 0}
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "nonzero": int((vals != 0).sum()),
        "quantiles": {
            q: float(np.quantile(vals, float(q))) for q in ("0.5", "0.75", "0.9", "0.95", "0.99")
        },
        "max": float(vals.max()),
    }


def _pairs(pos: Sequence[float], neg: Sequence[float]) -> Tuple[float, int]:
    conc = 0.0
    for p in pos:
        for n in neg:
            conc += 1.0 if p > n else (0.5 if p == n else 0.0)
    return conc, len(pos) * len(neg)


def point_candidates(point: Mapping[str, Any]) -> List[Tuple[int, bool]]:
    """``(action, rescued)`` for every masked-legal action: alternatives' outcomes plus
    v8's own final action (the original path, which dies: not rescued)."""
    rows = [(int(b["action"]), bool(b["rescued"])) for b in alternatives(point)]
    final = int(point["decision"]["final"])
    if final not in [a for a, _ in rows]:
        rows.append((final, False))
    return sorted(rows)


def feature_auc(episodes: Sequence[Mapping[str, Any]], scope: str, name: str) -> Dict[str, Any]:
    """AUC (rescued vs not) of feature ``name`` over pairs within points, pooled; episode
    bootstrap CI; plus top-1 pick rate against chance."""
    per_ep: List[Tuple[float, int]] = []
    picks: List[float] = []
    chance: List[float] = []
    for ep in episodes:
        conc_ep, pairs_ep = 0.0, 0
        for point in ep["points"]:
            if not in_scope(point, scope) or "features" not in point["decision"]:
                continue
            cands = point_candidates(point)
            scores = point["decision"]["features"][name]
            pos = [float(scores[a]) for a, r in cands if r]
            neg = [float(scores[a]) for a, r in cands if not r]
            if pos and neg:
                c, n = _pairs(pos, neg)
                conc_ep += c
                pairs_ep += n
            if pos:
                q = point["decision"]["q"]
                legal = [a for a, _ in cands]
                pick = min(legal, key=lambda a: (-float(scores[a]), -float(q[a]), a))
                picks.append(float(dict(cands)[pick]))
                chance.append(len(pos) / len(cands))
        per_ep.append((conc_ep, pairs_ep))
    total_pairs = sum(n for _, n in per_ep)
    auc = sum(c for c, _ in per_ep) / total_pairs if total_pairs else None
    lower = upper = None
    if total_pairs:
        rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
        conc = np.asarray([c for c, _ in per_ep])
        pairs = np.asarray([n for _, n in per_ep], dtype=np.float64)
        draws = rng.integers(0, len(per_ep), size=(AUC_BOOTSTRAP_B, len(per_ep)))
        num, den = conc[draws].sum(axis=1), pairs[draws].sum(axis=1)
        boot = num[den > 0] / den[den > 0]
        if boot.size:
            lower, upper = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "auc": auc,
        "lower95": lower,
        "upper95": upper,
        "pairs": int(total_pairs),
        "top1_rescuing_rate": float(np.mean(picks)) if picks else None,
        "top1_chance": float(np.mean(chance)) if chance else None,
        "points_with_rescue": len(picks),
    }


def rule_action(point: Mapping[str, Any], rule: str) -> Optional[int]:
    """The action a one-shot rule takes at a point (None = keep v8's action).

    ``hq_alternative``: the highest-Q masked-legal action other than v8's final;
    ``feature:<name>``: the masked argmax of the feature (ties: higher Q, lower index),
    None when that is v8's own final action.
    """
    decision = point["decision"]
    q, mask, final = decision["q"], decision["mask"], int(decision["final"])
    legal = [a for a in range(6) if mask[a]]
    if rule == "hq_alternative":
        alts = [a for a in legal if a != final]
        return min(alts, key=lambda a: (-float(q[a]), a)) if alts else None
    if rule.startswith("feature:"):
        if "features" not in decision:
            return None
        scores = decision["features"][rule.split(":", 1)[1]]
        pick = min(legal, key=lambda a: (-float(scores[a]), -float(q[a]), a)) if legal else None
        return None if pick is None or pick == final else int(pick)
    raise ValueError(f"unknown rule {rule!r}")


def rules() -> List[str]:
    return ["hq_alternative"] + [f"feature:{n}" for n in FEATURE_NAMES if n != "q"]


def branch_for(point: Mapping[str, Any], action: Optional[int]) -> Optional[Mapping[str, Any]]:
    if action is None:
        return None
    for branch in alternatives(point):
        if int(branch["action"]) == int(action):
            return branch
    raise KeyError(f"no branch for action {action} at frame {point['frame']}")


def label_rates(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Random-alternative rescue / avoid / re-death rates per point label (fatal)."""
    by_label: Dict[str, Dict[str, List[float]]] = {}
    for ep in episodes:
        for point in ep["points"]:
            alts = alternatives(point)
            if not alts:
                continue
            row = by_label.setdefault(
                point["label"], {"rescue": [], "avoid": [], "redeath": [], "alternatives": []}
            )
            row["rescue"].append(float(np.mean([b["rescued"] for b in alts])))
            avoid = [b for b in alts if b.get("avoid") is not None]
            if avoid:
                row["avoid"].append(float(np.mean([bool(b["avoid"]) for b in avoid])))
            redeath = [b for b in alts if b.get("avoid")]
            if redeath:
                row["redeath"].append(float(np.mean([bool(b["redeath"]) for b in redeath])))
            row["alternatives"].append(float(len(alts)))
    out = {}
    for label, row in sorted(by_label.items(), key=lambda kv: _label_order(kv[0])):
        out[label] = {
            "episodes": len(row["rescue"]),
            "rescue_rate": simple_bootstrap_mean(row["rescue"], b=2000),
            "avoid_rate": simple_bootstrap_mean(row["avoid"], b=2000),
            "redeath_300_rate": simple_bootstrap_mean(row["redeath"], b=2000),
            "mean_alternatives": float(np.mean(row["alternatives"])),
        }
    return out


def _label_order(label: str) -> Tuple[int, int]:
    if label.startswith("delta_"):
        return (0, -int(label.split("_")[1]))
    return (1, int(label.split("+")[1]))


def placebo_harm(episodes: Sequence[Mapping[str, Any]], n_total: int) -> Dict[str, Any]:
    """Harm of overriding v8 in the 13 non-fatal runs: random, hq alternative, feature rules."""
    out: Dict[str, Any] = {"runs": len(episodes)}
    random_rows: Dict[str, Dict[str, List[float]]] = {}
    for ep in episodes:
        for point in ep["points"]:
            alts = alternatives(point)
            if not alts:
                continue
            row = random_rows.setdefault(point["label"], {"died": [], "delta": []})
            row["died"].append(float(np.mean([not b["rescued"] for b in alts])))
            row["delta"].append(float(np.mean([b["delta_mi"] for b in alts])))
    out["random_alternative_by_label"] = {
        label: {
            "points": len(row["died"]),
            "death_in_window_rate": float(np.mean(row["died"])),
            "mean_delta_mi": float(np.mean(row["delta"])),
        }
        for label, row in sorted(random_rows.items(), key=lambda kv: _label_order(kv[0]))
    }
    by_rule: Dict[str, Any] = {}
    for rule in rules():
        points, died_fired, delta_all, delta_fired, exact = 0, [], [], [], 0
        start_delta = 0.0
        for ep in episodes:
            for point in ep["points"]:
                points += 1
                branch = branch_for(point, rule_action(point, rule))
                if branch is None:
                    delta_all.append(0.0)
                    continue
                died_fired.append(float(not branch["rescued"]))
                delta_fired.append(float(branch["delta_mi"]))
                delta_all.append(float(branch["delta_mi"]))
                exact += int(bool(branch["exact"]))
                if point["label"] == "delta_0":
                    start_delta += float(branch["delta_mi"])
        by_rule[rule] = {
            "points": points,
            "fired": len(died_fired),
            "fired_death_in_window_rate": float(np.mean(died_fired)) if died_fired else None,
            "mean_delta_mi_fired": float(np.mean(delta_fired)) if delta_fired else None,
            "mean_delta_mi_all_points": float(np.mean(delta_all)) if delta_all else None,
            "exact_deltas": exact,
            "one_shot_at_run_start_pooled_per_episode": start_delta / float(n_total),
        }
    out["by_rule"] = by_rule
    return out


def one_shot_gains(
    episodes: Sequence[Mapping[str, Any]], n_total: int
) -> Dict[str, Dict[str, float]]:
    """Fatal: pooled gain of each one-shot rule applied at the streak start only."""
    out: Dict[str, Dict[str, float]] = {}
    for rule in rules():
        total, fired, rescued = 0.0, 0, 0
        for ep in episodes:
            for point in ep["points"]:
                if point["label"] != "delta_0":
                    continue
                branch = branch_for(point, rule_action(point, rule))
                if branch is None:
                    continue
                fired += 1
                rescued += int(bool(branch["rescued"]))
                total += float(branch["mi"]) - float(ep["original_mi"])
        out[rule] = {"pooled_gain": total / float(n_total), "fired": fired, "rescued": rescued}
    return out


def q_rank_of_rescuers(episodes: Sequence[Mapping[str, Any]], scope: str) -> Dict[str, int]:
    tally: Dict[str, int] = {}
    for ep in episodes:
        for point in ep["points"]:
            if not in_scope(point, scope) or "features" not in point["decision"]:
                continue
            ranks = point["decision"]["features"]["q_rank"]
            for branch in alternatives(point):
                if branch["rescued"]:
                    key = str(ranks[int(branch["action"])])
                    tally[key] = tally.get(key, 0) + 1
    return dict(sorted(tally.items()))


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------
def decide(
    *,
    fidelity_ok: bool,
    provenance_ok: bool,
    missing_episodes: int,
    episode_cpu_capped: int,
    capped_share: float,
    g_in_streak: float,
    g_delta_le_32: float,
    upper_in_streak: float,
    upper_delta_le_32: float,
    mde_probe: float,
    r300: Optional[float],
) -> Dict[str, Any]:
    """The pre-registered rule (README section 6), evaluated in order."""
    checks = {
        "go_a_gain": g_in_streak >= GO_A_MIN_GAIN,
        "go_a_mde": g_in_streak >= GO_A_MDE_MULTIPLE * mde_probe,
        "go_a_redeath": r300 is not None and r300 < REDEATH_LIMIT,
        "go_b_gain": g_delta_le_32 >= GO_B_MIN_GAIN,
        "stop_ceiling": upper_in_streak < STOP_IN_STREAK_UPPER
        and upper_delta_le_32 < STOP_DELTA32_UPPER,
        "stop_redeath": r300 is not None and r300 >= REDEATH_LIMIT,
    }
    if not (fidelity_ok and provenance_ok):
        outcome = "INVALID"
    elif missing_episodes or episode_cpu_capped or capped_share > MAX_CAPPED_SHARE:
        outcome = "INCOMPLETE"
    elif checks["go_a_gain"] and checks["go_a_mde"] and checks["go_a_redeath"]:
        outcome = "GO-A"
    elif checks["go_b_gain"]:
        outcome = "GO-B"
    elif checks["stop_ceiling"] or checks["stop_redeath"]:
        outcome = "STOP"
    else:
        outcome = "RERUN"
    return {"outcome": outcome, "checks": checks}


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarize(
    fatal: Sequence[Mapping[str, Any]],
    placebo: Sequence[Mapping[str, Any]],
    census_keys: Sequence[Tuple[str, int]],
    *,
    fidelity_ok: bool,
    provenance_ok: bool,
    missing_episodes: int,
    boundary: Optional[float] = None,
) -> Dict[str, Any]:
    """Everything README section 5 lists, plus the decision."""
    keys = [(str(m), int(s)) for m, s in census_keys]
    n = len(keys)
    mixes = sorted({m for m, _ in keys})
    gains = {(ep["mix"], int(ep["world_seed"])): episode_gains(ep) for ep in fatal}
    c = c_final() if boundary is None else float(boundary)

    def per_episode(scope: str, kind: str) -> Dict[Tuple[str, int], float]:
        return {k: g[scope][kind] for k, g in gains.items()}

    g_table: Dict[str, Any] = {}
    for scope in level1_scopes():
        kinds = ("best_l1", "best_rec", "hq_first", "hq_last")
        row: Dict[str, Any] = {}
        for kind in kinds:
            vals = per_episode(scope, kind)
            pooled = cluster_bootstrap_mean(vals, keys)
            by_mix = {}
            for mix in mixes:
                mix_keys = [k for k in keys if k[0] == mix]
                full = [vals.get(k, 0.0) for k in mix_keys]
                by_mix[mix] = simple_bootstrap_mean(full)
            row[kind] = {"pooled": pooled, "by_mix": by_mix}
        row["chaos_inflation_l1"] = row["best_l1"]["pooled"]["mean"] - (
            row["hq_first"]["pooled"]["mean"]
        )
        rec = per_episode(scope, "best_rec")
        dist = distribution([rec.get(k, 0.0) for k in keys])
        row["per_world_rec"] = dist
        row["per_world_rec_fatal_only"] = distribution([rec[k] for k in gains])
        row["mde_probe_rec"] = mde(dist.get("sd", 0.0), boundary=c)
        row["mde_probe_rec_by_mix"] = {}
        for mix in mixes:
            mix_dist = distribution([rec.get(k, 0.0) for k in keys if k[0] == mix])
            row["mde_probe_rec_by_mix"][mix] = mde(mix_dist.get("sd", 0.0), boundary=c)
        redeath = [episode_redeath(ep, scope) for ep in fatal]
        redeath = [r for r in redeath if r is not None]
        row["r300"] = float(np.mean(redeath)) if redeath else None
        row["r300_episodes"] = len(redeath)
        avoid_pooled = [
            b for ep in fatal for p in ep["points"] if in_scope(p, scope) for b in alternatives(p)
        ]
        avoiding = [b for b in avoid_pooled if b.get("avoid")]
        row["r300_branch_pooled"] = (
            float(np.mean([bool(b["redeath"]) for b in avoiding])) if avoiding else None
        )
        row["episodes_any_rescue"] = sum(
            any(b["rescued"] for p in ep["points"] if in_scope(p, scope) for b in alternatives(p))
            for ep in fatal
        )
        g_table[scope] = row

    level1 = [b for ep in fatal for p in ep["points"] for b in alternatives(p)]
    capped = sum(1 for b in level1 if b.get("stop_reason") == "cpu_cap")
    capped_share = capped / len(level1) if level1 else 0.0
    episode_capped = sum(bool(ep.get("flags", {}).get("episode_cpu_capped")) for ep in fatal)
    in_streak = g_table["in_streak"]
    d32 = g_table["delta_le_32"]
    decision = decide(
        fidelity_ok=fidelity_ok,
        provenance_ok=provenance_ok,
        missing_episodes=missing_episodes,
        episode_cpu_capped=episode_capped,
        capped_share=capped_share,
        g_in_streak=in_streak["best_rec"]["pooled"]["mean"],
        g_delta_le_32=d32["best_rec"]["pooled"]["mean"],
        upper_in_streak=in_streak["best_rec"]["pooled"]["upper95"],
        upper_delta_le_32=d32["best_rec"]["pooled"]["upper95"],
        mde_probe=in_streak["mde_probe_rec"],
        r300=in_streak["r300"],
    )
    decision["inputs"] = {
        "G_in_streak": in_streak["best_rec"]["pooled"],
        "G_delta_le_32": d32["best_rec"]["pooled"],
        "MDE_probe": in_streak["mde_probe_rec"],
        "c_final": c,
        "R300": in_streak["r300"],
        "capped_share": capped_share,
        "episode_cpu_capped": episode_capped,
        "missing_episodes": missing_episodes,
        "fidelity_ok": fidelity_ok,
        "provenance_ok": provenance_ok,
    }
    features = {
        scope: {name: feature_auc(fatal, scope, name) for name in FEATURE_NAMES}
        for scope in ("in_streak", "pre_entry", "all")
    }
    return {
        "episodes_total": n,
        "fatal_episodes": len(fatal),
        "placebo_runs": len(placebo),
        "branches_level1": len(level1),
        "branches_cpu_capped": capped,
        "G": g_table,
        "rates_by_label": label_rates(fatal),
        "placebo": placebo_harm(placebo, n),
        "one_shot_at_streak_start": one_shot_gains(fatal, n),
        "features": features,
        "q_rank_of_rescuing_alternatives": {
            scope: q_rank_of_rescuers(fatal, scope) for scope in ("in_streak", "pre_entry", "all")
        },
        "decision": decision,
    }


def keys_of(rows: Iterable[Mapping[str, Any]]) -> List[Tuple[str, int]]:
    return [(str(r["mix"]), int(r["world_seed"])) for r in rows]


def safe_mean(values: Sequence[float], default: Callable[[], Any] = lambda: None) -> Any:
    return float(np.mean(values)) if len(values) else default()
