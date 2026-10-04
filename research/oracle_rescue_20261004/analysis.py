"""Pure analysis of the oracle-rescue probe: selection rules, statistics and the decision.

Every function here reads episode result dicts (``probe.run_episode`` output) and never
plays a frame. The decision rule is the README's pre-registered rule (section 6, as
amended by A1 and A2 before any population run, with its terminal stage 2); the constants
below are its numbers and a test keeps them in sync with the README text.
:func:`pool_namespaces` builds the stage-2 input (two census namespaces pooled).
:func:`decide_original` and
:func:`decide_a1` evaluate the superseded rules and are reported for transparency only.
:func:`open_entry_summary` reports the descriptive ``open_entry`` scope (A2), which the
decision rule never reads.
"""

from __future__ import annotations

import hashlib
import math
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HORIZON = 5000
DELTAS = (128, 64, 32, 16, 8, 4)
STREAK_STRIDE = 4
REDEATH_WINDOW = 300
MAX_RECURSIVE_RESCUES = 3
RECURSIVE_SCOPES = ("all", "in_streak", "pre_entry", "delta_le_32")
DEPTHS = tuple(range(1, MAX_RECURSIVE_RESCUES + 2))  # interventions: 1 .. 1 + 3
N_GATE = 249
POWER_Z = 0.841621  # z_0.80
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 20261004
AUC_BOOTSTRAP_B = 2_000
GO_A_MIN_GAIN = 20.0
GO_A_MDE_MULTIPLE = 2.0
GO_A_MIXES_REQUIRED = 2
GO_A_GRADIENT_LOWER = 0.0  # A2: lower95(Gamma_in) > 0
GO_B_MIN_GAIN = 50.0
GO_B_GRADIENT_LOWER = 0.0
STOP_IN_STREAK_UPPER = 10.0
STOP_DELTA32_UPPER = 25.0
STOP_RATIO_UPPER = GO_A_MDE_MULTIPLE  # A2 (5c): upper95(Ratio[m]) < 2 ...
STOP_MIXES_REQUIRED = GO_A_MIXES_REQUIRED  # ... in at least 2 of 3 mixes
STOP_GRADIENT_IN_UPPER = 0.0  # A2 (5d): upper95(Gamma_in) <= 0 ...
STOP_GO_B_CLOSED_GRADIENT_UPPER = 0.0  # ... AND (G_delta_le_32 < 50 OR upper95(Gamma) <= 0)
# A2 (terminal stage 2): the RERUN residue is resolved on the pooled point estimates.
TERMINAL_GRADIENT_POINT = 0.0  # Gamma_in > 0 (GO-A), Gamma > 0 (GO-B)
STAGES = (1, 2)
# A2: the in-streak near set of Gamma_in is the first three in-streak points (offsets 0, 4, 8).
GAMMA_IN_OFFSETS = (0, 4, 8)
# Stage 2 pools two census namespaces; a world's cluster id there is
# namespace_index * 2**32 + world_seed (namespace 0 = stage 1, ids unchanged).
POOL_ID_STRIDE = 1 << 32
REDEATH_LIMIT = 0.50
MAX_CAPPED_SHARE = 0.01
# A2: the pre-registered bootstrap of Ratio[m] = G_in_streak[m] / MDE_gate[m] (per mix, over
# its 60 world seeds; a fresh generator with this seed for each mix).
RATIO_BOOTSTRAP_B = 10_000
RATIO_BOOTSTRAP_SEED = 20261006
# A2 (descriptive): stratified bootstrap of the open_entry class rates and gaps.
OPEN_ENTRY_BOOTSTRAP_B = 10_000
OPEN_ENTRY_BOOTSTRAP_SEED = 20261007
OPEN_ENTRY_CLASSES = ("decisive", "control", "other")
NUM_DIRECTIONS = 3
# Per-mix paired SDs of the v8 strict gate (v7 -> v8, 187 worlds per mix, receipt
# 29b1f7f6...; docs/experiments/apex_veto_v8_2026-10-03/README.md section 3): the noise
# floor a real rescue layer's strict gate would face. Pre-declared in amendment A1.
SD_STRICT_BY_MIX = {"frozen": 136.4, "mixed": 124.1, "scripted": 165.0}
NEAR_LABELS = ("delta_32", "delta_16", "delta_8", "delta_4", "delta_0")
FAR_LABEL = "delta_128"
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
_NORMAL = NormalDist()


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
    """``(s, length, censored)`` of the ``no_spacious`` run ending at the last decision.

    Raises ``ValueError`` when the last decision is not ``no_spacious`` (callers that can
    meet such a death check :func:`last_reason_is` first).
    """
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


def last_reason_is(reasons: Sequence[int], code: int) -> bool:
    return bool(len(reasons)) and int(reasons[-1]) == int(code)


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
    """Per scope: level-1 best, recursive best (and per intervention depth), hq-first and
    hq-last gains (best is floored at 0; hq is signed, ``hq_*_floored`` floored)."""
    base = float(ep["original_mi"])
    out: Dict[str, Dict[str, float]] = {}
    for scope in level1_scopes():
        found = best_branch(ep["points"], scope)
        best = max(0.0, float(found[1]["mi"]) - base) if found else 0.0
        row = {"best_l1": best}
        for which in ("first", "last"):
            hq = hq_survivor(ep["points"], scope, which)
            row[f"hq_{which}"] = float(hq[1]["mi"]) - base if hq else 0.0
            row[f"hq_{which}_floored"] = max(0.0, row[f"hq_{which}"])
        rec = ep.get("recursion", {}).get(scope)
        row["best_rec"] = float(rec["gain"]) if rec is not None else best
        by_depth = (rec or {}).get("gain_by_depth") or {}
        for depth in DEPTHS:
            value = by_depth.get(str(depth))
            row[f"best_rec_d{depth}"] = float(value) if value is not None else row["best_rec"]
        out[scope] = row
    return out


def episode_redeath_branch_share(ep: Mapping[str, Any], scope: str) -> Optional[float]:
    """Diagnostic (chaos): fraction of ALL death-avoiding alternatives in ``scope`` that die
    within 300 frames (None if no alternative avoids the original death)."""
    avoid = [
        b for p in ep["points"] if in_scope(p, scope) for b in alternatives(p) if b.get("avoid")
    ]
    if not avoid:
        return None
    return float(np.mean([bool(b["redeath"]) for b in avoid]))


def hero_redeath(ep: Mapping[str, Any], scope: str = "in_streak") -> Optional[bool]:
    """R300 unit (A1): does the oracle-selected rescue die again within 300 frames?

    The hero is the scope's level-1 best-by-mass alternative. It qualifies when it gains
    mass over the original (the oracle intervenes) and is alive after the original fatal
    frame; the answer is whether it then dies at a loop index in ``(d, d + 300]``.
    None when the episode does not qualify.
    """
    found = best_branch(ep["points"], scope)
    if found is None:
        return None
    branch = found[1]
    if float(branch["mi"]) <= float(ep["original_mi"]) or not branch.get("avoid"):
        return None
    return bool(branch["redeath"])


def label_best_gain(ep: Mapping[str, Any], label: str) -> Optional[float]:
    """Best-by-mass level-1 gain at the single point with ``label`` (None: no such point)."""
    points = [p for p in ep["points"] if p["label"] == label]
    if not points:
        return None
    alts = alternatives(points[0])
    if not alts:
        return 0.0
    return max(0.0, max(float(b["mi"]) for b in alts) - float(ep["original_mi"]))


def near_far_contrast_unmatched(ep: Mapping[str, Any]) -> Optional[float]:
    """A1's GO-B chaos guard unit (superseded by A2, reported as an annotation): mean
    per-point best gain over the ``Delta <= 32`` labels minus the best gain at
    ``Delta = 128``, each the best of all of that point's alternatives (unmatched draws).
    None when the episode has no ``Delta = 128`` point."""
    far = label_best_gain(ep, FAR_LABEL)
    if far is None:
        return None
    near = [label_best_gain(ep, label) for label in NEAR_LABELS]
    near_vals = [x for x in near if x is not None]
    if not near_vals:
        return None
    return float(np.mean(near_vals)) - far


def expected_best_of_k(values: Sequence[float], k: int) -> float:
    """Expected maximum of ``k`` of ``values`` drawn without replacement, exactly over all
    ``k``-subsets: with the values sorted ascending, position ``i`` (0-based) is the maximum
    of ``C(i, k - 1)`` of the ``C(n, k)`` subsets. 0.0 for no values or ``k <= 0``."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0 or int(k) <= 0:
        return 0.0
    k = min(int(k), n)
    total = math.comb(n, k)
    return float(sum(v * math.comb(i, k - 1) for i, v in enumerate(vals)) / total)


def floored_alternative_gains(ep: Mapping[str, Any], point: Mapping[str, Any]) -> List[float]:
    base = float(ep["original_mi"])
    return [max(0.0, float(b["mi"]) - base) for b in alternatives(point)]


def matched_contrast(
    ep: Mapping[str, Any],
    near_points: Sequence[Mapping[str, Any]],
    far_point: Mapping[str, Any],
) -> Dict[str, Any]:
    """A2's matched-k near/far unit: ``mean(best_k(near)) - best_k(far)``.

    ``k`` is the smallest number of alternatives among the compared points that have any;
    ``best_k`` is :func:`expected_best_of_k` of a point's floored gains (0 for a point
    without alternatives), so every compared point gets the same number of draws.
    """
    compared = list(near_points) + [far_point]
    counts = [len(alternatives(p)) for p in compared]
    have = [c for c in counts if c > 0]
    k = min(have) if have else 0

    def score(point: Mapping[str, Any]) -> float:
        return expected_best_of_k(floored_alternative_gains(ep, point), k)

    near = [score(p) for p in near_points]
    return {
        "value": float(np.mean(near)) - score(far_point),
        "k": int(k),
        "alternatives": {p["label"]: len(alternatives(p)) for p in compared},
    }


def _far_point(ep: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    found = [p for p in ep["points"] if p["label"] == FAR_LABEL]
    return found[0] if found else None


def near_far_detail(ep: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """GO-B chaos guard unit (A2, matched-k): near = the ``Delta in {32, 16, 8, 4, 0}``
    points, far = the ``Delta = 128`` point. None without a far or a near point."""
    far = _far_point(ep)
    near = [p for p in ep["points"] if p["label"] in NEAR_LABELS]
    if far is None or not near:
        return None
    return matched_contrast(ep, near, far)


def near_far_contrast(ep: Mapping[str, Any]) -> Optional[float]:
    detail = near_far_detail(ep)
    return None if detail is None else float(detail["value"])


def in_streak_far_detail(
    ep: Mapping[str, Any], offsets: Optional[Sequence[int]] = GAMMA_IN_OFFSETS
) -> Optional[Dict[str, Any]]:
    """GO-A chaos guard unit (A2, matched-k): near = the first three in-streak points
    ``s + 4j`` (offsets 0, 4, 8; fewer when the streak is shorter), far = the
    ``Delta = 128`` point. ``offsets=None`` uses every in-streak point (the first A2 text,
    reported as an annotation: late points past the point of no return dilute it).
    None without a far or a near point."""
    far = _far_point(ep)
    near = [
        p
        for p in ep["points"]
        if p["kind"] == "streak" and (offsets is None or int(p["offset"]) in offsets)
    ]
    if far is None or not near:
        return None
    return matched_contrast(ep, near, far)


def in_streak_far_detail_all_points(ep: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Annotation: Gamma_in over every in-streak point (the diluted first A2 definition)."""
    return in_streak_far_detail(ep, offsets=None)


def in_streak_far_detail_start(ep: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Annotation: Gamma_in at the streak start alone (``Delta = 0``)."""
    return in_streak_far_detail(ep, offsets=(0,))


def in_streak_far_contrast(ep: Mapping[str, Any]) -> Optional[float]:
    detail = in_streak_far_detail(ep)
    return None if detail is None else float(detail["value"])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def t_quantile(p: float, df: int) -> float:
    """Student-t quantile (Cornish-Fisher expansion; error < 1e-3 for df >= 10)."""
    z = _NORMAL.inv_cdf(float(p))
    nu = float(df)
    return (
        z
        + (z**3 + z) / (4 * nu)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * nu**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * nu**3)
    )


def _bca_upper(boot: np.ndarray, theta: float, jack: np.ndarray, level: float) -> Optional[float]:
    if boot.size == 0 or float(boot.max()) == float(boot.min()):
        return float(theta)
    prop = (float(np.sum(boot < theta)) + 0.5 * float(np.sum(boot == theta))) / boot.size
    if not 0.0 < prop < 1.0:
        return None
    z0 = _NORMAL.inv_cdf(prop)
    centered = jack.mean() - jack
    den = 6.0 * float(np.sum(centered**2)) ** 1.5
    a = float(np.sum(centered**3)) / den if den > 0 else 0.0
    z = _NORMAL.inv_cdf(level)
    adj = _NORMAL.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z)))
    return float(np.quantile(boot, adj))


def cluster_bootstrap_mean(
    values: Mapping[Tuple[str, int], float],
    keys: Sequence[Tuple[str, int]],
    *,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    resampled_sizes: bool = True,
) -> Dict[str, Any]:
    """Mean over ``keys`` (missing = 0) and its world-seed cluster bootstrap 95% CI.

    ``lower95``/``upper95`` are the percentile bounds (the pre-registered ones). Each draw
    is the mean over the episodes it drew (A2: the drawn clusters' summed sizes are the
    denominator; identical to A1 when every seed carries the same number of episodes, as
    for the pooled G). ``resampled_sizes=False`` reproduces A1's fixed denominator (used
    only for the A1 annotation). Reported alongside: the BCa upper bound and the seed-level
    t upper bound (the per-seed means treated as the sample), both diagnostics for the
    zero-inflated, skewed gains.
    """
    seeds = sorted({int(s) for _, s in keys})
    index = {s: i for i, s in enumerate(seeds)}
    sums = np.zeros(len(seeds), dtype=np.float64)
    sizes = np.zeros(len(seeds), dtype=np.float64)
    nonzero = 0
    for key in keys:
        value = float(values.get(key, 0.0))
        sums[index[int(key[1])]] += value
        sizes[index[int(key[1])]] += 1
        nonzero += int(value != 0.0)
    n = len(keys)
    mean = float(sums.sum() / n) if n else 0.0
    if not len(seeds):
        return {"mean": 0.0, "lower95": 0.0, "upper95": 0.0, "n": 0, "nonzero": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(seeds), size=(int(b), len(seeds)))
    if resampled_sizes:
        boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    else:
        boot = sums[draws].sum(axis=1) / n
    out: Dict[str, Any] = {
        "mean": mean,
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
        "n": int(n),
        "nonzero": int(nonzero),
        "upper95_bca": None,
        "upper95_seed_t": None,
    }
    if len(seeds) >= 2:
        jack = np.asarray(
            [(sums.sum() - sums[i]) / (n - sizes[i]) for i in range(len(seeds)) if n > sizes[i]]
        )
        if jack.size == len(seeds):
            out["upper95_bca"] = _bca_upper(boot, mean, jack, 0.975)
        per_seed = sums / sizes
        se = float(per_seed.std(ddof=1)) / math.sqrt(len(seeds))
        out["upper95_seed_t"] = mean + t_quantile(0.975, len(seeds) - 1) * se
    return out


def simple_bootstrap_mean(
    values: Sequence[float], *, b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED
) -> Dict[str, Any]:
    vals = np.asarray(list(values), dtype=np.float64)
    if not vals.size:
        return {"mean": None, "lower95": None, "upper95": None, "n": 0, "nonzero": 0}
    rng = np.random.default_rng(seed)
    boot = vals[rng.integers(0, vals.size, size=(int(b), vals.size))].mean(axis=1)
    return {
        "mean": float(vals.mean()),
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
        "n": int(vals.size),
        "nonzero": int((vals != 0).sum()),
    }


def c_final(n_max: int = N_GATE) -> float:
    """Final efficacy boundary of the sequential strict gate at ``n_max`` per mix."""
    from src.evaluation.sequential_gate import sequential_gate_plan

    return float(sequential_gate_plan(int(n_max), mde=1.0).efficacy_boundaries[-1])


def mde(sd: float, n: int = N_GATE, boundary: Optional[float] = None) -> float:
    """``(c_final + z_0.80) * sd / sqrt(n)``."""
    c = c_final(n) if boundary is None else float(boundary)
    return (c + POWER_Z) * float(sd) / math.sqrt(int(n))


def sd_strict(mix: str) -> float:
    """The pre-declared strict-gate noise SD of ``mix`` (the largest one for other mixes)."""
    return float(SD_STRICT_BY_MIX.get(str(mix), max(SD_STRICT_BY_MIX.values())))


def mde_gate(sd_probe: float, mix: str, boundary: float, n: int = N_GATE) -> float:
    """A1's per-mix gate MDE: ``(c_final + z_0.80) * sqrt(SD_probe^2 + SD_strict^2) / sqrt(n)``."""
    return mde(math.hypot(float(sd_probe), sd_strict(mix)), n=n, boundary=boundary)


def gain_mde_ratio_ci(
    values: Sequence[float],
    mix: str,
    boundary: float,
    *,
    b: int = RATIO_BOOTSTRAP_B,
    seed: int = RATIO_BOOTSTRAP_SEED,
) -> Dict[str, Optional[float]]:
    """``Ratio[m] = G_m / MDE_gate_m`` and its pre-registered world bootstrap 95% CI (A2:
    B = 10000, ``default_rng(20261006)`` fresh for each mix, MDE recomputed per draw)."""
    vals = np.asarray(list(values), dtype=np.float64)
    if vals.size < 2:
        return {"ratio": None, "lower95": None, "upper95": None}
    k = (float(boundary) + POWER_Z) / math.sqrt(N_GATE)
    noise = sd_strict(mix)

    def ratio(sample: np.ndarray) -> np.ndarray:
        sd = sample.std(axis=-1, ddof=1)
        return sample.mean(axis=-1) / (k * np.sqrt(sd**2 + noise**2))

    rng = np.random.default_rng(int(seed))
    boot = ratio(vals[rng.integers(0, vals.size, size=(int(b), vals.size))])
    return {
        "ratio": float(ratio(vals)),
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
    }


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
    """Random-alternative rescue / avoid / re-death rates and mean signed gain per point
    label (fatal; the chaos baseline)."""
    by_label: Dict[str, Dict[str, List[float]]] = {}
    for ep in episodes:
        base = float(ep["original_mi"])
        for point in ep["points"]:
            alts = alternatives(point)
            if not alts:
                continue
            row = by_label.setdefault(
                point["label"],
                {"rescue": [], "avoid": [], "redeath": [], "alternatives": [], "gain": []},
            )
            row["rescue"].append(float(np.mean([b["rescued"] for b in alts])))
            row["gain"].append(float(np.mean([float(b["mi"]) - base for b in alts])))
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
            "mean_signed_gain": simple_bootstrap_mean(row["gain"], b=2000),
            "mean_alternatives": float(np.mean(row["alternatives"])),
        }
    return out


def _label_order(label: str) -> Tuple[int, int]:
    if label.startswith("delta_"):
        return (0, -int(label.split("_")[1]))
    return (1, int(label.split("+")[1]))


def placebo_harm(episodes: Sequence[Mapping[str, Any]], n_total: int) -> Dict[str, Any]:
    """Harm of overriding v8 in the 13 non-fatal runs: random, hq alternative, feature rules.

    Every placebo branch runs to H5000 (A1), so ``delta_mi`` is exact unless the branch was
    CPU-capped (``exact`` false: a lower bound on the branch's mass integral).
    """
    out: Dict[str, Any] = {"runs": len(episodes)}
    random_rows: Dict[str, Dict[str, List[float]]] = {}
    for ep in episodes:
        for point in ep["points"]:
            alts = alternatives(point)
            if not alts:
                continue
            row = random_rows.setdefault(point["label"], {"died": [], "delta": [], "dead": []})
            row["died"].append(float(np.mean([not b["rescued"] for b in alts])))
            row["dead"].append(float(np.mean([b.get("death_t") is not None for b in alts])))
            row["delta"].append(float(np.mean([b["delta_mi"] for b in alts])))
    out["random_alternative_by_label"] = {
        label: {
            "points": len(row["died"]),
            "death_in_window_rate": float(np.mean(row["died"])),
            "death_before_horizon_rate": float(np.mean(row["dead"])),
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
    incomplete_episodes: int,
    capped_share: float,
    g_in_streak: float,
    g_in_streak_by_mix: Mapping[str, float],
    mde_gate_by_mix: Mapping[str, float],
    ratio_upper95_by_mix: Mapping[str, Optional[float]],
    g_delta_le_32: float,
    upper_in_streak: float,
    upper_delta_le_32: float,
    gradient_lower95: Optional[float],
    gradient_in_lower95: Optional[float],
    gradient_in_upper95: Optional[float],
    r300: Optional[float],
    gradient_upper95: Optional[float] = None,
    gradient_point: Optional[float] = None,
    gradient_in_point: Optional[float] = None,
    stage: int = 1,
) -> Dict[str, Any]:
    """The pre-registered rule as amended by A1 and A2 (README section 6), in order.

    ``stage`` 1 is the census namespace; stage 2 (only after a stage-1 RERUN) is both
    namespaces pooled, and its outcome is final: where outcome 6 would be RERUN it is
    resolved on the pooled point estimates (GO-A, else GO-B, else STOP), so a second RERUN
    cannot occur.
    """
    if int(stage) not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    mixes_passing = sorted(
        m
        for m in mde_gate_by_mix
        if float(g_in_streak_by_mix.get(m, 0.0)) >= GO_A_MDE_MULTIPLE * float(mde_gate_by_mix[m])
    )
    mixes_undetectable = sorted(
        m
        for m in mde_gate_by_mix
        if ratio_upper95_by_mix.get(m) is not None
        and float(ratio_upper95_by_mix[m]) < STOP_RATIO_UPPER  # type: ignore[arg-type]
    )
    go_b_gain = g_delta_le_32 >= GO_B_MIN_GAIN
    go_b_guard = gradient_lower95 is not None and gradient_lower95 > GO_B_GRADIENT_LOWER
    # 5d's "GO-B is closed": its gain clause fails, or its chaos guard's whole CI is <= 0.
    go_b_closed = not go_b_gain or (
        gradient_upper95 is not None and gradient_upper95 <= STOP_GO_B_CLOSED_GRADIENT_UPPER
    )
    checks = {
        "go_a_gain": g_in_streak >= GO_A_MIN_GAIN,
        "go_a_mde_mixes": len(mixes_passing) >= GO_A_MIXES_REQUIRED,
        "go_a_redeath": r300 is not None and r300 < REDEATH_LIMIT,
        "go_a_chaos_guard": gradient_in_lower95 is not None
        and gradient_in_lower95 > GO_A_GRADIENT_LOWER,
        "go_b_gain": go_b_gain,
        "go_b_chaos_guard": go_b_guard,
        "stop_ceiling": upper_in_streak < STOP_IN_STREAK_UPPER
        and upper_delta_le_32 < STOP_DELTA32_UPPER,
        "stop_redeath": r300 is not None and r300 >= REDEATH_LIMIT,
        "stop_undetectable": len(mixes_undetectable) >= STOP_MIXES_REQUIRED
        and not (go_b_gain and go_b_guard),
        "stop_chaos": gradient_in_upper95 is not None
        and gradient_in_upper95 <= STOP_GRADIENT_IN_UPPER
        and go_b_closed,
        "go_b_closed": go_b_closed,
    }
    stop_keys = ("stop_ceiling", "stop_redeath", "stop_undetectable", "stop_chaos")
    if not (fidelity_ok and provenance_ok):
        outcome = "INVALID"
    elif missing_episodes or incomplete_episodes or capped_share > MAX_CAPPED_SHARE:
        outcome = "INCOMPLETE"
    elif (
        checks["go_a_gain"]
        and checks["go_a_mde_mixes"]
        and checks["go_a_redeath"]
        and checks["go_a_chaos_guard"]
    ):
        outcome = "GO-A"
    elif checks["go_b_gain"] and checks["go_b_chaos_guard"]:
        outcome = "GO-B"
    elif any(checks[k] for k in stop_keys):
        outcome = "STOP"
    else:
        outcome = "RERUN"
    terminal: Optional[Dict[str, bool]] = None
    if outcome == "RERUN" and int(stage) == 2:
        terminal = {
            "go_a": checks["go_a_gain"]
            and checks["go_a_mde_mixes"]
            and checks["go_a_redeath"]
            and gradient_in_point is not None
            and gradient_in_point > TERMINAL_GRADIENT_POINT,
            "go_b": go_b_gain
            and gradient_point is not None
            and gradient_point > TERMINAL_GRADIENT_POINT,
        }
        outcome = "GO-A" if terminal["go_a"] else ("GO-B" if terminal["go_b"] else "STOP")
    return {
        "outcome": outcome,
        "stage": int(stage),
        "checks": checks,
        "go_a_mixes_passing": mixes_passing,
        "stop_undetectable_mixes": mixes_undetectable,
        "stop_clauses_holding": [k for k in stop_keys if checks[k]],
        # stage 2 only: outcome 6 resolved on the pooled point estimates (never RERUN)
        "terminal_resolution": terminal,
    }


def decide_a1(
    *,
    fidelity_ok: bool,
    provenance_ok: bool,
    missing_episodes: int,
    incomplete_episodes: int,
    capped_share: float,
    g_in_streak: float,
    g_in_streak_by_mix: Mapping[str, float],
    mde_gate_by_mix: Mapping[str, float],
    g_delta_le_32: float,
    upper_in_streak: float,
    upper_delta_le_32: float,
    gradient_lower95: Optional[float],
    r300: Optional[float],
) -> Dict[str, Any]:
    """The superseded A1 rule (commit 6dd4cfe); reported for transparency, not binding."""
    mixes_passing = sorted(
        m
        for m in mde_gate_by_mix
        if float(g_in_streak_by_mix.get(m, 0.0)) >= GO_A_MDE_MULTIPLE * float(mde_gate_by_mix[m])
    )
    checks = {
        "go_a_gain": g_in_streak >= GO_A_MIN_GAIN,
        "go_a_mde_mixes": len(mixes_passing) >= GO_A_MIXES_REQUIRED,
        "go_a_redeath": r300 is not None and r300 < REDEATH_LIMIT,
        "go_b_gain": g_delta_le_32 >= GO_B_MIN_GAIN,
        "go_b_chaos_guard": gradient_lower95 is not None and gradient_lower95 > GO_B_GRADIENT_LOWER,
        "stop_ceiling": upper_in_streak < STOP_IN_STREAK_UPPER
        and upper_delta_le_32 < STOP_DELTA32_UPPER,
        "stop_redeath": r300 is not None and r300 >= REDEATH_LIMIT,
    }
    if not (fidelity_ok and provenance_ok):
        outcome = "INVALID"
    elif missing_episodes or incomplete_episodes or capped_share > MAX_CAPPED_SHARE:
        outcome = "INCOMPLETE"
    elif checks["go_a_gain"] and checks["go_a_mde_mixes"] and checks["go_a_redeath"]:
        outcome = "GO-A"
    elif checks["go_b_gain"] and checks["go_b_chaos_guard"]:
        outcome = "GO-B"
    elif checks["stop_ceiling"] or checks["stop_redeath"]:
        outcome = "STOP"
    else:
        outcome = "RERUN"
    return {"outcome": outcome, "checks": checks, "go_a_mixes_passing": mixes_passing}


def decide_original(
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
) -> str:
    """The superseded pre-A1 rule (commit 3565b5c); reported for transparency, not binding."""
    if not (fidelity_ok and provenance_ok):
        return "INVALID"
    if missing_episodes or episode_cpu_capped or capped_share > MAX_CAPPED_SHARE:
        return "INCOMPLETE"
    if (
        g_in_streak >= GO_A_MIN_GAIN
        and g_in_streak >= GO_A_MDE_MULTIPLE * mde_probe
        and r300 is not None
        and r300 < REDEATH_LIMIT
    ):
        return "GO-A"
    if g_delta_le_32 >= GO_B_MIN_GAIN:
        return "GO-B"
    stop_ceiling = upper_in_streak < STOP_IN_STREAK_UPPER and upper_delta_le_32 < (
        STOP_DELTA32_UPPER
    )
    if stop_ceiling or (r300 is not None and r300 >= REDEATH_LIMIT):
        return "STOP"
    return "RERUN"


# ---------------------------------------------------------------------------
# open_entry (A2; descriptive, never read by the decision rule)
# ---------------------------------------------------------------------------
def speed_mode(action: int) -> str:
    return "boost" if int(action) >= NUM_DIRECTIONS else "normal"


def _open_entry_usable(oe: Optional[Mapping[str, Any]]) -> bool:
    """A branched open_entry point: not censored, and its replayed decision reproduced the
    frozen record (a point that did not reproduce is excluded and reported, README 2-3)."""
    return bool(
        oe
        and oe.get("class") not in (None, "censored")
        and oe.get("frame") is not None
        and oe.get("reproduced", True) is not False
    )


def open_entry_death(ep: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Per-death open_entry metrics (None when the episode has no usable open_entry point)."""
    oe = ep.get("open_entry")
    if not _open_entry_usable(oe):
        return None
    base = float(ep["original_mi"])
    branches = list(oe.get("branches", []))
    opened = [b for b in branches if b.get("open")]

    def mean(rows: Sequence[Mapping[str, Any]], fn: Callable[[Mapping[str, Any]], float]) -> Any:
        return float(np.mean([fn(b) for b in rows])) if rows else None

    return {
        "key": ep.get("key"),
        "mix": ep.get("mix"),
        "class": oe["class"],
        "frame": int(oe["frame"]),
        "before_death": oe.get("before_death"),
        "alternatives": len(branches),
        "open_alternatives": len(opened),
        "complete": bool(oe.get("complete", True)),
        "rescue_all": mean(branches, lambda b: float(bool(b["rescued"]))),
        "rescue_open": mean(opened, lambda b: float(bool(b["rescued"]))),
        "any_rescued": (any(bool(b["rescued"]) for b in branches) if branches else None),
        "any_open_rescued": (any(bool(b["rescued"]) for b in opened) if opened else None),
        "gain_all": mean(branches, lambda b: float(b["mi"]) - base),
        "gain_open": mean(opened, lambda b: float(b["mi"]) - base),
        "best_gain": (max(0.0, max(float(b["mi"]) for b in branches) - base) if branches else None),
    }


def _stratified_gap(
    a: Sequence[float], c: Sequence[float], *, b: int, seed: int
) -> Dict[str, Optional[float]]:
    """``mean(a) - mean(c)`` with a percentile CI (each group resampled within itself)."""
    va, vc = np.asarray(list(a), np.float64), np.asarray(list(c), np.float64)
    if not va.size or not vc.size:
        return {"gap": None, "lower95": None, "upper95": None}
    rng = np.random.default_rng(int(seed))
    ba = va[rng.integers(0, va.size, size=(int(b), va.size))].mean(axis=1)
    bc = vc[rng.integers(0, vc.size, size=(int(b), vc.size))].mean(axis=1)
    boot = ba - bc
    return {
        "gap": float(va.mean() - vc.mean()),
        "lower95": float(np.quantile(boot, 0.025)),
        "upper95": float(np.quantile(boot, 0.975)),
    }


def open_entry_summary(
    fatal: Sequence[Mapping[str, Any]],
    *,
    b: int = OPEN_ENTRY_BOOTSTRAP_B,
    seed: int = OPEN_ENTRY_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Decisive vs control (and other) at the last open moment (README sections 3-5).

    Rescued = alive at ``W = min(d + 300, 4999)``. Gains are exact H5000 deltas
    ``MI - MI_original`` (lower bounds for CPU-capped branches). Rates and gains are means
    over deaths of per-death means; CIs are percentile bootstraps over deaths (stratified
    by class for the gaps).
    """
    deaths = [d for d in (open_entry_death(ep) for ep in fatal) if d is not None]
    censored = sum(1 for ep in fatal if (ep.get("open_entry") or {}).get("class") == "censored")
    not_reproduced = [
        {
            "key": ep.get("key"),
            "class": ep["open_entry"].get("class"),
            "frame": ep["open_entry"].get("frame"),
            "problems": (ep["open_entry"].get("anchor") or {}).get("problems"),
        }
        for ep in fatal
        if (ep.get("open_entry") or {}).get("reproduced") is False
    ]
    metrics = (
        "rescue_open",
        "rescue_all",
        "any_rescued",
        "any_open_rescued",
        "gain_open",
        "gain_all",
        "best_gain",
    )

    def values(cls: str, metric: str) -> List[float]:
        return [float(d[metric]) for d in deaths if d["class"] == cls and d[metric] is not None]

    by_class: Dict[str, Any] = {}
    for cls in OPEN_ENTRY_CLASSES:
        rows = [d for d in deaths if d["class"] == cls]
        by_class[cls] = {
            "deaths": len(rows),
            "incomplete": sum(not d["complete"] for d in rows),
            "alternatives": sum(d["alternatives"] for d in rows),
            "open_alternatives": sum(d["open_alternatives"] for d in rows),
            **{m: simple_bootstrap_mean(values(cls, m), b=b, seed=seed) for m in metrics},
        }
    gaps = {
        m: _stratified_gap(values("decisive", m), values("control", m), b=b, seed=seed)
        for m in metrics
    }
    modes: List[Dict[str, Any]] = []
    other_mode, same_mode = [], []
    for ep in fatal:
        oe = ep.get("open_entry") or {}
        if oe.get("class") != "decisive" or not _open_entry_usable(oe):
            continue
        final = int(oe["frozen"]["decision"]["final"])
        moves = []
        for branch in oe.get("branches", []):
            if not branch.get("open"):
                continue
            other = speed_mode(branch["action"]) != speed_mode(final)
            (other_mode if other else same_mode).append(float(bool(branch["rescued"])))
            moves.append(
                {
                    "action": int(branch["action"]),
                    "mode": speed_mode(branch["action"]),
                    "other_mode": other,
                    "rescued": bool(branch["rescued"]),
                    "death_t": branch.get("death_t"),
                    "gain": float(branch["mi"]) - float(ep["original_mi"]),
                }
            )
        modes.append(
            {
                "key": ep.get("key"),
                "frame": int(oe["frame"]),
                "before_death": oe.get("before_death"),
                "final": final,
                "final_mode": speed_mode(final),
                "open_only_in_other_mode": bool(oe["frozen"].get("open_only_in_other_mode")),
                "open_moves": moves,
            }
        )
    agree, open_agree, compared = 0, 0, 0
    for ep in fatal:
        oe = ep.get("open_entry") or {}
        feats = (oe.get("decision") or {}).get("features")
        if not feats or "frozen" not in oe or not _open_entry_usable(oe):
            continue
        frozen, cap = oe["frozen"], int(oe["frozen"]["cap"])
        for action in range(6):
            if not oe["decision"]["mask"][action] or int(frozen["areas"][action]) < 0:
                continue
            compared += 1
            live = int(feats["v7_area"][action])
            agree += int(live == int(frozen["areas"][action]))
            open_agree += int(
                (live >= int(feats["v7_cap"])) == (int(frozen["areas"][action]) >= cap)
            )
    return {
        "deaths_with_point": len(deaths),
        "censored": censored,
        "not_reproduced": not_reproduced,
        "by_class": by_class,
        "decisive_minus_control": gaps,
        "decisive_speed_modes": {
            "deaths": len(modes),
            "open_only_in_other_mode": sum(m["open_only_in_other_mode"] for m in modes),
            "rescue_rate_other_mode_open_moves": safe_mean(other_mode),
            "other_mode_open_moves": len(other_mode),
            "rescue_rate_same_mode_open_moves": safe_mean(same_mode),
            "same_mode_open_moves": len(same_mode),
            "per_death": modes,
        },
        "live_v7_area_agreement": {
            "legal_actions_compared": compared,
            "equal_area": agree,
            "same_open_flag": open_agree,
        },
        "per_death": deaths,
        "note": "descriptive; not read by the decision rule (README section 3, A2)",
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def gradient_summary(
    fatal: Sequence[Mapping[str, Any]],
    detail_fn: Callable[[Mapping[str, Any]], Optional[Dict[str, Any]]],
    near_labels: Sequence[str],
) -> Dict[str, Any]:
    """Cluster bootstrap of a matched-k near/far contrast over the qualifying episodes, with
    the mean number of alternatives per compared label and the mean ``k`` (A2)."""
    details = {(ep["mix"], int(ep["world_seed"])): detail_fn(ep) for ep in fatal}
    keys = sorted(k for k, v in details.items() if v is not None)
    out = cluster_bootstrap_mean({k: float(details[k]["value"]) for k in keys}, keys)
    per_label: Dict[str, List[float]] = {}
    for key in keys:
        for label, count in details[key]["alternatives"].items():
            group = "in_streak" if label.startswith("streak_+") else label
            if "in_streak" in near_labels and label == "delta_0":
                group = "in_streak"
            per_label.setdefault(group, []).append(float(count))
    out.update(
        {
            "near_labels": list(near_labels),
            "far_label": FAR_LABEL,
            "matched": "exact expected best of k alternatives over all k-subsets",
            "mean_k": safe_mean([float(details[k]["k"]) for k in keys]),
            "mean_alternatives_by_label": {
                label: float(np.mean(v))
                for label, v in sorted(per_label.items(), key=lambda kv: kv[0])
            },
        }
    )
    return out


def summarize(
    fatal: Sequence[Mapping[str, Any]],
    placebo: Sequence[Mapping[str, Any]],
    census_keys: Sequence[Tuple[str, int]],
    *,
    fidelity_ok: bool,
    provenance_ok: bool,
    missing_episodes: int,
    boundary: Optional[float] = None,
    stage: int = 1,
) -> Dict[str, Any]:
    """Everything README section 5 lists, plus the decision.

    ``stage`` 2 is the terminal pooled decision (README section 6): pass the output of
    :func:`pool_namespaces` (both namespaces' episodes and census keys, pooled world ids).
    """
    keys = [(str(m), int(s)) for m, s in census_keys]
    n = len(keys)
    mixes = sorted({m for m, _ in keys})
    gains = {(ep["mix"], int(ep["world_seed"])): episode_gains(ep) for ep in fatal}
    c = c_final() if boundary is None else float(boundary)

    def per_episode(scope: str, kind: str) -> Dict[Tuple[str, int], float]:
        return {k: g[scope][kind] for k, g in gains.items()}

    g_table: Dict[str, Any] = {}
    for scope in level1_scopes():
        kinds = ["best_l1", "best_rec", "hq_first", "hq_last", "hq_first_floored"]
        if scope in RECURSIVE_SCOPES:
            kinds += [f"best_rec_d{depth}" for depth in DEPTHS]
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
        row["chaos_inflation_l1"] = (
            row["best_l1"]["pooled"]["mean"] - row["hq_first_floored"]["pooled"]["mean"]
        )
        rec = per_episode(scope, "best_rec")
        dist = distribution([rec.get(k, 0.0) for k in keys])
        row["per_world_rec"] = dist
        row["per_world_rec_fatal_only"] = distribution([rec[k] for k in gains])
        row["mde_probe_rec"] = mde(dist.get("sd", 0.0), boundary=c)
        row["mde_probe_rec_by_mix"] = {}
        row["mde_gate_rec_by_mix"] = {}
        row["gain_over_mde_gate_by_mix"] = {}
        row["sd_probe_rec_by_mix"] = {}
        for mix in mixes:
            mix_vals = [rec.get(k, 0.0) for k in keys if k[0] == mix]
            mix_dist = distribution(mix_vals)
            sd = mix_dist.get("sd", 0.0)
            row["sd_probe_rec_by_mix"][mix] = sd
            row["mde_probe_rec_by_mix"][mix] = mde(sd, boundary=c)
            row["mde_gate_rec_by_mix"][mix] = mde_gate(sd, mix, c)
            row["gain_over_mde_gate_by_mix"][mix] = gain_mde_ratio_ci(mix_vals, mix, c)
        hero = [hero_redeath(ep, scope) for ep in fatal]
        hero = [h for h in hero if h is not None]
        row["r300"] = float(np.mean(hero)) if hero else None
        row["r300_episodes"] = len(hero)
        share = [episode_redeath_branch_share(ep, scope) for ep in fatal]
        share = [r for r in share if r is not None]
        row["r300_branch_share_diagnostic"] = float(np.mean(share)) if share else None
        row["r300_branch_share_episodes"] = len(share)
        row["episodes_any_rescue"] = sum(
            any(b["rescued"] for p in ep["points"] if in_scope(p, scope) for b in alternatives(p))
            for ep in fatal
        )
        g_table[scope] = row

    gradient = gradient_summary(fatal, near_far_detail, list(NEAR_LABELS))
    gradient_in = gradient_summary(fatal, in_streak_far_detail, ["in_streak"])
    gradient_in["in_streak_offsets"] = list(GAMMA_IN_OFFSETS)
    gradient_in_all = gradient_summary(fatal, in_streak_far_detail_all_points, ["in_streak"])
    gradient_in_all["note"] = "every in-streak point (the first A2 text; diluted); not binding"
    gradient_in_start = gradient_summary(fatal, in_streak_far_detail_start, ["in_streak"])
    gradient_in_start["note"] = "the streak start alone (Delta = 0); not binding"
    unmatched = {
        (ep["mix"], int(ep["world_seed"])): near_far_contrast_unmatched(ep) for ep in fatal
    }
    unmatched_keys = sorted(k for k, v in unmatched.items() if v is not None)
    gradient_a1 = cluster_bootstrap_mean(
        {k: float(unmatched[k]) for k in unmatched_keys}, unmatched_keys, resampled_sizes=False
    )
    gradient_a1["note"] = "A1's unmatched Gamma with A1's fixed-denominator bootstrap"

    level1 = [
        b for ep in list(fatal) + list(placebo) for p in ep["points"] for b in alternatives(p)
    ]
    capped = sum(1 for b in level1 if b.get("stop_reason") == "cpu_cap")
    capped_share = capped / len(level1) if level1 else 0.0
    flags = [ep.get("flags", {}) for ep in list(fatal) + list(placebo)]
    episode_capped = sum(bool(f.get("episode_cpu_capped")) for f in flags)
    incomplete = sum(bool(f.get("incomplete")) for f in flags)
    recursion_errors = sum(int(f.get("recursion_errors", 0)) for f in flags)
    in_streak = g_table["in_streak"]
    d32 = g_table["delta_le_32"]
    g_by_mix = {m: in_streak["best_rec"]["by_mix"][m]["mean"] or 0.0 for m in mixes}
    ratio_by_mix = in_streak["gain_over_mde_gate_by_mix"]
    common = dict(
        fidelity_ok=fidelity_ok,
        provenance_ok=provenance_ok,
        missing_episodes=missing_episodes,
        incomplete_episodes=incomplete,
        capped_share=capped_share,
        g_in_streak=in_streak["best_rec"]["pooled"]["mean"],
        g_in_streak_by_mix=g_by_mix,
        mde_gate_by_mix=in_streak["mde_gate_rec_by_mix"],
        g_delta_le_32=d32["best_rec"]["pooled"]["mean"],
        upper_in_streak=in_streak["best_rec"]["pooled"]["upper95"],
        upper_delta_le_32=d32["best_rec"]["pooled"]["upper95"],
        r300=in_streak["r300"],
    )
    decision = decide(
        **common,
        ratio_upper95_by_mix={m: ratio_by_mix[m]["upper95"] for m in mixes},
        gradient_lower95=gradient["lower95"] if gradient["n"] else None,
        gradient_upper95=gradient["upper95"] if gradient["n"] else None,
        gradient_point=gradient["mean"] if gradient["n"] else None,
        gradient_in_lower95=gradient_in["lower95"] if gradient_in["n"] else None,
        gradient_in_upper95=gradient_in["upper95"] if gradient_in["n"] else None,
        gradient_in_point=gradient_in["mean"] if gradient_in["n"] else None,
        stage=stage,
    )
    decision["inputs"] = {
        "G_in_streak": in_streak["best_rec"]["pooled"],
        "G_in_streak_by_mix": g_by_mix,
        "MDE_gate_by_mix": in_streak["mde_gate_rec_by_mix"],
        "SD_probe_by_mix": in_streak["sd_probe_rec_by_mix"],
        "SD_strict_by_mix": {m: sd_strict(m) for m in mixes},
        "Ratio_by_mix": {m: ratio_by_mix[m] for m in mixes},
        "ratio_bootstrap": {"b": RATIO_BOOTSTRAP_B, "seed": RATIO_BOOTSTRAP_SEED},
        "G_delta_le_32": d32["best_rec"]["pooled"],
        "near_far_gradient": gradient,
        "near_far_gradient_in_streak": gradient_in,
        "stage": int(stage),
        "census_episodes": n,
        "R300_hero": in_streak["r300"],
        "R300_hero_episodes": in_streak["r300_episodes"],
        "c_final": c,
        "capped_share": capped_share,
        "incomplete_episodes": incomplete,
        "episode_cpu_capped": episode_capped,
        "recursion_errors": recursion_errors,
        "missing_episodes": missing_episodes,
        "fidelity_ok": fidelity_ok,
        "provenance_ok": provenance_ok,
    }
    decision["annotations"] = {
        "MDE_probe_pooled_no_noise": in_streak["mde_probe_rec"],
        "R300_branch_share_diagnostic": in_streak["r300_branch_share_diagnostic"],
        "G_in_streak_depth": {
            str(k): in_streak[f"best_rec_d{k}"]["pooled"]["mean"] for k in DEPTHS
        },
        "G_delta_le_32_depth": {str(k): d32[f"best_rec_d{k}"]["pooled"]["mean"] for k in DEPTHS},
        "G_hq_first_in_streak": in_streak["hq_first"]["pooled"]["mean"],
        "G_hq_first_delta_le_32": d32["hq_first"]["pooled"]["mean"],
        "chaos_inflation_l1_in_streak": in_streak["chaos_inflation_l1"],
        "chaos_inflation_l1_delta_le_32": d32["chaos_inflation_l1"],
        "original_rule_outcome_not_binding": decide_original(
            fidelity_ok=fidelity_ok,
            provenance_ok=provenance_ok,
            missing_episodes=missing_episodes,
            episode_cpu_capped=sum(
                bool(ep.get("flags", {}).get("episode_cpu_capped")) for ep in fatal
            ),
            capped_share=capped_share,
            g_in_streak=in_streak["best_rec"]["pooled"]["mean"],
            g_delta_le_32=d32["best_rec"]["pooled"]["mean"],
            upper_in_streak=in_streak["best_rec"]["pooled"]["upper95"],
            upper_delta_le_32=d32["best_rec"]["pooled"]["upper95"],
            mde_probe=in_streak["mde_probe_rec"],
            r300=in_streak["r300_branch_share_diagnostic"],
        ),
        "a1_rule_outcome_not_binding": decide_a1(
            **common, gradient_lower95=gradient_a1["lower95"] if unmatched_keys else None
        )["outcome"],
        "near_far_gradient_a1_unmatched": gradient_a1,
        "near_far_gradient_in_streak_all_points": gradient_in_all,
        "near_far_gradient_in_streak_start_only": gradient_in_start,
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
        "near_far_gradient": gradient,
        "near_far_gradient_in_streak": gradient_in,
        "near_far_gradient_in_streak_all_points": gradient_in_all,
        "near_far_gradient_in_streak_start_only": gradient_in_start,
        "stage": int(stage),
        "rates_by_label": label_rates(fatal),
        "open_entry": open_entry_summary(fatal),
        "placebo": placebo_harm(placebo, n),
        "one_shot_at_streak_start": one_shot_gains(fatal, n),
        "features": features,
        "q_rank_of_rescuing_alternatives": {
            scope: q_rank_of_rescuers(fatal, scope) for scope in ("in_streak", "pre_entry", "all")
        },
        "decision": decision,
    }


def pooled_world_id(namespace_index: int, world_seed: int) -> int:
    """Stage 2's cluster id of a world: ``namespace_index * 2**32 + world_seed``."""
    seed, index = int(world_seed), int(namespace_index)
    if not 0 <= seed < POOL_ID_STRIDE or index < 0:
        raise ValueError(f"world seed {seed} / namespace {index} out of range")
    return index * POOL_ID_STRIDE + seed


def pool_namespaces(
    namespaces: Sequence[
        Tuple[
            Sequence[Mapping[str, Any]],
            Sequence[Mapping[str, Any]],
            Sequence[Tuple[str, int]],
        ]
    ],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[str, int]]]:
    """Stage 2's input (README section 6): ``(fatal, placebo, census_keys)`` per namespace,
    stage 1 first, pooled with world ids :func:`pooled_world_id` so that the cluster
    bootstrap resamples (namespace, world seed) clusters. Episodes are shallow-copied with
    ``world_seed`` replaced and ``namespace_index``/``namespace_world_seed`` added."""
    if len(namespaces) != 2:
        raise ValueError("stage 2 pools exactly two namespaces (stage 1 and its rerun)")
    fatal: List[Dict[str, Any]] = []
    placebo: List[Dict[str, Any]] = []
    keys: List[Tuple[str, int]] = []

    def remap(ep: Mapping[str, Any], index: int) -> Dict[str, Any]:
        seed = int(ep["world_seed"])
        return {
            **ep,
            "world_seed": pooled_world_id(index, seed),
            "namespace_index": index,
            "namespace_world_seed": seed,
        }

    for index, (f_eps, p_eps, ns_keys) in enumerate(namespaces):
        fatal += [remap(ep, index) for ep in f_eps]
        placebo += [remap(ep, index) for ep in p_eps]
        keys += [(str(m), pooled_world_id(index, s)) for m, s in ns_keys]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate census keys after pooling")
    return fatal, placebo, keys


def keys_of(rows: Iterable[Mapping[str, Any]]) -> List[Tuple[str, int]]:
    return [(str(r["mix"]), int(r["world_seed"])) for r in rows]


def safe_mean(values: Sequence[float], default: Callable[[], Any] = lambda: None) -> Any:
    return float(np.mean(values)) if len(values) else default()
