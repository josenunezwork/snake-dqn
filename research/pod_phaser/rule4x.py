"""The per-step >= 4x rule for Phase R on pods (README O3; addendum P1 section 6).

Measured, not assumed: ``s_mac`` and ``s_pod`` (seconds per frame-world) come from the identity
check's two halves, which played the SAME units; ``s_pod`` is then x 1.25 (``CONTENTION_FACTOR``,
P1 E2: a Phase R pod runs every slot, the identity pod does not; ``identity`` verdict ``timing``).

* Mac projection = the study's own Mac platform: ``max_k cost(evaluate.shard_units(tier, M)[k])
  x s_mac`` (M = ``profile.mac_shards``, one slot each).
* Pod projection, end to end = seeding wall (this commit's seed receipt; 10 min if unknown) +
  15 min stock-wait allowance + setup (the identity pod's plan create -> first task start, at
  least 10 min) + waves x (max shard cost on ``profile.shards`` shards x ``s_pod`` x 1.29) + 5 min
  pull and teardown; waves = 1 if the lane's headroom covers every block still to launch at the
  current stocked rate (worst-case reservations), else 2. No stock now: no PASS now.
* PASS iff ``4 x pod <= Mac`` AND every pod shard finishes inside the shard window (Phase R max
  runtime - 10 min) under the study's own unit-budget stop rule, replayed at ``s_pod`` x 1.29
  from ``setup`` on (``shard_fit``).

Every check is written create-only to ``<study>/pods/rule4x/`` with all its inputs.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from research.pod_phaser import stages
from research.pod_phaser.profile import StudyProfile

MIN_SPEEDUP = 4.0
TAIL_FACTOR = 1.29  # FRP-v3's measured one-wave tail (p90/median of H10000 episodes)
# P1 E2: the identity pod measures s_pod with 6 tasks on a pool of >= 8 slots; a Phase R pod runs
# every slot (both hyperthreads of each core busy). Pre-declared, not measured.
CONTENTION_FACTOR = 1.25
STOCK_WAIT_SECONDS = 900.0
PULL_TEARDOWN_SECONDS = 300.0
SETUP_FLOOR_SECONDS = 600.0
SEED_DEFAULT_SECONDS = 600.0
SCHEMA = "pod-phaser-rule4x/v1"


def tier_units(profile: StudyProfile) -> List[Any]:
    ev = profile.mod("evaluate")
    return ev.select_tiers(ev.build_units(), ev.parse_tiers(profile.tiers))


def max_shard_cost(profile: StudyProfile, shards: int) -> int:
    ev = profile.mod("evaluate")
    split = ev.shard_units(tier_units(profile), int(shards))
    return max(sum(u.cost() for u in rows) for rows in split)


def shard_fit(
    profile: StudyProfile, s_pod: float, setup_s: float, window_s: float
) -> Dict[str, Any]:
    """Replay the study's own shard deadline rule (``evaluate._run_shard_body`` on a pod: a unit
    starts only if the time left is >= max(its cloud budget, 2 x the slowest unit so far)) for
    every pod shard at ``s_pod`` x the tail factor, starting ``setup_s`` into the window. A shard
    that would stop early does not fit (it would rerun whole)."""
    ev = profile.mod("evaluate")
    table = ev.MIN_UNIT_BUDGET_SECONDS_CLOUD
    worst: Optional[Dict[str, Any]] = None
    for k, rows in enumerate(ev.shard_units(tier_units(profile), int(profile.shards))):
        t, walls, stop = float(setup_s), [], None
        for u in rows:
            budget = table.get(u.horizon, 240.0) * len(u.worlds) / ev.BATCH_WORLDS
            budget = max(budget, 2 * max(walls) if walls else 0.0)
            if float(window_s) - t < budget:
                stop = u.unit_id
                break
            wall = u.cost() * float(s_pod) * TAIL_FACTOR
            t += wall
            walls.append(wall)
        margin = float(window_s) - t
        row = {
            "shard": k,
            "end_seconds": round(t, 1),
            "margin_seconds": round(margin, 1),
            "stops_before": stop,
        }
        if worst is None or stop or margin < worst["margin_seconds"]:
            if worst is None or not worst.get("stops_before") or stop:
                worst = row
    return {"fits": bool(worst) and not worst.get("stops_before"), "worst": worst}


def _seed_rows(commit: str, fp: Mapping[str, Any]) -> List[tuple]:
    """``(start epoch, finish epoch)`` of every successful seed run of ``commit``."""
    root = Path(fp["artifacts_root"]) / "runpod-fanout"
    rows = []
    for receipt in sorted(root.glob("seed-*/seed-*/receipt.json")):
        try:
            rec = json.loads(receipt.read_text())
            job = json.loads((receipt.parent / "job.json").read_text())
        except (OSError, ValueError):
            continue
        if job.get("repo_commit") != commit or rec.get("exit_code") != 0:
            continue
        try:
            start = datetime.strptime(receipt.parent.name[len("seed-") :], "%Y%m%dT%H%M%SZ")
            start = start.replace(tzinfo=timezone.utc)
            end = datetime.fromisoformat(rec["finished_utc"])
            rows.append((start.timestamp(), end.timestamp()))
        except (KeyError, ValueError):
            continue
    return rows


def seed_finishes(commit: str, fp: Mapping[str, Any]) -> List[float]:
    """Start epochs of every successful seed run of ``commit`` (a seed that STARTED before the
    lane baseline spent outside the lane)."""
    return [start for start, _end in _seed_rows(commit, fp)]


def seed_seconds(commit: str, fp: Mapping[str, Any]) -> Dict[str, Any]:
    """The longest successful seed run of ``commit`` (its receipts), else the default."""
    walls = [end - start for start, end in _seed_rows(commit, fp)]
    if walls:
        return {"seconds": max(walls), "source": "seed receipts", "n": len(walls)}
    return {"seconds": SEED_DEFAULT_SECONDS, "source": "default (no seed receipt of the commit)"}


def setup_seconds(profile: StudyProfile, commit: str, dest_root: Path) -> Dict[str, Any]:
    """Plan create -> first identity task start on the identity pod(s) (pulled status.json)."""
    rows = []
    for path in sorted((Path(dest_root) / "pods").glob("*/status.json")):
        try:
            st = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if st.get("study_id") != profile.study_id or st.get("commit") != commit:
            continue
        starts = [
            float(t["started"])
            for t in st.get("tasks") or []
            if str(t.get("id", "")).startswith("identity-") and t.get("started") is not None
        ]
        if starts and st.get("plan_created_epoch"):
            rows.append(min(starts) - float(st["plan_created_epoch"]))
    measured = max(rows) if rows else None
    return {
        "measured_seconds": measured,
        "seconds": max(SETUP_FLOOR_SECONDS, measured or 0.0),
        "floor_seconds": SETUP_FLOOR_SECONDS,
    }


def evaluate_rule(
    *,
    s_mac: float,
    s_pod: float,
    mac_shard_cost: int,
    pod_shard_cost: int,
    seed_s: float,
    setup_s: float,
    waves: int,
    stocked: bool,
    window_s: float,
    fits: Optional[bool] = None,
) -> Dict[str, Any]:
    mac_wall = float(mac_shard_cost) * float(s_mac)
    shard_wall = float(pod_shard_cost) * float(s_pod) * TAIL_FACTOR
    pod_wall = (
        float(seed_s)
        + STOCK_WAIT_SECONDS
        + float(setup_s)
        + int(waves) * shard_wall
        + PULL_TEARDOWN_SECONDS
    )
    speedup = mac_wall / pod_wall if pod_wall > 0 else math.inf
    if fits is None:
        fits = shard_wall + float(setup_s) <= float(window_s)
    reasons = []
    if not stocked:
        reasons.append("no stocked pod for the block now")
    if speedup < MIN_SPEEDUP:
        reasons.append(f"speed-up {speedup:.2f}x < {MIN_SPEEDUP:.0f}x")
    if not fits:
        reasons.append(
            f"a shard would stop before its last unit (slowest {shard_wall:.0f} s + setup "
            f"{setup_s:.0f} s, window {window_s:.0f} s, the study's own unit budgets)"
        )
    return {
        "mac_wall_seconds": round(mac_wall, 1),
        "pod_shard_wall_seconds": round(shard_wall, 1),
        "pod_wall_seconds": round(pod_wall, 1),
        "speedup": round(speedup, 3),
        "fits_window": fits,
        "pass": not reasons,
        "reasons": reasons,
    }


def check(
    profile: StudyProfile,
    commit: str,
    *,
    fp: Mapping[str, Any],
    dest_root: Path,
    block_vcpu: Optional[int],
    rate: Optional[float],
    free_blocks: int,
    lane_headroom: float,
    stage_name: str,
    verdict: Optional[Mapping[str, Any]] = None,
    write: bool = True,
    clock=time.time,
) -> Dict[str, Any]:
    """Compute (and record, create-only) the 4x rule for one block launch."""
    from research.pod_phaser import identity

    verdict = verdict if verdict is not None else identity.load_verdict(profile, commit)
    problems: List[str] = []
    if not verdict or verdict.get("status") != "PASS":
        problems.append("no PASS identity verdict (its timing is the rule's input)")
    t = (verdict or {}).get("timing") or {}
    s_mac = (t.get("mac") or {}).get("seconds_per_frame_world")
    s_pod = (t.get("pod") or {}).get("seconds_per_frame_world")
    if not s_mac or not s_pod:
        problems.append("identity timing missing")
    seed = seed_seconds(commit, fp)
    setup = setup_seconds(profile, commit, dest_root)
    stocked = block_vcpu is not None and rate is not None
    block_res = 0.0
    waves = 1
    if stocked:
        st = stages.Stage(
            "rule4x", profile.lane, "phaser", (int(block_vcpu),), stages.PHASER_MAX_RUNTIME_SECONDS
        )
        block_res = st.worst_case_usd(float(rate))
        waves = 1 if int(free_blocks) * block_res <= float(lane_headroom) + 1e-9 else 2
    window = stages.PHASER_MAX_RUNTIME_SECONDS - stages.SOFT_MARGIN_SECONDS
    inputs = {
        "s_mac": s_mac,
        "s_pod": s_pod,
        "mac_shards": profile.mac_shards,
        "mac_shard_cost": max_shard_cost(profile, profile.mac_shards),
        "pod_shards": profile.shards,
        "pod_shard_cost": max_shard_cost(profile, profile.shards),
        "seed": seed,
        "setup": setup,
        "stock": {"vcpu": block_vcpu, "usd_per_hr": rate},
        "free_blocks": int(free_blocks),
        "block_reservation_usd": round(block_res, 4),
        "lane_headroom_usd": round(float(lane_headroom), 4),
        "waves": waves,
        "window_seconds": window,
        "tail_factor": TAIL_FACTOR,
        "contention_factor": CONTENTION_FACTOR,
        "stock_wait_seconds": STOCK_WAIT_SECONDS,
        "pull_teardown_seconds": PULL_TEARDOWN_SECONDS,
    }
    if problems:
        result = {"pass": False, "reasons": problems}
    else:
        s_eff = float(s_pod) * CONTENTION_FACTOR
        inputs["s_pod_effective"] = s_eff
        fit = shard_fit(profile, s_eff, setup["seconds"], window)
        inputs["shard_fit"] = fit
        result = evaluate_rule(
            fits=fit["fits"],
            s_mac=float(s_mac),
            s_pod=s_eff,
            mac_shard_cost=inputs["mac_shard_cost"],
            pod_shard_cost=inputs["pod_shard_cost"],
            seed_s=seed["seconds"],
            setup_s=setup["seconds"],
            waves=waves,
            stocked=stocked,
            window_s=window,
        )
    now = clock()
    doc = {
        "schema": SCHEMA,
        "study": profile.study_id,
        "commit": commit,
        "stage": stage_name,
        "utc": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
        "epoch": now,
        "inputs": inputs,
        **result,
        "rule": "PASS iff 4 x pod wall <= Mac wall and the slowest shard + setup fits the window "
        "(addendum P1 section 6)",
    }
    if write:
        root = profile.rule4x_root()
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = root / f"{stamp}-{stage_name}-{commit[:12]}.json"
        n = 1
        while path.exists():
            n += 1
            path = root / f"{stamp}-{stage_name}-{commit[:12]}-{n}.json"
        profile.mod("common").write_new_json(path, doc)
        doc["path"] = str(path)
    return doc


def blocks_free(free_shards: Sequence[int], total: int, vcpu: int) -> int:
    """How many blocks the free shards still need on ``vcpu`` pods (rounded up)."""
    fitting = [b for b in stages.PHASER_BLOCKS if b <= stages.pool_of(vcpu)]
    if not fitting:
        raise ValueError(f"no Phase R block fits a {vcpu}-vCPU pod")
    n = max(fitting)
    return math.ceil(len(list(free_shards)) / n)
