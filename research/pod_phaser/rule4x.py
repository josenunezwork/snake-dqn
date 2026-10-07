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
# P1 E3: the user waived the >= 4x speed-up for FRP-v5-H Phase R (the speed-up is still computed
# and recorded); the window fit, the one-wave money check and stock still gate every launch.
STOP_MARGIN_USD = 2.0  # P1 E3 review: projected spend must stay this far under the hard stop
DONE_GRACE_SECONDS = 900.0  # the agent's done grace (a pod idles this long after its tasks)


def projected_block_seconds(
    profile: StudyProfile, shards: Sequence[int], s_pod: "stages.Speed"
) -> float:
    """P1 E3 review: a block pod's EXPECTED life (not its worst case): setup allowance + its
    slowest shard at the average pod speed (per speed class if a mapping) x contention (no
    tail) + the done grace."""
    split = stages.shard_rows(profile)
    work = max(
        sum(u.cost() * stages.unit_speed(profile, u, s_pod) for u in split[int(k)]) for k in shards
    )
    return stages.PHASER_SETUP_ALLOWANCE_SECONDS + work * CONTENTION_FACTOR + DONE_GRACE_SECONDS


def sizing_speed(profile: StudyProfile, measured: Optional[float]) -> Optional[float]:
    """P1 E4: max(the measured speed, the profile's floor); None if nothing measured."""
    if not measured:
        return None
    floor = getattr(profile, "phaser_speed_floor", None)
    return max(float(measured), float(floor)) if floor else float(measured)


def sizing_speeds(
    profile: StudyProfile, pod_timing: Mapping[str, Any], kind: str = "sizing"
) -> Optional["stages.Speed"]:
    """The pod speed Phase R is sized (``kind`` "sizing": slowest units) or projected
    ("projection": mean units) at. FRP-v5-H (no ``slow_heroes``): the scalar of
    :func:`sizing_speed`. S2 P1 section 3: ``{"base": max(base units, floor), "slow":
    max(slow units, floor x r_S)}``, ``r_S`` = max(1, mean slow rate / mean base rate) on the same
    pod; None (fail closed) if a class was not measured."""
    if kind not in ("sizing", "projection"):
        raise ValueError(f"unknown speed kind {kind!r}")
    if not getattr(profile, "slow_heroes", ()):
        key = (
            "slowest_unit_seconds_per_frame_world"
            if kind == "sizing"
            else "seconds_per_frame_world"
        )
        return sizing_speed(profile, (pod_timing or {}).get(key))
    classes = (pod_timing or {}).get("classes") or {}
    field = (
        "slowest_seconds_per_frame_world" if kind == "sizing" else "mean_seconds_per_frame_world"
    )
    base = (classes.get("base") or {}).get(field)
    slow = (classes.get("slow") or {}).get(field)
    mean_base = (classes.get("base") or {}).get("mean_seconds_per_frame_world")
    mean_slow = (classes.get("slow") or {}).get("mean_seconds_per_frame_world")
    if not (base and slow and mean_base and mean_slow):
        return None
    floor = float(getattr(profile, "phaser_speed_floor", None) or 0.0)
    ratio = max(1.0, float(mean_slow) / float(mean_base))
    return {"base": max(float(base), floor), "slow": max(float(slow), floor * ratio)}


def projected_usd(rate: float, seconds: float) -> float:
    return 1.02 * float(rate) * (max(0.0, float(seconds)) + 60.0) / 3600.0


# S2 P1 section 6 + erratum E2: the user waived the >= 4x speed-up for FRP-v5-S2 too.
SPEEDUP_WAIVERS = {
    "frp-v5h-20261008": (
        "user chat 2026-10-07 (option A, 'Raise cap, run on pods'): the >= 4x per-step rule is "
        "waived for FRP-v5-H Phase R (projected ~3.3-3.8x on wall time); addendum P1 E3"
    ),
    "frp-v5s2-20261009": (
        "user chat 2026-10-07: FRP-v5-S2 Phase R on pods approved (lane $40, hard stop $30); the "
        ">= 4x per-step rule is waived for S2's Phase R as for FRP-v5-H; S2 addendum P1 E2"
    ),
}


def tier_units(profile: StudyProfile) -> List[Any]:
    ev = profile.mod("evaluate")
    return ev.select_tiers(ev.build_units(), ev.parse_tiers(profile.tiers))


def max_shard_cost(profile: StudyProfile, shards: int) -> int:
    ev = profile.mod("evaluate")
    split = ev.shard_units(tier_units(profile), int(shards))
    return max(sum(u.cost() for u in rows) for rows in split)


def shard_fit(
    profile: StudyProfile,
    s_pod: "stages.Speed",
    setup_s: float,
    window_s: float,
    only: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Replay the study's own shard deadline rule (``evaluate._run_shard_body`` on a pod: a unit
    starts only if the time left is >= max(its cloud budget, 2 x the slowest unit so far)) for
    every pod shard at ``s_pod`` x the tail factor, starting ``setup_s`` into the window. A shard
    that would stop early does not fit (it would rerun whole)."""
    ev = profile.mod("evaluate")
    table = ev.MIN_UNIT_BUDGET_SECONDS_CLOUD
    worst: Optional[Dict[str, Any]] = None
    keep = None if only is None else set(int(k) for k in only)
    for k, rows in enumerate(ev.shard_units(tier_units(profile), int(profile.shards))):
        if keep is not None and k not in keep:
            continue
        t, walls, stop = float(setup_s), [], None
        for u in rows:
            budget = table.get(u.horizon, 240.0) * len(u.worlds) / ev.BATCH_WORLDS
            budget = max(budget, 2 * max(walls) if walls else 0.0)
            if float(window_s) - t < budget:
                stop = u.unit_id
                break
            wall = u.cost() * stages.unit_speed(profile, u, s_pod) * TAIL_FACTOR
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


def seed_starts(commit: str, fp: Mapping[str, Any]) -> List[float]:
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
    waiver: Optional[str] = None,
    one_wave: bool = True,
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
    if speedup < MIN_SPEEDUP and not waiver:
        reasons.append(f"speed-up {speedup:.2f}x < {MIN_SPEEDUP:.0f}x")
    if waves > 1 and one_wave:  # P1 E3: one wave (the lane covers every block still to launch)
        reasons.append("two waves needed: the lane headroom does not cover every free block")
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
        "speedup_waiver": waiver,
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
    stage_shards: Optional[Sequence[int]] = None,
    free_shards: Optional[Sequence[int]] = None,
    account_headroom: Optional[float] = None,
    balance_headroom: Optional[float] = None,
    attributed_drop: Optional[float] = None,
    stop_usd: Optional[float] = None,
    live_projected_usd: float = 0.0,
    live_pods: Optional[Sequence[Mapping[str, Any]]] = None,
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
    s_slow_measured = (t.get("pod") or {}).get("slowest_unit_seconds_per_frame_world")
    # P1 E4 floor (S2 P1 section 3: per speed class); the stop-margin projection at the floor too
    s_slow = sizing_speeds(profile, t.get("pod") or {}, "sizing")
    s_proj = sizing_speeds(profile, t.get("pod") or {}, "projection")
    one_wave = bool(getattr(profile, "one_wave", True))
    if not s_slow:
        problems.append("identity timing has no slowest pod unit (P1 E3 sizing input)")
    block_res = 0.0
    remaining_res = 0.0
    remaining_projected = 0.0
    waves = 1
    runtimes: Dict[str, int] = {}
    heads = [float(lane_headroom)] + [
        float(x) for x in (account_headroom, balance_headroom) if x is not None
    ]
    headroom = min(heads)
    window = stages.PHASER_MAX_RUNTIME_SECONDS - stages.SOFT_MARGIN_SECONDS
    if stocked and s_slow:
        # P1 E3: every block still to launch at its own sized runtime, at the stocked rate
        n = max(b for b in stages.PHASER_BLOCKS if b <= stages.pool_of(int(block_vcpu)))
        free = set(int(k) for k in (free_shards or []))
        try:
            for block in stages.phaser_blocks(profile.shards, n):
                left = [k for k in block if k in free] if free_shards is not None else list(block)
                if not left:
                    continue
                rt = stages.phaser_runtime_seconds(profile, left, s_slow)
                res = stages.Stage("rule4x", profile.lane, "phaser", (int(block_vcpu),), rt)
                runtimes[stages.phaser_name(block[0], block[-1])] = rt
                remaining_res += res.worst_case_usd(float(rate))
                this = stages.phaser_name(block[0], block[-1]) == stage_name
                if s_proj and (one_wave or this):  # S2: only this block (several waves)
                    remaining_projected += projected_usd(
                        float(rate), projected_block_seconds(profile, left, s_proj)
                    )
                if this:
                    block_res = res.worst_case_usd(float(rate))
            # the window each shard gets = its block's sized runtime - the soft margin
            window = (
                stages.phaser_runtime_seconds(profile, list(stage_shards or [0]), s_slow)
                - stages.SOFT_MARGIN_SECONDS
            )
        except stages.StageError as exc:  # a block over 12 h: a recorded refusal
            problems.append(f"block sizing refused: {exc}")
        if one_wave:
            waves = 1 if remaining_res <= headroom + 1e-9 else 2
        else:  # S2 P1 section 6: several waves; this block's worst case must fit now
            if block_res > headroom + 1e-9:
                problems.append(
                    f"this block's worst case {block_res:.2f} > headroom {headroom:.2f} "
                    "(min of lane, project cap, balance floor): wait for live pods to settle"
                )
            waves = max(1, math.ceil(remaining_res / headroom - 1e-9)) if headroom > 0 else 99
    if live_pods and s_proj:
        # the lane's live pods: expected remaining spend (Phase R blocks at their projected
        # life, anything else to its reservation horizon)
        now_ = clock()
        for row in live_pods:
            end = float(row.get("until") or now_)
            stage = str(row.get("stage") or "")
            if stage.startswith("phaser-"):
                try:
                    shards = stages.phaser_block(stage, profile.shards)
                    end = min(
                        end,
                        float(row["created"]) + projected_block_seconds(profile, shards, s_proj),
                    )
                except (stages.StageError, KeyError, ValueError):
                    pass
            live_projected_usd += projected_usd(float(row["usd_per_hr"]), end - now_)
    if stop_usd is not None and attributed_drop is not None and s_proj and stocked:
        total = float(attributed_drop) + float(live_projected_usd) + remaining_projected
        if total > float(stop_usd) - STOP_MARGIN_USD + 1e-9:
            problems.append(
                f"projected spend {total:.2f} (attributed {float(attributed_drop):.2f} + live "
                f"{float(live_projected_usd):.2f} + to launch {remaining_projected:.2f}) > hard "
                f"stop {float(stop_usd):.2f} - margin {STOP_MARGIN_USD:.2f} (P1 E3)"
            )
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
        "remaining_blocks_reservation_usd": round(remaining_res, 4),
        "remaining_blocks_projected_usd": round(remaining_projected, 4),
        "one_wave": one_wave,
        "projected_scope": "every block still to launch" if one_wave else "this block",
        "live_projected_usd": round(float(live_projected_usd), 4),
        "attributed_drop_usd": attributed_drop,
        "stop_usd": stop_usd,
        "stop_margin_usd": STOP_MARGIN_USD,
        "headroom_inputs_usd": {
            "lane": round(float(lane_headroom), 4),
            "account_cap": account_headroom,
            "balance_floor": balance_headroom,
        },
        "one_wave_headroom_usd": round(headroom, 4),
        "block_runtimes_seconds": runtimes,
        "s_pod_slowest_unit": s_slow_measured,
        "s_pod_sizing": s_slow,
        "s_pod_projection": s_proj,
        "speed_floor": getattr(profile, "phaser_speed_floor", None),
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
        # P1 E3: this block's shards replayed at the SLOWEST unit's speed in its sized window
        fit = shard_fit(
            profile,
            stages.scale_speed(s_slow, CONTENTION_FACTOR),
            setup["seconds"],
            window,
            only=stage_shards,
        )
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
            waiver=SPEEDUP_WAIVERS.get(profile.study_id),
            one_wave=one_wave,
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
        "rule": "PASS iff (4 x pod wall <= Mac wall, unless waived) and every shard of the block "
        "fits its sized window at the slowest measured unit and "
        + (
            "one wave fits the lane (addendum P1 section 6, E3)"
            if one_wave
            else "this block's worst case fits the headroom and the projected spend stays under "
            "the stop minus the margin (S2 addendum P1 section 6)"
        ),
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
