#!/usr/bin/env python3
"""FRP-v3 Phase R on RunPod serverless: owner commands (see ``README.md`` for the runbook).

    cli.py projection [--tiers 1] [--seed-minutes M]   # before training: wall, cost, speed-up
    cli.py pin [--tiers 1] [--write|--commit]   # after training: allow-list the trained heroes
    cli.py export --tiers 1 --job-id ID --out JOB.json   # ratified, clean HEAD -> job + sidecar
    cli.py plan JOB.json --budget USD [...]     # runner dry-run plan + the 5x rule (read-only API)
    cli.py run  JOB.json --budget USD --spend-cap-usd 10 --confirm [...]   # spends money
    cli.py intake --job JOB.json --runs RUN... --out DIR   # -> frp-v3 shard -> evaluate merge
    cli.py verify-cleanup --job-id ID [--run-dir RUN...]   # nothing left billing (read-only API)
    cli.py proof (--ref-smoke DIR | --ref-real DIR) --out DIR [...]  # Mac byte-identity proof

Speed (runpod-5x-rule, per step): ``plan`` and ``run`` refuse (exit 2) unless the cloud END TO
END (measured seeding of the job commit, the run with both cold starts, settle/teardown,
intake) is >= 5x faster than the Mac's 3-slot wall for the same units, GATED ON THE
TAIL-AWARE (p90) figure (a one-wave run lasts as long as its slowest job); the median-unit
figure is printed beside it. ``--force-below-5x`` overrides (an owner/user decision; ``run``
then requires ``--force-note`` with the decision, recorded in the run sidecar and intake.json).

Money: ``--spend-cap-usd`` (default $10) is ONE cap for all of FRP-v3 Phase R on RunPod (every
run of every job under ``<PHASE_R_ROOT>/runpod``): ``run`` subtracts what earlier runs spent
(per run max(balance delta, ledger upper bound)) and hands the runner the rest; the runner
stops (cancel, purge, delete) once max(reserved-rate accrual, balance drop) reaches it, and
each endpoint's horizon is capped so the watchdog alone also deletes it inside the cap.
Seeding (``serverless seed``, its own ``--budget``) is outside this cap. The
balance lags serverless billing by ~1 h, so inside a run the accrual is what trips: the cap
holds at serverless_policy.json's reserved rates (a higher real price p scales it by p /
reserved). A run whose spend stop or price check tripped blocks further runs until the
owner re-prices and passes ``--spend-stop-reviewed NOTE``. ``--budget`` is the ledger's
worst-case reservation, a separate (larger) bound.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v3_phaser_rp import intake as intake_mod  # noqa: E402
from research.frp_v3_phaser_rp import jobs  # noqa: E402
from research.frp_v3_phaser_rp import pin as pin_mod  # noqa: E402
from research.runpod_fanout import jobspec, platform_rule  # noqa: E402

DEFAULT_SPEND_CAP_USD = 10.0
DEFAULT_WORKERS = 10
DEFAULT_VCPU = 32
CONFIGS = (  # candidate serverless sizes the projection compares (workers, vCPU, flavors)
    (10, 32, ("cpu5c", "cpu3c")),
    (10, 32, ("cpu3c",)),
    (10, 16, ("cpu5c", "cpu3c")),
    (10, 16, ("cpu3c",)),
)


def die(msg: str, code: int = 2) -> int:
    print(msg, file=sys.stderr)
    return code


def parse_tiers(text: str) -> List[int]:
    tiers = sorted({int(t) for t in str(text).split(",") if t.strip()})
    if tiers not in ([1], [1, 2]):
        raise argparse.ArgumentTypeError("--tiers must be 1 or 1,2")
    return tiers


# ----------------------------------------------------------------- projection (pre-training)
def placeholder_job(tiers: Sequence[int], max_wall_minutes: float) -> Dict[str, Any]:
    """A job of the plan's units whose candidate heroes are placeholders (sizing only needs the
    units' worlds and horizons; the real job is exported after training)."""
    from research.frp_v3_20261005 import spec

    units = jobs.select_units(tiers)
    heroes = {(u.hero, int(u.seed)): ("<placeholder>", spec.PARENT[1]) for u in units}
    return jobs.build_job(units, heroes, "frp3-projection", "0" * 40, max_wall_minutes)


def projection(
    tiers: Sequence[int],
    budget: float,
    max_wall_minutes: float,
    headroom: Optional[float],
    configs: Sequence[Tuple[int, int, Sequence[str]]] = CONFIGS,
    seed_seconds: float = jobs.SEED_SECONDS_EST,
) -> Dict[str, Any]:
    from research.runpod_fanout import serverless

    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    job = placeholder_job(tiers, max_wall_minutes)
    cold = float(sp["cold_start_seconds_est"])
    rows = []
    for workers, vcpu, flavors in configs:
        sizing = serverless.sizing_plan(
            fp,
            sp,
            job["episodes"],
            budget,
            max_wall_minutes,
            list(flavors),
            headroom,
            None,
            workers,
            vcpu,
            units_per_job="auto",
        )
        c = sizing["choice"] or {}
        ok = bool(sizing["choice_ok"])
        speed = jobs.speed_check(
            jobs.job_unit_ids(job),
            c.get("wall_minutes") if ok else None,
            seed_seconds,
            None,
            cold,
            "given" if seed_seconds != jobs.SEED_SECONDS_EST else "estimate",
        )
        rows.append(
            {
                "workers": workers,
                "vcpu_per_worker": vcpu,
                "flavors": list(flavors),
                "refused": c.get("refused"),
                "jobs": c.get("jobs"),
                "units_per_job_max": c.get("units_per_job_max"),
                "parallel_episodes": c.get("parallel_episodes"),
                "run_wall_minutes": c.get("wall_minutes"),
                "expected_usd_list_price": c.get("expected_usd"),
                "worst_case_reserved_usd": c.get("worst_case_usd"),
                "usd_per_hr_list": c.get("usd_per_hr"),
                "speed": speed,
            }
        )
    usable = [r for r in rows if not r["refused"] and r["speed"]["ok"]]
    best = min(
        usable,
        key=lambda r: (r["speed"]["cloud_end_to_end_minutes"], r["worst_case_reserved_usd"]),
        default=None,
    )
    return {
        "tiers": list(tiers),
        "units": len(job["episodes"]),
        "world_units": len({platform_rule.unit_of_episode(e) for e in job["episodes"]}),
        "world_episodes": jobspec.summarize_job(job).get("world_episodes"),
        "budget_usd": budget,
        "max_wall_minutes": max_wall_minutes,
        "account_headroom_usd": headroom,
        "seed_minutes": round(seed_seconds / 60, 1),
        "configs": rows,
        "recommended": best,
        "rule": f">= {jobs.SPEEDUP_RULE}x vs the Mac (3 slots), per step (runpod-5x-rule), "
        "gated on the tail-aware (p90) end-to-end figure",
    }


def cmd_projection(a) -> int:
    headroom = a.headroom
    if a.account:
        from research.runpod_fanout import serverless
        from research.runpod_fanout.rp_client import RpClient

        headroom = serverless.account_headroom(RpClient(), jobspec.load_policy())["headroom_usd"]
    seed_s = jobs.SEED_SECONDS_EST if a.seed_minutes is None else 60.0 * float(a.seed_minutes)
    out = projection(a.tiers, a.budget, a.max_wall_minutes, headroom, seed_seconds=seed_s)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out["recommended"] else 2


# ----------------------------------------------------------------- export
def export_job(
    tiers: Sequence[int],
    job_id: str,
    out: Path,
    max_wall_minutes: float,
    *,
    smoke_frames: Optional[int] = None,
    smoke_candidate: Optional[Path] = None,
    unit_ids: Optional[Sequence[str]] = None,
    train_root: Optional[Path] = None,
    allow: Optional[Mapping[str, Mapping[str, str]]] = None,
    repo: Path = REPO,
    require_clean: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Write ``out`` (the runner job) and ``out.frp.json`` (its sidecar), create-only.

    A real export needs: a clean checkout whose HEAD is the job commit, the loop owner's
    ratification of HEAD (frp-v3 ``ratify.load_ratification``: time box, README, pinned rule,
    package hashes), the namespace report, completed training (``evaluate.resolve_heroes``,
    sha-verified), every hero on the upload allow-list (``pin``) and code identity with the
    ratified training commit."""
    from research.frp_v3_20261005 import common, evaluate, spec

    smoke = smoke_frames is not None
    state = jobs.checkout_state(repo)
    if require_clean and not state["clean"]:
        raise jobspec.JobError(f"the checkout is not clean: {state['dirty_paths'][:5]}")
    commit = state["commit"]
    ratification = None
    namespace = None
    if not smoke:
        from research.frp_v3_20261005.namespaces import load_namespace_report
        from research.frp_v3_20261005.ratify import (
            RatificationError,
            load_ratification,
            ratification_record,
        )

        try:
            ratification = ratification_record(load_ratification())
        except RatificationError as exc:
            raise jobspec.JobError(f"no valid ratification for HEAD {commit}: {exc}") from exc
        report = load_namespace_report()
        for seed in spec.SEEDS:
            if report["banks"][f"eval/seed{seed}"] != evaluate.seed_bank(seed, False):
                raise jobspec.JobError(f"bank eval/seed{seed} differs from the namespace report")
        namespace = {
            "path": str(spec.NAMESPACE_DIR / spec.NAMESPACE_REPORT_NAME),
            "banks": "eval/seed* verified",
        }
    identity = jobs.code_identity(commit, repo)
    if not smoke and not identity["ok"]:
        raise jobspec.JobError(f"HEAD does not run the ratified code: {identity['problems']}")
    settings = evaluate.phase_settings(smoke_frames)
    heroes = evaluate.resolve_heroes(settings["seeds"], smoke_candidate, train_root)
    units = jobs.select_units(tiers, smoke_frames, unit_ids)
    job = jobs.build_job(units, heroes, job_id, commit, max_wall_minutes, smoke_frames)
    policy = jobspec.load_policy()
    try:
        jobspec.validate_job(job, policy, allow if allow is not None else jobspec.load_allowlist())
    except jobspec.JobError as exc:
        raise jobspec.JobError(
            f"{exc} (heroes not on the upload allow-list? run 'cli pin --commit' first)"
        ) from exc
    problems = jobspec.check_commit(repo, job)
    if problems:
        raise jobspec.JobError("; ".join(problems))
    data = jobs.json_bytes(job)
    jobs.write_create_only(out, data)
    side = {
        "schema": jobs.SIDECAR_SCHEMA,
        "job_id": job_id,
        "job_sha256": jobs.file_sha256(out),
        "repo_commit": commit,
        "tiers": list(tiers),
        "unit_ids_filter": list(unit_ids) if unit_ids is not None else None,
        "smoke_frames": smoke_frames,
        "plan_digest": jobs.plan_digest(smoke_frames),
        "planned_units": len(jobs.plan_units(smoke_frames)),
        "job_units": jobs.job_unit_ids(job),
        "heroes": {f"{h}|s{s}": {"path": p, "sha256": sha} for (h, s), (p, sha) in heroes.items()},
        "ratification": ratification,
        "namespace_report": namespace,
        "package": common.package_hashes(),
        "decision_rule_sha256": spec.decision_rule_sha256(),
        "code_identity": identity,
        "summary": jobspec.summarize_job(job),
        "created_utc": jobs.utc_now(),
        "argv": sys.argv,
    }
    jobs.write_create_only(jobs.sidecar_path(out), jobs.json_bytes(side))
    return job, side


def cmd_export(a) -> int:
    try:
        job, side = export_job(
            a.tiers,
            a.job_id,
            a.out,
            a.max_wall_minutes,
            smoke_frames=a.smoke_frames,
            smoke_candidate=a.smoke_candidate,
            train_root=a.train_root,
        )
    except (jobspec.JobError, ValueError, FileExistsError) as exc:
        return die(f"refusing: {exc}")
    print(
        json.dumps(
            {
                "job": str(a.out),
                "sidecar": str(jobs.sidecar_path(a.out)),
                "summary": side["summary"],
                "repo_commit": side["repo_commit"],
            },
            indent=1,
        )
    )
    return 0


# ----------------------------------------------------------------- plan / run
def load_checked_job(path: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    job, side = intake_mod.load_job(path)
    allow = jobspec.load_allowlist()
    job = jobspec.validate_job(job, jobspec.load_policy(), allow)
    intake_mod.job_units(job, side)  # every episode is exactly its frp-v3 unit (+ sidecar)
    return job, side, allow


def time_box_refusal() -> Optional[str]:
    from research.frp_v3_20261005 import common

    return common.time_box_refusal()


def time_box_fit(
    wall_minutes: float, fp: Mapping[str, Any], now: Optional[datetime] = None
) -> Optional[str]:
    """A run must END inside the frp-v3 time box: now + run wall + watchdog grace (the Mac
    shards cap their deadline at the box end the same way, ``evaluate.effective_deadline``)."""
    from research.frp_v3_20261005 import spec

    now = now or datetime.now(timezone.utc)
    end = now + timedelta(minutes=float(wall_minutes), seconds=float(fp["watchdog_grace_seconds"]))
    if end > spec.time_box_end():
        return (
            f"a {wall_minutes:g}-min run started now could end at {end.isoformat()}, after the "
            f"FRP-v3 time box ({spec.time_box_end().isoformat()}); shorten --max-wall-minutes"
        )
    return None


def min_workers_for(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    choice: Mapping[str, Any],
    units_per_job: Any,
    wall_minutes: float,
    unit_ids: Sequence[str],
    seed_seconds: float,
    smoke: Optional[int],
    force: bool,
    cap_minutes: Optional[float] = None,
) -> int:
    """The fewest running workers for which the plan still fits the run wall, (with
    ``cap_minutes``) its tail-aware endpoint life still fits what the spend cap buys (the
    accrual counts every worker of the endpoint, running or not) and (unless forced) it still
    passes the 5x rule; the runner aborts below it (partial capacity)."""
    from research.runpod_fanout import serverless

    vcpu, top = int(choice["vcpu_per_worker"]), int(choice["workers"])
    slots = max(1, min(serverless.MAX_JOB_SLOTS, vcpu // int(fp["threads_per_episode"])))
    fixed = serverless.parse_units_per_job(units_per_job)
    batches = None
    for n in range(1, top + 1):
        if batches is None or fixed is not None:
            batches = serverless.plan_batches(fp, sp, episodes, slots, n, fixed)
        wall_s = serverless.wall_estimate(sp, batches, slots, n)
        if not serverless.wall_fits(sp, wall_s, 60.0 * wall_minutes):
            continue
        speed = jobs.speed_check(
            unit_ids, wall_s / 60.0, seed_seconds, smoke, float(sp["cold_start_seconds_est"])
        )
        if cap_minutes is not None and speed["endpoint_life_minutes_p90"] > cap_minutes:
            continue
        if force or speed["ok"]:
            return n
    return top


def receipts_balance_deltas(fp: Mapping[str, Any]) -> Dict[str, Any]:
    """Sum of the balance deltas every local runner receipt recorded (the ledger under-records
    real serverless cost; these are themselves lagged lower bounds)."""
    roots = [Path(fp["artifacts_root"]) / "runpod-fanout", jobs.runpod_root()]
    total, n = 0.0, 0
    seen = set()
    for root in roots:
        for path in root.glob("**/receipt.json") if root.is_dir() else []:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            try:
                d = json.loads(path.read_text(encoding="utf-8")).get(
                    "actual_cost_usd_balance_delta"
                )
            except (OSError, ValueError, AttributeError):
                continue
            if d is not None:
                total, n = total + float(d), n + 1
    return {"sum_usd": round(total, 3), "receipts": n}


def spend_plan(
    cap: float,
    prior: Mapping[str, Any],
    choice: Mapping[str, Any],
    speed: Mapping[str, Any],
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
) -> Dict[str, Any]:
    """The Phase-R-wide real-spend cap against this run: what earlier runs spent, what is left,
    how many endpoint minutes the rest buys at the reserved rate (the runner's accrual stop),
    and whether the tail-aware endpoint life fits."""
    from research.runpod_fanout import serverless

    reserved_hr = float(choice.get("usd_per_hr") or 0.0) * float(sp["price_margin"])
    remaining = float(cap) - float(prior["spent_usd"])
    # = the capped endpoint horizon (rpf_until_epoch) the runner gives the endpoint, which the
    # watchdog enforces without the runner; the runner's own accrual stop trips just after it
    margin = serverless.SPEND_CAP_HORIZON_MARGIN_SECONDS
    cap_min = max(0.0, remaining / reserved_hr * 60.0 - margin / 60.0) if reserved_hr > 0 else 0.0
    life = speed.get("endpoint_life_minutes_p90")
    fits = remaining > 0 and life is not None and float(life) <= cap_min
    return {
        "spend_cap_usd_phase_r_total": float(cap),
        "prior_phase_r_runs": prior["runs"],
        "prior_phase_r_spend_usd": prior["spent_usd"],
        "prior_problems": prior["problems"],
        "prior_tripped": prior["tripped"],
        "remaining_cap_usd": round(remaining, 3),
        "reserved_usd_per_hr": round(reserved_hr, 3),
        "cap_buys_endpoint_minutes": round(cap_min, 1),
        "endpoint_life_minutes_p90": life,
        "fits": bool(fits),
        "expected_usd_list_price": choice.get("expected_usd"),
        "ledger_worst_case_reserved_usd": choice.get("worst_case_usd"),
        "watchdog_overshoot_usd_max": round(
            reserved_hr * float(fp["runner_dead_seconds"]) / 3600.0, 2
        ),
        "guarantee": "the runner stops (cancel, purge, scale to 0, delete) once max(reserved-rate "
        "accrual of every worker since endpoint create + lookahead, account balance drop) "
        "reaches the remaining cap. The balance lags serverless billing by ~1 h, so inside a "
        "run the accrual trips: real spend <= remaining cap x (billed price / reserved price); "
        "the reserved price is unverified at 32 vCPU (the balance guard and the receipt's price "
        "check flag a higher one, and it then blocks further runs). If the runner process "
        "dies, the watchdog deletes the endpoint after runner_dead_seconds: up to "
        "watchdog_overshoot_usd_max more. --budget is the ledger's separate worst-case "
        "reservation at the reserved rate to the run's hard end",
    }


def stock_hint(
    rp: Any, sp: Mapping[str, Any], choice: Mapping[str, Any], flavors: Sequence[str]
) -> Dict[str, Any]:
    """Read-only GraphQL ``cpuFlavors.specifics.stockStatus`` of the chosen size in the volume's
    data center. It is POD instance stock: serverless CPU stock is not exposed by the API (and
    differed from pod stock on 2026-10-03), so it is a hint only; the run's capacity check is
    what guards a short-handed endpoint."""
    if not hasattr(rp, "stock") or not choice.get("vcpu_per_worker"):
        return {"available": False}
    vcpu = int(choice["vcpu_per_worker"])
    rows = {}
    for flavor in flavors:
        try:
            rows[flavor] = rp.stock(flavor, vcpu, 2 * vcpu, sp["data_center"]).get("stockStatus")
        except Exception as exc:  # noqa: BLE001 - a hint, never a reason to fail the plan
            rows[flavor] = f"unreadable: {str(exc)[:80]}"
    return {
        "available": True,
        "pod_instance_stock": rows,
        "data_center": sp["data_center"],
        "vcpu": vcpu,
        "note": "pod stock, not serverless stock (not exposed); the run aborts on partial "
        "capacity five minutes after its probe",
    }


def plan_and_speed(
    a,
    job: Mapping[str, Any],
    allow,
    rp: Any = None,
    fp: Optional[Mapping[str, Any]] = None,
    sp: Optional[Mapping[str, Any]] = None,
    prior: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The runner's serverless dry-run plan (read-only API: balance, endpoint listing) for the
    requested size, the 5x rule on the units it would run (end to end, tail-aware), the
    fewest workers the plan needs, and the Phase-R-wide spend cap against it."""
    from research.runpod_fanout import serverless

    fp = fp or jobspec.load_policy()
    sp = sp or serverless.load_sls_policy()
    if rp is None:
        from research.runpod_fanout.rp_client import RpClient

        rp = RpClient()
    out = serverless.plan_serverless(
        job,
        fp,
        sp,
        allow,
        float(a.budget),
        rp=rp,
        flavor=a.flavor,
        workers=a.workers,
        vcpu=a.vcpu_per_worker,
        resume_from=a.resume_from,
        units_per_job=a.units_per_job,
        max_wall_minutes=a.max_wall_minutes,
    )
    episodes, _ = serverless.resume_episodes(job, fp, allow, a.resume_from)
    ids = [str(e["unit"]["unit_id"]) for e in episodes]
    smoke = job["episodes"][0]["unit"]["smoke_frames"]
    choice = out["sizing"]["choice"] or {}
    ok = bool(out["sizing"]["choice_ok"])
    seeding = jobs.seeding_seconds(job["repo_commit"], fp)
    cold = float(sp["cold_start_seconds_est"])
    speed = jobs.speed_check(
        ids,
        choice.get("wall_minutes") if ok else None,
        seeding["seconds"],
        smoke,
        cold,
        seeding["source"],
    )
    wall = serverless.run_wall_minutes(job, a.max_wall_minutes)
    prior = prior if prior is not None else jobs.prior_spend()
    money = spend_plan(
        float(getattr(a, "spend_cap_usd", None) or DEFAULT_SPEND_CAP_USD),
        prior,
        choice,
        speed,
        fp,
        sp,
    )
    min_workers = (
        min_workers_for(
            fp,
            sp,
            episodes,
            choice,
            a.units_per_job,
            wall,
            ids,
            seeding["seconds"],
            smoke,
            bool(a.force_below_5x),
            money["cap_buys_endpoint_minutes"],
        )
        if ok
        else None
    )
    return {
        "runner_plan": out,
        "speed": speed,
        "choice": choice,
        "choice_ok": ok,
        "stock_hint": stock_hint(rp, sp, choice, out.get("flavors_in_order") or []),
        "min_workers": min_workers,
        "money": money,
        "time_box": time_box_fit(wall, fp),
        "run_wall_minutes": wall,
    }


def verdict(res: Mapping[str, Any], force: bool) -> Optional[str]:
    if not res["choice_ok"]:
        return f"no serverless size fits: {res['choice'].get('refused')}"
    if res["runner_plan"]["commit_problems"]:
        return f"commit problems: {res['runner_plan']['commit_problems']}"
    if res.get("time_box"):
        return str(res["time_box"])
    money = res.get("money") or {}
    if money.get("prior_problems"):
        return f"earlier Phase R runs without a usable receipt: {money['prior_problems'][:3]}"
    if money and not money.get("fits"):
        return (
            f"the real-spend cap: ${money.get('remaining_cap_usd')} left of "
            f"${money.get('spend_cap_usd_phase_r_total')} buys "
            f"{money.get('cap_buys_endpoint_minutes')} endpoint minutes at the reserved "
            f"${money.get('reserved_usd_per_hr')}/hr; the tail-aware run needs "
            f"{money.get('endpoint_life_minutes_p90')} (raising the cap is an owner/user decision)"
        )
    if not res["speed"]["ok"] and not force:
        s = res["speed"]
        return (
            f"projected speed-up {s['speed_up']}x (p90, tail-aware; median-unit "
            f"{s.get('speed_up_median')}x) < {jobs.SPEEDUP_RULE}x vs the Mac (runpod-5x-rule): "
            "run it on the Mac (frp-v3 evaluate shards) or resize; --force-below-5x overrides "
            "(an owner/user decision)"
        )
    return None


def run_command(a, job_path: Path) -> str:
    parts = [
        "./venv/bin/python -m research.frp_v3_phaser_rp.cli run",
        str(job_path),
        f"--budget {a.budget:g}",
        f"--spend-cap-usd {getattr(a, 'spend_cap_usd', None) or DEFAULT_SPEND_CAP_USD:g}",
        f"--workers {a.workers}",
        f"--vcpu-per-worker {a.vcpu_per_worker}",
    ]
    if a.flavor:
        parts.append(f"--flavor {a.flavor}")
    if a.max_wall_minutes:
        parts.append(f"--max-wall-minutes {a.max_wall_minutes:g}")
    parts += [f"--resume-from {d}" for d in a.resume_from]
    if getattr(a, "force_below_5x", False):
        parts.append("--force-below-5x")
        parts.append('--force-note "<the user\'s decision, with its date>"')
    if getattr(a, "include_tier2", False):
        parts.append("--include-tier2")
    return " ".join(parts + ["--confirm"])


def run_sidecar(run_dir: Path) -> Path:
    """``<run dir>.frp-run.json``: the speed check, spend accounting and overrides of a run."""
    return Path(run_dir).parent / f"{Path(run_dir).name}.frp-run.json"


def fresh_run_dir(job_dir: Path) -> Path:
    base = Path(job_dir) / f"sls-{jobs.stamp()}"
    d, n = base, 1
    while d.exists() or run_sidecar(d).exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    return d


def tier2_refusal(side: Mapping[str, Any], a) -> Optional[str]:
    if list(side.get("tiers") or [1]) != [1] and not getattr(a, "include_tier2", False):
        return (
            "the job carries tier 2 (M3@30000) in the same world units: a world unit missing "
            "one tier-2 record would be re-run whole; tier 1 alone is the decision tier "
            "(--include-tier2 to run it anyway, after the user approved its uploads)"
        )
    return None


def summary_line(job: Mapping[str, Any], res: Mapping[str, Any], why: Optional[str]) -> str:
    s = res["speed"]
    return (
        f"PLAN {job['job_id']}: cloud end to end {s.get('cloud_end_to_end_minutes_median')} min "
        f"median / {s.get('cloud_end_to_end_minutes_p90')} min p90 (seeding "
        f"{s.get('cloud_seeding_minutes')} min, run {s.get('cloud_run_wall_minutes')} min "
        f"planned) vs the Mac {s.get('mac_three_slot_hours')} h on 3 slots = "
        f"{s.get('speed_up_median')}x median / {s.get('speed_up_p90')}x p90 (gated on p90); "
        f"spend cap ${res['money'].get('remaining_cap_usd')} left -> "
        f"{'OK' if not why else 'REFUSED: ' + why}"
    )


def cmd_plan(a) -> int:
    refusal = time_box_refusal()
    if refusal:
        return die(f"refusing: {refusal}")
    try:
        job, side, allow = load_checked_job(a.job)
    except (jobspec.JobError, intake_mod.IntakeError) as exc:
        return die(f"refusing: {exc}")
    res = plan_and_speed(a, job, allow)
    why = tier2_refusal(side, a) or verdict(res, a.force_below_5x)
    acct = res["runner_plan"]["account"]
    fp = jobspec.load_policy()
    print(
        json.dumps(
            {
                "job": str(a.job),
                "speed": res["speed"],
                "choice": res["choice"],
                "min_workers": res["min_workers"],
                "stock_hint": res["stock_hint"],
                "money": res["money"],
                "seeding": res["runner_plan"]["seeding"],
                "account": {
                    **acct,
                    "receipts_balance_deltas": receipts_balance_deltas(fp),
                    "note": "the ledger's spent_usd under-records real serverless cost (its "
                    "upper bounds were exceeded by live billing); the binding limit is "
                    "min(balance - floor, project cap - ledger), i.e. usually the balance",
                },
                "worker_quota": res["runner_plan"]["worker_quota"],
                "endpoint_body_dry_run": res["runner_plan"]["endpoint_body_dry_run"],
                "time_box": res["time_box"] or "ok",
                "verdict": "REFUSED: " + why if why else "OK",
                "run_command": None if why else run_command(a, a.job),
            },
            indent=1,
            sort_keys=True,
        )
    )
    print(summary_line(job, res, why), file=sys.stderr)
    return 0 if not why else 2


def cmd_run(a) -> int:
    from research.runpod_fanout import serverless

    refusal = time_box_refusal()
    if refusal:
        return die(f"refusing: {refusal}")
    if not a.confirm:
        return die("run spends money: it needs --confirm (dry run: plan)")
    if not a.spend_cap_usd or a.spend_cap_usd <= 0:
        return die("run needs a real-spend hard stop: --spend-cap-usd > 0")
    if a.force_below_5x and not str(getattr(a, "force_note", None) or "").strip():
        return die(
            'run --force-below-5x needs --force-note "<the user\'s decision, with its date>" '
            "(recorded in the run sidecar and carried into intake.json)"
        )
    try:
        job, side, allow = load_checked_job(a.job)
    except (jobspec.JobError, intake_mod.IntakeError) as exc:
        return die(f"refusing: {exc}")
    why = tier2_refusal(side, a)
    if why:
        return die(f"refusing: {why}")
    state = jobs.checkout_state(REPO)
    if state["commit"] != job["repo_commit"] or not state["clean"]:
        return die(
            f"refusing: run from a clean checkout at the job commit {job['repo_commit'][:12]} "
            f"(HEAD {state['commit'][:12]}, dirty {state['dirty_paths'][:3]})"
        )
    if side.get("smoke_frames") is None:
        try:
            intake_mod.ratification_at(job["repo_commit"])
        except intake_mod.IntakeError as exc:
            return die(f"refusing: {exc}")
    fp = jobspec.load_policy()
    if not 0 < float(a.budget) <= float(fp["project_cap_usd"]):
        return die("--budget must be in (0, project cap]")
    root = jobs.runpod_root()
    job_dir = root / str(job["job_id"])
    existing = {d.resolve() for d in jobs.job_run_dirs(str(job["job_id"]), root)}
    resumed = {Path(d).resolve() for d in a.resume_from}
    if existing - resumed:
        return die(
            f"refusing: job {job['job_id']} already has run dir(s) "
            f"{sorted(str(d) for d in existing - resumed)[:3]}: continue it with --resume-from "
            "each of them (a fresh run of a job that has runs is refused)"
        )
    run_dir = Path(a.run_dir) if a.run_dir else fresh_run_dir(job_dir)
    if run_dir.resolve().parent != job_dir.resolve():
        return die(f"refusing: the run dir must be directly under {job_dir}")
    if run_dir.exists() or run_sidecar(run_dir).exists():
        return die(f"refusing: {run_dir} (or its run sidecar) already exists")
    prior = jobs.prior_spend(root)
    if prior["tripped"] and not a.spend_stop_reviewed:
        return die(
            f"refusing: an earlier Phase R run tripped its spend stop or price check "
            f"({prior['tripped'][:2]}): re-price serverless_policy.json, get the owner's "
            'decision, then pass --spend-stop-reviewed "<note>"'
        )
    res = plan_and_speed(a, job, allow, prior=prior)
    why = verdict(res, a.force_below_5x)
    print(
        json.dumps(
            {"speed": res["speed"], "choice": res["choice"], "money": res["money"]},
            indent=1,
            sort_keys=True,
        )
    )
    print(summary_line(job, res, why), file=sys.stderr)
    if why:
        return die(f"refusing: {why}")
    remaining = float(res["money"]["remaining_cap_usd"])
    job_dir.mkdir(parents=True, exist_ok=True)
    jobs.write_create_only(
        run_sidecar(run_dir),
        jobs.json_bytes(
            {
                "schema": "frp-v3-phaser-rp/run-sidecar/v1",
                "job": str(a.job),
                "job_id": job["job_id"],
                "run_dir": str(run_dir),
                "created_utc": jobs.utc_now(),
                "speed": res["speed"],
                "forced_below_5x": bool(a.force_below_5x and not res["speed"]["ok"]),
                "force_below_5x_note": getattr(a, "force_note", None) if a.force_below_5x else None,
                "min_workers": res["min_workers"],
                "money": res["money"],
                "spend_cap_usd_for_this_run": remaining,
                "spend_stop_reviewed": a.spend_stop_reviewed,
                "resume_from": [str(d) for d in a.resume_from],
                "argv": sys.argv,
            }
        ),
    )
    ns = SimpleNamespace(
        flavor=a.flavor,
        budget=float(a.budget),
        target_minutes=None,
        workers=a.workers,
        vcpu_per_worker=a.vcpu_per_worker,
        units_per_job=a.units_per_job,
        max_wall_minutes=a.max_wall_minutes,
        resume_from=list(a.resume_from),
        spend_cap_usd=remaining,
        min_workers=res["min_workers"],
    )
    code = serverless.run_serverless(ns, job, fp, allow, run_dir)
    print(
        json.dumps(
            {
                "exit_code": code,
                "run_dir": str(run_dir),
                "next": "./venv/bin/python -m research.frp_v3_phaser_rp.cli intake "
                f"--job {a.job} --all-runs --out <R>/rp-v1",
            },
            indent=1,
        )
    )
    return code


# ----------------------------------------------------------------- cleanup check
def verify_cleanup(job_id: str, run_dirs: Sequence[Path], rp: Any = None) -> Dict[str, Any]:
    """Nothing of this job left billing: no endpoint with the job's prefix, no runner pod (a
    seeder), no live ledger run of the job, every given run's receipt with no leftovers and a
    finished watchdog. Read-only API calls only (list endpoints / pods, balance)."""
    from research.runpod_fanout import serverless
    from research.runpod_fanout.ledger import SharedLedger
    from research.runpod_fanout.rp_client import RpClient

    rp = rp or RpClient()
    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    prefix = f"{sp['endpoint_prefix']}{job_id}--"
    problems: List[str] = []
    endpoints = [
        {"id": e.get("id"), "name": e.get("name"), "workersMax": e.get("workersMax")}
        for e in rp.list_endpoints()
        if serverless.owned_endpoint(prefix, e.get("name"))
    ]
    if endpoints:
        problems.append(f"{len(endpoints)} endpoint(s) of this job still exist")
    pods = [
        {"id": p.get("id"), "name": p.get("name")}
        for p in rp.list_pods()
        if str(p.get("name", "")).startswith(fp["pod_name_prefix"])
    ]
    if pods:
        problems.append(f"{len(pods)} runner pod(s) exist (seeder?)")
    peek = SharedLedger(fp).peek()
    if job_id in peek["live_jobs"]:
        problems.append("the ledger still has a live run of this job")
    runs = []
    for d in run_dirs:
        d = Path(d)
        try:
            r = json.loads((d / "receipt.json").read_text())
        except (OSError, ValueError):
            problems.append(f"{d}: no receipt.json")
            continue
        if r.get("final_endpoints_runner_owned"):
            problems.append(f"{d}: receipt lists leftover endpoints")
        if not (d / "watchdog.done").exists():
            problems.append(f"{d}: watchdog has not finished (watchdog.done missing)")
        runs.append(
            {
                "run_dir": str(d),
                "exit_code": r.get("exit_code"),
                "balance_delta_usd": r.get("actual_cost_usd_balance_delta"),
                "spend_cap": r.get("spend_cap"),
            }
        )
    return {
        "clean": not problems,
        "problems": problems,
        "endpoints": endpoints,
        "runner_pods": pods,
        "ledger": {k: peek[k] for k in ("reserved_usd", "spent_usd", "live_jobs")},
        "balance_usd": float(rp.balance()),
        "runs": runs,
    }


def cmd_verify_cleanup(a) -> int:
    out = verify_cleanup(a.job_id, a.run_dir or jobs.job_run_dirs(a.job_id))
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out["clean"] else 5


# ----------------------------------------------------------------- CLI
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("projection", help="before training: wall / cost / speed-up (offline)")
    pr.add_argument("--tiers", type=parse_tiers, default=[1])
    pr.add_argument("--budget", type=float, default=15.0)
    pr.add_argument("--max-wall-minutes", type=float, default=45.0)
    pr.add_argument("--headroom", type=float, default=None, help="account headroom USD")
    pr.add_argument("--account", action="store_true", help="read the balance (read-only API)")
    pr.add_argument(
        "--seed-minutes", type=float, default=None, help="seeding wall (default: the estimate)"
    )
    pn = sub.add_parser("pin", help="after training: allow-list the trained heroes")
    pin_mod.add_arguments(pn)
    ex = sub.add_parser("export", help="the runner job (+ sidecar) of the chosen tiers")
    ex.add_argument("--tiers", type=parse_tiers, default=[1])
    ex.add_argument("--include-tier2", action="store_true", help="required for --tiers 1,2")
    ex.add_argument("--job-id", required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--max-wall-minutes", type=float, default=60.0)
    ex.add_argument("--train-root", type=Path, default=None)
    ex.add_argument("--smoke-frames", type=int, default=None)
    ex.add_argument("--smoke-candidate", type=Path, default=None)
    for name in ("plan", "run"):
        q = sub.add_parser(name)
        q.add_argument("job", type=Path)
        q.add_argument("--budget", type=float, required=True, help="ledger worst-case cap USD")
        q.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
        q.add_argument("--vcpu-per-worker", type=int, default=DEFAULT_VCPU)
        q.add_argument("--flavor", choices=("cpu5c", "cpu3c"), default=None)
        q.add_argument("--units-per-job", default="auto")
        q.add_argument("--max-wall-minutes", type=float, default=None)
        q.add_argument("--resume-from", type=Path, action="append", default=[])
        q.add_argument("--force-below-5x", action="store_true")
        q.add_argument(
            "--force-note",
            default=None,
            metavar="NOTE",
            help="run: required with --force-below-5x (the user's decision text, with its date)",
        )
        q.add_argument("--include-tier2", action="store_true")
        q.add_argument(
            "--spend-cap-usd",
            type=float,
            default=DEFAULT_SPEND_CAP_USD,
            help="real-spend hard stop for ALL of Phase R on RunPod (earlier runs subtract)",
        )
        if name == "run":
            q.add_argument("--run-dir", type=Path, default=None)
            q.add_argument("--spend-stop-reviewed", default=None, metavar="NOTE")
            q.add_argument("--confirm", action="store_true")
    it = sub.add_parser("intake", help="runner run dirs -> frp-v3 shard -> evaluate merge")
    it.add_argument("--job", type=Path, required=True)
    ig = it.add_mutually_exclusive_group(required=True)
    ig.add_argument("--runs", type=Path, nargs="+")
    ig.add_argument("--all-runs", action="store_true", help="every run dir of the job")
    it.add_argument("--out", type=Path, required=True)
    it.add_argument("--train-root", type=Path, default=None)
    vc = sub.add_parser("verify-cleanup", help="nothing of the job left billing (read-only)")
    vc.add_argument("--job-id", required=True)
    vc.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        default=[],
        help="default: every run dir of the job under the runpod root",
    )
    pf = sub.add_parser("proof", help="Mac byte-identity proof of the wrapper (1 slot, waits)")
    pf.add_argument(
        "--ref-smoke",
        type=Path,
        action="append",
        default=[],
        help="frp-v3 evaluate smoke shard dir",
    )
    pf.add_argument("--ref-real", type=Path, default=None, help="real reference dir")
    pf.add_argument("--out", type=Path, required=True)
    pf.add_argument("--slot-timeout", type=float, default=5 * 3600.0)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parse_args(argv)
    if a.cmd == "projection":
        return cmd_projection(a)
    if a.cmd == "pin":
        return pin_mod.run(a)
    if a.cmd == "export":
        if a.tiers != [1] and not a.include_tier2:
            return die(f"refusing: {tier2_refusal({'tiers': a.tiers}, a)}")
        return cmd_export(a)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "intake":
        runs = ["--all-runs"] if a.all_runs else ["--runs", *map(str, a.runs)]
        return intake_mod.main(
            ["--job", str(a.job), "--out", str(a.out), *runs]
            + (["--train-root", str(a.train_root)] if a.train_root else [])
        )
    if a.cmd == "verify-cleanup":
        return cmd_verify_cleanup(a)
    from research.frp_v3_phaser_rp import proof

    return proof.main(a)


if __name__ == "__main__":
    raise SystemExit(main())
