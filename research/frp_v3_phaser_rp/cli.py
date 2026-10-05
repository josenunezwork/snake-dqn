#!/usr/bin/env python3
"""FRP-v3 Phase R on RunPod serverless: owner commands (see ``README.md`` for the runbook).

    cli.py projection [--tiers 1] [--workers 10 --vcpu-per-worker 32 --flavor cpu3c]
                                         # before training: projected wall, cost, speed-up (offline)
    cli.py pin [--tiers 1] [--write|--commit]   # after training: allow-list the trained heroes
    cli.py export --tiers 1 --job-id ID --out JOB.json   # ratified, clean HEAD -> job + sidecar
    cli.py plan JOB.json --budget USD [...]     # runner dry-run plan + the 5x rule (read-only API)
    cli.py run  JOB.json --budget USD --spend-cap-usd 10 --confirm [...]   # spends money
    cli.py intake --job JOB.json --runs RUN... --out DIR   # -> frp-v3 shard -> evaluate merge
    cli.py verify-cleanup --job-id ID [--run-dir RUN...]   # nothing left billing (read-only API)
    cli.py proof (--ref-smoke DIR | --ref-real DIR) --out DIR [...]  # Mac byte-identity proof

``plan`` and ``run`` refuse (exit 2) when the projected cloud wall is not >= 5x faster than the
Mac's 3-slot wall for the same units (runpod-5x-rule, per step) unless ``--force-below-5x``.
``run`` always has a real-spend hard stop (``--spend-cap-usd``, default $10: the account
balance falling that much since the run started aborts it and deletes the endpoint) on top
of the ledger's worst-case reservation (``--budget``).
"""

from __future__ import annotations

import argparse
import json
import sys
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
    seeded: bool = False,
) -> Dict[str, Any]:
    from research.runpod_fanout import serverless

    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    job = placeholder_job(tiers, max_wall_minutes)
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
            jobs.job_unit_ids(job), c.get("wall_minutes") if ok else None, seeded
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
        "configs": rows,
        "recommended": best,
        "rule": f">= {jobs.SPEEDUP_RULE}x vs the Mac (3 slots), per step (runpod-5x-rule)",
    }


def cmd_projection(a) -> int:
    headroom = a.headroom
    if a.account:
        from research.runpod_fanout import serverless
        from research.runpod_fanout.rp_client import RpClient

        headroom = serverless.account_headroom(RpClient(), jobspec.load_policy())["headroom_usd"]
    out = projection(a.tiers, a.budget, a.max_wall_minutes, headroom)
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
    intake_mod.job_units(job)  # every episode is exactly its frp-v3 unit
    return job, side, allow


def time_box_refusal() -> Optional[str]:
    from research.frp_v3_20261005 import common

    return common.time_box_refusal()


def plan_and_speed(
    a,
    job: Mapping[str, Any],
    allow,
    rp: Any = None,
    fp: Optional[Mapping[str, Any]] = None,
    sp: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The runner's serverless dry-run plan (read-only API: balance, endpoint listing) for the
    requested size, and the 5x rule on the units it would run."""
    from research.runpod_fanout import serverless

    fp = fp or jobspec.load_policy()
    sp = sp or serverless.load_sls_policy()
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
    speed = jobs.speed_check(
        ids, choice.get("wall_minutes") if ok else None, bool(out["seeding"]["ready"]), smoke
    )
    return {"runner_plan": out, "speed": speed, "choice": choice, "choice_ok": ok}


def verdict(res: Mapping[str, Any], force: bool) -> Optional[str]:
    if not res["choice_ok"]:
        return f"no serverless size fits: {res['choice'].get('refused')}"
    if res["runner_plan"]["commit_problems"]:
        return f"commit problems: {res['runner_plan']['commit_problems']}"
    if not res["speed"]["ok"] and not force:
        return (
            f"projected speed-up {res['speed']['speed_up']}x < {jobs.SPEEDUP_RULE}x vs the Mac "
            "(runpod-5x-rule): run it on the Mac (frp-v3 evaluate shards) or resize; "
            "--force-below-5x overrides"
        )
    return None


def run_command(a, job_path: Path) -> str:
    parts = [
        "./venv/bin/python -m research.frp_v3_phaser_rp.cli run",
        str(job_path),
        f"--budget {a.budget:g}",
        f"--spend-cap-usd {getattr(a, 'spend_cap_usd', DEFAULT_SPEND_CAP_USD):g}",
        f"--workers {a.workers}",
        f"--vcpu-per-worker {a.vcpu_per_worker}",
    ]
    if a.flavor:
        parts.append(f"--flavor {a.flavor}")
    if a.max_wall_minutes:
        parts.append(f"--max-wall-minutes {a.max_wall_minutes:g}")
    parts += [f"--resume-from {d}" for d in a.resume_from]
    return " ".join(parts + ["--confirm"])


def cmd_plan(a) -> int:
    refusal = time_box_refusal()
    if refusal:
        return die(f"refusing: {refusal}")
    try:
        job, side, allow = load_checked_job(a.job)
    except (jobspec.JobError, intake_mod.IntakeError) as exc:
        return die(f"refusing: {exc}")
    res = plan_and_speed(a, job, allow)
    why = verdict(res, a.force_below_5x)
    print(
        json.dumps(
            {
                "job": str(a.job),
                "speed": res["speed"],
                "choice": res["choice"],
                "seeding": res["runner_plan"]["seeding"],
                "account": res["runner_plan"]["account"],
                "worker_quota": res["runner_plan"]["worker_quota"],
                "endpoint_body_dry_run": res["runner_plan"]["endpoint_body_dry_run"],
                "spend_cap_usd": DEFAULT_SPEND_CAP_USD,
                "verdict": "REFUSED: " + why if why else "OK",
                "run_command": None if why else run_command(a, a.job),
            },
            indent=1,
            sort_keys=True,
        )
    )
    print(
        f"PLAN {job['job_id']}: projected {res['speed'].get('cloud_end_to_end_minutes')} min "
        f"end-to-end (run {res['speed'].get('cloud_run_wall_minutes')} min) vs the Mac "
        f"{res['speed'].get('mac_three_slot_hours')} h on 3 slots = "
        f"{res['speed'].get('speed_up')}x -> {'OK' if not why else 'REFUSED'}",
        file=sys.stderr,
    )
    return 0 if not why else 2


def cmd_run(a) -> int:
    from research.frp_v3_20261005 import spec
    from research.runpod_fanout import serverless

    refusal = time_box_refusal()
    if refusal:
        return die(f"refusing: {refusal}")
    if not a.confirm:
        return die("run spends money: it needs --confirm (dry run: plan)")
    if not a.spend_cap_usd or a.spend_cap_usd <= 0:
        return die("run needs a real-spend hard stop: --spend-cap-usd > 0")
    try:
        job, side, allow = load_checked_job(a.job)
    except (jobspec.JobError, intake_mod.IntakeError) as exc:
        return die(f"refusing: {exc}")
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
    res = plan_and_speed(a, job, allow)
    why = verdict(res, a.force_below_5x)
    print(json.dumps({"speed": res["speed"], "choice": res["choice"]}, indent=1, sort_keys=True))
    if why:
        return die(f"refusing: {why}")
    run_dir = a.run_dir or (spec.PHASE_R_ROOT / "runpod" / job["job_id"] / f"sls-{jobs.stamp()}")
    ns = SimpleNamespace(
        flavor=a.flavor,
        budget=float(a.budget),
        target_minutes=None,
        workers=a.workers,
        vcpu_per_worker=a.vcpu_per_worker,
        units_per_job=a.units_per_job,
        max_wall_minutes=a.max_wall_minutes,
        resume_from=list(a.resume_from),
        spend_cap_usd=float(a.spend_cap_usd),
    )
    fp = jobspec.load_policy()
    if not 0 < ns.budget <= float(fp["project_cap_usd"]):
        return die("--budget must be in (0, project cap]")
    code = serverless.run_serverless(ns, job, fp, allow, Path(run_dir))
    print(
        json.dumps(
            {
                "exit_code": code,
                "run_dir": str(run_dir),
                "next": "./venv/bin/python -m research.frp_v3_phaser_rp.cli intake "
                f"--job {a.job} --runs {run_dir} --out <R>/rp-intake-v1",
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
    out = verify_cleanup(a.job_id, a.run_dir)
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
    pn = sub.add_parser("pin", help="after training: allow-list the trained heroes")
    pn.add_argument("rest", nargs=argparse.REMAINDER)
    ex = sub.add_parser("export", help="the runner job (+ sidecar) of the chosen tiers")
    ex.add_argument("--tiers", type=parse_tiers, default=[1])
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
        if name == "run":
            q.add_argument("--spend-cap-usd", type=float, default=DEFAULT_SPEND_CAP_USD)
            q.add_argument("--run-dir", type=Path, default=None)
            q.add_argument("--confirm", action="store_true")
    it = sub.add_parser("intake", help="runner run dirs -> frp-v3 shard -> evaluate merge")
    it.add_argument("--job", type=Path, required=True)
    it.add_argument("--runs", type=Path, nargs="+", required=True)
    it.add_argument("--out", type=Path, required=True)
    it.add_argument("--train-root", type=Path, default=None)
    vc = sub.add_parser("verify-cleanup", help="nothing of the job left billing (read-only)")
    vc.add_argument("--job-id", required=True)
    vc.add_argument("--run-dir", type=Path, action="append", default=[])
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
        return pin_mod.main(a.rest)
    if a.cmd == "export":
        return cmd_export(a)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "intake":
        return intake_mod.main(
            ["--job", str(a.job), "--out", str(a.out), "--runs", *map(str, a.runs)]
            + (["--train-root", str(a.train_root)] if a.train_root else [])
        )
    if a.cmd == "verify-cleanup":
        return cmd_verify_cleanup(a)
    from research.frp_v3_phaser_rp import proof

    return proof.main(a)


if __name__ == "__main__":
    raise SystemExit(main())
