#!/usr/bin/env python3
"""Serverless fallback for Phase R shard stages ONLY. NOT exercised live (tests use fakes).

Eligible only after a recorded pod-stock exhaustion: ``podrun poll`` appends every poll to
``spec.PODS_ROOT/poll-log.jsonl``; the stage needs >= 4 consecutive failed polls (after its last
stocked one) covering >= 2 h (``last - first + every``), the last one at most 2 h old. Training
and fidelity stages never fall back (a long-lived learner needs a pod): pause and report.

Same tasks (the stage's ``evaluate run`` shards), same volume, same outputs: each serverless job
runs ``task_agent.sls_handle`` (the task agent IS the runtime's handler: seed it with
``serverless seed --commit C --handler frp4`` and ``serverless template-create --handler
frp4``), which does the pod agent's setup on the worker and runs ONE shard synchronously.
Outputs land on the volume; pull them afterwards with ``podrun pull phaser-<i>`` (a fetch pod).

Money safety: dry run unless ``--confirm``; one endpoint (workersMin 0, workersMax <= the free
account worker quota, <= 10), reserved at ``workers x max(vCPU x usd_per_vcpu_hr, min per
worker) x price_margin`` in the study lane ledger and the account SharedLedger; its horizon
(``rpf_until_epoch``, also the executionTimeout and every job's timeout) ends before that
reserved-rate accrual can pass the lane's remaining cap; a reserved-rate accrual stop and the
lane balance stop run every loop; the detached watchdog deletes the endpoint past its horizon;
the endpoint is ALWAYS torn down (scale to 0, purge, cancel, delete) when the driver exits.

    sls_fallback.py plan phaser-<i> --commit C [--shards S] [--workers W] [--vcpu V]
    sls_fallback.py run  phaser-<i> --commit C ... --confirm
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v4_20261007.pods import podrun, stages, task_agent  # noqa: E402
from research.runpod_fanout import runner as rmod  # noqa: E402
from research.runpod_fanout import serverless  # noqa: E402
from research.runpod_fanout.ledger import DuplicateRun, SharedLedger  # noqa: E402
from research.runpod_fanout.rp_client import RunPodError  # noqa: E402

HANDLER_KEY = "frp4"
POLLS_NEEDED = 4
SPAN_NEEDED_SECONDS = 2 * 3600
FRESH_SECONDS = 2 * 3600
MIN_HORIZON_SECONDS = 1800
HORIZON_MARGIN_SECONDS = 300  # accrual's +60 s, the lookahead and the watchdog's grace
LOOKAHEAD_SECONDS = 180
POLL_SECONDS = 30


def eligibility(stage_name: str, root: Optional[Path] = None, now: Optional[float] = None):
    now = time.time() if now is None else float(now)
    out = {"stage": stage_name, "eligible": False, "failed_polls": 0, "span_seconds": 0.0}
    if not stage_name.startswith("phaser"):
        out["reason"] = "only phaser stages may fall back to serverless (training/fidelity pause)"
        return out
    path = podrun.poll_log_path(root)
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("stage") == stage_name:
                rows.append(row)
    trailing: List[Dict[str, Any]] = []
    for row in rows:
        trailing = [] if row.get("stocked") else trailing + [row]
    out["failed_polls"] = len(trailing)
    if trailing:
        span = float(trailing[-1]["epoch"]) - float(trailing[0]["epoch"])
        out["span_seconds"] = span + float(trailing[-1].get("every") or 0)
        out["last_poll_age_seconds"] = round(now - float(trailing[-1]["epoch"]), 1)
    if len(trailing) < POLLS_NEEDED:
        out["reason"] = f"{len(trailing)} consecutive failed polls < {POLLS_NEEDED}"
    elif out["span_seconds"] < SPAN_NEEDED_SECONDS:
        out["reason"] = f"failed polls cover {out['span_seconds']:.0f} s < {SPAN_NEEDED_SECONDS} s"
    elif out["last_poll_age_seconds"] > FRESH_SECONDS:
        out["reason"] = "the last failed poll is older than 2 h (poll again)"
    else:
        out["eligible"] = True
        out["reason"] = "pod stock exhausted for >= 2 h"
    return out


def handler_runtime_id(fp, sp) -> str:
    if HANDLER_KEY not in serverless.HANDLERS:
        raise stages.StageError("serverless.HANDLERS has no 'frp4' runtime")
    return serverless.runtime_id(fp, sp, serverless.HANDLERS[HANDLER_KEY])


def with_deadline(argv: Sequence[str], iso: str) -> List[str]:
    argv = list(argv)
    if "--deadline-utc" in argv:
        argv[argv.index("--deadline-utc") + 1] = iso
    return task_agent.validate_argv(argv)


class SlsFallback:
    def __init__(
        self,
        ctx: podrun.Ctx,
        *,
        spawn_watchdog: Optional[Callable[[Any], Any]] = None,
        workers: int = 10,
        vcpu: int = 2,
    ):
        self.ctx = ctx
        self.spawn_watchdog = spawn_watchdog or rmod.spawn_watchdog_process
        self.workers = int(workers)
        self.vcpu = int(vcpu)

    # ------------------------------------------------------------ plan (no side effects)
    def prepare(self, stage_name: str, commit: str, shards: Optional[int] = None) -> Dict[str, Any]:
        ctx, sp, fp = self.ctx, self.ctx.sp, self.ctx.fp
        now = ctx.clock()
        st = stages.stage(stage_name, shards=shards, created=now)
        if st.kind != "phaser":
            raise stages.StageError("serverless fallback is for phaser stages only")
        elig = eligibility(st.name, ctx.root, now)
        rid = handler_runtime_id(fp, sp)
        seed = podrun.seed_state(
            commit, repo=ctx.repo, fp=fp, sp=sp, allowlist=ctx.allow, registry=ctx.registry, rid=rid
        )
        gov_rows, blobs = stages.governance_pins(commit, ctx.gov_files)
        problems = stages.preconditions(st, commit, ctx.checks, balance=None)
        problems = [p for p in problems if "balance not read" not in p]
        problems += [f"volume not seeded: {p}" for p in seed["problems"]]
        if not 1 <= self.workers <= int(sp["account_worker_quota"]):
            problems.append(f"workers must be 1..{sp['account_worker_quota']} (account quota)")
        if self.vcpu not in sp["vcpu_sizes"]:
            problems.append(f"vcpu must be one of {sp['vcpu_sizes']}")
        per_worker = serverless.worker_rate(sp, sp["flavors_pref"], self.vcpu) * float(
            sp["price_margin"]
        )
        rate = self.workers * per_worker
        lane = ctx.lanes.totals(ctx.lanes.read(), now)[st.lane]
        remaining = float(lane["headroom_usd"])
        horizon = min(
            float(st.max_runtime_seconds),
            remaining / (stages.SAFETY * rate) * 3600.0 - 60.0 - HORIZON_MARGIN_SECONDS,
        )
        if horizon < MIN_HORIZON_SECONDS:
            problems.append(
                f"lane {st.lane} headroom ${remaining:.2f} buys {max(0, horizon):.0f} s at "
                f"${rate:.3f}/hr (< {MIN_HORIZON_SECONDS} s)"
            )
        horizon = max(horizon, 0.0)
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        job_id = podrun.job_id_for(st, commit) + "-sls"
        run = f"run-{stamp}"
        name = f"{sp['endpoint_prefix']}{job_id}--{run}-1"
        deadline_iso = stages.iso_utc(now + horizon - stages.SOFT_MARGIN_SECONDS)
        short = dataclasses.replace(st, max_runtime_seconds=int(max(horizon, 1)))
        jobs = []
        for t in st.tasks:
            task = dict(
                t, argv=with_deadline(t["argv"], deadline_iso), timeout_seconds=int(max(horizon, 1))
            )
            if seed["archive_sha256"]:
                plan = stages.build_plan(
                    short,
                    commit=commit,
                    archive_sha256=seed["archive_sha256"],
                    runtime_id=rid,
                    checkpoints=seed["checkpoints"],
                    governance=gov_rows,
                    vcpu=self.vcpu,
                    pod_name=f"{name}--{t['id']}",
                    created=now,
                    platform="runpod-serverless",
                    tasks=[task],
                )
                jobs.append({"task": t["id"], "plan": plan})
        reg = ctx.registry.read()
        template = ((reg.get("runtimes") or {}).get(rid) or {}).get("template_id")
        body = None
        if seed["volume"] and template:
            body = serverless.endpoint_body(
                sp,
                name,
                template,
                seed["volume"],
                sp["flavors_pref"],
                self.workers,
                self.vcpu,
                horizon,
            )
        return {
            "stage": st.name,
            "lane": st.lane,
            "commit": commit,
            "eligibility": elig,
            "runtime_id": rid,
            "seed_state": {k: v for k, v in seed.items() if k != "checkpoints"},
            "seed_command": (
                f"{podrun.PY} -m research.runpod_fanout.serverless seed --commit {commit} "
                f"--handler {HANDLER_KEY}; ... template-create --handler {HANDLER_KEY}"
            ),
            "problems": problems,
            "job_id": job_id,
            "run": run,
            "endpoint_name": name,
            "endpoint_body": body,
            "workers": self.workers,
            "vcpu": self.vcpu,
            "usd_per_worker_hr_reserved": round(per_worker, 4),
            "usd_per_hr_reserved": round(rate, 4),
            "lane_headroom_usd": remaining,
            "horizon_seconds": round(horizon, 1),
            "worst_case_usd": round(stages.SAFETY * rate * (horizon + 60) / 3600.0, 4),
            "jobs": jobs,
            "governance": gov_rows,
            "_blobs": {
                g["sha256"]: base64.b64encode(blobs[g["sha256"]]).decode() for g in gov_rows
            },
            "created": now,
            "note": "NOT exercised live; outputs stay on the volume (pull with podrun pull)",
        }

    # ------------------------------------------------------------ run (spends money)
    def run(self, prep: Mapping[str, Any], confirm: bool) -> int:
        ctx, rp, sp = self.ctx, self.ctx.rp, self.ctx.sp
        if not confirm:
            print("dry run: add --confirm (spends money)", file=sys.stderr)
            return 0
        if not prep["eligibility"]["eligible"]:
            print(f"refusing: not eligible: {prep['eligibility']['reason']}", file=sys.stderr)
            return 2
        if prep["problems"] or not prep["endpoint_body"] or not prep["jobs"]:
            print(f"refusing: {prep['problems'] or 'no endpoint body / jobs'}", file=sys.stderr)
            return 2
        held = sum(int(e.get("workersMax") or 0) for e in rp.list_endpoints())
        free = int(sp["account_worker_quota"]) - held
        if free < int(prep["workers"]):
            print(f"refusing: {free} free workers in the account quota", file=sys.stderr)
            return 2
        run_dir = ctx.root / "sls" / prep["job_id"] / prep["run"]
        run_dir.mkdir(parents=True)
        events = (run_dir / "events.jsonl").open("x")

        def log(event: str, **kw: Any) -> None:
            line = json.dumps({"utc": podrun.utc_now(), "event": event, **kw}, default=str)
            print(line, flush=True)
            events.write(line + "\n")
            events.flush()

        name, rate = prep["endpoint_name"], float(prep["usd_per_hr_reserved"])
        now = ctx.clock()
        until = now + float(prep["horizon_seconds"])
        balance = float(rp.balance())
        shared = SharedLedger(ctx.fp, clock=ctx.clock)
        run_id = f"{run_dir}#{secrets.token_hex(4)}"
        key = f"sls:{name}"
        code, eid, open_jobs, results = 3, None, {}, {}
        try:
            shared.register_run(
                run_id, prep["job_id"], str(run_dir), prep["worst_case_usd"], os.getpid()
            )
        except DuplicateRun as exc:
            log("refused", reason=f"duplicate: {exc}")
            events.close()
            return 2
        why = ctx.lanes.reserve(prep["lane"], prep["stage"], name, rate, until, balance, True)
        if why is None:
            why = shared.reserve_pod(run_id, key, rate, until, balance, kind="serverless")
            if why:
                ctx.lanes.release(name, absent=True)
        if why:
            log("refused", reason=why)
            shared.finish_run(run_id, success=False, episodes_complete=False)
            events.close()
            return 2
        created_at = now
        try:
            self.watchdog = self.spawn_watchdog(_WatchdogShim(run_dir, prep, until, ctx.fp))
            path = run_dir / "endpoints" / f"{name}.request.json"
            path.parent.mkdir()
            path.write_text(json.dumps(prep["endpoint_body"], indent=1))
            try:
                out = rp.create_endpoint(path, confirm=True)
            except RunPodError as exc:
                log("endpoint_create_failed", detail=str(exc)[:300])
                out = next(
                    (
                        e
                        for e in rp.list_endpoints()
                        if str(e.get("name", "")).split(" ")[0] == name
                    ),
                    None,
                )
            if not isinstance(out, dict) or not out.get("id"):
                raise rmod.Abort("endpoint create returned no endpoint")
            eid = str(out["id"])
            (run_dir / "endpoints" / f"{name}.response.json").write_text(
                json.dumps({"id": eid, "name": name, "rpf_until_epoch": until})
            )
            shared.annotate(run_id, key, endpoint_id=eid)
            log("endpoint_created", endpoint=eid, workers=prep["workers"], usd_per_hr=rate)
            timeout_ms = int(float(prep["horizon_seconds"]) * 1000)
            for job in prep["jobs"]:
                inp = {"plan": job["plan"], "governance_blobs": prep["_blobs"]}
                body = {"input": inp, "policy": {"executionTimeout": timeout_ms, "ttl": timeout_ms}}
                got = rp.sls(eid, "run", body=body, confirm=True)
                if not isinstance(got, dict) or not got.get("id"):
                    raise rmod.Abort(f"job submit failed for {job['task']}")
                open_jobs[str(got["id"])] = job["task"]
            (run_dir / "endpoints" / "jobs.json").write_text(json.dumps({eid: sorted(open_jobs)}))
            remaining = float(prep["lane_headroom_usd"])
            while open_jobs:
                now = ctx.clock()
                accrued = stages.SAFETY * rate * (now - created_at + 60 + LOOKAHEAD_SECONDS) / 3600
                if accrued >= remaining:
                    raise rmod.Abort(
                        f"reserved-rate accrual {accrued:.3f} >= lane headroom {remaining:.3f}"
                    )
                if now >= until:
                    raise rmod.Abort("endpoint horizon reached")
                tripped = podrun.enforce_balance_stops(
                    ctx.lanes, rp, float(rp.balance()), log=print
                )
                if any(t["lane"] == prep["lane"] for t in tripped):
                    raise rmod.Abort(f"balance stop on lane {prep['lane']}")
                for jid, task in list(open_jobs.items()):
                    st = rp.sls(eid, "status", jid) or {}
                    status = str(st.get("status") or "")
                    if status in ("IN_QUEUE", "IN_PROGRESS", ""):
                        continue
                    open_jobs.pop(jid)
                    output = st.get("output") if isinstance(st.get("output"), dict) else {}
                    results[task] = {
                        "status": status,
                        "all_ok": bool(output.get("all_ok")),
                        "error": output.get("error") or st.get("error"),
                        "cpu_model": output.get("cpu_model"),
                    }
                    log("job_done", task=task, **results[task])
                if open_jobs:
                    ctx.sleep(POLL_SECONDS)
            code = 0 if all(r["all_ok"] for r in results.values()) else 4
        except rmod.Abort as exc:
            log("abort", reason=str(exc))
            code = 3
        except KeyboardInterrupt:
            log("interrupted")
            code = 130
        except (RunPodError, OSError, ValueError) as exc:
            log("error", detail=f"{type(exc).__name__}: {str(exc)[:300]}")
            code = 3
        finally:
            gone = True
            if eid is None:  # a create may still have made one: find it by name
                try:
                    found = [
                        e
                        for e in rp.list_endpoints()
                        if str(e.get("name", "")).split(" ")[0] == name
                    ]
                except RunPodError:
                    found = []
                eid = str(found[0]["id"]) if found else None
            if eid is not None:
                gone = serverless.teardown_endpoint(
                    rp, eid, sorted(open_jobs), log=print, sleep=ctx.sleep, clock=ctx.clock
                )
            end = ctx.clock()
            cost = rate * max(0.0, end - created_at) / 3600.0
            ctx.lanes.release(name, end)
            shared.release_pod(run_id, key, cost)
            shared.finish_run(run_id, success=(code == 0 and gone), episodes_complete=code == 0)
            receipt = {
                "schema": "frp4-sls-fallback-receipt/v1",
                "stage": prep["stage"],
                "endpoint": eid,
                "endpoint_deleted": gone,
                "exit_code": code if gone else 5,
                "results": results,
                "reserved_usd_per_hr": rate,
                "estimated_cost_usd": round(cost, 4),
                "finished_utc": podrun.utc_now(),
                "note": "outputs on the volume; pull with podrun pull",
            }
            (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
            if not gone:
                print(
                    f"!!! ENDPOINT {eid} MAY STILL BILL: serverless.py endpoint-cleanup --job-id "
                    f"{prep['job_id']} --confirm",
                    file=sys.stderr,
                )
            events.close()
        return code if gone else 5


class _WatchdogShim:
    """What ``runner.spawn_watchdog_process`` reads from a runner: fires at the horizon + 2 min
    and tears down this run's endpoint (no pods exist)."""

    def __init__(self, run_dir: Path, prep: Mapping[str, Any], until: float, fp: Mapping[str, Any]):
        self.run_dir = Path(run_dir)
        self.job = {"job_id": prep["job_id"]}
        self.policy = {"watchdog_grace_seconds": float(fp["watchdog_grace_seconds"])}
        self.deadline = until + 120 - self.policy["watchdog_grace_seconds"]
        self._run = prep["run"]
        self._sp_prefix = prep["endpoint_name"][: -len("1")]

    def run_prefix(self) -> str:
        return f"rpf-{self.job['job_id']}--{self._run}-"

    def endpoint_prefix(self) -> str:
        return self._sp_prefix


def main(argv: Optional[Sequence[str]] = None, ctx: Optional[podrun.Ctx] = None, **kw: Any) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("plan", "run"):
        s = sub.add_parser(cmd)
        s.add_argument("stage")
        s.add_argument("--commit", required=True)
        s.add_argument("--shards", type=int, default=None)
        s.add_argument("--workers", type=int, default=10)
        s.add_argument("--vcpu", type=int, default=2)
        s.add_argument("--confirm", action="store_true")
    a = p.parse_args(argv)
    if not task_agent.COMMIT_RE.match(a.commit):
        print("--commit must be the full 40-hex commit", file=sys.stderr)
        return 2
    ctx = ctx or podrun.Ctx()
    fb = SlsFallback(ctx, workers=a.workers, vcpu=a.vcpu, **kw)
    try:
        prep = fb.prepare(a.stage, a.commit, a.shards)
    except (stages.StageError, task_agent.PlanError, OSError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    view = {k: v for k, v in prep.items() if k not in ("_blobs", "jobs")}
    view["jobs"] = [
        {"task": j["task"], "argv": j["plan"]["tasks"][0]["argv"]} for j in prep["jobs"]
    ]
    view["dry_run"] = a.cmd == "plan" or not a.confirm
    print(json.dumps(view, indent=1, sort_keys=True, default=str))
    if a.cmd == "plan":
        return 0
    return fb.run(prep, a.confirm)


if __name__ == "__main__":
    raise SystemExit(main())
