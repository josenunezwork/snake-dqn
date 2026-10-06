#!/usr/bin/env python3
"""Serverless CPU backend for the fan-out runner (the default backend for Tier-1 CPU jobs).

Code and checkpoints reach workers ONLY through a private RunPod network volume (no image
or registry holds our code). The worker image is a public base image pinned by digest; its
start command runs ``sls_handler.py`` from the volume. Lifecycle (all spending steps are
dry runs unless ``--confirm``)::

    serverless.py volume-create   [--confirm]               # one-time, ~$0.35/month (5 GB)
    serverless.py seed --commit C [--confirm]                # short cpu5c-2 pod: archive +
                                                             #   4 checkpoints + venvs
    serverless.py template-create [--confirm]                # serverless template (free)
    serverless.py seed / template-create --handler strict    # the strict gate runtime (template
                                                             #   v3 of sequential_strict_template)
    runner.py plan JOB.json --budget USD                     # sizing + speed/cost table,
                                                             #   K units/job, worker quota
    runner.py run  JOB.json --budget USD --confirm           # per-run endpoint, then delete
        [--units-per-job auto|K] [--max-wall-minutes M]      #   (batches; shorter run wall)
    serverless.py endpoint-cleanup --job-id ID [--confirm]   # manual teardown
    serverless.py volume-cleanup  [--confirm]                # delete the volume
    serverless.py settle                                     # ledger: upper bound -> billing
    serverless.py status

Per-run endpoints (``rpf-sls-<job>--<run>-<n>``), not one shared endpoint per commit: each
run owns its queue (cancel/purge/scale-to-0/delete never touch another run's jobs), its
ledger reservation is exactly its own ``workersMax x vCPU`` worst case, and its watchdog may
delete it without coordination. The cost is one cold start per run (~2-3 min).

Determinism (per WORLD, see platform_rule.py): a world unit (every arm of one
wrapper/mix/world_seed) always runs whole on ONE worker, so paired comparisons never cross
CPU models; different worlds may land on different models (the endpoint rents cpu5c, then
cpu3c). A probe job verifies the runtime first. Workers run with fixed threads and
MKL_CBWR=COMPATIBLE; duplicates must be byte-identical (deterministic) or the run aborts.

Batches (``--units-per-job``, default ``auto``): the account's serverless quota caps the
WORKER count across all endpoints (10), not vCPUs, so one job may carry a batch of K whole
world units that one worker runs concurrently in its ``vCPU/2`` slots (10 workers x 32 vCPU
= 160 episodes at once instead of ~10 units). The handler is unchanged (it runs a flat
episode list, <= 64 episodes, <= 16 slots), so batches run on the already-seeded runtime.
Auto mode fills each job with whole units up to ONE wave (<= slots episodes): the fewest
jobs, since a one-wave job lasts as long as its slowest episode whatever it holds; a fixed K
allows several waves and spreads them over the workers; K=1 is exactly the one-unit-per-job
behaviour. Each unit's records publish only when that unit is complete: a batch whose
episodes partly fail publishes its complete units and re-dispatches the others whole (an
attempt each, then alone); a lost/timed-out batch re-dispatches every unit whole with one
free re-dispatch each (a lost batch cannot be pinned on one unit), alone from then on.
Per-episode timeouts keep a batch inside its executionTimeout (wave bound: ceil(episodes /
slots) x per-episode cap), so a hung episode costs only its own unit.

Worker quota: before a run starts (no run dir, ledger entry or watchdog yet) it reads every
endpoint's workersMax and sizes itself to the workers free (``--workers W`` becomes
min(W, free) if that still fits the run wall), or waits up to quota_wait_seconds, or exits 2
with nothing created; the endpoint create re-checks for a run that took workers in between.

Price: a worker is reserved at max(vCPU x usd_per_vcpu_hr, usd_per_worker_hr_min) x margin
(live billing showed 2-vCPU workers at 7x their vCPU list price, see serverless_policy.json
``price_evidence``), and every few minutes the account balance must not fall faster than the
ledger's reservations allow (``balance_guard_seconds``), else the run aborts.

Real-spend hard stop (``runner.py run ... --spend-cap-usd USD``, optional): the run aborts
(jobs cancelled, queue purged, endpoint scaled to 0 and deleted, receipt written) once the
LARGER of two spend measures reaches USD: (a) the reserved-rate accrual, checked every loop:
every worker of every endpoint of the run billed from its create to now +
``SPEND_CAP_LOOKAHEAD_SECONDS`` at the reserved rate (``Endpoint.upper_bound``; it needs no
API and does not lag), and (b) the account balance drop since the run started, read every
``SPEND_CAP_CHECK_SECONDS`` (account-wide; serverless billing reaches the balance only ~1 h
later, so inside a run (a) is what trips; (b) catches spend outside the runner and a price
above the reserved one once it shows). Repeated balance read failures abort too. The cap
holds at the reserved rates; a price above them shows only in the balance (the balance
guard, the receipt's price check). The API-free accrual check also runs before every job
submission and between the loop's API calls, so one slow iteration cannot carry it past the
cap. The cap does not rely on the runner alone: each endpoint of a capped run gets a horizon
(``rpf_until_epoch``, which also bounds its executionTimeout and every job timeout) of at most
the time its reserved-rate accrual, added to what the run's other endpoints can accrue, comes
within ``SPEND_CAP_HORIZON_MARGIN_SECONDS`` of the cap; the watchdog deletes an endpoint past
its horizon whether the runner is alive, hung or dead. In addition to the ledger's worst-case
reservation (``--budget``), which bounds what the run may commit.

Partial capacity (``min_workers``, optional; the capacity check runs either way): once,
``capacity_check_seconds`` after the probe came back, episode jobs that have waited a whole
cold start IN_QUEUE while fewer workers run than the endpoint has mean RunPod gave the run
less capacity than planned; if the running workers are fewer than ``min_workers`` (what the
caller's plan needs, e.g. for its speed rule) or the open units no longer fit the remaining
wall on them (``wall_fits``), the run aborts (cancel, purge, delete) instead of queueing
until its deadline. An endpoint created with fewer than ``min_workers`` workers (quota race,
budget) aborts at once.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Container,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobspec, platform_rule  # noqa: E402
from research.runpod_fanout import runner as rmod  # noqa: E402
from research.runpod_fanout.ledger import SLACK_SECONDS, DuplicateRun, SharedLedger  # noqa: E402
from research.runpod_fanout.rp_client import RpClient, RunPodError  # noqa: E402

HERE = Path(__file__).resolve().parent
SLS_POLICY_PATH = HERE / "serverless_policy.json"
HANDLER_SOURCE = HERE / "sls_handler.py"
# Runtimes a seed may build: the Tier-1 handler (default) and the strict gate handler of the
# sequential strict template v3 (its own runtime id; the Tier-1 runtime is unchanged).
HANDLERS = {
    "fanout": HANDLER_SOURCE,
    "strict": REPO / "research" / "sequential_strict_template" / "strict_sls_handler.py",
}
SEED_AGENT_SOURCE = HERE / "seed_agent.py"
REGISTRY_SCHEMA = "runpod-fanout-serverless-registry/v1"
LEDGER_SAFETY = 1.02
MAX_JOB_EPISODES = 64  # sls_handler accepts at most 64 episodes per job ...
MAX_JOB_SLOTS = 16  # ... and at most 16 parallel slots
MAX_UNIT_EPISODES = MAX_JOB_EPISODES  # (old name) a unit must fit one job
OUTPUT_OVERHEAD = 1.3  # a record travels as a JSON string inside the job output (escaping)
OUTPUT_FIXED_BYTES = 65536  # worker info + per-result fields
QUOTA_CREATE_RETRIES = 3  # a create refused for the worker quota (a race) re-checks the quota
SPEND_CAP_CHECK_SECONDS = 60.0  # balance read interval of the real-spend hard stop
SPEND_CAP_READ_FAILURES = 5  # consecutive unreadable balances that abort a capped run
SPEND_CAP_LOOKAHEAD_SECONDS = 180.0  # accrual looks ahead: next loop + the teardown
# A capped run's endpoint horizon (rpf_until_epoch) ends this long before the reserved-rate
# accrual reaches the cap: Endpoint.upper_bound's +60 s, plus the lookahead, plus 60 s for the
# watchdog's 120 s grace + 30 s poll to be absorbed (see ServerlessRunner.cap_until).
SPEND_CAP_HORIZON_MARGIN_SECONDS = 60.0 + SPEND_CAP_LOOKAHEAD_SECONDS + 60.0
Abort = rmod.Abort


class QuotaRefused(RuntimeError):
    """RunPod refused the endpoint create for the account worker quota (nothing created)."""


def quota_refusal(exc: Exception) -> bool:
    """RunPod's create error for the account worker quota. Seen live (2026-10-04) as HTTP
    500: 'Max workers across all endpoints must not exceed your workers quota (10)'."""
    text = f"{exc} {getattr(exc, 'payload', '')}".lower()
    return "workers quota" in text or ("quota" in text and "max workers" in text)


# ---------------------------------------------------------------- policy / runtime


def load_sls_policy(path: Path = SLS_POLICY_PATH) -> Dict[str, Any]:
    pol = json.loads(Path(path).read_text(encoding="utf-8"))
    if pol.get("schema") != "runpod-fanout-serverless-policy/v1":
        raise jobspec.JobError("unknown serverless policy schema")
    if not set(pol["flavors_pref"]) <= {"cpu5c", "cpu3c"}:
        raise jobspec.JobError("serverless flavors must stay cpu5c/cpu3c (user-approved)")
    if "@sha256:" not in pol["image"]:
        raise jobspec.JobError("serverless image must be pinned by digest")
    return pol


def volume_root(sp: Mapping[str, Any]) -> str:
    return f"{sp['mount']}/{sp['root_dir']}"


def runtime_spec(fp: Mapping[str, Any], sp: Mapping[str, Any]) -> Dict[str, Any]:
    """What the seeder builds: the pod pins (same order as a pod) + the handler venv."""
    return {
        "evenv_pip": [
            ["install", "-q", "--no-cache-dir", *fp["pip_pins"]],
            [
                "install",
                "-q",
                "--no-cache-dir",
                fp["torch_pin"],
                "--index-url",
                fp["torch_index_url"],
            ],
        ],
        "hvenv_pip": [list(x) for x in sp["handler_pip"]],
        "hvenv_import": sp["handler_import"],
        "expect": {
            "torch": fp["torch_pin"].split("==")[1] + "+cpu",
            "numpy": next(p for p in fp["pip_pins"] if p.startswith("numpy=="))[7:],
        },
    }


def handler_sha256(source: Path = HANDLER_SOURCE) -> str:
    return hashlib.sha256(Path(source).read_bytes()).hexdigest()


def runtime_id(fp: Mapping[str, Any], sp: Mapping[str, Any], handler: Path = HANDLER_SOURCE) -> str:
    """Runtime id of ``handler`` (default: the Tier-1 handler, whose id is unchanged)."""
    blob = json.dumps(
        {
            "handler": handler_sha256(handler),
            "image": sp["image"],
            "root": volume_root(sp),
            "spec": runtime_spec(fp, sp),
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def runtime_dir(sp: Mapping[str, Any], rid: str) -> str:
    return f"{volume_root(sp)}/runtime/{rid}"


# ---------------------------------------------------------------- local registry


class Registry:
    """What has been seeded/created (written only after RunPod confirmed it). fcntl-locked."""

    def __init__(self, fp: Mapping[str, Any]):
        self.root = Path(fp["artifacts_root"]) / "runpod-fanout" / "serverless"
        self.path = self.root / "registry.json"

    @contextmanager
    def locked(self, write: bool = True) -> Iterator[Dict[str, Any]]:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "registry.lock").open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                state = (
                    json.loads(self.path.read_text())
                    if self.path.exists()
                    else {
                        "schema": REGISTRY_SCHEMA,
                        "volume": None,
                        "commits": {},
                        "ckpts": {},
                        "runtimes": {},
                    }
                )
                yield state
                if write:
                    tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read(self) -> Dict[str, Any]:
        with self.locked(write=False) as state:
            return json.loads(json.dumps(state))


def seed_problems(
    reg: Mapping[str, Any], commit: str, repo_sha: str, ckpts: Sequence[str], rid: str
) -> List[str]:
    out = []
    if not reg.get("volume"):
        out.append("no network volume registered (serverless.py volume-create)")
    if (reg.get("commits") or {}).get(commit, {}).get("repo_sha256") != repo_sha:
        out.append(
            f"commit {commit[:12]} not seeded with archive {repo_sha[:12]} "
            f"(serverless.py seed --commit {commit})"
        )
    missing = [s[:12] for s in ckpts if s not in (reg.get("ckpts") or {})]
    if missing:
        out.append(f"checkpoints not seeded: {missing}")
    rt = (reg.get("runtimes") or {}).get(rid) or {}
    if not rt.get("ready"):
        out.append(f"runtime {rid} not built on the volume (serverless.py seed)")
    elif not rt.get("template_id"):
        out.append(f"no serverless template for runtime {rid} (serverless.py template-create)")
    return out


# ---------------------------------------------------------------- bodies


def template_body(sp: Mapping[str, Any], rid: str) -> Dict[str, Any]:
    rdir = runtime_dir(sp, rid)
    return {
        "name": f"{sp['template_prefix']}{rid}",
        "imageName": sp["image"],
        "isServerless": True,
        "isPublic": False,
        "category": "CPU",
        "containerDiskInGb": int(sp["container_disk_gb"]),
        "volumeInGb": 0,
        "dockerStartCmd": ["bash", "-c", f"exec {rdir}/hvenv/bin/python -u {rdir}/sls_handler.py"],
        "env": {"RPF_VOLUME_ROOT": volume_root(sp), "PYTHONUNBUFFERED": "1"},
        "readme": "snake-dqn fan-out serverless worker; code lives on a private network volume",
    }


def endpoint_body(
    sp: Mapping[str, Any],
    name: str,
    template_id: str,
    volume: Mapping[str, Any],
    flavors: Sequence[str],
    workers: int,
    vcpu: int,
    execution_timeout_s: float,
) -> Dict[str, Any]:
    return {
        "name": name,
        "templateId": template_id,
        "computeType": "CPU",
        # rent order = preference (cpu5c first); mixed models are fine: one unit per worker
        "cpuFlavorIds": list(flavors),
        "vcpuCount": int(vcpu),
        "dataCenterIds": [volume["dataCenterId"]],
        "networkVolumeId": volume["id"],
        "workersMin": 0,
        "workersMax": int(workers),
        "idleTimeout": int(sp["idle_timeout_seconds"]),
        "scalerType": sp["scaler_type"],
        "scalerValue": int(sp["scaler_value"]),
        "executionTimeoutMs": int(execution_timeout_s * 1000),
        "flashboot": False,
    }


def start_command(source: Path, dest: str) -> List[str]:
    blob = base64.b64encode(gzip.compress(Path(source).read_bytes(), mtime=0)).decode()
    return [
        "bash",
        "-c",
        f"mkdir -p /r && echo {blob} | base64 -d | gunzip > {dest} && " f"exec python {dest}",
    ]


GPU_SEEDER_PREFIX = "gpu:"


def gpu_seeder_rows(rp: Any, sp: Mapping[str, Any], dc: str) -> List[Dict[str, Any]]:
    """Stocked secure GPU pods in ``dc`` usable as a seeder when no CPU pod is stocked there,
    capped by seeder.gpu_max_hourly_usd; cheapest first. Read-only."""
    s = sp["seeder"]
    cap = float(s.get("gpu_max_hourly_usd") or 0)
    if not s.get("gpu_fallback") or cap <= 0:
        return []
    q = (
        "query($dc:String){ gpuTypes { id lowestPrice(input:{gpuCount:1, dataCenterId:$dc,"
        " secureCloud:true}) { stockStatus uninterruptablePrice minVcpu } } }"
    )
    out = rp.gql(q, {"dc": dc}) or {}
    rows = []
    for g in out.get("gpuTypes") or []:
        lp = g.get("lowestPrice") or {}
        price = lp.get("uninterruptablePrice")
        if lp.get("stockStatus") in rmod.STOCKED and price and float(price) <= cap:
            rows.append(
                {
                    "flavor": GPU_SEEDER_PREFIX + g["id"],
                    "vcpu": int(lp.get("minVcpu") or 0),
                    "dc": dc,
                    "stock": lp["stockStatus"],
                    "usd_per_hr": float(price),
                }
            )
    return sorted(rows, key=lambda r: r["usd_per_hr"])


def seeder_pod_body(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    name: str,
    volume: Mapping[str, Any],
    token_sha: str,
    until_epoch: float,
    job_id: str,
    flavor: Optional[str] = None,
    vcpu: Optional[int] = None,
) -> Dict[str, Any]:
    s = sp["seeder"]
    if flavor and flavor.startswith(GPU_SEEDER_PREFIX):
        # GPU-pod fallback: only used when no CPU pod is stocked in the volume's DC. The GPU
        # sits idle; the seeder just copies files and builds venvs on the mounted volume.
        compute = {
            "computeType": "GPU",
            "gpuTypeIds": [flavor[len(GPU_SEEDER_PREFIX) :]],
            "gpuCount": 1,
        }
    else:
        compute = {
            "computeType": "CPU",
            "cpuFlavorIds": [flavor or s["flavors"][0]],
            "vcpuCount": int(vcpu or s["vcpu"][0]),
        }
    return {
        "name": name,
        **compute,
        "cloudType": "SECURE",
        "dataCenterIds": [volume["dataCenterId"]],
        "imageName": sp["image"],  # the same image the workers run (venv base python)
        "containerDiskInGb": int(sp["container_disk_gb"]),
        "volumeInGb": 0,
        "networkVolumeId": volume["id"],
        "volumeMountPath": sp["mount"],  # same absolute path as serverless workers
        "ports": [f"{fp['agent_port']}/http"],
        "env": {
            "FANOUT_TOKEN_SHA256": token_sha,
            "FANOUT_SELF_DELETE_EPOCH": str(int(until_epoch)),
            "SEED_ROOT": volume_root(sp),
            "SEED_RUNTIME_JSON": json.dumps(runtime_spec(fp, sp), sort_keys=True),
            "FANOUT_JOB": job_id,
        },
        "dockerStartCmd": start_command(SEED_AGENT_SOURCE, "/r/seed_agent.py"),
    }


# ---------------------------------------------------------------- sizing / batches


def parse_units_per_job(value: Any) -> Optional[int]:
    """``--units-per-job``: ``auto`` (None) or a fixed K >= 1 (1 = one unit per job)."""
    if value is None or str(value).strip().lower() == "auto":
        return None
    try:
        k = int(value)
    except (TypeError, ValueError) as exc:
        raise jobspec.JobError(
            f"--units-per-job must be auto or an int >= 1, not {value!r}"
        ) from exc
    if k < 1:
        raise jobspec.JobError("--units-per-job must be auto or an int >= 1")
    return k


def run_wall_minutes(job: Mapping[str, Any], override: Optional[float] = None) -> float:
    """The run's max wall: the job's ``max_wall_minutes``, or a SHORTER ``--max-wall-minutes``
    (>= 5). It sets the run deadline, the watchdog's fire time and the ledger horizon (worst
    case = workers x vCPU x price x margin x wall), so a batched run that needs 15 minutes
    need not reserve the job's 240. The job file (and so resume) is unchanged."""
    wall = float(job["max_wall_minutes"])
    if override is None:
        return wall
    if not 5 <= float(override) <= wall:
        raise jobspec.JobError(
            f"--max-wall-minutes must be in [5, the job's max_wall_minutes {wall:g}]"
        )
    return float(override)


def worker_rate(sp: Mapping[str, Any], flavors: Sequence[str], vcpu: int) -> float:
    """List $/hr of ONE worker (no margin): vCPU x the dearest flavor's per-vCPU price, never
    below ``usd_per_worker_hr_min``. Live billing (2026-10-04, see ``price_evidence``): the
    2-vCPU workers of two runs were billed ~$0.60 per worker-hour, 7x their vCPU list price,
    while an 8-vCPU run billed about its list price; the floor makes every reservation cover
    the billed rate, and the run's balance guard aborts if a size bills faster still."""
    price = max(float(sp["usd_per_vcpu_hr"][f]) for f in flavors)
    return max(int(vcpu) * price, float(sp.get("usd_per_worker_hr_min") or 0.0))


def units_cap(pending_units: int, workers: int, fixed: Optional[int]) -> int:
    """Units per job. auto (``fixed`` None): no unit cap, the one-wave episode cap binds, so
    the fewest jobs: an auto job's time is its longest episode whatever it holds, so splitting
    it never shortens the run but bills more workers. A fixed K (several waves): at most K
    and at most ceil(pending units / workers), so the waves spread over the workers (K=1:
    one unit per job, as before batching)."""
    if fixed is None:
        return max(1, int(pending_units))
    spread = max(1, math.ceil(int(pending_units) / max(1, int(workers))))
    return max(1, min(int(fixed), spread))


def job_episode_cap(
    sp: Mapping[str, Any], slots: int, fixed: Optional[int], record_bytes: float = 0.0
) -> int:
    """Episodes one batch may hold: ONE wave (= slots: every episode starts at once) in auto
    mode, the handler's 64 with a fixed K; never more than the job-output budget allows (the
    records travel inside the /run result, which RunPod caps at 10 MB): ``max_job_output_mb``
    over max(``record_bytes_est``, the largest record seen) x the escaping overhead."""
    cap = int(slots) if fixed is None else MAX_JOB_EPISODES
    per = max(float(record_bytes), float(sp.get("record_bytes_est") or 0), 1.0)
    budget = float(sp.get("max_job_output_mb") or 6) * 2**20 - OUTPUT_FIXED_BYTES
    return max(1, min(cap, MAX_JOB_EPISODES, int(budget // (per * OUTPUT_OVERHEAD))))


def pack_batch(
    units: Sequence[Tuple[str, int]],
    max_units: int,
    cap_episodes: int,
    solo: Container[str] = (),
) -> List[str]:
    """The next job's units from ``(unit, open episodes)`` in dispatch order: the first unit
    always (a unit bigger than the cap runs alone, in several waves, exactly as before
    batching), then first fit within ``max_units`` units and ``cap_episodes`` episodes. A
    ``solo`` unit (it was in a lost batch) only ever runs alone. Units are never split."""
    if not units:
        return []
    first, n = units[0]
    batch = [first]
    if first in solo:
        return batch
    for unit, size in units[1:]:
        if len(batch) >= max_units or n >= cap_episodes:
            break
        if unit in solo or n + size > cap_episodes:
            continue
        batch.append(unit)
        n += size
    return batch


def batch_seconds(secs: Sequence[float], slots: int) -> float:
    """Wall bound of one job on one worker with ``slots`` parallel episodes: ceil(episodes /
    slots) x the longest (holds for any start order: while episodes wait, every slot frees
    at least once per 'longest' seconds). For one unit this is the pre-batching estimate."""
    return math.ceil(len(secs) / max(1, int(slots))) * max(secs)


def _unit_seconds(fp: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]]):
    by: Dict[str, List[float]] = {}
    for e in episodes:
        by.setdefault(platform_rule.unit_of_episode(e), []).append(rmod.episode_seconds(fp, e))
    return by


def unit_times(
    fp: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]], slots: int
) -> List[float]:
    """Per world unit: wall on ONE worker with ``slots`` parallel episodes."""
    return [batch_seconds(v, slots) for v in _unit_seconds(fp, episodes).values()]


def plan_batches(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    slots: int,
    workers: int,
    fixed: Optional[int],
) -> List[Tuple[List[str], List[float]]]:
    """The jobs a run forms for ``episodes`` with no losses (the packing of
    :meth:`ServerlessRunner.next_batch`): per job, its whole units and their episode-second
    estimates. ``fixed`` = 1 gives one job per unit."""
    by = _unit_seconds(fp, episodes)
    if fixed == 1:
        return [([u], v) for u, v in by.items()]
    cap = job_episode_cap(sp, slots, fixed)
    pending = [(u, len(v)) for u, v in by.items()]
    out: List[Tuple[List[str], List[float]]] = []
    while pending:
        batch = pack_batch(pending, units_cap(len(pending), workers, fixed), cap)
        taken = set(batch)
        pending = [p for p in pending if p[0] not in taken]
        out.append((batch, [s for u in batch for s in by[u]]))
    return out


def wall_estimate(
    sp: Mapping[str, Any],
    jobs: Sequence[Tuple[Sequence[str], Sequence[float]]],
    slots: int,
    workers: int,
) -> float:
    """Planned wall (s) of ``jobs`` (from :func:`plan_batches`) on ``workers`` workers: one
    cold start + max(the longest job, rounds x the mean job). Episode estimates are
    pod-calibrated; serverless CPUs ran slower (``episode_time_factor``, measured
    2026-10-04), and a one-wave batch lasts as long as its slowest episode."""
    factor = float(sp.get("episode_time_factor") or 1.0)
    times = [factor * batch_seconds(b, slots) for _, b in jobs]
    mean_t, max_t = sum(times) / len(times), max(times)
    cold = float(sp["cold_start_seconds_est"])
    return cold + max(max_t, math.ceil(len(times) / max(1, int(workers))) * mean_t)


def wall_fits(sp: Mapping[str, Any], wall_s: float, available_s: float) -> bool:
    """A plan fits when its estimated wall is at most ``max_wall_fill`` of the time it has
    (the estimate is pod-calibrated; serverless runs took 0.66x-1.53x of plan)."""
    return wall_s <= float(sp.get("max_wall_fill") or 1.0) * available_s + 1e-9


def endpoint_exec_timeout(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    slots: int,
    fixed: Optional[int],
    record_bytes: float = 0.0,
) -> float:
    """The endpoint's executionTimeout: the longest any job may get (4 x critical path +
    300 s) - a unit alone, or (batching) the biggest batch the packing allows."""
    base = 4 * max(unit_times(fp, episodes, slots)) + 300
    if fixed == 1:
        return base
    longest = max(rmod.episode_seconds(fp, e) for e in episodes)
    cap = job_episode_cap(sp, slots, fixed, record_bytes)
    return max(base, 4 * batch_seconds([longest] * cap, slots) + 300)


def quota_held(rows: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, int], int]:
    """(label -> workersMax, total) over every endpoint holding workers, deduplicated by id.
    Labels are ``name (id)``, so endpoints that share a name, or rows without a name or id,
    are each counted (RunPod's quota sums workersMax over ALL endpoints)."""
    held: Dict[str, int] = {}
    ids: set = set()
    for i, e in enumerate(rows):
        n = int(e.get("workersMax") or 0)
        eid = str(e.get("id") or "")
        if n <= 0 or (eid and eid in ids):
            continue
        ids.add(eid)
        held[f"{e.get('name') or '<no name>'} ({eid or f'row {i}'})"] = n
    return held, sum(held.values())


def read_quota(
    rp: Any, sp: Mapping[str, Any], sleep: Callable[[float], None] = time.sleep
) -> Tuple[Optional[int], Dict[str, int]]:
    """(workers free now, holders) from one endpoint listing (3 tries); free is None when
    ``account_worker_quota`` is 0 (guard off). Raises RunPodError when unreadable."""
    quota = int(sp.get("account_worker_quota") or 0)
    if quota <= 0:
        return None, {}
    err: Optional[RunPodError] = None
    for attempt in range(3):
        try:
            held, total = quota_held(list(rp.list_endpoints()))
            return quota - total, held
        except RunPodError as exc:
            err = exc
            sleep(10 * (attempt + 1))
    raise RunPodError(
        f"cannot list the account's endpoints to check the serverless worker quota "
        f"({quota}): {str(err)[:160]}",
        getattr(err, "payload", None),
    )


def quota_rule(sp: Mapping[str, Any]) -> str:
    return (
        "before a run starts (no run dir, ledger entry or watchdog yet) it sizes itself to the "
        "free quota (workers <= free; --workers W takes min(W, free) when that plan still fits "
        "the run wall) and otherwise waits for workers to free, polling every "
        f"{sp.get('quota_poll_seconds')} s for up to {sp.get('quota_wait_seconds')} s, then "
        "refuses with exit 2 (nothing created); the run wall starts after that wait. At endpoint "
        "create it re-checks (another run may have taken workers in between): it takes what is "
        "free if the plan still fits the remaining wall, else waits only while the plan could "
        "still finish, else aborts (nothing created)"
    )


def quota_status(rows: Sequence[Mapping[str, Any]], sp: Mapping[str, Any]) -> Dict[str, Any]:
    """Account worker quota vs the workersMax every endpoint holds (read-only)."""
    quota = int(sp.get("account_worker_quota") or 0)
    held, total = quota_held(rows)
    return {
        "account_worker_quota": quota or None,
        "workers_max_held_by_endpoints": held,
        "workers_in_use": total,
        "free_now": (quota - total) if quota else None,
        "rule": quota_rule(sp),
    }


def sizing_plan(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    budget: float,
    max_wall_minutes: float,
    flavors: Sequence[str],
    headroom: Optional[float] = None,
    target_minutes: Optional[float] = None,
    workers: Optional[int] = None,
    vcpu: Optional[int] = None,
    units_per_job: Any = "auto",
    quota_free: Optional[int] = None,
) -> Dict[str, Any]:
    """Pick workersMax x vCPU/worker, and so K units per job: the cheapest config finishing
    within the target wall (default 30 min, else <= 60 min, else the fastest that fits).
    A worker runs a batch of whole world units concurrently in its vCPU/2 slots (see
    :func:`plan_batches`; ``units_per_job`` 1 = one unit per job). workersMax is capped
    by ``account_worker_quota`` (RunPod counts workersMax across ALL endpoints) and, given
    ``quota_free`` (the workers free right now), by that too: an explicit ``workers`` W then
    becomes min(W, free). Every option's worst case (= what the ledger reserves: workers x
    :func:`worker_rate` x margin to the run's hard end) must fit the budget, the account
    headroom and the hourly cap, and its estimated wall (:func:`wall_estimate`) must fit
    ``max_wall_fill`` of the run wall."""
    fixed = parse_units_per_job(units_per_job)
    secs = [rmod.episode_seconds(fp, e) for e in episodes]
    price = max(float(sp["usd_per_vcpu_hr"][f]) for f in flavors)
    margin = float(sp["price_margin"])
    threads = int(fp["threads_per_episode"])
    horizon_s = 60 * max_wall_minutes + float(fp["watchdog_grace_seconds"]) + 300 + SLACK_SECONDS
    idle = float(sp["idle_timeout_seconds"])
    target = float(target_minutes or sp["target_wall_minutes"])
    quota = int(sp.get("account_worker_quota") or 0)
    requested = workers
    if workers and quota_free is not None and quota_free >= 1:
        workers = min(int(workers), int(quota_free))
    rows = []
    n_units = len({platform_rule.unit_of_episode(e) for e in episodes})
    packed: Dict[Tuple[int, int], List[Tuple[List[str], List[float]]]] = {}
    for w in sp["vcpu_sizes"]:
        slots = max(1, min(MAX_JOB_SLOTS, int(w) // threads))
        for n in range(1, int(sp["max_workers"]) + 1):
            pk = (slots, 0 if fixed is None else n)  # auto packing does not depend on n
            if pk not in packed:
                packed[pk] = plan_batches(fp, sp, episodes, slots, n, fixed)
            jobs = packed[pk]
            per_job = [len(b) for _, b in jobs]
            ks = [len(u) for u, _ in jobs]
            wall = wall_estimate(sp, jobs, slots, n)
            rate = n * worker_rate(sp, flavors, int(w))
            worst = LEDGER_SAFETY * margin * rate * horizon_s / 3600
            why = []
            if worst > budget + 1e-9:
                why.append("budget")
            if headroom is not None and worst > headroom:
                why.append("account headroom")
            if rate * margin > float(sp["max_endpoint_hourly_usd"]):
                why.append("hourly cap")
            if not wall_fits(sp, wall, 60 * max_wall_minutes):
                why.append("max wall")
            if quota and n > quota:
                why.append("account worker quota")
            elif quota_free is not None and n > quota_free:
                why.append("worker quota busy")
            rows.append(
                {
                    "workers": n,
                    "vcpu_per_worker": int(w),
                    "slots_per_worker": slots,
                    "units_per_job": "auto" if fixed is None else fixed,
                    "units_per_job_max": max(ks),
                    "units_per_job_mean": round(sum(ks) / len(ks), 2),
                    "jobs": len(jobs),
                    "episodes_per_job_max": max(per_job),
                    "parallel_units": n * max(ks),
                    "parallel_episodes": n * min(slots, max(per_job)),
                    "vcpu_total": n * int(w),
                    "wall_minutes": round(wall / 60, 1),
                    "expected_usd": round(rate * (wall + idle) / 3600, 3),
                    "worst_case_usd": round(worst, 3),
                    "usd_per_hr": round(rate, 3),
                    "refused": why,
                }
            )
    ok = [r for r in rows if not r["refused"]]
    if workers or vcpu:
        pick = [
            r
            for r in rows
            if (not workers or r["workers"] == workers)
            and (not vcpu or r["vcpu_per_worker"] == vcpu)
        ]
        pick.sort(key=lambda r: (r["refused"] != [], r["wall_minutes"], r["expected_usd"]))
        choice = pick[0] if pick else None
    else:

        def best(limit):
            c = [r for r in ok if r["wall_minutes"] <= limit]
            return min(
                c,
                key=lambda r: (r["expected_usd"], r["workers"], -r["vcpu_per_worker"]),
                default=None,
            )

        choice = (
            best(target)
            or best(float(sp["max_target_wall_minutes"]))
            or min(ok, key=lambda r: (r["wall_minutes"], r["expected_usd"]), default=None)
        )
    front: Dict[float, Dict[str, Any]] = {}
    for r in sorted(ok, key=lambda r: (r["wall_minutes"], r["expected_usd"])):
        if all(r["expected_usd"] < f["expected_usd"] for f in front.values()):
            front[r["wall_minutes"]] = r
    return {
        "flavors": list(flavors),
        "usd_per_vcpu_hr_reserved": price,
        "usd_per_worker_hr_min": float(sp.get("usd_per_worker_hr_min") or 0.0),
        "price_margin_reserved": margin,
        "episodes": len(secs),
        "world_units": n_units,
        "units_per_job_mode": "auto" if fixed is None else fixed,
        "account_worker_quota": quota or None,
        "worker_quota_free_now": quota_free,
        "workers_requested": requested,
        "episode_seconds_total_est": round(sum(secs), 1),
        "longest_episode_seconds_est": round(max(secs), 1),
        "episode_time_factor": float(sp.get("episode_time_factor") or 1.0),
        "max_wall_fill": float(sp.get("max_wall_fill") or 1.0),
        "target_wall_minutes": target,
        "reservation_horizon_minutes": round(horizon_s / 60, 1),
        "choice": choice,
        "choice_ok": bool(choice and not choice["refused"]),
        "speed_cost_tradeoff": list(front.values())[:10],
        "note": "a job = a batch of whole world units on one worker (K = units_per_job; auto: "
        "filled to one wave of <= slots episodes, the fewest jobs); wall = cold start + rounds "
        "x jobs, episodes x episode_time_factor, and must be <= max_wall_fill x the run wall; "
        "expected = all workers billed for the whole wall (+idle timeout); worst = workersMax "
        "x max(vCPU x max flavor price, usd_per_worker_hr_min) x margin to the run's hard end "
        "(what the ledger reserves); workersMax <= account_worker_quota and <= the workers "
        "free now (worker_quota_free_now)",
    }


# ---------------------------------------------------------------- endpoint teardown


def owned_endpoint(prefix: str, name: Any) -> bool:
    """``prefix`` + counter (RunPod may append a suffix after a space, e.g. ' -fb'). A
    prefix ending in ``--`` (a job) or equal to the bare policy prefix matches any run."""
    head = str(name or "").split(" ")[0]
    if prefix.endswith("--") or "--" not in prefix:
        return head.startswith(prefix)
    return head.startswith(prefix) and head[len(prefix) :].isdigit()


def _status(exc: RunPodError) -> Optional[int]:
    return exc.payload.get("http_status") if isinstance(exc.payload, dict) else None


def _gone(rp: Any, endpoint_id: str) -> bool:
    try:
        return rp.get_endpoint(endpoint_id) is None
    except RunPodError:
        return False


def teardown_endpoint(
    rp: Any,
    endpoint_id: str,
    job_ids: Sequence[str] = (),
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    wait_workers_seconds: float = 180.0,
) -> bool:
    """Scale to 0, purge the queue, cancel ``job_ids``, wait for workers to leave, DELETE.
    True only when the endpoint is confirmed gone."""
    try:
        rp.update_endpoint(endpoint_id, {"workersMin": 0, "workersMax": 0}, confirm=True)
    except RunPodError as exc:
        if _status(exc) == 404 or _gone(rp, endpoint_id):
            return True
        log(f"scale-to-0 {endpoint_id} failed: {str(exc)[:160]}")
    for op, jid in [("purge-queue", None)] + [("cancel", j) for j in job_ids]:
        try:
            rp.sls(endpoint_id, op, jid, confirm=True)
        except RunPodError as exc:
            log(f"{op} {endpoint_id} {jid or ''} failed: {str(exc)[:120]}")
    t0 = clock()
    while clock() - t0 < wait_workers_seconds:
        try:
            info = rp.get_endpoint(endpoint_id, workers=True)
        except RunPodError:
            break
        if info is None:
            return True
        if not info.get("workers"):
            break
        sleep(15)
    for attempt in range(4):
        try:
            rp.delete_endpoint(endpoint_id, confirm=True)
        except RunPodError as exc:
            if _status(exc) == 404 or _gone(rp, endpoint_id):
                return True
            log(f"delete {endpoint_id} failed (attempt {attempt + 1}): {str(exc)[:160]}")
            sleep(10 * (attempt + 1))
            continue
        for _ in range(3):
            if _gone(rp, endpoint_id):
                return True
            sleep(10)
    return False


def endpoint_registry(run_dir: Path, prefix: str) -> Dict[str, Dict[str, Any]]:
    """endpoint id -> registry row from ``<run>/endpoints/*.response.json`` (owned names)."""
    out = {}
    for path in sorted((Path(run_dir) / "endpoints").glob("*.response.json")):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if row.get("id") and owned_endpoint(prefix, row.get("name")):
            out[str(row["id"])] = row
    return out


def open_jobs(run_dir: Optional[Path]) -> Dict[str, List[str]]:
    """endpoint id -> job ids the runner had in flight (``<run>/endpoints/jobs.json``)."""
    if run_dir is None:
        return {}
    try:
        data = json.loads((Path(run_dir) / "endpoints" / "jobs.json").read_text())
        return {str(k): [str(j) for j in v] for k, v in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def sweep_endpoints(
    rp: Any,
    prefix: str,
    run_dir: Optional[Path],
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    give_up_seconds: float = 3600.0,
    only_overdue_before: Optional[float] = None,
) -> List[str]:
    """Tear down this prefix's endpoints (registry ids even if listing fails), cancelling
    the jobs the runner persisted; returns leftovers ([] = confirmed none left)."""
    started, gone = clock(), set()
    delay, left = 15.0, ["unconfirmed"]
    while clock() - started < give_up_seconds:
        reg = endpoint_registry(run_dir, prefix) if run_dir else {}
        if only_overdue_before is not None:
            reg = {
                i: r
                for i, r in reg.items()
                if float(r.get("rpf_until_epoch") or 0) + 120 < only_overdue_before
            }
        wanted = set(reg) - gone
        listed, list_ok = [], True
        try:
            listed = [
                str(e["id"]) for e in rp.list_endpoints() if owned_endpoint(prefix, e.get("name"))
            ]
        except RunPodError as exc:
            list_ok = False
            log(f"list endpoints failed: {str(exc)[:120]}")
        if only_overdue_before is not None:
            listed = [i for i in listed if i in reg]
        targets = sorted(set(listed) | wanted)
        if list_ok:
            gone |= wanted - set(listed)
            if not listed:
                return []
        jobs = open_jobs(run_dir)
        for eid in targets:
            if teardown_endpoint(rp, eid, jobs.get(eid, ()), log, sleep, clock):
                gone.add(eid)
                log(f"endpoint {eid} deleted")
        left = [t for t in targets if t not in gone]
        if not left and list_ok:
            sleep(10)  # then confirm with one more listing
            continue
        sleep(delay)
        delay = min(120.0, delay * 1.5)
    return left


# ---------------------------------------------------------------- serverless run


@dataclass
class SlsJob:
    id: str
    endpoint: str  # endpoint name
    op: str
    unit: Optional[str]  # the unit of a one-unit job (None for a probe or a batch)
    keys: List[str]
    submitted: float
    timeout_s: float
    status: str = "IN_QUEUE"
    started: Optional[float] = None
    errors: int = 0
    units: List[str] = field(default_factory=list)  # every whole unit the job carries


@dataclass
class Endpoint:
    name: str
    key: str
    flavors: List[str]
    workers: int
    vcpu: int
    rate: float  # reserved $/hr for all workers (max flavor price x margin)
    price_rate: float  # list $/hr for all workers (max flavor price, no margin)
    created: float
    until: float
    id: Optional[str] = None
    deleted: Optional[float] = None
    exec_seconds: float = 0.0
    workers_seen: set = field(default_factory=set)
    billing_usd: Optional[float] = None
    released: bool = False

    def estimate(self, sp: Mapping[str, Any]) -> float:
        """Best guess (job execution + one cold start/idle per worker seen); NOT a bound."""
        boot = len(self.workers_seen) * (
            float(sp["cold_start_seconds_est"]) + float(sp["idle_timeout_seconds"])
        )
        return self.price_rate / max(1, self.workers) * (self.exec_seconds + boot) / 3600

    def upper_bound(self, now: float) -> float:
        """Every worker billed for the endpoint's whole life at the reserved rate (+60 s)."""
        end = self.deleted if self.deleted is not None else now
        return self.rate * (max(0.0, end - self.created) + 60) / 3600

    def worst(self, now: float) -> float:
        end = self.deleted if self.deleted is not None else self.until
        return LEDGER_SAFETY * self.rate * (max(0.0, end - self.created) + 60) / 3600


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ServerlessRunner(rmod.Runner):
    """Same job files, records, ledger, receipts and watchdog as pods; work goes to a
    per-run serverless endpoint, a batch of whole world units per job (``sizing``
    ``units_per_job``: ``"auto"`` or a fixed K; absent = 1, one unit per job; see the
    module docstring)."""

    def __init__(
        self,
        job: Mapping[str, Any],
        policy: Mapping[str, Any],
        allowlist: Mapping[str, Mapping[str, str]],
        run_dir: Path,
        *,
        sls_policy: Mapping[str, Any],
        sizing: Mapping[str, Any],
        flavors: Sequence[str],
        registry: Optional[Registry] = None,
        max_wall_minutes: Optional[float] = None,
        spend_cap_usd: Optional[float] = None,
        min_workers: Optional[int] = None,
        **kw: Any,
    ):
        if spend_cap_usd is not None and not float(spend_cap_usd) > 0:
            raise jobspec.JobError("--spend-cap-usd must be > 0")
        if min_workers is not None and int(min_workers) < 1:
            raise jobspec.JobError("min_workers must be >= 1")
        super().__init__(job, policy, allowlist, run_dir, **kw)
        self.sp = sls_policy
        self.spend_cap_usd = None if spend_cap_usd is None else float(spend_cap_usd)
        self.last_spend_check = 0.0
        self.spend_read_failures = 0
        self.spend_last: Dict[str, Any] = {}
        self.spend_tripped = False
        self.spend_trip_reason: Optional[str] = None
        self.min_workers = None if min_workers is None else int(min_workers)
        self.probe_ok_at: Optional[float] = None
        self.capacity: Dict[str, Any] = {}
        self.episode_workers: set = set()  # workers that completed an episode job
        self.wall_minutes = run_wall_minutes(job, max_wall_minutes)
        self.workers = int(sizing["workers"])
        self.vcpu = int(sizing["vcpu_per_worker"])
        self.slots = max(1, min(MAX_JOB_SLOTS, self.vcpu // int(policy["threads_per_episode"])))
        self.fixed_units = parse_units_per_job(sizing.get("units_per_job", 1))
        self.solo: set = set()  # units of a lost batch: from then on they run alone
        self.record_bytes_seen = 0  # largest record returned so far (job-output budget)
        self.batch_sizes: Dict[int, int] = {}  # units per submitted job -> jobs
        self.flavors = list(flavors)
        self.registry = registry or Registry(policy)
        self.rid = runtime_id(policy, sls_policy)
        self.endpoints: Dict[str, Endpoint] = {}
        self.jobs: Dict[str, SlsJob] = {}
        self.ep_counter = 0
        self.volume: Dict[str, Any] = {}
        self.template_id: Optional[str] = None
        self.probe_ok = False
        self.probe_job: Optional[str] = None
        self.probe_worker: Dict[str, Any] = {}
        self.last_billing_check = 0.0
        self.balance_t0: Optional[float] = None
        self.last_balance_check = 0.0
        self.balance_last: Dict[str, Any] = {}
        big = [u for u, keys in self.units.items() if len(keys) > MAX_UNIT_EPISODES]
        if big:
            raise jobspec.JobError(
                f"{len(big)} world units exceed {MAX_UNIT_EPISODES} episodes (a unit runs "
                f"whole in one serverless job), e.g. {big[0]}"
            )

    # ------------------------------------------------------------ naming
    def endpoint_prefix(self) -> str:
        return f"{self.sp['endpoint_prefix']}{self.job['job_id']}--{self.run_dir.name}-"

    # ------------------------------------------------------------ money
    def estimated_cost(self) -> float:
        return sum(e.estimate(self.sp) for e in self.endpoints.values())

    def committed_worst(self) -> float:
        now = self.clock()
        return sum(e.worst(now) for e in self.endpoints.values())

    # ------------------------------------------------------------ preparation
    def prepare_uploads(self, workdir: Path) -> Dict[str, Any]:
        """Nothing is uploaded by a run: verify the commit/checkpoints/runtime are seeded."""
        problems = jobspec.check_commit(self.repo, self.job)
        if problems:
            raise jobspec.JobError("; ".join(problems))
        archive = Path(workdir) / "repo.tar.gz"
        self.repo_sha = jobspec.git_archive(self.repo, self.job["repo_commit"], archive)
        archive.unlink()
        self.ckpt_paths = jobspec.resolve_checkpoints(
            self.job["checkpoints"], self.policy, self.allowlist
        )
        reg = self.registry.read()
        problems = seed_problems(
            reg, self.job["repo_commit"], self.repo_sha, self.job["checkpoints"], self.rid
        )
        if problems:
            raise jobspec.JobError("serverless volume not ready: " + "; ".join(problems))
        self.volume = dict(reg["volume"])
        self.template_id = reg["runtimes"][self.rid]["template_id"]
        return {
            "uploads": "none (code and checkpoints are already on the private volume)",
            "volume": self.volume,
            "runtime_id": self.rid,
            "template_id": self.template_id,
            "repo_sha256": self.repo_sha,
            "checkpoints": sorted(self.job["checkpoints"]),
        }

    # ------------------------------------------------------------ endpoint
    def exec_timeout(self, keys: Sequence[str]) -> float:
        """A job's executionTimeout: 4 x its critical path (ceil(episodes / slots) x the
        longest episode, see :func:`batch_seconds`) + 300 s; one unit: as before batching."""
        return 4 * self.unit_seconds(keys, self.slots) + 300

    def max_exec_timeout(self) -> float:
        """The endpoint's executionTimeout: the longest any job of this run may get (a unit
        alone, or the biggest batch the packing allows)."""
        base = max(self.exec_timeout(keys) for keys in self.units.values())
        if self.fixed_units == 1 or not self.order:
            return base
        eps = [self.episodes[k] for k in self.order]
        return max(
            base,
            endpoint_exec_timeout(
                self.policy, self.sp, eps, self.slots, self.fixed_units, self.record_bytes_seen
            ),
        )

    # ------------------------------------------------------------ worker quota
    def planned_wall_seconds(self, workers: int) -> float:
        """The planner's wall estimate (:func:`wall_estimate`) for the open units on
        ``workers`` workers of this run's size."""
        keys = [k for k in self.order if k not in self.completed and k not in self.failed]
        if not keys:
            return 0.0
        eps = [self.episodes[k] for k in keys]
        jobs = plan_batches(self.policy, self.sp, eps, self.slots, workers, self.fixed_units)
        return wall_estimate(self.sp, jobs, self.slots, workers)

    def quota_free_workers(self) -> int:
        """Workers this run may take at endpoint create. ``run_serverless`` already sized the
        run to the free quota (and waited for it) before the run started; this re-check covers
        another run taking workers in between. RunPod refuses a create whose workersMax would
        push the sum over ALL endpoints past the account quota (10). Free >= the planned
        workers: all of them. Fewer free: take them only if the plan still fits the remaining
        wall (:func:`wall_fits`); otherwise wait (up to quota_wait_seconds, and only while the
        planned workers could still finish in time), then abort cleanly. Read-only (lists
        endpoints); nothing is reserved while waiting."""
        quota = int(self.sp.get("account_worker_quota") or 0)
        if quota <= 0:
            return self.workers
        poll = float(self.sp.get("quota_poll_seconds") or 60)
        t0 = self.clock()
        fill = float(self.sp.get("max_wall_fill") or 1.0)
        give_up = min(
            t0 + float(self.sp.get("quota_wait_seconds") or 0),
            self.deadline - self.planned_wall_seconds(self.workers) / fill,
        )
        announced = False
        while True:
            try:
                free, held = read_quota(self.rp, self.sp, self.sleep)
            except RunPodError as exc:
                raise Abort(f"{exc}; nothing was created") from exc
            free = int(free or 0)
            if free >= self.workers:
                return self.workers
            left = self.deadline - self.clock()
            if free >= 1 and wall_fits(self.sp, self.planned_wall_seconds(free), left):
                self.log(
                    "workers_capped_by_quota",
                    wanted=self.workers,
                    got=free,
                    quota=quota,
                    held_by_other_endpoints=held,
                    planned_wall_minutes=round(self.planned_wall_seconds(free) / 60, 1),
                )
                return free
            msg = (
                f"serverless worker quota {'full' if free < 1 else 'short'}: other endpoints "
                f"hold {sum(held.values())} of the account's {quota} workers ({held}); "
                f"{max(0, free)} free, this run is sized for {self.workers}"
                + ("" if free < 1 else " and fewer would not finish inside its wall")
            )
            if not announced:
                announced = True
                self.log("worker_quota_full", quota=quota, held=held, free=free, until=give_up)
                print(f"waiting: {msg}", file=sys.stderr, flush=True)
            if self.clock() + poll > give_up:
                waited = self.clock() - t0
                tail = (
                    "the run wall leaves no time to wait for the quota"
                    if give_up <= t0
                    else f"waited {waited:.0f} s"
                )
                raise Abort(
                    f"{msg}; {tail}; nothing was created (rerun when they finish, or lower "
                    "their workersMax)"
                )
            self.check_watchdog()
            self.sleep(poll)

    def open_endpoint(self) -> Endpoint:
        """Quota guard, then the ledger reservation and the create. A create RunPod refuses
        for the worker quota (another run took workers in between) re-checks the quota."""
        for attempt in range(QUOTA_CREATE_RETRIES + 1):
            want = self.quota_free_workers()
            try:
                return self._open_endpoint(want)
            except QuotaRefused as exc:
                if attempt >= QUOTA_CREATE_RETRIES:
                    raise Abort(f"endpoint create refused for the worker quota: {exc}") from exc
                self.log("endpoint_quota_retry", attempt=attempt + 1, detail=str(exc)[:200])
                self.sleep(float(self.sp.get("quota_poll_seconds") or 60))
        raise Abort("unreachable")  # pragma: no cover

    def _open_endpoint(self, want: int) -> Endpoint:
        now = self.clock()
        until = self.hard_end
        per_worker = worker_rate(self.sp, self.flavors, self.vcpu)  # list $/hr, floored
        margin = float(self.sp["price_margin"])
        self.ep_counter += 1
        name = f"{self.endpoint_prefix()}{self.ep_counter}"
        key = f"sls:{name}"
        try:
            balance = self.account_balance()
        except RunPodError as exc:
            raise Abort(f"balance unavailable: {exc}") from exc
        why: Optional[str] = "no worker count fits"
        workers = min(self.workers, int(want))
        while workers >= 1:
            rate = workers * per_worker * margin
            until = self.cap_until(now, rate)
            if until - now < 120:
                raise Abort(
                    f"the ${self.spend_cap_usd:.2f} spend cap leaves this endpoint "
                    f"{max(0.0, until - now):.0f} s at its reserved rate (${rate:.3f}/hr)"
                )
            worst = LEDGER_SAFETY * rate * (max(0.0, until - now) + 60) / 3600
            if worst > self.budget - self.committed_worst() + 1e-9:
                why = f"job budget: worst {worst:.3f} > remaining budget"
            else:
                why = self.ledger.reserve_pod(
                    self.run_id, key, rate, until, balance, kind="serverless"
                )
                if why is None:
                    break
            workers -= 1
        if workers < 1:
            raise Abort(f"no serverless reservation fits: {why}")
        if until < self.hard_end:
            self.log(
                "endpoint_horizon_capped",
                until_epoch=round(until, 1),
                minutes=round((until - now) / 60, 1),
                hard_end_minutes=round((self.hard_end - now) / 60, 1),
                cap_usd=self.spend_cap_usd,
            )
        if workers != min(self.workers, int(want)):
            self.log(
                "workers_reduced", wanted=min(self.workers, int(want)), got=workers, reason=why
            )
        ep = Endpoint(
            name,
            key,
            list(self.flavors),
            workers,
            self.vcpu,
            workers * per_worker * margin,
            workers * per_worker,
            now,
            until,
        )
        self.endpoints[name] = ep
        body = endpoint_body(
            self.sp,
            name,
            self.template_id,
            self.volume,
            self.flavors,
            workers,
            self.vcpu,
            min(self.max_exec_timeout(), until - now),
        )
        path = self.run_dir / "endpoints" / f"{name}.request.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(body, indent=1))
        rmod._DEFER["active"] = True
        try:
            out = self.rp.create_endpoint(path, confirm=self.confirm)
        except RunPodError as exc:
            rmod._DEFER["active"] = False
            status = _status(exc)
            self.log("endpoint_create_refused", name=name, detail=str(exc.payload)[:300])
            if isinstance(status, int) and 400 <= status < 500:
                ep.deleted = self.clock()
                self.ledger_call("release_pod", self.run_id, key, 0.0)
                ep.released = True
                self.raise_deferred()
                if quota_refusal(exc):
                    raise QuotaRefused(f"({status}): {str(exc.payload)[:200]}")
                raise Abort(f"endpoint create refused ({status}): {str(exc.payload)[:200]}")
            out = self.find_endpoint_by_name(name)
            if out is None:
                ep.deleted = self.clock()  # proven absent (two empty listings >= 60 s apart)
                self.ledger_call("release_pod", self.run_id, key, 0.0)
                ep.released = True
                self.raise_deferred()
                if quota_refusal(exc):  # RunPod sends this one as HTTP 500 (live 2026-10-04)
                    raise QuotaRefused(f"({status}): {str(exc.payload)[:200]}")
                raise Abort("endpoint create failed (no endpoint exists)")
        except BaseException:
            rmod._DEFER["active"] = False
            raise
        rmod._DEFER["active"] = False
        if not isinstance(out, dict) or not out.get("id"):
            out = self.find_endpoint_by_name(name) or {}
            if not out.get("id"):
                ep.deleted = self.clock()  # proven absent (two empty listings >= 60 s apart)
                self.ledger_call("release_pod", self.run_id, key, 0.0)
                ep.released = True
                self.raise_deferred()
                raise Abort("endpoint create returned no id and no endpoint exists")
        ep.id = str(out["id"])
        (self.run_dir / "endpoints" / f"{name}.response.json").write_text(
            json.dumps(
                {
                    "id": ep.id,
                    "name": name,
                    "rpf_until_epoch": until,
                    "flavors": self.flavors,
                    "workersMax": workers,
                    "vcpuCount": self.vcpu,
                },
                indent=1,
            )
        )
        self.ledger_call("annotate", self.run_id, key, endpoint_id=ep.id)
        self.log(
            "endpoint_created",
            endpoint=ep.id,
            name=name,
            flavors=self.flavors,
            workers=workers,
            vcpu=self.vcpu,
            reserved_usd_per_hr=round(ep.rate, 4),
            committed_worst=round(self.committed_worst(), 4),
        )
        self.raise_deferred()
        return ep

    def find_endpoint_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """A create with an unknown outcome: found, or absent in two listings >= 60 s apart."""
        empty_since: Optional[float] = None
        for _ in range(30):
            try:
                rows = self.rp.list_endpoints()
            except RunPodError:
                self.sleep(10)
                continue
            for e in rows:
                if str(e.get("name", "")).split(" ")[0] == name:
                    return e
            now = self.clock()
            if empty_since is not None and now - empty_since >= 60:
                return None
            empty_since = empty_since if empty_since is not None else now
            self.sleep(30)
        raise Abort(f"cannot tell whether endpoint {name} exists (listing keeps failing)")

    def persist_jobs(self) -> None:
        """Open job ids per endpoint, so the watchdog can cancel them if this process dies."""
        out: Dict[str, List[str]] = {}
        for j in self.jobs.values():
            ep = self.endpoints[j.endpoint]
            if ep.id:
                out.setdefault(ep.id, []).append(j.id)
        d = self.run_dir / "endpoints"
        d.mkdir(exist_ok=True)
        tmp = d / ".jobs.json.tmp"
        tmp.write_text(json.dumps(out, sort_keys=True))
        os.replace(tmp, d / "jobs.json")

    def close_endpoint(self, ep: Endpoint, why: str) -> bool:
        if ep.deleted is not None:
            return True
        open_ids = [j.id for j in self.jobs.values() if j.endpoint == ep.name]
        ok = True
        if ep.id:
            ok = teardown_endpoint(
                self.rp,
                ep.id,
                open_ids,
                lambda m: self.log("teardown", detail=m),
                self.sleep,
                self.clock,
            )
        if ok:
            ep.deleted = self.clock()
            self.log(
                "endpoint_deleted", endpoint=ep.id, why=why, est_cost=round(ep.estimate(self.sp), 5)
            )
            for jid in open_ids:
                self.jobs.pop(jid, None)
            self.persist_jobs()
        else:
            print(
                f"!!! ENDPOINT {ep.id} NOT CONFIRMED DELETED; the watchdog keeps trying; "
                f"manual: serverless.py endpoint-cleanup --job-id {self.job['job_id']} "
                "--confirm",
                file=sys.stderr,
                flush=True,
            )
            self.log("endpoint_delete_unconfirmed", endpoint=ep.id)
        return ok

    # ------------------------------------------------------------ jobs
    def base_input(self, op: str) -> Dict[str, Any]:
        return {
            "op": op,
            "runtime_id": self.rid,
            "commit": self.job["repo_commit"],
            "repo_sha256": self.repo_sha,
            "checkpoints": sorted(self.job["checkpoints"]),
        }

    def submit(
        self,
        ep: Endpoint,
        op: str,
        unit: Optional[str] = None,
        units: Optional[Sequence[str]] = None,
    ) -> bool:
        """Submit a probe, or one job carrying ``units`` (whole world units; ``unit`` = a
        one-unit job, exactly the pre-batching input). A batch's per-episode timeout is
        (executionTimeout - 60 s) / waves, so ceil(episodes / slots) waves of capped
        episodes end inside the job's executionTimeout: a hung episode costs its own unit,
        never the batch."""
        now = self.clock()
        units = list(units) if units else ([unit] if unit else [])
        keys = [k for u in units for k in self.unit_keys(u)]
        timeout = self.exec_timeout(keys) if keys else 600.0
        timeout = min(timeout, min(self.hard_end, ep.until) - now - 60)
        if timeout < 30 or any(not self.unit_keys(u) for u in units):
            return False
        per_episode = max(30.0, timeout - 60)  # inside RunPod's limit
        if len(units) > 1:
            per_episode = max(30.0, (timeout - 60) / math.ceil(len(keys) / self.slots))
        inp = self.base_input(op)
        if op == "episodes":
            inp.update(
                {
                    "job_id": self.job["job_id"],
                    "provider": f"runpod-serverless:{'/'.join(ep.flavors)}",
                    "slots": self.slots,
                    "timeout_seconds": per_episode,
                    "deadline_epoch": self.deadline,
                    "require_cpu_model": None,  # per-world: any model, one worker per unit
                    "numerics_env": dict(self.numerics),
                    "episodes": [{"key": k, "spec": self.episodes[k]} for k in keys],
                }
            )
        body = {
            "input": inp,
            "policy": {
                "executionTimeout": int(max(5.0, timeout) * 1000),
                "ttl": int(max(10.0, self.deadline - now) * 1000),
            },
        }
        try:
            out = self.rp.sls(ep.id, "run", body=body, confirm=True)
        except RunPodError as exc:
            self.log("submit_failed", endpoint=ep.id, detail=str(exc)[:200])
            return False
        if not isinstance(out, dict) or not out.get("id"):
            self.log("submit_no_id", detail=str(out)[:200])
            return False
        jid = str(out["id"])
        for u in units:
            self.take_unit(u, f"sls:{jid}")
        one = units[0] if len(units) == 1 else None
        self.jobs[jid] = SlsJob(jid, ep.name, op, one, list(keys), now, timeout, units=units)
        if op == "probe":
            self.probe_job = jid
        if units:
            self.batch_sizes[len(units)] = self.batch_sizes.get(len(units), 0) + 1
        self.persist_jobs()
        if len(units) > 1:
            self.log("submitted", job=jid, op=op, units=units, keys=len(keys))
        else:
            self.log("submitted", job=jid, op=op, unit=one, keys=len(keys))
        return True

    def save_failure(self, job: SlsJob, info: Any) -> None:
        d = self.run_dir / "failures"
        d.mkdir(exist_ok=True)
        (d / f"{job.id}.json").write_text(json.dumps(info, indent=1, default=str)[:200000])

    def poll(self) -> None:
        if not self.jobs:
            return
        jobs = list(self.jobs.values())

        def one(j: SlsJob):
            ep = self.endpoints[j.endpoint]
            try:
                return j, self.rp.sls(ep.id, "status", j.id), None
            except RunPodError as exc:
                return j, None, exc

        with concurrent.futures.ThreadPoolExecutor(max(1, self.probe_workers)) as pool:
            results = list(pool.map(one, jobs))
        for j, st, exc in results:
            if j.id not in self.jobs:
                continue
            if exc is not None:
                j.errors += 1
                if _status(exc) == 404 or j.errors >= 20:
                    self.cancel_quietly(j)
                    self.drop_job(j)
                    self.save_failure(j, {"status_error": str(exc)[:500]})
                    self.on_lost(j, "status unavailable")
                continue
            j.errors = 0
            self.on_status(j, st if isinstance(st, dict) else {})
        self.persist_jobs()

    def drop_job(self, j: SlsJob) -> None:
        self.jobs.pop(j.id, None)
        if self.probe_job == j.id:
            self.probe_job = None

    def on_lost(self, j: SlsJob, why: str) -> None:
        """Nothing of the job came back: every unit it carried restarts whole on one worker.
        A lost one-unit job costs that unit an attempt (as before batching). A lost BATCH
        cannot be pinned on one unit, so each of its units gets its one free re-dispatch
        (``requeue_unit(penalize=False)``; a unit that already used it is charged) and then
        runs alone, where a further loss is attributable and charged as for K=1: a batch-mate
        never uses up another unit's attempts."""
        batch = len(j.units) > 1
        for unit in j.units:
            self.requeue_unit(unit, why, penalize=not batch)  # whole world, one worker
        if batch:
            self.solo.update(j.units)
            self.log("batch_lost", job=j.id, units=j.units, why=why)

    def on_status(self, j: SlsJob, st: Mapping[str, Any]) -> None:
        status = str(st.get("status") or "")
        j.status = status
        now = self.clock()
        if status == "IN_PROGRESS" and j.started is None:
            j.started = now
        if status in ("IN_QUEUE", "IN_PROGRESS", ""):
            if j.started and now - j.started > j.timeout_s + 600:  # should have timed out
                self.drop_job(j)
                self.cancel_quietly(j)
                self.on_lost(j, "job overran its execution timeout")
            return
        self.drop_job(j)
        ep = self.endpoints[j.endpoint]
        ep.exec_seconds += float(st.get("executionTime") or 0) / 1000.0
        if st.get("workerId"):
            ep.workers_seen.add(str(st["workerId"]))
            if j.op == "episodes":
                self.episode_workers.add(str(st["workerId"]))
        out = st.get("output")
        if status != "COMPLETED" or not isinstance(out, dict):
            self.save_failure(j, dict(st))
            if j.op == "probe":
                raise Abort(f"probe job {status}: {str(st.get('error'))[:300]}")
            self.on_lost(j, f"job {status or 'without output'}")
            return
        worker = dict(out.get("worker") or {})
        if out.get("refused"):
            self.save_failure(j, dict(st))
            if j.op == "probe":
                raise Abort(f"probe refused: {out['refused']}")
            self.on_lost(j, f"refused: {str(out['refused'])[:80]}")
            return
        if j.op == "probe":
            self.on_probe(worker)
            return
        winfo = {
            "isa_flags": list(worker.get("isa_flags") or []),
            "worker_id": worker.get("worker_id") or st.get("workerId"),
            "backend": "serverless",
        }
        results = {r.get("key"): r for r in out.get("results") or [] if isinstance(r, dict)}
        unknown = set(results) - set(j.keys)
        if unknown:
            raise Abort(f"job {j.id} returned unknown records {sorted(unknown)[:3]}")
        bad: List[str] = []
        requeued: List[str] = []
        for unit in j.units:  # each unit publishes only when all its records are good
            unit_bad = []
            for key in [k for k in j.keys if platform_rule.unit_of_key(k) == unit]:
                r = results.get(key)
                if not r or not r.get("ok"):
                    unit_bad.append(key)
                    continue
                data = str(r["record"]).encode("utf-8")
                if hashlib.sha256(data).hexdigest() != r.get("sha256"):
                    unit_bad.append(key)
                    continue
                self.record_bytes_seen = max(self.record_bytes_seen, len(data))
                self.accept_record(key, data, source=f"sls:{j.id}", worker=winfo)
            if unit_bad:
                bad += unit_bad
                requeued.append(unit)
        if bad:
            self.save_failure(j, {"bad": bad, "results": [results.get(k) for k in bad]})
            for unit in requeued:
                self.requeue_unit(unit, "episode error on worker")
            if len(j.units) > 1:
                # its retry runs alone (as for K=1), so a batch-mate (e.g. one that starves
                # the worker's memory) can never cost it its last attempt
                self.solo.update(requeued)
        fields: Dict[str, Any] = {"unit": j.unit}
        if len(j.units) > 1:
            fields = {"units": len(j.units), "units_requeued": requeued}
        self.log(
            "collected",
            job=j.id,
            **fields,
            ok=len(j.keys) - len(bad),
            bad=len(bad),
            completed=len(self.completed),
            of=len(self.order),
        )

    def on_probe(self, worker: Mapping[str, Any]) -> None:
        if worker.get("runtime_id") != self.rid:
            raise Abort(f"worker runtime {worker.get('runtime_id')} != {self.rid}")
        if worker.get("handler_sha256") != handler_sha256():
            raise Abort("worker handler bytes differ from this runner's sls_handler.py")
        self.probe_ok = True
        self.probe_ok_at = self.clock()
        self.probe_worker = dict(worker)
        self.log("probe_ok", worker=worker)

    def cancel_quietly(self, j: SlsJob) -> None:
        try:
            self.rp.sls(self.endpoints[j.endpoint].id, "cancel", j.id, confirm=True)
        except RunPodError:
            pass

    def next_batch(self, ep: Endpoint) -> List[str]:
        """The next job's whole units in dispatch order (requeued units first): K =
        units_cap(pending units, workers, fixed K); auto fills one wave (<= slots episodes);
        never over the handler's 64 episodes or the job-output budget; a unit of a lost
        batch, or one whose episodes failed in a batch, runs alone. K=1: the next pending
        unit, as before batching."""
        units = [(u, len(self.unit_keys(u))) for u in self.pending_units()]
        units = [(u, n) for u, n in units if n]
        if not units:
            return []
        if self.fixed_units == 1:
            return [units[0][0]]
        k = units_cap(len(units), ep.workers, self.fixed_units)
        cap = job_episode_cap(self.sp, self.slots, self.fixed_units, self.record_bytes_seen)
        return pack_batch(units, k, cap, self.solo)

    def fill(self, ep: Endpoint) -> None:
        cap = max(1, math.ceil(ep.workers * float(self.sp["inflight_jobs_per_worker"])))
        while len([j for j in self.jobs.values() if j.op == "episodes"]) < cap:
            self.accrual_guard()  # a submit can block; never submit past the cap
            batch = self.next_batch(ep)
            if not batch or not self.submit(ep, "episodes", units=batch):
                return

    def billing_guard(self, ep: Endpoint) -> None:
        """Every 10 min: what RunPod billed this endpoint must stay inside its reserved rate
        (the policy prices are not readable from the API)."""
        now = self.clock()
        if now - self.last_billing_check < 600 or not ep.id:
            return
        self.last_billing_check = now
        try:
            billed = self.rp.endpoint_billing(ep.id, iso(ep.created - 3600), iso(now + 3600))
        except (RunPodError, ValueError, TypeError) as exc:
            self.log("billing_check_failed", detail=str(exc)[:120])
            return
        allowed = ep.rate * (now - ep.created + 120) / 3600
        self.log("billing_check", billed=billed, allowed=round(allowed, 4))
        if billed > allowed + 0.01:
            raise Abort(
                f"billing {billed:.4f} exceeds the reserved rate ({allowed:.4f}): the serverless "
                "prices in serverless_policy.json are too low"
            )

    def ledger_allowance(self, t0: float, now: float) -> float:
        """What every runner reservation in the shared ledger (this run's and any other run's,
        pods or serverless) may have spent in [t0, now] at its RESERVED rate."""
        total = 0.0
        with self.ledger.locked(write=False) as state:
            for run in state["runs"].values():
                for pod in run["pods"].values():
                    start = max(t0, float(pod.get("created") or now))
                    end = min(now, float(pod.get("until") or now))
                    if pod.get("deleted") is not None:
                        end = min(end, float(pod["deleted"]) + 60)
                    if end > start:
                        total += float(pod.get("rate") or 0.0) * (end - start) / 3600
        return total

    def balance_check(self) -> Dict[str, Any]:
        """Account balance drop since this run started vs :meth:`ledger_allowance` (+ slack)."""
        now = self.clock()
        bal = float(self.rp.balance())
        allowed = self.ledger_allowance(float(self.balance_t0 or now), now)
        allowed += float(self.sp.get("balance_guard_slack_usd") or 0.0)
        drop = float(self.balance_start or bal) - bal
        self.balance_last = {
            "balance": round(bal, 4),
            "drop": round(drop, 4),
            "allowed": round(allowed, 4),
            "exceeded": drop > allowed,
        }
        return self.balance_last

    def balance_guard(self) -> None:
        """Every ``balance_guard_seconds``: the account balance must not fall faster than the
        ledger's reservations allow. /billing/endpoints reads $0 while an endpoint lives (seen
        live 2026-10-04: two runs billed 5x their reservation while the billing guard read
        0), so the balance is the in-run check that a size's price is not higher than
        serverless_policy.json reserves. Account-wide: spend outside the runner counts too."""
        every = float(self.sp.get("balance_guard_seconds") or 0)
        now = self.clock()
        if every <= 0 or self.balance_t0 is None or now - self.last_balance_check < every:
            return
        self.last_balance_check = now
        try:
            out = self.balance_check()
        except (RunPodError, ValueError, TypeError, KeyError) as exc:
            self.log("balance_check_failed", detail=str(exc)[:120])
            return
        self.log("balance_check", **out)
        if out["exceeded"]:
            raise Abort(
                f"the account balance fell ${out['drop']:.3f} since this run started, more than "
                f"every runner reservation allows at its reserved rate (${out['allowed']:.3f}): "
                "serverless_policy.json under-prices this worker size (or something outside "
                "the runner is spending); re-price before another run"
            )

    def accrued_upper(self, now: float) -> float:
        """Reserved-rate accrual of this run: every worker of every endpoint billed from its
        create to ``now`` + :data:`SPEND_CAP_LOOKAHEAD_SECONDS` (to its delete once deleted)
        at the reserved rate (:meth:`Endpoint.upper_bound`, +60 s). No API, no lag."""
        return sum(
            e.upper_bound(now + SPEND_CAP_LOOKAHEAD_SECONDS) for e in self.endpoints.values()
        )

    def cap_until(self, now: float, rate: float) -> float:
        """Horizon of an endpoint created at ``now`` with reserved ``rate``: ``hard_end``, or
        for a capped run the earlier time at which its reserved-rate accrual plus what the
        run's other endpoints can accrue (to their delete, else their own horizon) comes
        within ``SPEND_CAP_HORIZON_MARGIN_SECONDS`` of the cap. The watchdog deletes the
        endpoint at that horizon (+ its grace) without the runner."""
        if self.spend_cap_usd is None or rate <= 0:
            return self.hard_end
        others = sum(
            e.upper_bound(e.deleted if e.deleted is not None else e.until)
            for e in self.endpoints.values()
        )
        left = self.spend_cap_usd - others
        horizon = now + left * 3600.0 / rate - SPEND_CAP_HORIZON_MARGIN_SECONDS
        return min(self.hard_end, horizon)

    def _trip(self, why: str, cause: Optional[BaseException] = None) -> None:
        self.spend_tripped = True
        self.spend_trip_reason = why
        raise Abort(f"real-spend hard stop: {why}") from cause

    def accrual_guard(self) -> float:
        """The API-free half of :meth:`spend_guard`: trip once the reserved-rate accrual
        (looking ``SPEND_CAP_LOOKAHEAD_SECONDS`` ahead) reaches the cap. Cheap, so it runs
        between the loop's API calls and before every submission."""
        if self.spend_cap_usd is None:
            return 0.0
        cap = self.spend_cap_usd
        accrued = self.accrued_upper(self.clock())
        self.spend_last["accrued_reserved_usd"] = round(accrued, 4)
        if accrued >= cap - 1e-9:
            self.log("spend_check", accrued_reserved_usd=round(accrued, 4), cap=cap)
            self._trip(
                f"the reserved-rate accrual of this run's endpoint(s) reached ${accrued:.3f} "
                f"(every worker since create + {SPEND_CAP_LOOKAHEAD_SECONDS:.0f} s; cap "
                f"${cap:.2f}); stopping and deleting the endpoint"
            )
        return accrued

    def spend_guard(self) -> None:
        """Real-spend hard stop (``spend_cap_usd``, see the module docstring): abort once the
        larger of the reserved-rate accrual (every loop) and the account balance drop since
        this run started (every ``SPEND_CAP_CHECK_SECONDS``) reaches the cap. The run's exit
        path cancels jobs, purges the queue, scales the endpoint to 0 and deletes it.
        ``SPEND_CAP_READ_FAILURES`` unreadable balances in a row abort too."""
        if self.spend_cap_usd is None:
            return
        cap = self.spend_cap_usd
        now = self.clock()
        accrued = self.accrual_guard()
        if self.balance_start is None:
            return
        if self.last_spend_check and now - self.last_spend_check < SPEND_CAP_CHECK_SECONDS:
            return
        self.last_spend_check = now
        try:
            bal = float(self.rp.balance())
        except (RunPodError, ValueError, TypeError, KeyError) as exc:
            self.spend_read_failures += 1
            self.log("spend_check_failed", failures=self.spend_read_failures, detail=str(exc)[:120])
            if self.spend_read_failures >= SPEND_CAP_READ_FAILURES:
                self._trip(
                    f"the account balance was unreadable {self.spend_read_failures} times in a "
                    f"row (the ${cap:.2f} cap cannot be enforced)",
                    exc,
                )
            return
        self.spend_read_failures = 0
        drop = float(self.balance_start) - bal
        self.spend_last = {
            "balance": round(bal, 4),
            "drop": round(drop, 4),
            "accrued_reserved_usd": round(accrued, 4),
            "spent_estimate_usd": round(max(drop, accrued), 4),
            "cap": cap,
            "utc": rmod.utc_now(),
        }
        self.log("spend_check", **self.spend_last)
        if drop >= cap - 1e-9:
            self._trip(
                f"the account balance fell ${drop:.3f} since this run started (cap "
                f"${cap:.2f}); stopping and deleting the endpoint"
            )

    def spend_summary(self) -> Dict[str, Any]:
        return {
            "cap_usd": self.spend_cap_usd,
            "tripped": self.spend_tripped,
            "trip_reason": self.spend_trip_reason,
            "last_check": dict(self.spend_last),
            "accrued_reserved_usd_final": (
                round(self.accrued_upper(self.clock()), 5) if self.endpoints else 0.0
            ),
            "check_seconds": SPEND_CAP_CHECK_SECONDS,
            "lookahead_seconds": SPEND_CAP_LOOKAHEAD_SECONDS,
            "rule": "abort (cancel, purge, scale to 0, delete) once max(reserved-rate accrual of "
            "every worker since endpoint create + lookahead, balance_start - balance) >= cap, "
            "or after repeated unreadable balances; the balance lags billing ~1 h, so the cap "
            "holds at the reserved rates (a higher price shows only in the balance later)",
        }

    def capacity_guard(self, ep: Endpoint) -> None:
        """Once, ``capacity_check_seconds`` (default 2 cold starts) after the probe: episode
        jobs that waited a whole cold start IN_QUEUE while fewer workers run than the
        endpoint has = partial capacity. Abort when the running workers are fewer than
        ``min_workers`` or the open units no longer fit the remaining wall on them."""
        if self.capacity or self.probe_ok_at is None:
            return
        cold = float(self.sp["cold_start_seconds_est"])
        wait = float(self.sp.get("capacity_check_seconds") or 2 * cold)
        now = self.clock()
        if now - self.probe_ok_at < wait:
            return
        eps = [j for j in self.jobs.values() if j.op == "episodes"]
        running = sum(1 for j in eps if j.status == "IN_PROGRESS")
        stale = sum(1 for j in eps if j.status in ("IN_QUEUE", "") and now - j.submitted >= cold)
        active = max(running, len(self.episode_workers))
        need = self.min_workers or 1
        left = self.deadline - now
        planned = self.planned_wall_seconds(max(1, active))
        self.capacity = {
            "checked_utc": rmod.utc_now(),
            "endpoint_workers": ep.workers,
            "running": running,
            "workers_completed_jobs": len(self.episode_workers),
            "stale_queued_jobs": stale,
            "min_workers": self.min_workers,
            "replanned_wall_minutes": round(planned / 60, 1),
            "remaining_minutes": round(left / 60, 1),
        }
        self.log("capacity_check", **self.capacity)
        if not stale or active >= ep.workers:
            self.capacity["verdict"] = "ok"
            return
        short = active < need
        if short or not wall_fits(self.sp, planned, left):
            self.capacity["verdict"] = "abort"
            raise Abort(
                f"partial capacity: {active} of {ep.workers} workers running after "
                f"{wait:.0f} s, {stale} job(s) queued a whole cold start"
                + (
                    f", fewer than the {need} the plan needs"
                    if short
                    else f"; the open units need {planned / 60:.1f} min on them, more than "
                    f"the remaining {left / 60:.1f} min allow"
                )
                + " (stopping instead of queueing to the deadline)"
            )
        self.capacity["verdict"] = "ok (fewer workers, still fits)"

    # ------------------------------------------------------------ main loop
    def loop(self) -> None:
        if not self.order:
            self.stop_reason = "nothing to run (every unit already complete)"
            return
        ep = self.open_endpoint()
        if self.min_workers and ep.workers < self.min_workers:
            raise Abort(
                f"the endpoint got {ep.workers} workers, fewer than the {self.min_workers} the "
                "plan needs (quota or budget); stopping before any job"
            )
        poll_s = float(self.sp["poll_seconds"])
        while True:
            now = self.clock()
            if len(self.completed) + len(self.failed) == len(self.order):
                self.stop_reason = "all episodes finished"
                return
            if now >= self.deadline:
                self.stop_reason = "max wall time reached"
                return
            self.accrual_guard()
            self.check_watchdog()
            self.try_legacy_lock()
            if now - self.last_reconcile >= 300:
                self.last_reconcile = now
                try:
                    out = self.ledger.reconcile(self.rp)
                    if out["released"] or out["deleted_overdue_dead_run_pods"]:
                        self.log("ledger_reconciled", **out)
                except (RunPodError, OSError, ValueError, KeyError) as exc:
                    self.log("ledger_reconcile_failed", detail=str(exc)[:160])
            self.accrual_guard()
            self.poll()
            self.accrual_guard()
            self.billing_guard(ep)
            self.accrual_guard()
            self.balance_guard()
            self.spend_guard()
            if not self.probe_ok:
                probe = self.jobs.get(self.probe_job) if self.probe_job else None
                if probe is None:
                    self.submit(ep, "probe")
                elif probe.status == "IN_QUEUE" and now - ep.created > float(
                    self.sp["startup_deadline_seconds"]
                ):
                    self.stop_reason = "no serverless worker started (capacity)"
                    self.log("no_worker_started", flavors=ep.flavors)
                    return
            else:
                self.fill(ep)
                self.capacity_guard(ep)
            if self.committed_worst() > self.budget + 1e-6:
                raise Abort("committed worst case exceeds the budget")
            self.write_state()
            self.sleep(poll_s)

    def release(self, ep: Endpoint, billing: Optional[float] = None) -> None:
        """Ledger cost = an upper bound (every worker for the endpoint's whole life at the
        reserved rate); ``SharedLedger.settle_serverless`` lowers it from final billing."""
        if ep.released or ep.deleted is None:
            return  # an unconfirmed endpoint keeps its full reservation until its horizon
        upper = max(ep.upper_bound(ep.deleted), ep.estimate(self.sp))
        self.ledger_call("release_pod", self.run_id, ep.key, upper)
        self.ledger_call(
            "annotate",
            self.run_id,
            ep.key,
            settle={
                "endpoint_id": ep.id,
                "start": ep.created,
                "end": ep.deleted,
                "estimate": round(ep.estimate(self.sp), 6),
                "upper": upper,
                "billing_at_finish": billing,
            },
        )
        ep.released = True

    def teardown_all(self) -> List[Dict[str, Any]]:
        for ep in list(self.endpoints.values()):
            if ep.deleted is None and ep.id:
                self.close_endpoint(ep, "run exit")
        # a create with an unknown outcome or a failed DELETE: sweep this run's prefix
        try:
            left = sweep_endpoints(
                self.rp,
                self.endpoint_prefix(),
                self.run_dir,
                lambda m: self.log("sweep", detail=m),
                self.sleep,
                self.clock,
                give_up_seconds=600,
            )
        except Exception as exc:  # noqa: BLE001 - the watchdog retries
            left = [f"sweep error: {exc!r}"[:200]]
        if not left:  # confirmed: no endpoint of this run exists any more
            for ep in self.endpoints.values():
                if ep.deleted is None:
                    ep.deleted = self.clock()
            self.jobs.clear()
            self.persist_jobs()
        out = [{"id": i} for i in left]
        out += [
            {"id": e.id, "unconfirmed": True}
            for e in self.endpoints.values()
            if e.deleted is None and e.id not in left
        ]
        if out:
            self.log("cleanup_incomplete", leftovers=out)
        return out

    def write_state(self) -> None:
        state = {
            "backend": "serverless",
            "job_id": self.job["job_id"],
            "updated_utc": rmod.utc_now(),
            "deadline_epoch": self.deadline,
            "episodes": len(self.order),
            "units": len(self.units),
            "completed": len(self.completed),
            "pending": len(self.pending),
            "failed": self.failed,
            "jobs_open": len(self.jobs),
            "batching": self.batching_summary(),
            "endpoints": [self.ep_public(e) for e in self.endpoints.values()],
            "estimated_cost_usd": round(self.estimated_cost(), 4),
            "committed_worst_usd": round(self.committed_worst(), 4),
            "budget_usd": self.budget,
            "stop_reason": self.stop_reason,
            "runner_pid": os.getpid(),
        }
        tmp = self.run_dir / ".state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        os.replace(tmp, self.run_dir / "state.json")

    def batching_summary(self) -> Dict[str, Any]:
        return {
            "units_per_job": "auto" if self.fixed_units is None else self.fixed_units,
            "slots_per_worker": self.slots,
            "jobs_by_units_per_job": {str(k): v for k, v in sorted(self.batch_sizes.items())},
            "solo_units": len(self.solo),
            "largest_record_bytes": self.record_bytes_seen,
        }

    def ep_public(self, e: Endpoint) -> Dict[str, Any]:
        return {
            "id": e.id,
            "name": e.name,
            "flavors": e.flavors,
            "workers_max": e.workers,
            "vcpu_per_worker": e.vcpu,
            "reserved_usd_per_hr": round(e.rate, 4),
            "created": e.created,
            "deleted": e.deleted,
            "exec_seconds": round(e.exec_seconds, 1),
            "workers_seen": len(e.workers_seen),
            "est_cost_usd": round(e.estimate(self.sp), 5),
            "upper_bound_usd": round(e.upper_bound(e.deleted or self.clock()), 5),
            "billing_usd": e.billing_usd,
        }

    def run(self) -> int:
        if not self.confirm:
            raise jobspec.JobError("run needs --confirm")
        self.start = self.clock()
        self.deadline = self.start + 60.0 * self.wall_minutes
        self.hard_end = self.deadline + float(self.policy["watchdog_grace_seconds"]) + 300.0
        if self.run_dir.exists():
            raise jobspec.JobError(f"run dir {self.run_dir} already exists")
        self.try_legacy_lock()
        try:
            totals = self.ledger.register_run(
                self.run_id, self.job["job_id"], self.run_id, self.budget, os.getpid()
            )
        except DuplicateRun as exc:
            print(f"refusing: {exc}", file=sys.stderr)
            self.stop_reason = f"duplicate: {exc}"
            return rmod.EXIT_DUPLICATE
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "job.json").write_text(json.dumps(self.job, indent=1, sort_keys=True))
        self.events = (self.run_dir / "events.jsonl").open("x")
        self.log("account_ledger", **totals)
        workdir = Path(tempfile.mkdtemp(prefix="rpf-sls-"))
        leftovers: List[Dict[str, Any]] = [{"unknown": True}]
        old_handlers = rmod.install_signal_handlers()
        code, awake = 1, None
        try:
            self.tls_preflight()
            manifest = self.prepare_uploads(workdir)
            self.balance_start = self.rp.balance()
            self.balance_t0 = self.clock()
            if self.balance_start - float(self.policy["global_floor_usd"]) <= 0:
                raise Abort(f"balance {self.balance_start:.2f} is at or below the floor")
            plan = {
                "backend": "serverless",
                "seeded": manifest,
                "workers": self.workers,
                "vcpu_per_worker": self.vcpu,
                "units_per_job": "auto" if self.fixed_units is None else self.fixed_units,
                "max_wall_minutes": self.wall_minutes,
                "flavors": self.flavors,
                "balance_start": self.balance_start,
                "budget_usd_hard_cap": self.budget,
                "spend_cap_usd": self.spend_cap_usd,
                "min_workers": self.min_workers,
            }
            (self.run_dir / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True))
            self.watchdog = self.spawn_watchdog(self)
            self.check_watchdog(startup=True)
            self.log(
                "watchdog_armed",
                fires_at_epoch=self.deadline + float(self.policy["watchdog_grace_seconds"]),
            )
            awake = rmod.keep_awake(getattr(self.watchdog, "pid", None))
            self.loop()
            code = 0 if len(self.completed) == len(self.order) else 4
        except Abort as exc:
            self.stop_reason = f"abort: {exc}"
            self.log("abort", reason=str(exc))
            code = 3
        except KeyboardInterrupt:
            self.stop_reason = "interrupted (signal)"
            self.log("interrupted")
            code = 130
        finally:
            rmod.ignore_signals()
            try:
                leftovers = self.teardown_all() if self.endpoints else []
                shutil.rmtree(workdir, ignore_errors=True)
                self.finish(leftovers, code)
                self.ledger_call(
                    "finish_run",
                    self.run_id,
                    success=(code == 0 and not leftovers),
                    episodes_complete=len(self.completed) == len(self.order),
                )
                if self.legacy_lock is not None:
                    self.legacy_lock.close()
            finally:
                if awake is not None:
                    awake.terminate()
                rmod.restore_signal_handlers(old_handlers)
        return code if not leftovers else 5

    def finish(self, leftovers: List[Dict[str, Any]], code: int) -> None:
        balance_end = None
        self.sleep(60)  # let per-second billing settle
        try:
            balance_end = self.rp.balance()
        except RunPodError:
            pass
        price_check: Optional[Dict[str, Any]] = None
        if balance_end is not None and self.balance_start is not None and self.balance_t0:
            # before release: the ledger still holds this run's rows at the reserved rate
            allowed = self.ledger_allowance(self.balance_t0, self.clock())
            allowed += float(self.sp.get("balance_guard_slack_usd") or 0.0)
            drop = float(self.balance_start) - float(balance_end)
            price_check = {
                "balance_drop": round(drop, 5),
                "allowed_at_reserved_rates": round(allowed, 5),
                "exceeded": drop > allowed,
            }
            if drop > allowed:
                self.log("price_check_exceeded", **price_check)
                print(
                    f"!!! the account balance fell ${drop:.3f} during this run, more than the "
                    f"runner's reservations allow (${allowed:.3f}): re-price "
                    "serverless_policy.json before another run",
                    file=sys.stderr,
                    flush=True,
                )
        end_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for ep in self.endpoints.values():
            if ep.id:
                start_iso = datetime.fromtimestamp(ep.created - 3600, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                try:
                    ep.billing_usd = self.rp.endpoint_billing(ep.id, start_iso, end_iso)
                except (RunPodError, ValueError, TypeError):
                    ep.billing_usd = None
            self.release(ep, ep.billing_usd)
        receipt = {
            "schema": rmod.RECEIPT_SCHEMA,
            "backend": "serverless",
            "job_id": self.job["job_id"],
            "run_dir": str(self.run_dir),
            "exit_code": code,
            "stop_reason": self.stop_reason,
            "episodes": len(self.order),
            "completed": len(self.completed),
            "failed": self.failed,
            **self.unit_summary(),
            "probe_worker": self.probe_worker,
            "runtime_id": self.rid,
            "batching": self.batching_summary(),
            "endpoints": [self.ep_public(e) for e in self.endpoints.values()],
            "estimated_cost_usd": round(self.estimated_cost(), 5),
            "billing_usd": round(sum(e.billing_usd or 0 for e in self.endpoints.values()), 5),
            "ledger_cost_usd_upper_bound": round(
                sum(e.upper_bound(e.deleted or self.clock()) for e in self.endpoints.values()), 5
            ),
            "balance_start": self.balance_start,
            "balance_end": balance_end,
            "balance_guard": price_check,
            "spend_cap": self.spend_summary(),
            "capacity_check": dict(self.capacity),
            "actual_cost_usd_balance_delta": (
                None
                if balance_end is None or self.balance_start is None
                else round(self.balance_start - balance_end, 5)
            ),
            "cost_note": "the ledger records the upper bound (all workers x endpoint life x "
            "reserved rate) and lowers it from /billing/endpoints once hour buckets are final "
            "(SharedLedger.settle_serverless); the balance delta is account-wide",
            "final_endpoints_runner_owned": leftovers,
            "final_get_pods_runner_owned": [],
            "finished_utc": rmod.utc_now(),
        }
        (self.run_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
        self.log(
            "actual_spend",
            estimated=receipt["estimated_cost_usd"],
            billing=receipt["billing_usd"],
            balance_delta=receipt["actual_cost_usd_balance_delta"],
            leftover_endpoints=len(leftovers),
        )
        self.write_state()
        if self.events is not None:
            self.events.close()
            self.events = None


# ---------------------------------------------------------------- seeder


class SeedRunner(rmod.Runner):
    """One short-lived cpu5c-2 pod with the volume mounted: upload the commit archive, the
    allow-listed checkpoints and the handler, build the venvs, verify, delete the pod."""

    def __init__(
        self,
        fp,
        sp,
        allowlist,
        run_dir,
        *,
        commit: str,
        volume: Mapping[str, Any],
        ckpts: Sequence[str],
        registry: Optional[Registry] = None,
        handler_source: Path = HANDLER_SOURCE,
        **kw,
    ):
        self.sp = sp
        self.handler_source = Path(handler_source)
        self.rid = runtime_id(fp, sp, self.handler_source)
        s = sp["seeder"]
        seed_policy = dict(
            fp,
            flavor=s["flavors"][0],
            vcpu_sizes_desc=sorted((int(v) for v in s["vcpu"]), reverse=True),
            max_hourly_per_pod_usd=float(s["max_hourly_usd"]),
            pod_max_lifetime_seconds=60 * float(s["max_wall_minutes"]) + 600,
        )
        ident = json.dumps([commit, self.rid, str(volume.get("id")), sorted(ckpts)])
        job = {
            # one id per (commit, runtime, volume, checkpoint set): a re-created volume or a
            # new allow-listed checkpoint gets a new seed, an identical one is idempotent
            "job_id": "seed-" + hashlib.sha256(ident.encode()).hexdigest()[:16],
            "repo_commit": commit,
            "episodes": [],
            "checkpoints": list(ckpts),
            "max_wall_minutes": float(s["max_wall_minutes"]),
        }
        super().__init__(job, seed_policy, allowlist, run_dir, **kw)
        self.volume = dict(volume)
        self.registry = registry or Registry(fp)
        self.fp = fp
        self.stage = "boot"
        self.seed_done = False

    def pod_body_for(self, name, row, token_sha, now, until):  # hook used by create_pod
        return seeder_pod_body(
            self.fp,
            self.sp,
            name,
            self.volume,
            token_sha,
            until,
            self.job["job_id"],
            flavor=row.get("flavor"),
            vcpu=row.get("vcpu"),
        )

    def probe(self, sizes=None):
        """Only the volume's data center can mount the volume; cheapest stocked first (the
        seeder's CPU does not matter: it only copies files and installs wheels)."""
        dc, rows = self.volume["dataCenterId"], []
        for flavor in self.sp["seeder"]["flavors"]:
            for v in sorted(int(x) for x in self.sp["seeder"]["vcpu"]):
                s = self.rp.stock(flavor, v, rmod.ram_gb(self.policy, v), dc)
                if s.get("stockStatus") in rmod.STOCKED and s.get("securePrice"):
                    rows.append(
                        {
                            "flavor": flavor,
                            "vcpu": v,
                            "dc": dc,
                            "stock": s["stockStatus"],
                            "usd_per_hr": float(s["securePrice"]),
                        }
                    )
        if not rows:
            rows = gpu_seeder_rows(self.rp, self.sp, dc)
        return sorted(rows, key=lambda r: r["usd_per_hr"])

    def prepare_uploads(self, workdir: Path) -> Dict[str, Any]:
        commit = self.job["repo_commit"]
        problems = jobspec.check_commit(self.repo, self.job)
        if problems:
            raise jobspec.JobError("; ".join(problems))
        self.repo_archive = Path(workdir) / "repo.tar.gz"
        self.repo_sha = jobspec.git_archive(self.repo, commit, self.repo_archive)
        self.ckpt_paths = jobspec.resolve_checkpoints(
            self.job["checkpoints"], self.policy, self.allowlist
        )
        return {
            "volume": self.volume,
            "repo": {
                "commit": commit,
                "kind": "git archive (tracked files only)",
                "sha256": self.repo_sha,
                "bytes": self.repo_archive.stat().st_size,
            },
            "checkpoints": [
                {"sha256": sha, "path": self.allowlist[sha]["path"], "bytes": p.stat().st_size}
                for sha, p in sorted(self.ckpt_paths.items())
            ],
            "handler": {
                "runtime_id": self.rid,
                "sha256": handler_sha256(self.handler_source),
                "source": str(self.handler_source),
            },
            "venvs": runtime_spec(self.fp, self.sp),
            "nothing_else": "no untracked files, artifacts, scores.db, keys or venv",
        }

    def tick_seed(self, pod, agent) -> None:
        h = agent.get_json("/health")
        pod.cpu_model = h.get("cpu_model")
        if pod.state == "booting":
            pod.state = "ready"
            self.log(
                "seeder_ready",
                pod=pod.id,
                health={
                    k: h.get(k)
                    for k in (
                        "python",
                        "cpu_model",
                        "root_exists",
                        "free_bytes",
                        "self_delete_capable",
                    )
                },
            )
        inv = h.get("inventory") or {}
        commit = self.job["repo_commit"]
        if self.stage == "boot":
            if (inv.get("commits") or {}).get(commit) != self.repo_sha:
                got = agent.put_file(f"/in/commit/{commit}.tar.gz", self.repo_archive)
                if got.get("sha256") != self.repo_sha:
                    raise Abort("archive upload sha mismatch")
                out = agent.post_json("/commit", {"commit": commit, "repo_sha256": self.repo_sha})
                self.log("commit_published", out=out)
            for sha, path in sorted(self.ckpt_paths.items()):
                if sha not in (inv.get("ckpts") or []):
                    got = agent.put_file(f"/in/ckpt/{sha}.pth", path)
                    if got.get("sha256") != sha:
                        raise Abort("checkpoint upload sha mismatch")
            rt = (inv.get("runtimes") or {}).get(self.rid)
            hsha = handler_sha256(self.handler_source)
            if not rt:
                got = agent.put_file(f"/in/handler/{self.rid}", self.handler_source)
                if got.get("sha256") != hsha:
                    raise Abort("handler upload sha mismatch")
            out = agent.post_json("/runtime", {"runtime_id": self.rid, "handler_sha256": hsha})
            self.log("runtime_build", out=out)
            self.stage = "building"
            return
        if self.stage == "building":
            state = (h.get("build") or {}).get(self.rid)
            if state and state.startswith("failed"):
                raise Abort(f"runtime build failed: {state}")
            if state != "ready":
                return
            rep = agent.post_json("/verify", {})
            inv = rep.get("inventory") or {}
            ready = (inv.get("runtimes") or {}).get(self.rid) or {}
            spec = runtime_spec(self.fp, self.sp)
            problems = list(rep.get("bad") or [])
            if (inv.get("commits") or {}).get(commit) != self.repo_sha:
                problems.append("commit missing after seeding")
            problems += [
                f"ckpt {s[:12]} missing"
                for s in self.ckpt_paths
                if s not in (inv.get("ckpts") or [])
            ]
            if ready.get("handler_sha256") != handler_sha256(self.handler_source):
                problems.append("runtime handler sha differs")
            for k, want in spec["expect"].items():
                if ready.get(k) != want:
                    problems.append(f"runtime {k} {ready.get(k)} != {want}")
            if problems:
                raise Abort("volume verification failed: " + "; ".join(problems))
            utc = rmod.utc_now()
            with self.registry.locked() as reg:
                if reg.get("volume") and reg["volume"].get("id") != self.volume["id"]:
                    raise Abort("seeded a volume other than the registered one")
                reg["volume"] = reg.get("volume") or dict(self.volume)
                reg["commits"][commit] = {"repo_sha256": self.repo_sha, "seeded_utc": utc}
                for sha in self.ckpt_paths:
                    reg["ckpts"].setdefault(sha, utc)
                old = reg["runtimes"].get(self.rid) or {}
                reg["runtimes"][self.rid] = {**old, "ready": ready, "image": self.sp["image"]}
            self.log("seeded", verify_checked=rep.get("checked"), runtime=ready)
            self.stage = "done"
            self.seed_done = True
            self.completed["seed"] = self.repo_sha

    def loop(self) -> None:
        startup = float(self.policy["startup_deadline_seconds"])
        build_deadline = float(self.policy["ready_deadline_seconds"]) + 1800
        while not self.seed_done:
            now = self.clock()
            if now >= self.deadline:
                raise Abort("seeding did not finish before its max wall time")
            self.check_watchdog()
            self.check_pending_creates()
            live = [p for p in self.pods.values() if p.deleted is None]
            if not live:
                if now - self.last_capacity_check >= 120:
                    self.last_capacity_check = now
                    rows = self.probe()
                    self.log("capacity_probe", stocked=rows)
                    for row in rows:
                        if self.launch_allowed(row["usd_per_hr"]) is None and self.create_pod(row):
                            break
            for pod in live:
                try:
                    self.tick_seed(pod, self.agents[pod.id])
                    pod.last_ok = now
                except rmod.NET_ERRORS as exc:
                    code = getattr(exc, "code", None)
                    if isinstance(code, int) and 400 <= code < 500 and code != 404:
                        raise Abort(f"seeder refused a step ({code}): {str(exc)[:160]}")
                    if pod.state == "booting" and now - pod.created > startup:
                        raise Abort(
                            f"seeder pod {pod.id} unreachable before the startup "
                            f"deadline: {str(exc)[:120]}"
                        )
                    if pod.state == "ready" and now - pod.last_ok > 300:
                        raise Abort(f"seeder pod {pod.id} lost: {str(exc)[:120]}")
                if self.stage == "building" and now - pod.created > build_deadline:
                    raise Abort("runtime build too slow")
            self.write_state()
            if not self.seed_done:
                self.sleep(10)

    def unit_summary(self) -> Dict[str, Any]:
        return {"seed": {"runtime_id": self.rid, "stage": self.stage}}

    def cost_plan(self, sizes_rows=None) -> Dict[str, Any]:
        return {
            "cost": {
                "budget_usd_hard_cap": self.budget,
                "seeder": dict(self.sp["seeder"]),
                "note": "one seeder pod; worst = its rate to its reservation horizon",
            }
        }

    def run(self) -> int:
        """Runner.run's skeleton: register, watchdog, loop, always delete the pod. The one
        "episode" is the seeding itself, so an aborted seed is not 'complete' in the ledger.
        One seeder at a time (a local lock): two would race on a shared runtime build."""
        self.episodes, self.order, self.pending, self.units = {}, ["seed"], [], {}
        self.registry.root.mkdir(parents=True, exist_ok=True)
        with (self.registry.root / "seed.lock").open("a") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("refusing: another seeder is running", file=sys.stderr)
                return 2
            try:
                return super().run()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------- planning / CLI


def account_headroom(rp: Any, fp: Mapping[str, Any]) -> Dict[str, Any]:
    balance = float(rp.balance())
    peek = SharedLedger(fp).peek()
    head = min(
        balance - float(fp["global_floor_usd"]) - peek["reserved_usd"],
        float(fp["project_cap_usd"]) - peek["spent_usd"] - peek["reserved_usd"],
    )
    return {"balance_usd": balance, "ledger": peek, "headroom_usd": round(head, 3)}


def resume_episodes(
    job: Mapping[str, Any],
    fp: Mapping[str, Any],
    allow: Mapping[str, Any],
    resume_from: Sequence[Path],
    run_dir: Optional[Path] = None,
) -> tuple:
    """(episodes a run with ``--resume-from`` dispatches, resume summary): the units no
    earlier run of this job completed on one platform (the whole job when nothing remains
    or without ``resume_from``; the summary is then None or says 0 to run)."""
    if not resume_from:
        return list(job["episodes"]), None
    probe = rmod.Runner(
        job,
        fp,
        allow,
        Path(run_dir or Path(tempfile.gettempdir()) / "rpf-resume-probe"),
        rp=rmod._NoRunPod(),
        resume_from=[Path(d) for d in resume_from],
    )
    return [probe.episodes[k] for k in probe.order] or list(job["episodes"]), probe.resume_info


def plan_serverless(
    job: Mapping[str, Any],
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    allow: Mapping[str, Any],
    budget: float,
    rp: Any = None,
    flavor: Optional[str] = None,
    target_minutes: Optional[float] = None,
    workers: Optional[int] = None,
    vcpu: Optional[int] = None,
    repo: Path = REPO,
    resume_from: Sequence[Path] = (),
    units_per_job: Any = "auto",
    max_wall_minutes: Optional[float] = None,
) -> Dict[str, Any]:
    rp = rp or RpClient()
    fixed = parse_units_per_job(units_per_job)
    wall = run_wall_minutes(job, max_wall_minutes)
    episodes, resume = resume_episodes(job, fp, allow, resume_from)
    problems = jobspec.check_commit(repo, job)
    work = Path(tempfile.mkdtemp(prefix="rpf-sls-plan-"))
    try:
        repo_sha = jobspec.git_archive(repo, job["repo_commit"], work / "repo.tar.gz")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    jobspec.resolve_checkpoints(job["checkpoints"], fp, allow)
    rid = runtime_id(fp, sp)
    reg = Registry(fp).read()
    seeded = seed_problems(reg, job["repo_commit"], repo_sha, job["checkpoints"], rid)
    acct = account_headroom(rp, fp)
    flavors = [flavor] if flavor else list(sp["flavors_pref"])
    endpoints: List[Dict[str, Any]] = []
    quota: Dict[str, Any] = {}
    free: Optional[int] = None
    try:
        rows = list(rp.list_endpoints())
        endpoints = [
            {"id": e.get("id"), "name": e.get("name"), "workersMax": e.get("workersMax")}
            for e in rows
            if str(e.get("name", "")).startswith(sp["endpoint_prefix"])
        ]
        quota = quota_status(rows, sp)
        free = quota.get("free_now")
    except RunPodError as exc:
        endpoints = [{"error": str(exc)[:120]}]
        quota = {"error": str(exc)[:120], "rule": quota_rule(sp)}

    def size(q: Optional[int]) -> Dict[str, Any]:
        return sizing_plan(
            fp,
            sp,
            episodes,
            budget,
            wall,
            flavors,
            acct["headroom_usd"],
            target_minutes,
            workers,
            vcpu,
            units_per_job=units_per_job,
            quota_free=q,
        )

    sizing = size(free)  # what a run started now would do (it sizes to the free quota)
    if free is not None:
        full = size(None)
        if sizing["choice_ok"]:
            quota["a_run_started_now"] = (
                f"runs {sizing['choice']['workers']} x {sizing['choice']['vcpu_per_worker']} "
                f"vCPU ({free} workers free)"
            )
        elif full["choice_ok"]:
            quota["a_run_started_now"] = (
                f"waits for the quota (up to {sp.get('quota_wait_seconds')} s, before its wall "
                f"starts; {max(0, free)} free), then runs as choice_when_quota_free or refuses"
            )
        else:
            quota["a_run_started_now"] = "refused (exit 2): no size fits even with the quota free"
        if full["choice"] != sizing["choice"]:
            quota["choice_when_quota_free"] = full["choice"]
    choice = sizing["choice"] or {"workers": 1, "vcpu_per_worker": 2}
    vol = reg.get("volume") or {"id": "<volume id>", "dataCenterId": sp["data_center"]}
    tmpl = ((reg.get("runtimes") or {}).get(rid) or {}).get("template_id") or "<template id>"
    slots = max(
        1, min(MAX_JOB_SLOTS, int(choice["vcpu_per_worker"]) // int(fp["threads_per_episode"]))
    )
    body = endpoint_body(
        sp,
        f"{sp['endpoint_prefix']}{job['job_id']}--sls-<stamp>-1",
        tmpl,
        vol,
        flavors,
        choice["workers"],
        choice["vcpu_per_worker"],
        endpoint_exec_timeout(fp, sp, episodes, slots, fixed),
    )
    gb = int((reg.get("volume") or {}).get("size") or sp["volume_size_gb"])
    return {
        "dry_run": True,
        "backend": "serverless",
        "job": jobspec.summarize_job(job),
        "resume": resume,
        "to_run": jobspec.summarize_job({"episodes": episodes}) if resume else None,
        "commit_problems": problems,
        "seeding": {
            "runtime_id": rid,
            "repo_sha256": repo_sha,
            "ready": not seeded,
            "problems": seeded,
        },
        "flavors_in_order": flavors,
        "max_wall_minutes_run": wall,
        "sizing": sizing,
        "endpoint_body_dry_run": body,
        "account": acct,
        "storage": {"volume_gb": gb, "usd_per_month": round(gb * sp["volume_usd_per_gb_month"], 3)},
        "existing_runner_endpoints": endpoints,
        "worker_quota": quota,
        "budget_usd": budget,
    }


def run_serverless(
    a: Any,
    job: Mapping[str, Any],
    fp: Mapping[str, Any],
    allow: Mapping[str, Any],
    run_dir: Path,
    *,
    rp: Any = None,
    sp: Optional[Mapping[str, Any]] = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    runner_cls: Any = None,
    **runner_kw: Any,
) -> int:
    """Size the run to the budget, the run wall AND the worker quota free right now, waiting
    for the quota when only a busy account blocks it, all BEFORE the run starts: no run dir,
    ledger entry, watchdog or endpoint exists while it waits, its wall starts afterwards, and
    a refusal is exit 2 with nothing created. Then run (the runner re-checks the quota at
    endpoint create, for a run that took workers in between)."""
    sp = sp or load_sls_policy()
    if a.flavor and a.flavor not in sp["flavors_pref"]:
        print(f"--flavor must be one of {sp['flavors_pref']}", file=sys.stderr)
        return 2
    if Path(run_dir).exists():
        print(f"run dir {run_dir} already exists (pick a new one)", file=sys.stderr)
        return 2
    rp = rp or RpClient()
    flavors = [a.flavor] if a.flavor else list(sp["flavors_pref"])
    try:
        wall = run_wall_minutes(job, getattr(a, "max_wall_minutes", None))
    except jobspec.JobError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    episodes, _resume = resume_episodes(job, fp, allow, a.resume_from, run_dir)

    def size(free: Optional[int]) -> Dict[str, Any]:
        return sizing_plan(
            fp,
            sp,
            episodes,
            a.budget,
            wall,
            flavors,
            account_headroom(rp, fp)["headroom_usd"],
            a.target_minutes,
            a.workers,
            a.vcpu_per_worker,
            units_per_job=getattr(a, "units_per_job", "auto"),
            quota_free=free,
        )

    quota = int(sp.get("account_worker_quota") or 0)
    poll = float(sp.get("quota_poll_seconds") or 60)
    t0, announced = clock(), False
    while True:
        try:
            free, held = read_quota(rp, sp, sleep)
        except RunPodError as exc:
            print(json.dumps({"refused": f"{exc}; nothing was created"}), file=sys.stderr)
            return 2
        plan = size(free)
        if plan["choice_ok"]:
            break
        when_free = size(None) if free is not None else plan
        if not when_free["choice_ok"]:  # budget, headroom, caps or wall: not the quota
            print(
                json.dumps({"refused": "no serverless size fits", "choice": plan["choice"]}),
                file=sys.stderr,
            )
            return 2
        msg = (
            f"serverless worker quota: {max(0, int(free or 0))} of the account's {quota} "
            f"workers free (held: {held}); no size within the free workers fits the budget "
            f"and the run wall (with the quota free: {when_free['choice']['workers']} x "
            f"{when_free['choice']['vcpu_per_worker']} vCPU)"
        )
        waited = clock() - t0
        if waited + poll > float(sp.get("quota_wait_seconds") or 0):
            print(
                json.dumps(
                    {
                        "refused": f"{msg}; waited {waited:.0f} s; nothing was created (no run "
                        "dir, ledger entry, watchdog or endpoint): rerun when they finish",
                        "choice_when_quota_free": when_free["choice"],
                    }
                ),
                file=sys.stderr,
            )
            return 2
        if not announced:
            announced = True
            print(f"waiting: {msg}", file=sys.stderr, flush=True)
        sleep(poll)
    print(
        json.dumps(
            {
                "serverless_choice": plan["choice"],
                "flavors": flavors,
                "max_wall": wall,
                "worker_quota_free": free,
                "waited_for_quota_seconds": round(clock() - t0, 1),
            }
        ),
        flush=True,
    )
    kw: Dict[str, Any] = {
        "rp": rp,
        "budget": a.budget,
        "confirm": True,
        "preflight_fn": lambda: rmod.preflight(SLS_PREFLIGHT_URLS),
        "resume_from": a.resume_from,
        "max_wall_minutes": wall,
        "spend_cap_usd": getattr(a, "spend_cap_usd", None),
        "min_workers": getattr(a, "min_workers", None),
        "clock": clock,
        "sleep": sleep,
    }
    kw.update(runner_kw)
    r = (runner_cls or ServerlessRunner)(
        job, fp, allow, run_dir, sls_policy=sp, sizing=plan["choice"], flavors=flavors, **kw
    )
    return r.run()


SLS_PREFLIGHT_URLS = (
    "https://rest.runpod.io/v1/endpoints",
    "https://api.runpod.io/graphql",
    "https://api.runpod.ai/v2/",
)


def _volume_from_api(rp: Any, volume_id: str, sp: Mapping[str, Any]) -> Dict[str, Any]:
    vol = rp.get_volume(volume_id)
    if not vol:
        raise SystemExit(f"network volume {volume_id} not found")
    if vol.get("dataCenterId") != sp["data_center"]:
        raise SystemExit(
            f"volume is in {vol.get('dataCenterId')}, policy wants {sp['data_center']}"
        )
    return {k: vol.get(k) for k in ("id", "name", "size", "dataCenterId")}


def cmd_volume_create(a, fp, sp) -> int:
    rp, reg = RpClient(), Registry(fp)
    if reg.read().get("volume"):
        print("refusing: a volume is already registered", file=sys.stderr)
        return 2
    body = {
        "name": sp["volume_name"],
        "size": int(sp["volume_size_gb"]),
        "dataCenterId": sp["data_center"],
    }
    print(
        json.dumps(
            {
                "cost_usd_per_month": round(body["size"] * sp["volume_usd_per_gb_month"], 3),
                "body": body,
            }
        )
    )
    out = rp.create_volume(body, confirm=a.confirm)
    print(json.dumps(out, indent=1))
    if a.confirm and isinstance(out, dict) and out.get("id"):
        with reg.locked() as state:
            state["volume"] = {
                "id": out["id"],
                "name": out.get("name"),
                "size": out.get("size"),
                "dataCenterId": out.get("dataCenterId"),
            }
    return 0


def seed_checkpoints(allow: Mapping[str, Any], only: Optional[str] = None) -> List[str]:
    """The checkpoints a seed uploads: every allow-listed one (default), or with
    ``--only-ckpts SHA,SHA`` that subset (each must be allow-listed)."""
    if not only:
        return sorted(allow)
    shas = sorted({s.strip() for s in str(only).split(",") if s.strip()})
    bad = [s for s in shas if s not in allow]
    if bad or not shas:
        raise SystemExit(f"--only-ckpts: not on the allow-list: {[b[:16] for b in bad]}")
    return shas


def cmd_seed(a, fp, sp) -> int:
    allow = jobspec.load_allowlist()
    rp = RpClient()
    reg = Registry(fp).read()
    registered = (reg.get("volume") or {}).get("id")
    if a.volume_id and registered and a.volume_id != registered:
        print(f"refusing: volume {registered} is registered, not {a.volume_id}", file=sys.stderr)
        return 2
    vol_id = a.volume_id or registered
    if not vol_id and a.confirm:
        print("no volume (serverless.py volume-create first, or --volume-id)", file=sys.stderr)
        return 2
    volume = (
        _volume_from_api(rp, vol_id, sp)
        if vol_id
        else {"id": "<volume id>", "dataCenterId": sp["data_center"]}
    )
    commit = jobspec.git(REPO, "rev-parse", a.commit).stdout.strip()
    ckpts = seed_checkpoints(allow, getattr(a, "only_ckpts", None))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    handler = HANDLERS[getattr(a, "handler", "fanout") or "fanout"]
    probe = SeedRunner(
        fp,
        sp,
        allow,
        Path(tempfile.gettempdir()) / "rpf-seed-plan-unused",
        commit=commit,
        volume=volume,
        ckpts=ckpts,
        rp=rp,
        handler_source=handler,
    )
    base = Path(fp["artifacts_root"]) / "runpod-fanout" / probe.job["job_id"]
    if not a.confirm:
        work = Path(tempfile.mkdtemp(prefix="rpf-seed-plan-"))
        try:
            manifest = probe.prepare_uploads(work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        rows = probe.probe()
        rate = rows[0]["usd_per_hr"] if rows else None
        life_h = (60 * float(sp["seeder"]["max_wall_minutes"]) + 900) / 3600
        body = seeder_pod_body(
            fp,
            sp,
            f"rpf-{probe.job['job_id']}--seed-{stamp}-1",
            volume,
            "<sha256 of a fresh token>",
            time.time() + life_h * 3600,
            probe.job["job_id"],
            flavor=rows[0]["flavor"] if rows else None,
            vcpu=rows[0]["vcpu"] if rows else None,
        )
        body["dockerStartCmd"] = [
            "bash",
            "-c",
            "<seed_agent.py, gzip+base64, "
            f"{len(start_command(SEED_AGENT_SOURCE, '/r/s.py')[2])} chars>",
        ]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "job_id": probe.job["job_id"],
                    "stock": rows,
                    "pod_body": body,
                    "uploads": manifest,
                    "cost": {
                        "usd_per_hr": rate,
                        "expected_usd": None if rate is None else round(rate * 0.33, 4),
                        "worst_case_usd": None if rate is None else round(1.02 * rate * life_h, 4),
                        "worst_case_cap_usd": round(
                            1.02 * float(sp["seeder"]["max_hourly_usd"]) * life_h, 4
                        ),
                        "note": "expected ~20 min (venv build); worst = pod lifetime cap",
                    },
                    "budget_needed": (
                        None if rate is None else round(1.02 * rate * life_h + 0.01, 3)
                    ),
                },
                indent=1,
            )
        )
        return 0
    budget = float(a.budget or 0.2)
    r = SeedRunner(
        fp,
        sp,
        allow,
        base / f"seed-{stamp}",
        commit=commit,
        volume=volume,
        ckpts=ckpts,
        rp=rp,
        budget=budget,
        confirm=True,
        handler_source=handler,
    )
    return r.run()


def cmd_template_create(a, fp, sp) -> int:
    rp, reg = RpClient(), Registry(fp)
    rid = runtime_id(fp, sp, HANDLERS[getattr(a, "handler", "fanout") or "fanout"])
    rt = (reg.read().get("runtimes") or {}).get(rid) or {}
    if not rt.get("ready"):
        print(
            f"runtime {rid} is not seeded yet (serverless.py seed): --confirm is refused "
            "until then; the body would be:",
            file=sys.stderr,
        )
        print(json.dumps(template_body(sp, rid), indent=1))
        return 2 if a.confirm else 0
    if rt.get("template_id"):
        print(f"template already exists: {rt['template_id']}")
        return 0
    body = template_body(sp, rid)
    path = reg.root / f"template-{rid}.request.json"
    reg.root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1))
    print(json.dumps({"cost": "templates are free; only endpoints bill", "body": body}, indent=1))
    out = rp.create_template(path, confirm=a.confirm)
    print(json.dumps(out, indent=1))
    if a.confirm and isinstance(out, dict) and out.get("id"):
        with reg.locked() as state:
            state["runtimes"][rid]["template_id"] = out["id"]
    return 0


def cmd_endpoint_cleanup(a, fp, sp) -> int:
    rp = RpClient()
    if not a.job_id and not a.all_runner_endpoints:
        print("need --job-id ID or --all-runner-endpoints", file=sys.stderr)
        return 2
    prefix = f"{sp['endpoint_prefix']}{a.job_id}--" if a.job_id else sp["endpoint_prefix"]
    peek = SharedLedger(fp).peek()
    live = [j for j in peek["live_jobs"] if not a.job_id or j == a.job_id]
    if live and a.confirm and not a.force:
        print(f"refusing: live runs could lose endpoints: {live} (use --force)", file=sys.stderr)
        return 2
    eps = [e for e in rp.list_endpoints() if owned_endpoint(prefix, e.get("name"))]
    print(
        json.dumps(
            {
                "prefix": prefix,
                "confirm": a.confirm,
                "endpoints": [
                    {"id": e["id"], "name": e["name"], "workersMax": e.get("workersMax")}
                    for e in eps
                ],
            }
        )
    )
    if not a.confirm:
        return 0
    left = [e["id"] for e in eps if not teardown_endpoint(rp, e["id"])]
    print(json.dumps({"left": left}))
    return 0 if not left else 5


def cmd_volume_cleanup(a, fp, sp) -> int:
    rp, reg = RpClient(), Registry(fp)
    vol = (reg.read().get("volume") or {}).get("id") or a.volume_id
    if not vol:
        print("no registered volume", file=sys.stderr)
        return 2
    attached = [
        e.get("id")
        for e in rp.list_endpoints()
        if e.get("networkVolumeId") == vol or vol in (e.get("networkVolumeIds") or [])
    ]
    pods = [p.get("id") for p in rp.list_pods() if p.get("networkVolumeId") == vol]
    print(
        json.dumps(
            {
                "volume": vol,
                "attached_endpoints": attached,
                "attached_pods": pods,
                "confirm": a.confirm,
                "warning": "permanent: deletes every seeded "
                "commit, checkpoint and runtime on it",
            }
        )
    )
    if attached or pods:
        print("refusing: endpoints/pods still use the volume", file=sys.stderr)
        return 2
    out = rp.delete_volume(vol, confirm=a.confirm)
    print(json.dumps(out))
    if a.confirm:
        with reg.locked() as state:
            state.update(
                {
                    "volume": None,
                    "commits": {},
                    "ckpts": {},
                    "runtimes": {k: {**v, "ready": None} for k, v in state["runtimes"].items()},
                }
            )
    return 0


def cmd_settle(a, fp, sp) -> int:
    """Lower released serverless ledger rows to final billing (reads billing, writes only
    the local ledger; runs also do this in their periodic reconcile)."""
    done = SharedLedger(fp).settle_serverless(RpClient(), min_age_seconds=a.min_age_seconds)
    print(json.dumps({"settled": done}))
    return 0


def cmd_status(a, fp, sp) -> int:
    rp = RpClient()
    out = {"registry": Registry(fp).read(), "runtime_id_current": runtime_id(fp, sp)}
    for name, fn in (
        ("endpoints", rp.list_endpoints),
        ("volumes", rp.list_volumes),
        ("templates", rp.list_templates),
    ):
        try:
            rows = fn()
            out[name] = [
                {
                    k: r.get(k)
                    for k in ("id", "name", "workersMax", "dataCenterId", "size", "networkVolumeId")
                }
                for r in rows
                if str(r.get("name", "")).startswith("rpf-")
            ]
        except RunPodError as exc:
            out[name] = str(exc)[:160]
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    vc = sub.add_parser("volume-create")
    vc.add_argument("--confirm", action="store_true")
    sd = sub.add_parser("seed")
    sd.add_argument("--commit", default="HEAD")
    sd.add_argument("--volume-id")
    sd.add_argument("--budget", type=float, default=0.2)
    sd.add_argument("--confirm", action="store_true")
    sd.add_argument(
        "--only-ckpts",
        default=None,
        metavar="SHA,SHA",
        help="upload only these allow-listed checkpoints (default: every allow-listed one)",
    )
    sd.add_argument(
        "--handler",
        choices=sorted(HANDLERS),
        default="fanout",
        help="runtime to build: fanout (Tier-1, default) or strict (sequential strict v3)",
    )
    tc = sub.add_parser("template-create")
    tc.add_argument("--confirm", action="store_true")
    tc.add_argument("--handler", choices=sorted(HANDLERS), default="fanout")
    ec = sub.add_parser("endpoint-cleanup")
    ec.add_argument("--job-id")
    ec.add_argument("--all-runner-endpoints", action="store_true")
    ec.add_argument("--confirm", action="store_true")
    ec.add_argument("--force", action="store_true")
    vd = sub.add_parser("volume-cleanup")
    vd.add_argument("--volume-id")
    vd.add_argument("--confirm", action="store_true")
    sub.add_parser("status")
    st = sub.add_parser("settle")
    st.add_argument("--min-age-seconds", type=float, default=7200.0)
    a = p.parse_args(argv)
    fp, sp = jobspec.load_policy(), load_sls_policy()
    return {
        "volume-create": cmd_volume_create,
        "seed": cmd_seed,
        "template-create": cmd_template_create,
        "endpoint-cleanup": cmd_endpoint_cleanup,
        "volume-cleanup": cmd_volume_cleanup,
        "settle": cmd_settle,
        "status": cmd_status,
    }[a.cmd](a, fp, sp)


if __name__ == "__main__":
    raise SystemExit(main())
