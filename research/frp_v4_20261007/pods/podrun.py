#!/usr/bin/env python3
"""FRP-v4 RunPod pod runner (Mac CLI). Dry run unless ``--confirm``; never prints secrets.

One stage = ONE volume-mounted CPU pod (cpu3c, then cpu5c; SECURE; EU-RO-1, the data center
of the private network volume ``rpf-sls-eu-ro-1``) running the stage's fixed task list with
``task_agent.py`` (shipped in the start command). Code, checkpoints and the runtime venv are
already on the volume (``python -m research.runpod_fanout.serverless seed --commit C``);
the runner only uploads the sha-pinned governance JSON files (train stages add the G6
commit-equivalence certificate, reinstated by G9 for ``fidelity-r2``). Outputs land on the
volume and are pulled create-only (sha-verified against the pod's index) to the Mac::

    podrun.py plan   STAGE --commit C [--shards S] [--probe]   # read-only (--probe: stock, $/hr)
    podrun.py launch STAGE --commit C --confirm                # one pod; pull; delete; receipt
    podrun.py poll   STAGE --commit C [--every 1800] [--max-polls 4] [--confirm]
    podrun.py poll   phaser|phaser-b4 --commit C --confirm     # next free shard block that
                                                               #   fits the stocked pod size
    podrun.py launch phaser-<lo>-<hi> --commit C --attempt N --confirm   # recovery: shard-K.
                                                               #   recovery-{N-1} of the block's
                                                               #   launched shards w/o a
                                                               #   complete attempt
    podrun.py status [--offline]                               # reports only (never deletes)
    podrun.py stock  STAGE --commit C [--dcs A,B]              # read-only stock in other DCs
    podrun.py pull   STAGE --commit C --confirm                # a fetch pod pulls STAGE's trees
    podrun.py fetch  --commit C --rel SUBTREE ... --confirm    # a fetch pod pulls named trees
    podrun.py stop   --lane R4|B4 --reason R --confirm [--delete]
    podrun.py baseline --confirm [--note N]                    # set the lane baseline early
    podrun.py rebaseline --confirm --note "<user top-up note>" # after a top-up
    podrun.py reconcile                                        # lane ledger vs GET /pods
    podrun.py cleanup --confirm                                # delete ONLY rpf-frp4- pods

Pod sizes (2026-10-07): each stage takes the smallest of 8 / 16 / 32 vCPU whose slot pool
(vCPU // 2) starts all of its independent tasks at once, and accepts the larger ones. Training
is one seed per pod (``train-r4-s20`` .. ``train-b4-s24``); Phase R runs aligned blocks of 4 / 8
/ 16 shards (``phaser[-b4]-<lo>-<hi>``, one shard per slot, one wave). The study ledger's claims
(``lanes.py``) keep one pod per seed / shard at a time and one pod per shard attempt, ever.

No serverless fallback (owner decision): after ``poll`` exhausts its polls it exits 7, "pause
and report", for every stage.

Money safety (README G5): every launch reserves its worst case (rate x (max runtime + delete
grace + 1 min) x 1.02) in the study lane ledger (``lanes.py``: R4 $14, B4 $8, B4's first launch
needs a balance >= $36) AND in the account-level SharedLedger (the runner base class). Each pod
has an agent hard deadline, pod-side self-deletes (epoch, done grace, 45 min without runner
contact; the pod-scoped key's delete is UNVERIFIED live, so a pod whose /health says it cannot
self-delete is deleted at once), a detached local watchdog and the runner's delete. A balance
stop (checked every runner loop; ``launch/poll --confirm`` enforce it too, ``plan --probe`` and
``status`` only report it) marks the lane stopped, raises the pods' stop flag (waiting for the
200), deletes the lane's pods; every runner of a stopped lane aborts and new pods are refused
until ``--lane-stop-reviewed "<note>" --confirm``. Outputs of tasks that did not end ok are
pulled to ``pods/<pod>/quarantine/``, never into the study tree.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import shutil
import signal
import sys
import tarfile
import tempfile
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v4_20261007 import spec  # noqa: E402
from research.frp_v4_20261007.pods import lanes as lanes_mod  # noqa: E402
from research.frp_v4_20261007.pods import stages, task_agent  # noqa: E402
from research.runpod_fanout import jobspec  # noqa: E402
from research.runpod_fanout import runner as rmod  # noqa: E402
from research.runpod_fanout import serverless  # noqa: E402
from research.runpod_fanout.ledger import SharedLedger  # noqa: E402
from research.runpod_fanout.rp_client import RpClient, RunPodError  # noqa: E402

AGENT_SOURCE = Path(task_agent.__file__).resolve()
NAME_PREFIX = "rpf-frp4-"
JOB_PREFIX = "frp4-"
EXIT_NO_STOCK = 7
PY = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"
STOP_REQUESTS = "stop-requests"
HOLD_SECONDS = 3600
PULL_TIMEOUT = 900.0
POD_STARTUP_SECONDS = 900.0  # volume pods: image pull + archive extract + runtime probe
STOCK_WAIT_SECONDS = 900.0  # inside a launch: stock vanished since the pre-probe
SETUP_DEADLINE_SECONDS = 900.0  # the agent must be setup-ready this long after first health
STOP_TIMEOUT = 20.0
OWNER_WAIT_SECONDS = 45.0  # ~one runner heartbeat (30 s) + slack before deleting others' pods


class PullError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pods_root() -> Path:
    return spec.PODS_ROOT


def poll_log_path(root: Optional[Path] = None) -> Path:
    return Path(root or pods_root()) / "poll-log.jsonl"


def job_id_for(st: stages.Stage, commit: str, attempt: int = 1) -> str:
    jid = f"{JOB_PREFIX}{st.name}-{commit[:8]}" + (f"-a{int(attempt)}" if attempt > 1 else "")
    if stages.forbidden_fragment(jid):
        raise stages.StageError(f"job id {jid} has a forbidden fragment")
    return jid


# ---------------------------------------------------------------- agent channel


class StudyAgentClient(rmod.AgentClient):
    """The fan-out AgentClient (HTTPS via RunPod's proxy, token in a header) plus raw PUTs
    and long binary GETs (tar pulls)."""

    def put_bytes(self, path: str, data: bytes) -> Any:
        return json.loads(self._req("PUT", path, data, "application/octet-stream", timeout=300))

    def get_bytes_long(self, path: str, timeout: float = PULL_TIMEOUT) -> bytes:
        return self._req("GET", path, timeout=timeout)

    def post_json_short(self, path: str, body: Mapping[str, Any]) -> Any:
        data = json.dumps(body).encode()
        return json.loads(self._req("POST", path, data, "application/json", timeout=STOP_TIMEOUT))


# ---------------------------------------------------------------- pulls (create-only)


def _safe_parts(name: str) -> List[str]:
    try:
        return task_agent.validate_rel(name, allow_empty=False).split("/")
    except task_agent.PlanError as exc:
        raise PullError(f"unsafe path {name!r}: {exc}") from exc


def apply_pull(rel: str, index: Sequence[Mapping[str, Any]], blob: bytes, dest_root: Path):
    """Verify a pulled tar.gz against the pod's index, then write it create-only under
    ``dest_root/rel``. Nothing is written unless every member verifies. A differing existing
    file is a conflict (never overwritten); an identical one is fine."""
    rel = task_agent.validate_rel(rel)
    want: Dict[str, Mapping[str, Any]] = {}
    for row in index:
        name = "/".join(_safe_parts(str(row.get("path"))))
        if name in want:
            raise PullError(f"duplicate index entry {name}")
        want[name] = row
    got: Dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = "/".join(_safe_parts(m.name))
            if not m.isreg():
                raise PullError(f"non-regular tar member {m.name!r}")
            if name in got:
                raise PullError(f"duplicate tar member {name}")
            got[name] = tar.extractfile(m).read()
    problems = []
    if set(got) != set(want):
        problems.append(
            f"tar/index mismatch: only in tar {sorted(set(got) - set(want))[:5]}, "
            f"only in index {sorted(set(want) - set(got))[:5]}"
        )
    for name, data in got.items():
        row = want.get(name)
        if row is not None and (
            hashlib.sha256(data).hexdigest() != row.get("sha256") or len(data) != row.get("bytes")
        ):
            problems.append(f"sha256/size mismatch for {name}")
    if problems:
        raise PullError("; ".join(problems))
    dest_root = Path(dest_root)
    base_parts = rel.split("/") if rel else []
    out = {"rel": rel, "files": len(got), "written": [], "identical": [], "conflicts": []}
    for name in sorted(got):
        parts = base_parts + name.split("/")
        cur = dest_root
        for part in parts[:-1]:
            cur = cur / part
            if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
                raise PullError(f"destination component {cur} is a symlink or not a directory")
        status = task_agent.create_only(dest_root.joinpath(*parts), got[name])
        key = {"written": "written", "identical": "identical", "conflict": "conflicts"}[status]
        out[key].append(name)
    out["ok"] = not out["conflicts"]
    return out


def pull_subtree(agent: Any, rel: str, dest_root: Path) -> Dict[str, Any]:
    rel = task_agent.validate_rel(rel)
    q = urllib.parse.quote(rel, safe="")
    index = agent.get_json(f"/index?rel={q}")
    if not isinstance(index, list):
        raise PullError(f"bad index for {rel!r}")
    blob = agent.get_bytes_long(f"/tar?rel={q}")
    return apply_pull(rel, index, blob, dest_root)


# ---------------------------------------------------------------- pod body / probe


def volume_pod_body(
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    name: str,
    volume: Mapping[str, Any],
    flavor: str,
    vcpu: int,
    token_sha: str,
    plan: Mapping[str, Any],
    until: float,
    job_id: str,
) -> Dict[str, Any]:
    if flavor not in stages.FLAVORS:
        raise stages.StageError(f"flavor {flavor} not approved")
    if volume.get("dataCenterId") != sp["data_center"]:
        raise stages.StageError("volume data center differs from the serverless policy's")
    if not name.startswith(NAME_PREFIX) or stages.forbidden_fragment(name):
        raise stages.StageError(f"pod name {name} not allowed")
    return {
        "name": name,
        "computeType": "CPU",
        "cpuFlavorIds": [flavor],
        "vcpuCount": int(vcpu),
        "cloudType": stages.CLOUD,
        "dataCenterIds": [volume["dataCenterId"]],
        "imageName": sp["image"],
        "containerDiskInGb": int(sp["container_disk_gb"]),
        "volumeInGb": 0,
        "networkVolumeId": volume["id"],
        "volumeMountPath": sp["mount"],
        "ports": [f"{fp['agent_port']}/http"],
        "env": {
            "FANOUT_TOKEN_SHA256": token_sha,
            "FANOUT_DEADLINE_EPOCH": str(int(plan["hard_deadline_epoch"])),
            "FANOUT_SELF_DELETE_EPOCH": str(int(until)),
            "FANOUT_JOB": job_id,
            "FRP4_VOLUME_ROOT": serverless.volume_root(sp),
            "FRP4_POD_PLAN_JSON": json.dumps(plan, sort_keys=True, separators=(",", ":")),
        },
        "dockerStartCmd": serverless.start_command(AGENT_SOURCE, "/r/task_agent.py"),
    }


def redacted_body(body: Mapping[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(body))
    out["env"]["FANOUT_TOKEN_SHA256"] = "<sha256 of a fresh token>"
    out["env"]["FRP4_POD_PLAN_JSON"] = json.loads(out["env"]["FRP4_POD_PLAN_JSON"])
    cmd = body["dockerStartCmd"]
    out["dockerStartCmd"] = ["bash", "-c", f"<task_agent.py gzip+base64, {len(cmd[2])} chars>"]
    return out


def probe_stock(rp: Any, st: stages.Stage, fp: Mapping[str, Any], dc: str) -> List[Dict[str, Any]]:
    """Read-only stock probe in ``dc``: stocked (flavor, vCPU) rows within the stage's price
    ceiling, in preference order (vCPU preference first, then cpu3c before cpu5c)."""
    rows = []
    for v in st.vcpu_prefs:
        for flavor in stages.FLAVORS:
            try:
                s = rp.stock(flavor, v, rmod.ram_gb(fp, v), dc)
            except RunPodError:
                continue
            price = s.get("securePrice")
            if s.get("stockStatus") in rmod.STOCKED and price:
                row = {
                    "flavor": flavor,
                    "vcpu": int(v),
                    "dc": dc,
                    "stock": s["stockStatus"],
                    "usd_per_hr": float(price),
                    "max_usd_per_hr": st.max_usd_per_hr(v),
                }
                row["within_cap"] = row["usd_per_hr"] <= row["max_usd_per_hr"] + 1e-9
                rows.append(row)
    return rows


def usable(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows if r.get("within_cap")]


# ---------------------------------------------------------------- stops


@contextlib.contextmanager
def no_interrupts():
    """Ignore SIGINT/SIGTERM/SIGHUP while deleting pods (teardown must not be cut short)."""
    old = {}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            old[sig] = signal.signal(sig, signal.SIG_IGN)
        except ValueError:  # not the main thread
            pass
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def enforce_balance_stops(
    lanes: lanes_mod.Lanes,
    rp: Any,
    balance: float,
    log: Callable[..., None] = print,
    stop_fn: Optional[Callable[[Mapping[str, Any]], bool]] = None,
    sleep: Optional[Callable[[float], None]] = None,
    wait_seconds: float = OWNER_WAIT_SECONDS,
) -> List[Dict[str, Any]]:
    """Trip the balance stop. (1) Mark the lane(s) stopped: every live runner of the lane sees
    it on its next loop, raises its pods' stop flag (waiting for the 200) and deletes them.
    (2) Pods this caller owns (``stop_fn`` returns True after a successful POST /stop) are
    deleted at once. (3) For the others it waits ``wait_seconds`` (about one runner heartbeat)
    so their owning runners can stop them cooperatively, then deletes whatever is still live
    (a pod whose runner is dead or hung is deleted without a stop flag: its pod agent's own
    deadline/idle backstops and the money matter more). Returns the tripped lanes."""
    tripped = lanes.balance_stops(balance)
    if not tripped:
        return []

    def delete(pod: Mapping[str, Any]) -> None:
        if not pod.get("id"):
            return
        try:
            rp.delete_pod(pod["id"], confirm=True)
            lanes.release(pod["name"])
        except RunPodError as exc:
            log(f"!!! balance-stop delete of {pod['id']} failed: {str(exc)[:200]}")

    with no_interrupts():
        for row in tripped:
            lanes.mark_stopped(row["lane"], row["reason"])
            log(f"BALANCE STOP lane {row['lane']}: {row['reason']}")
        others = []
        for row in tripped:
            for pod in lanes.live_pods(row["lane"]):
                owned = False
                if stop_fn is not None:
                    try:
                        owned = bool(stop_fn(pod))
                    except Exception as exc:  # noqa: BLE001 - deleting is what matters
                        log(f"stop flag on {pod['name']} failed: {str(exc)[:120]}")
                if owned:
                    delete(pod)
                else:
                    others.append(pod["name"])
        if others and sleep is not None:
            log(f"waiting {wait_seconds:.0f} s for the owning runners of {others}")
            sleep(wait_seconds)
        for row in tripped:
            for pod in lanes.live_pods(row["lane"]):
                delete(pod)
    return tripped


def stop_request(lane: str, root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = Path(root or pods_root()) / STOP_REQUESTS / f"{lane}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- seed state


def seed_command(commit: str, ckpts: Sequence[Mapping[str, str]]) -> str:
    only = ",".join(c["sha256"] for c in ckpts)
    return (
        f"{PY} -m research.runpod_fanout.serverless seed --commit {commit} --only-ckpts {only}"
        "   # dry run; then add --confirm"
    )


def seed_state(
    commit: str,
    *,
    repo: Path,
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    allowlist: Mapping[str, Any],
    registry: Optional[serverless.Registry] = None,
    rid: Optional[str] = None,
) -> Dict[str, Any]:
    """The volume must hold the commit archive, the plan's 5 checkpoints (only those are
    checked) and the READY runtime (``serverless.seed_problems`` empty); the archive sha is
    recomputed here from git."""
    reg = (registry or serverless.Registry(fp)).read()
    rid = rid or serverless.runtime_id(fp, sp)
    ckpts = stages.plan_checkpoints(allowlist)
    work = Path(tempfile.mkdtemp(prefix="frp4-archive-"))
    try:
        archive_sha = jobspec.git_archive(Path(repo), commit, work / "repo.tar.gz")
    except jobspec.JobError as exc:
        archive_sha = None
        problems = [f"git archive failed: {exc}"]
    else:
        problems = serverless.seed_problems(
            reg, commit, archive_sha, [c["sha256"] for c in ckpts], rid
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    volume = reg.get("volume") or {}
    if volume and volume.get("dataCenterId") != sp["data_center"]:
        problems.append(f"volume is in {volume.get('dataCenterId')}, not {sp['data_center']}")
    return {
        "commit": commit,
        "archive_sha256": archive_sha,
        "runtime_id": rid,
        "volume": volume or None,
        "checkpoints": ckpts,
        "problems": problems,
        "seed_command": seed_command(commit, ckpts),
        "checkpoint_note": (
            "only the plan's 5 checkpoints (dev_screen.POOL + step 0) are required and checked; "
            "a plain `serverless seed` would upload every allow-listed checkpoint (all approved "
            "and already on the volume): podrun's seed command restricts it with --only-ckpts"
        ),
    }


# ---------------------------------------------------------------- pull routing


def latest_task_rows(dest_root: Path) -> Dict[str, Dict[str, Any]]:
    """output rel -> the newest status row (by end time) of a task producing it, read from the
    pulled ``pods/*/status.json`` files (with the pod name)."""
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted((Path(dest_root) / "pods").glob("*/status.json")):
        try:
            status = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for row in status.get("tasks") or []:
            rel = row.get("output")
            if not rel:
                continue
            old = out.get(rel)
            if old is None or float(row.get("ended") or 0) >= float(old.get("ended") or 0):
                out[rel] = dict(row, pod_name=status.get("pod_name"))
    return out


def quarantine_root(dest_root: Path, pod_name: str) -> Path:
    return Path(dest_root) / "pods" / pod_name / "quarantine"


# ---------------------------------------------------------------- the runner


class StageRunner(rmod.Runner):
    """One volume-mounted pod for one stage (the fan-out Runner's money machinery: account
    ledger reservation, detached watchdog, delete_everything, receipt)."""

    def __init__(
        self,
        fp: Mapping[str, Any],
        sp: Mapping[str, Any],
        allowlist: Mapping[str, Any],
        run_dir: Path,
        *,
        st: stages.Stage,
        commit: str,
        seed: Mapping[str, Any],
        governance: Sequence[Mapping[str, str]],
        gov_blobs: Mapping[str, bytes],
        lanes: lanes_mod.Lanes,
        attempt: int = 1,
        only: Optional[Sequence[int]] = None,
        shards: Optional[int] = None,
        dest_root: Path = spec.ARTIFACT_ROOT,
        extra_pull: Sequence[str] = (),
        stop_root: Optional[Path] = None,
        job_id: Optional[str] = None,
        require_self_delete: bool = True,
        **kw: Any,
    ):
        self.st, self.sp, self.fp = st, sp, fp
        self.commit, self.seed = commit, dict(seed)
        self.governance = [dict(g) for g in governance]
        self.gov_blobs = dict(gov_blobs)
        self.lanes = lanes
        self.attempt, self.only = int(attempt), (None if only is None else tuple(only))
        self.shards = shards
        self.dest_root = Path(dest_root)
        self.extra_pull = [task_agent.validate_rel(r, allow_empty=False) for r in extra_pull]
        self.stop_root = stop_root
        self.require_self_delete = require_self_delete
        prefs = st.vcpu_prefs
        policy = dict(
            fp,
            flavor=stages.FLAVORS[0],
            vcpu_sizes_desc=sorted(prefs, reverse=True),
            max_hourly_per_pod_usd=st.max_usd_per_hr(max(prefs)),
            pod_max_lifetime_seconds=st.max_runtime_seconds,
            pod_delete_grace_seconds=stages.DELETE_GRACE_SECONDS,
            startup_deadline_seconds=max(
                float(fp["startup_deadline_seconds"]), POD_STARTUP_SECONDS
            ),
        )
        job = {
            "job_id": job_id or job_id_for(st, commit, attempt),
            "repo_commit": commit,
            "episodes": [],
            "checkpoints": [c["sha256"] for c in seed["checkpoints"]],
            "max_wall_minutes": (st.max_runtime_seconds + 1800) / 60.0,
            "stage": st.name,
            "attempt": self.attempt,
        }
        kw.setdefault(
            "agent_factory",
            lambda pod_id, token: StudyAgentClient(
                rmod.proxy_url(pod_id, int(fp["agent_port"])), token
            ),
        )
        super().__init__(job, policy, allowlist, run_dir, **kw)
        self.volume = dict(seed["volume"] or {})
        self.plans: Dict[str, Dict[str, Any]] = {}
        self.launched = False
        self.finished = False
        self.health: Dict[str, Any] = {}
        self.first_health_at: Optional[float] = None
        self.pulls: List[Dict[str, Any]] = []
        self.pull_errors: List[str] = []
        self.quarantined: List[str] = []
        self.stop_sent = False
        self.last_balance_check = 0.0
        self.lane_refusals: List[str] = []

    # ------------------------------------------------------------ hooks
    def probe(self, sizes=None):  # noqa: ARG002 - the stage's own preference order
        return usable(probe_stock(self.rp, self.st, self.policy, self.volume["dataCenterId"]))

    def stage_for(self, now: float) -> stages.Stage:
        return stages.stage(
            self.st.name,
            shards=self.shards,
            created=now,
            attempt=self.attempt,
            only=self.only,
            modes=dict(self.st.modes) if self.st.modes else None,
        )

    def pod_body_for(self, name, row, token_sha, now, until):
        st = self.stage_for(now)
        plan = stages.build_plan(
            st,
            commit=self.commit,
            archive_sha256=self.seed["archive_sha256"],
            runtime_id=self.seed["runtime_id"],
            checkpoints=self.seed["checkpoints"],
            governance=self.governance,
            vcpu=int(row["vcpu"]),
            pod_name=name,
            created=now,
        )
        self.plans[name] = plan
        return volume_pod_body(
            self.fp,
            self.sp,
            name,
            self.volume,
            row["flavor"],
            row["vcpu"],
            token_sha,
            plan,
            until,
            self.job["job_id"],
        )

    def next_name(self) -> str:
        prefix = rmod.pod_prefix(self.policy, self.job["job_id"])
        return f"{prefix}{self.run_dir.name}-{self.pod_counter + 1}"

    def create_pod(self, row: Mapping[str, Any]) -> bool:
        if float(row["usd_per_hr"]) > self.st.max_usd_per_hr(row["vcpu"]) + 1e-9:
            self.log("launch_refused_rate", row=row)
            return False
        now = self.clock()
        name, until = self.next_name(), self.pod_until(now)
        try:
            balance = self.account_balance()
        except RunPodError as exc:
            self.log("launch_refused_lane", row=row, reason=f"balance unavailable: {exc}")
            return False
        why = self.lanes.reserve(
            self.st.lane,
            self.st.name,
            name,
            float(row["usd_per_hr"]),
            until,
            balance,
            self.confirm,
            claims=self.st.claims(),
        )
        if why:
            self.lane_refusals.append(why)
            self.log("launch_refused_lane", row=row, reason=why)
            return False
        returned, ok = False, False
        try:
            ok = super().create_pod(row)
            returned = True
        finally:
            pod = next((p for p in self.pods.values() if p.name == name), None)
            if pod is not None:
                self.lanes.bind(name, pod.id, pod.rate)
                self.launched = self.launched or ok
            elif returned and name not in self.held:
                self.lanes.release(name, absent=True)  # a definite refusal: nothing exists
            # else: an unknown create keeps its reservation until check_pending_creates /
            # lanes.reconcile prove the pod absent (two empty listings >= 60 s apart)
        return ok

    def check_pending_creates(self) -> None:
        before = set(self.pending_creates)
        super().check_pending_creates()
        for name in before - set(self.pending_creates):
            pod = next((p for p in self.pods.values() if p.name == name), None)
            if pod is not None:  # it surfaced: tracked (and deleted as an orphan)
                self.lanes.bind(name, pod.id, pod.rate)
            else:  # proven absent
                self.lanes.release(name, absent=True)

    def delete_pod(self, pod, why: str, tries: int = 3) -> None:
        super().delete_pod(pod, why, tries)
        if pod.deleted is not None:  # confirmed gone
            self.lanes.release(pod.name, pod.deleted)

    def prepare_uploads(self, workdir: Path) -> Dict[str, Any]:
        for g in self.governance:
            if hashlib.sha256(self.gov_blobs[g["sha256"]]).hexdigest() != g["sha256"]:
                raise rmod.Abort(f"governance blob for {g['dest']} changed")
        if self.seed.get("problems"):
            raise rmod.Abort("volume not seeded: " + "; ".join(self.seed["problems"]))
        return {
            "volume": self.volume,
            "repo": {
                "commit": self.commit,
                "archive_sha256": self.seed["archive_sha256"],
                "source": "already on the volume (serverless seed)",
            },
            "runtime_id": self.seed["runtime_id"],
            "checkpoints": self.seed["checkpoints"],
            "governance_uploads": self.governance,
            "nothing_else": "only the governance JSON files travel; no keys, no weights",
        }

    def cost_plan(self, sizes_rows=None) -> Dict[str, Any]:
        top = self.st.max_usd_per_hr(max(self.st.vcpu_prefs))
        return {
            "cost": {
                "stage": self.st.name,
                "lane": self.st.lane,
                "attempt": self.attempt,
                "budget_usd_hard_cap": self.budget,
                "worst_case_at_max_rate_usd": self.st.worst_case_usd(top),
                "max_runtime_seconds": self.st.max_runtime_seconds,
                "note": "one pod; worst = rate x (max runtime + delete grace + 1 min) x 1.02",
            }
        }

    def unit_summary(self) -> Dict[str, Any]:
        return {
            "stage": self.st.name,
            "lane": self.st.lane,
            "attempt": self.attempt,
            "only": self.only,
            "commit": self.commit,
            "plans": {n: task_agent.plan_digest(p) for n, p in self.plans.items()},
            "tasks": self.health.get("tasks"),
            "setup": self.health.get("setup"),
            "cpu_model": self.health.get("cpu_model"),
            "guard_marker": self.health.get("guard_marker"),
            "pulls": self.pulls,
            "pull_errors": self.pull_errors,
            "quarantined": self.quarantined,
            "lane_refusals": self.lane_refusals[-5:],
            "lanes": self.lanes.totals(self.lanes.read()),
        }

    # ------------------------------------------------------------ stops
    def post_stop(self, reason: str) -> None:
        """POST /stop to every live pod and wait for its 200 (short timeout)."""
        for pod in self.pods.values():
            if pod.deleted is None and pod.id in self.agents:
                try:
                    agent = self.agents[pod.id]
                    if hasattr(agent, "post_json_short"):
                        agent.post_json_short("/stop", {"reason": reason})
                    else:
                        agent.post_json("/stop", {"reason": reason})
                    self.log("stop_flag_sent", pod=pod.id, reason=reason)
                except rmod.NET_ERRORS as exc:
                    self.log("stop_flag_failed", pod=pod.id, detail=str(exc)[:160])

    def abort_for_lane(self, why: str) -> None:
        self.stop_reason = why
        self.post_stop(why)
        with no_interrupts():
            for pod in list(self.pods.values()):
                if pod.deleted is None:
                    self.delete_pod(pod, why)
        raise rmod.Abort(why)

    def check_balance(self, now: float) -> None:
        stopped = self.lanes.stopped(self.st.lane)  # every loop: a stopped lane aborts its runs
        if stopped:
            self.abort_for_lane(f"lane {self.st.lane} is stopped: {stopped.get('reason')}")
        req = stop_request(self.st.lane, self.stop_root)  # every loop: operator stop requests
        if req and not self.stop_sent and float(req.get("epoch") or 0) >= self.start:
            self.stop_sent = True
            self.post_stop(f"operator: {req.get('reason')}")
        if now - self.last_balance_check < 60 and self.last_balance_check:
            return
        self.last_balance_check = now
        try:
            balance = self.account_balance()
        except RunPodError as exc:
            self.log("balance_unreadable", detail=str(exc)[:160])
            return
        mine = {p.name for p in self.pods.values()}

        def stop_mine(row: Mapping[str, Any]) -> bool:
            if row["name"] not in mine:
                return False
            self.post_stop("balance stop")
            return True

        tripped = enforce_balance_stops(
            self.lanes,
            self.rp,
            balance,
            log=lambda m: self.log("balance_stop", detail=m),
            stop_fn=stop_mine,
            sleep=self.sleep,
        )
        if any(t["lane"] == self.st.lane for t in tripped):
            self.abort_for_lane(f"balance stop on lane {self.st.lane}")

    # ------------------------------------------------------------ pulls
    def pull_one(self, agent, rel: str, dest: Path, label: str) -> bool:
        try:
            out = pull_subtree(agent, rel, dest)
            row = dict(out, written=len(out["written"]), identical=len(out["identical"]))
            row["dest"] = label
            self.pulls.append(row)
            if not out["ok"]:
                self.pull_errors.append(f"{rel}: conflicts {out['conflicts'][:5]}")
            self.log(
                "pulled", rel=rel, dest=label, files=out["files"], conflicts=len(out["conflicts"])
            )
            return bool(out["ok"])
        except (PullError, task_agent.PlanError, tarfile.TarError, *rmod.NET_ERRORS) as exc:
            self.pull_errors.append(f"{rel}: {type(exc).__name__}: {str(exc)[:200]}")
            self.log("pull_failed", rel=rel, detail=str(exc)[:200])
            return False

    def pull_all(self, pod, agent, health: Mapping[str, Any]) -> None:
        """Outputs of tasks that ended ok go to the study tree; outputs of tasks that started
        and did not end ok go to ``pods/<pod>/quarantine/`` (never the study tree). A fetch
        pod routes each requested subtree by the newest pulled status row producing it."""
        try:
            agent.post_json("/hold", {"seconds": HOLD_SECONDS})
        except rmod.NET_ERRORS as exc:
            self.log("hold_failed", detail=str(exc)[:160])
        quarantine = quarantine_root(self.dest_root, pod.name)
        if self.extra_pull:  # fetch pod: status files first, then route
            self.pull_one(agent, "pods", self.dest_root, "study")
            latest = latest_task_rows(self.dest_root)
            for rel in self.extra_pull:
                row = latest.get(rel)
                if row is not None and row.get("state") == "ok":
                    self.pull_one(agent, rel, self.dest_root, "study")
                else:
                    self.quarantined.append(rel)
                    self.pull_one(agent, rel, quarantine, "quarantine")
        for t in health.get("tasks") or []:
            rel = t.get("output")
            if not rel:
                continue
            if t.get("state") == "ok":
                self.pull_one(agent, rel, self.dest_root, "study")
            elif t.get("started") is not None:
                self.quarantined.append(rel)
                self.pull_one(agent, rel, quarantine, "quarantine")
        self.pull_one(agent, f"pods/{pod.name}", self.dest_root, "study")

    # ------------------------------------------------------------ loop
    def tick_stage(self, pod, agent) -> None:
        h = agent.get_json("/health")
        self.health = h
        now = self.clock()
        pod.cpu_model = h.get("cpu_model")
        if pod.state == "booting":
            pod.state = "ready"
            self.first_health_at = now
            self.log(
                "pod_ready",
                pod=pod.id,
                cpu_model=pod.cpu_model,
                setup=h.get("setup", {}).get("state"),
                self_delete_capable=h.get("self_delete_capable"),
            )
            if self.require_self_delete and not h.get("self_delete_capable"):
                raise rmod.Abort(
                    "pod cannot delete itself (no pod-scoped RunPod key): deleting it now"
                )
        setup = (h.get("setup") or {}).get("state")
        if setup == "failed":
            raise rmod.Abort(f"pod setup failed: {(h.get('setup') or {}).get('error')}")
        if setup == "waiting_gov":
            placed = (h.get("governance") or {}).get("placed") or {}
            for g in self.governance:
                if g["sha256"] not in placed:
                    out = agent.put_bytes(f"/in/gov/{g['sha256']}", self.gov_blobs[g["sha256"]])
                    self.log("governance_uploaded", dest=g["dest"], status=out.get("status"))
        if (
            setup != "ready"
            and not h.get("all_finished")
            and self.first_health_at is not None
            and now - self.first_health_at > SETUP_DEADLINE_SECONDS
        ):
            raise rmod.Abort(
                f"pod not setup-ready {SETUP_DEADLINE_SECONDS:.0f} s after first health"
            )
        if h.get("all_finished") and not self.finished:
            self.pull_all(pod, agent, h)
            self.finished = True
            tasks_ok = h.get("all_ok") or not self.plans.get(pod.name, {}).get("tasks")
            if tasks_ok and not self.pull_errors and not (self.extra_pull and self.quarantined):
                self.completed["stage"] = task_agent.plan_digest(self.plans.get(pod.name, {}))
            else:
                self.failed["stage"] = {
                    "tasks_ok": bool(tasks_ok),
                    "pull_errors": self.pull_errors,
                    "quarantined": self.quarantined,
                }
            self.stop_reason = "stage finished"

    def loop(self) -> None:
        startup = float(self.policy["startup_deadline_seconds"])
        hb = float(self.policy["heartbeat_seconds"])
        while not self.finished:
            now = self.clock()
            if now >= self.deadline:
                self.stop_reason = "max wall time reached"
                self.post_stop("runner deadline")
                for pod in self.pods.values():
                    if pod.deleted is None and pod.id in self.agents:
                        try:
                            h = self.agents[pod.id].get_json("/health")
                        except rmod.NET_ERRORS:
                            h = self.health
                        self.pull_all(pod, self.agents[pod.id], h)
                return
            self.check_watchdog()
            self.check_pending_creates()
            self.check_balance(now)
            live = [p for p in self.pods.values() if p.deleted is None]
            if not live:
                if self.launched:
                    raise rmod.Abort("the stage pod is gone before the stage finished")
                if now - self.start > STOCK_WAIT_SECONDS:
                    raise rmod.Abort("no stocked pod within the price ceiling (nothing created)")
                if now - self.last_capacity_check >= 120 or not self.last_capacity_check:
                    self.last_capacity_check = now
                    rows = self.probe()
                    self.log("capacity_probe", stocked=rows)
                    before = len(self.lane_refusals)
                    created = False
                    for row in rows:
                        if self.bad_slots.get((row["vcpu"], row["dc"]), 0) > now:
                            continue  # a create just failed there (runner base: 10 min)
                        if self.launch_allowed(row["usd_per_hr"]) is None and self.create_pod(row):
                            created = True
                            break
                    tried = [r for r in rows if self.bad_slots.get((r["vcpu"], r["dc"]), 0) <= now]
                    if tried and not created and len(self.lane_refusals) - before == len(tried):
                        raise rmod.Abort(
                            f"lane {self.st.lane} refused the reservation (nothing created): "
                            f"{self.lane_refusals[-1]}"
                        )
            for pod in live:
                if pod.id not in self.agents:
                    self.delete_pod(pod, "orphan")
                    continue
                try:
                    self.tick_stage(pod, self.agents[pod.id])
                    pod.last_ok = now
                except rmod.NET_ERRORS as exc:
                    code = getattr(exc, "code", None)
                    if isinstance(code, int) and 400 <= code < 500 and code != 404:
                        raise rmod.Abort(f"agent refused a step ({code}): {str(exc)[:160]}")
                    if pod.state == "booting" and now - pod.created > startup:
                        raise rmod.Abort(f"pod {pod.id} unreachable before the startup deadline")
                    if pod.state == "ready" and now - pod.last_ok > 300:
                        raise rmod.Abort(f"pod {pod.id} lost: {str(exc)[:120]}")
            self.write_state()
            if not self.finished:
                self.sleep(hb)

    def delete_everything(self, attempts: int = 10) -> List[Dict[str, Any]]:
        """Every abort (setup failed / setup deadline / cannot self-delete / pod lost / lane
        stop / deadline): raise the stop flag first on every reachable pod (waiting for the
        200, short timeout), then delete. A finished stage needs no stop flag."""
        if not self.finished:
            try:
                self.post_stop(f"runner exit: {self.stop_reason or 'abort'}")
            except Exception as exc:  # noqa: BLE001 - never skip the deletes below
                self.log("post_stop_failed", detail=repr(exc)[:200])
        return super().delete_everything(attempts)

    def run(self) -> int:
        self.episodes, self.order, self.pending, self.units = {}, ["stage"], [], {}
        return super().run()


# ---------------------------------------------------------------- context / commands


def default_complete_fn(run_root: Path, shard: int, b4: bool) -> Optional[Path]:
    from research.frp_v4_20261007 import evaluate

    fn = getattr(evaluate, "complete_shard_attempt", None)
    if fn is None:
        raise RuntimeError("evaluate.complete_shard_attempt is unavailable (fail closed)")
    return fn(run_root, shard, b4)


class Ctx:
    """Everything a command touches (tests replace the parts)."""

    def __init__(self, **kw: Any):
        self.fp = kw.get("fp") or jobspec.load_policy()
        self.sp = kw.get("sp") or serverless.load_sls_policy()
        self.allow = kw.get("allow") or jobspec.load_allowlist()
        self.registry = kw.get("registry") or serverless.Registry(self.fp)
        self._rp = kw.get("rp")
        self.lanes = kw.get("lanes") or lanes_mod.Lanes()
        self.checks = kw.get("checks") or stages.Checks()
        self.repo = Path(kw.get("repo") or REPO)
        self.root = Path(kw.get("root") or pods_root())
        self.dest_root = Path(kw.get("dest_root") or spec.ARTIFACT_ROOT)
        self.clock = kw.get("clock") or time.time
        self.sleep = kw.get("sleep") or time.sleep
        self.runner_kw = dict(kw.get("runner_kw") or {})
        self.gov_files = kw.get("gov_files")
        self.complete_fn = kw.get("complete_fn") or default_complete_fn
        self.fidelity_mode_fn = kw.get("fidelity_mode_fn") or default_fidelity_mode

    @property
    def rp(self):
        if self._rp is None:
            self._rp = RpClient()
        return self._rp


def phaser_run_root(ctx: Ctx) -> Path:
    return ctx.dest_root / stages.rel_of(spec.PHASE_R_ROOT / stages.PHASER_RUN)


def phaser_mac_attempts(ctx: Ctx, shard: int, b4: bool) -> List[Path]:
    """Every Mac-side attempt dir of ``shard`` (study tree and every pod quarantine)."""
    run_root = phaser_run_root(ctx)
    rel_run = stages.rel_of(spec.PHASE_R_ROOT / stages.PHASER_RUN)
    roots = [run_root] + sorted(ctx.dest_root.glob(f"pods/*/quarantine/{rel_run}"))
    return [d for r in roots for d in stages.phaser_attempt_dirs(r, shard, b4)]


def dir_attempt(path) -> int:
    """Attempt number of a shard dir: ``shard-K`` = 1, ``shard-K.recovery-N`` = N + 1."""
    name = Path(path).name
    if ".recovery-" in name:
        tail = name.rsplit(".recovery-", 1)[1]
        return int(tail) + 1 if tail.isdigit() else 0
    return 1


def shard_history(ctx: Ctx, arm: str, shard: int, b4: bool, held=None) -> Dict[str, Any]:
    """What is known about one Phase R shard: a pod holding it now (live claim), the attempts
    launched (once claims of pods that may have existed) and its Mac-side attempt dirs."""
    held = held if held is not None else ctx.lanes.held_claims(ctx.lanes.read())
    prefix = stages.shard_claim(arm, shard) + "/attempt-"
    return {
        "live": held["live"].get(stages.shard_claim(arm, shard)),
        "attempts": sorted(int(k[len(prefix) :]) for k in held["once"] if k.startswith(prefix)),
        "dirs": [str(d) for d in phaser_mac_attempts(ctx, shard, b4)],
    }


def phaser_free_shards(ctx: Ctx, b4: bool, total: int) -> List[int]:
    """Shards never launched: no pod ever held any attempt of them, no Mac-side attempt dir."""
    arm = spec.ARM_B4 if b4 else spec.ARM_R4
    held = ctx.lanes.held_claims(ctx.lanes.read())
    out = []
    for k in range(int(total)):
        h = shard_history(ctx, arm, k, b4, held)
        if not (h["live"] or h["attempts"] or h["dirs"]):
            out.append(k)
    return out


def pick_block(free: Sequence[int], total: int, vcpu: int) -> Optional[Tuple[int, ...]]:
    """The first aligned block of free shards for a ``vcpu`` pod: the largest block its slot
    pool runs in one wave first (16 / 8 / 4 shards), then the next smaller one after
    fragmentation; never a block that leaves more than half the pool idle (the block stage's
    own sizes stop at 2x its smallest fitting size)."""
    free_set = set(int(k) for k in free)
    pool = stages.pool_of(vcpu)
    for n in sorted(stages.PHASER_BLOCKS, reverse=True):
        if n > pool:
            continue
        for block in stages.phaser_blocks(total, n):
            if set(block) <= free_set and 2 * len(block) >= pool:
                return block
    return None


def phaser_selection(ctx: Ctx, stage_name: str, commit: str, shards, attempt: int):
    """(only, problems) for a Phase R block. Attempt 1: every shard of the block must never have
    been launched (no Mac-side attempt dir, no ledger pod that may have held any attempt of it,
    under any block stage). Attempt N > 1: the block's shards that were launched and have no
    complete attempt (``evaluate.complete_shard_attempt``); none of them may be held by a pod
    now, have had an attempt N, or have an attempt-N dir on the Mac. ``lanes.reserve``
    re-checks the claims under the ledger lock."""
    st = stages.stage(stage_name, shards=shards)
    b4 = st.arm == spec.ARM_B4
    held = ctx.lanes.held_claims(ctx.lanes.read())
    hist = {k: shard_history(ctx, st.arm, k, b4, held) for k in st.shards}
    busy = sorted(k for k, h in hist.items() if h["live"])
    problems = []
    if busy:
        problems.append(f"shards {busy[:6]} are held by a live pod ({hist[busy[0]]['live']})")
    if attempt == 1:
        found = [d for h in hist.values() for d in h["dirs"]]
        if found:
            problems.append(f"attempt dirs already exist for this pod's shards: {found[:4]}")
        launched = sorted(k for k, h in hist.items() if h["attempts"])
        if launched:
            problems.append(f"shards {launched[:6]} were already launched (attempt 1 is once)")
        return None, problems
    run_root = phaser_run_root(ctx)
    try:
        incomplete = [k for k in st.shards if ctx.complete_fn(run_root, k, b4) is None]
    except Exception as exc:  # noqa: BLE001
        return None, problems + [f"shard completeness unreadable: {exc}"]
    only = [k for k in incomplete if hist[k]["attempts"] or hist[k]["dirs"]]
    if not only:
        return [], problems + [
            f"{stage_name}: no launched shard without a complete attempt (nothing to recover)"
        ]
    again = [k for k in only if attempt in hist[k]["attempts"]]
    if again:
        problems.append(f"shards {again[:6]} already had attempt {attempt}")
    # attempts are numbered in time order per shard (the merge takes the first complete one
    # by number): N must exceed every attempt any pod held and every Mac-side attempt dir
    known = {k: set(hist[k]["attempts"]) | {dir_attempt(d) for d in hist[k]["dirs"]} for k in only}
    stale = {k: max(v) for k, v in known.items() if v and max(v) >= attempt}
    if stale and not again:
        k = sorted(stale)[0]
        problems.append(
            f"--attempt {attempt} is not after shard {k}'s attempt {stale[k]} "
            f"(shards {sorted(stale)[:6]}); use --attempt {max(stale.values()) + 1}"
        )
    rel_run = stages.rel_of(spec.PHASE_R_ROOT / stages.PHASER_RUN)
    names = {stages.phaser_out(k, b4, attempt).name: k for k in only}
    clash = [
        d for k in only for d in hist[k]["dirs"] if Path(d).name in names and rel_run in str(d)
    ]
    if clash:
        problems.append(f"attempt-{attempt} dirs already exist: {clash[:4]}")
    return only, problems


def default_fidelity_mode(base: Path) -> str:
    from research.frp_v4_20261007 import fidelity

    return fidelity.next_run_mode(base)


def fidelity_state_dir(dest_root: Path, check: str):
    """``(dir, problem)``: the Mac-side copy of the volume's ``fidelity/<check>`` tree. An ok
    check was pulled into the study tree; a check that did not end ok was pulled (the whole
    volume tree, every attempt) to some pod's quarantine (its own pod's, or a fetch pod's).
    The volume tree only grows (create-only attempts), so the copy with the most attempts is
    the newest (ties: one whose latest attempt finished). ``(None, None)`` = no pulled status
    row shows the check started (a first run); started but no copy anywhere = a problem."""
    from research.frp_v4_20261007 import common

    rel = stages.rel_of(spec.FIDELITY_ROOT / check)
    study = Path(dest_root) / rel
    if study.exists():
        return study, None
    started = []
    for path in sorted((Path(dest_root) / "pods").glob("*/status.json")):
        try:
            status = json.loads(path.read_text())
        except (OSError, ValueError):
            return None, f"{check}: unreadable pod status {path} (fail closed)"
        started += [
            status.get("pod_name") or path.parent.name
            for row in status.get("tasks") or []
            if row.get("output") == rel and row.get("started") is not None
        ]
    copies = [p for p in sorted((Path(dest_root) / "pods").glob(f"*/quarantine/{rel}"))]
    if not copies:
        if started:
            return None, (
                f"{check}: started on pod(s) {sorted(set(started))} but no copy of {rel} was "
                "pulled (pull it first)"
            )
        return None, None

    def rank(path: Path):
        dirs = common.attempt_dirs(path)
        return (len(dirs), bool(dirs) and (dirs[-1] / "result.json").is_file())

    return max(copies, key=rank), None


def unpulled_stage_pods(ctx: Ctx, stage_name: str) -> List[str]:
    """Pods of ``stage_name`` (lane ledger, created) newer than the newest one whose
    ``pods/<name>/status.json`` was pulled: their attempts are not in any Mac-side copy."""
    rows = [
        r
        for r in ctx.lanes.read()["pods"].values()
        if r.get("stage") == stage_name and r.get("id") and r.get("name")
    ]
    pulled = [
        float(r.get("created") or 0)
        for r in rows
        if (ctx.dest_root / "pods" / r["name"] / "status.json").is_file()
    ]
    newest = max(pulled) if pulled else float("-inf")
    return sorted(
        r["name"]
        for r in rows
        if float(r.get("created") or 0) > newest
        and not (ctx.dest_root / "pods" / r["name"] / "status.json").is_file()
    )


def fidelity_selection(ctx: Ctx, stage_name: str):
    """(modes, problems) for a fidelity stage from the Mac-side study state, by the attempt rule
    (``fidelity.next_run_mode``): ok -> skip; never run or guard-stopped -> plain run; failed
    with the recovery unused -> ``--recovery``; recovery used up (KILL), still running or the
    attempt limit -> a problem (the launch refuses). The verdict task always runs."""
    from research.frp_v4_20261007 import common

    modes: Dict[str, str] = {}
    problems: List[str] = []
    unpulled = unpulled_stage_pods(ctx, stage_name)
    if unpulled:
        problems.append(
            f"{stage_name}: pods {unpulled[:3]} ran after the newest pulled status; pull their "
            "pods/<name> and outputs first (the volume may hold attempts the Mac has not seen)"
        )
    for check in stages.FIDELITY_STAGE_CHECKS[stage_name]:
        base, why = fidelity_state_dir(ctx.dest_root, check)
        if why:
            problems.append(why)
            modes[check] = "skip"
            continue
        if base is None:
            modes[check] = "run"
            continue
        try:
            modes[check] = ctx.fidelity_mode_fn(base)
        except common.AttemptRefused as exc:
            problems.append(f"{check}: {exc}")
            modes[check] = "skip"
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{check}: state unreadable at {base}: {exc} (fail closed)")
            modes[check] = "skip"
    return modes, problems


def job_attempt(ctx: Ctx, st: stages.Stage, commit: str, attempt: int) -> int:
    """A fidelity stage's job attempt: the next one without a run dir or a lane-ledger pod
    (attempt 1 = the bare job id, the default: derived); an explicit ``--attempt N`` > 1 must
    be exactly that next one (no reuse, no gaps)."""
    lanes = ctx.lanes.read()["pods"]

    def used(n: int) -> bool:
        jid = job_id_for(st, commit, n)
        return (ctx.root / "runs" / jid).exists() or any(
            name.startswith(f"rpf-{jid}--") for name in lanes
        )

    n = 1
    while used(n):
        n += 1
    if int(attempt) > 1 and int(attempt) != n:
        raise stages.StageError(
            f"{st.name}: --attempt {attempt} is not the next job attempt {n} "
            f"({job_id_for(st, commit, attempt)} already exists or would leave a gap)"
        )
    return n


def resolve_stage(ctx: Ctx, stage_name: str, commit: str, shards, attempt: int):
    """(stage, only, attempt, problems): phaser shard selection or fidelity modes + job
    attempt, else the catalogue entry."""
    if stage_name.startswith("phaser"):
        only, problems = phaser_selection(ctx, stage_name, commit, shards, attempt)
        st = stages.stage(stage_name, shards=shards, attempt=attempt, only=only if only else None)
        return st, only, attempt, problems
    if stage_name in stages.FIDELITY_STAGE_CHECKS:
        modes, problems = fidelity_selection(ctx, stage_name)
        st = stages.stage(stage_name, modes=modes)
        attempt = job_attempt(ctx, st, commit, attempt)
        return dataclasses.replace(st, attempt=attempt), None, attempt, problems
    return stages.stage(stage_name, shards=shards, attempt=attempt), None, attempt, []


def stage_succeeded(ctx: Ctx, st: stages.Stage, commit: str) -> Optional[str]:
    """A receipt with exit 0 for this stage (any attempt) at this commit."""
    base = job_id_for(st, commit, 1)
    for receipt in sorted((ctx.root / "runs").glob(f"{base}*/*/receipt.json")):
        jid = receipt.parent.parent.name
        if jid != base and not jid.startswith(base + "-a"):
            continue
        try:
            if json.loads(receipt.read_text()).get("exit_code") == 0:
                return str(receipt)
        except (OSError, ValueError):
            continue
    return None


def stage_report(
    ctx: Ctx, st: stages.Stage, commit: str, probe: bool, attempt: int = 1, job_id=None
):
    out: Dict[str, Any] = {"stage": st.public(), "commit": commit}
    seed = seed_state(
        commit, repo=ctx.repo, fp=ctx.fp, sp=ctx.sp, allowlist=ctx.allow, registry=ctx.registry
    )
    out["seed_state"] = {k: v for k, v in seed.items() if k != "checkpoints"}
    gov_rows, blobs = [], {}
    try:
        gov_rows, blobs = stages.governance_pins(commit, ctx.gov_files, st.kind)
    except OSError as exc:
        out["governance_error"] = str(exc)
    out["governance"] = gov_rows
    balance = None
    rows: List[Dict[str, Any]] = []
    if probe:
        rows = probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"])
        balance = float(ctx.rp.balance())
        out["stock"] = rows
        out["balance_usd"] = balance
    state = ctx.lanes.read()
    floor = bool((state["lanes"].get(spec.ARM_B4) or {}).get("floor_checked"))
    out["preconditions"] = stages.preconditions(st, commit, ctx.checks, balance, floor)
    if st.lane == spec.ARM_B4 and not probe:
        out["preconditions"] = [p for p in out["preconditions"] if "balance not read" not in p]
        out["preconditions_note"] = "B4 balance floor checked at B4's first launch (or --probe)"
    out["sizes"] = [
        {
            "vcpu": v,
            "max_usd_per_hr": st.max_usd_per_hr(v),
            "worst_case_at_max_usd": st.worst_case_usd(st.max_usd_per_hr(v)),
            "worst_case_at_cpu3c_list_usd": st.worst_case_usd(stages.CPU3C_USD_PER_VCPU_HR * v),
            "stock": (
                [
                    {k: r[k] for k in ("flavor", "stock", "usd_per_hr", "within_cap")}
                    for r in rows
                    if r["vcpu"] == v
                ]
                if probe
                else "not probed (use --probe)"
            ),
        }
        for v in st.vcpu_prefs
    ]
    out["lanes"] = {
        "baseline_balance": state.get("baseline_balance"),
        **ctx.lanes.totals(state, ctx.clock()),
    }
    if probe:
        out["balance_stops_would_trip"] = ctx.lanes.balance_stops(balance)  # report only
    peek = SharedLedger(ctx.fp).peek()
    out["account_ledger"] = {
        "spent_usd": peek["spent_usd"],
        "reserved_usd": peek["reserved_usd"],
        "project_cap_usd": ctx.fp["project_cap_usd"],
        "cap_headroom_usd": round(
            float(ctx.fp["project_cap_usd"]) - peek["spent_usd"] - peek["reserved_usd"], 3
        ),
        "balance_headroom_usd": (
            None
            if balance is None
            else round(balance - float(ctx.fp["global_floor_usd"]) - peek["reserved_usd"], 3)
        ),
    }
    jid = job_id or job_id_for(st, commit, attempt)
    if seed["volume"] and seed["archive_sha256"]:
        now = ctx.clock()
        name = f"rpf-{jid}--run-{datetime.fromtimestamp(now, timezone.utc):%Y%m%dT%H%M%SZ}-1"
        try:
            plan = stages.build_plan(
                stages.stage(
                    st.name,
                    shards=st.shard_total,
                    created=now,
                    attempt=st.attempt,
                    only=st.shards if st.kind == "phaser" else None,
                    modes=dict(st.modes) if st.modes else None,
                ),
                commit=commit,
                archive_sha256=seed["archive_sha256"],
                runtime_id=seed["runtime_id"],
                checkpoints=seed["checkpoints"],
                governance=gov_rows,
                vcpu=st.vcpu_prefs[0],
                pod_name=name,
                created=now,
            )
            body = volume_pod_body(
                ctx.fp,
                ctx.sp,
                name,
                seed["volume"],
                stages.FLAVORS[0],
                st.vcpu_prefs[0],
                "x" * 64,
                plan,
                plan["self_delete_epoch"],
                jid,
            )
            out["pod_body"] = redacted_body(body)
        except (stages.StageError, task_agent.PlanError, KeyError) as exc:
            out["pod_body_error"] = str(exc)
    out["job_id"] = jid
    out["launch_command"] = (
        f"{PY} -m research.frp_v4_20261007.pods.podrun launch {st.name} --commit {commit}"
        + (f" --shards {st.shard_total}" if st.shard_total else "")
        + (f" --attempt {attempt}" if attempt > 1 else "")
        + " --confirm"
    )
    return out, seed, gov_rows, blobs, rows


def meta_total(meta: str, shards: Optional[int]) -> int:
    b4 = meta == "phaser-b4"
    return int(shards or (stages.DEFAULT_PHASER_B4_SHARDS if b4 else stages.DEFAULT_PHASER_SHARDS))


def meta_probe_stage(meta: str, shards: Optional[int]) -> stages.Stage:
    """A stand-in for probing a meta stage's stock: every pod size, LARGEST first (fewer pods
    and runners; the per-vCPU price is the same), the block lane and price ceiling."""
    b4 = meta == "phaser-b4"
    total = meta_total(meta, shards)
    first = stages.phaser_blocks(total, stages.PHASER_BLOCKS[0])[0]
    st = stages.stage(stages.phaser_name(first[0], first[-1], b4), shards=total)
    return dataclasses.replace(st, vcpu_prefs=tuple(sorted(stages.POD_SIZES, reverse=True)))


def resolve_meta(ctx: Ctx, meta: str, shards, rows: Sequence[Mapping[str, Any]]):
    """(block stage name or None, info): the next free aligned block for the first stocked row
    (``pick_block``). Recovery is never meta: it names its block."""
    b4 = meta == "phaser-b4"
    total = meta_total(meta, shards)
    free = phaser_free_shards(ctx, b4, total)
    info: Dict[str, Any] = {"meta": meta, "shard_total": total, "free_shards": free}
    for row in rows:
        block = pick_block(free, total, int(row["vcpu"]))
        if block:
            info["row"] = dict(row)
            return stages.phaser_name(block[0], block[-1], b4), info
    return None, info


def meta_plan(a, ctx: Ctx) -> int:
    probe = meta_probe_stage(a.stage, a.shards)
    total = meta_total(a.stage, a.shards)
    free = phaser_free_shards(ctx, a.stage == "phaser-b4", total)
    blocks = {}
    for v in stages.POD_SIZES:
        block = pick_block(free, total, v)
        blocks[v] = (
            stages.phaser_name(block[0], block[-1], a.stage == "phaser-b4") if block else None
        )
    out: Dict[str, Any] = {
        "meta": a.stage,
        "dry_run": True,
        "shard_total": total,
        "free_shards": free,
        "block_by_vcpu": blocks,
        "worst_case_by_vcpu": {
            v: probe.worst_case_usd(probe.max_usd_per_hr(v)) for v in stages.POD_SIZES
        },
        "poll_command": (
            f"{PY} -m research.frp_v4_20261007.pods.podrun poll {a.stage} --commit {a.commit}"
            + (f" --shards {total}" if a.shards else "")
            + " --confirm"
        ),
        "note": "each poll launches ONE block pod (blocking until it is done); run several "
        "pollers for parallel pods (the ledger claims keep their shards disjoint)",
    }
    if a.probe:
        rows = usable(probe_stock(ctx.rp, probe, ctx.fp, ctx.sp["data_center"]))
        out["stock"] = rows
        out["next_block"] = resolve_meta(ctx, a.stage, a.shards, rows)[0]
    if a.attempt != 1:
        out["problems"] = ["recovery is per block: launch phaser-<lo>-<hi> --attempt N"]
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def cmd_plan(a, ctx: Ctx) -> int:
    """Read-only: with --probe it reads stock and balance and REPORTS a balance stop that
    would trip (it never deletes; launch/poll --confirm and stop enforce)."""
    if a.stage in stages.META_STAGES:
        return meta_plan(a, ctx)
    st, _only, attempt, problems = resolve_stage(ctx, a.stage, a.commit, a.shards, a.attempt)
    out = stage_report(ctx, st, a.commit, bool(a.probe), attempt)[0]
    out["attempt_problems"] = problems
    out["dry_run"] = True
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def launch(
    ctx: Ctx,
    stage_name: str,
    commit: str,
    *,
    shards=None,
    confirm=False,
    attempt=1,
    extra_pull: Sequence[str] = (),
    review: Optional[str] = None,
    st=None,
) -> int:
    only = None
    if st is None:
        st, only, attempt, problems = resolve_stage(ctx, stage_name, commit, shards, attempt)
        if problems:
            print("refusing: " + "; ".join(problems), file=sys.stderr)
            return 2
    # a Phase R recovery is decided per shard (no complete attempt, pre-registered), not by a
    # block's receipt; attempt 1 of a block is guarded by the shard claims
    if st.kind != "fetch" and not (st.kind == "phaser" and attempt > 1):
        done = stage_succeeded(ctx, st, commit)
        if done:
            print(f"refusing: {st.name} already succeeded ({done})", file=sys.stderr)
            return 2
    if review and confirm:
        ctx.lanes.review(st.lane, review)
    elif review:
        print("note: --lane-stop-reviewed takes effect only with --confirm", file=sys.stderr)
    jid = None
    if st.kind == "fetch":
        stamp = datetime.fromtimestamp(ctx.clock(), timezone.utc).strftime("%Y%m%dt%H%M%S")
        jid = f"{job_id_for(st, commit, attempt)}-{stamp}"
    out, seed, gov_rows, blobs, _ = stage_report(
        ctx, st, commit, probe=False, attempt=attempt, job_id=jid
    )
    balance = float(ctx.rp.balance())
    if confirm:
        tripped = enforce_balance_stops(ctx.lanes, ctx.rp, balance, sleep=ctx.sleep)
        reconciled = ctx.lanes.reconcile(ctx.rp)
    else:
        tripped, reconciled = ctx.lanes.balance_stops(balance), None
    state = ctx.lanes.read()
    floor = bool((state["lanes"].get(spec.ARM_B4) or {}).get("floor_checked"))
    problems = stages.preconditions(st, commit, ctx.checks, balance, floor)
    problems += [f"volume not seeded: {p}" for p in seed["problems"]]
    if out.get("governance_error"):
        problems.append(out["governance_error"])
    lane_state = state["lanes"].get(st.lane) or {}
    if lane_state.get("stopped"):
        problems.append(
            f"lane {st.lane} is stopped ({lane_state['stopped']['reason']}): pass "
            '--lane-stop-reviewed "<note>" --confirm after review'
        )
    topup = ctx.lanes.topup_problem(state, balance)
    if topup:
        problems.append(topup)
    rows = usable(probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"]))
    top = st.max_usd_per_hr(max(st.vcpu_prefs))
    summary = {
        "stage": st.name,
        "lane": st.lane,
        "attempt": attempt,
        "shards": list(st.shards),
        "balance_usd": balance,
        "balance_stops": tripped,
        "lanes_reconciled": reconciled,
        "stock": rows,
        "first_choice": rows[0] if rows else None,
        "usd_per_hr": rows[0]["usd_per_hr"] if rows else None,
        "worst_case_usd": st.worst_case_usd(rows[0]["usd_per_hr"]) if rows else None,
        "worst_case_cap_usd": st.worst_case_usd(top),
        "problems": problems,
        "seed_command": seed["seed_command"] if seed["problems"] else None,
    }
    print(json.dumps(summary, indent=1, sort_keys=True, default=str))
    if problems:
        print("refusing: " + "; ".join(problems), file=sys.stderr)
        return 2
    if not rows:
        print("no stocked pod within the price ceiling; nothing created", file=sys.stderr)
        return EXIT_NO_STOCK
    if not confirm:
        print("dry run: add --confirm to create the pod (spends money)", file=sys.stderr)
        return 0
    stamp = datetime.fromtimestamp(ctx.clock(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jid = jid or job_id_for(st, commit, attempt)
    runner = StageRunner(
        ctx.fp,
        ctx.sp,
        ctx.allow,
        ctx.root / "runs" / jid / f"run-{stamp}",
        st=st,
        commit=commit,
        seed=seed,
        governance=gov_rows,
        gov_blobs=blobs,
        lanes=ctx.lanes,
        attempt=attempt,
        only=only,
        shards=st.shard_total,
        dest_root=ctx.dest_root,
        extra_pull=extra_pull,
        stop_root=ctx.root,
        job_id=jid,
        rp=ctx.rp,
        budget=st.worst_case_usd(top) + 0.01,
        confirm=True,
        repo=ctx.repo,
        clock=ctx.clock,
        sleep=ctx.sleep,
        **ctx.runner_kw,
    )
    code = runner.run()
    print(
        json.dumps(
            {
                "stage": st.name,
                "exit_code": code,
                "stop_reason": runner.stop_reason,
                "run_dir": str(runner.run_dir),
            }
        )
    )
    return code


def meta_launch(a, ctx: Ctx, rows=None) -> int:
    """One meta step: pick the next free block for the stock in hand and launch it."""
    if a.attempt != 1:
        print("refusing: recovery is per block (phaser-<lo>-<hi> --attempt N)", file=sys.stderr)
        return 2
    if rows is None:
        rows = usable(
            probe_stock(ctx.rp, meta_probe_stage(a.stage, a.shards), ctx.fp, ctx.sp["data_center"])
        )
    name, info = resolve_meta(ctx, a.stage, a.shards, rows)
    print(json.dumps({k: v for k, v in info.items()}, sort_keys=True, default=str), flush=True)
    if name is None:
        if not info["free_shards"]:
            print(f"{a.stage}: every shard was launched (recover per block)", file=sys.stderr)
            return 2
        print("no stocked pod within the price ceiling; nothing created", file=sys.stderr)
        return EXIT_NO_STOCK
    print(json.dumps({"meta": a.stage, "block": name}), flush=True)
    if not a.confirm:
        cmd = f"{PY} -m research.frp_v4_20261007.pods.podrun launch {name} --commit {a.commit}"
        print(
            "stock found; launch with: "
            + cmd
            + (f" --shards {a.shards}" if a.shards else "")
            + " --confirm"
        )
        return 0
    return launch(
        ctx,
        name,
        a.commit,
        shards=a.shards,
        confirm=True,
        attempt=1,
        review=a.lane_stop_reviewed,
    )


def cmd_launch(a, ctx: Ctx) -> int:
    if a.stage in stages.META_STAGES:
        return meta_launch(a, ctx)
    return launch(
        ctx,
        a.stage,
        a.commit,
        shards=a.shards,
        confirm=a.confirm,
        attempt=a.attempt,
        review=a.lane_stop_reviewed,
    )


def append_poll(root: Path, row: Mapping[str, Any]) -> None:
    path = poll_log_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(dict(row), sort_keys=True) + "\n")


def cmd_poll(a, ctx: Ctx) -> int:
    """Probe every ``--every`` s (at most ``--max-polls``); on stock: launch with --confirm,
    else print the launch command. The probe uses the RESOLVED stage's pod sizes (a fidelity
    stage's sizes follow the checks still to run; a meta stage probes every size and picks a
    block for the stock found)."""
    meta = a.stage in stages.META_STAGES
    if meta:
        if a.attempt != 1:
            print("refusing: recovery is per block (phaser-<lo>-<hi> --attempt N)", file=sys.stderr)
            return 2
        st = meta_probe_stage(a.stage, a.shards)
    else:
        st, _only, _attempt, problems = resolve_stage(ctx, a.stage, a.commit, a.shards, a.attempt)
        if problems:
            print("refusing: " + "; ".join(problems), file=sys.stderr)
            return 2
    for i in range(int(a.max_polls)):
        if i:
            ctx.sleep(float(a.every))
        rows = usable(probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"]))
        now = ctx.clock()
        append_poll(
            ctx.root,
            {
                "stage": a.stage,
                "epoch": now,
                "utc": utc_now(),
                "stocked": bool(rows),
                "every": float(a.every),
                "rows": rows[:6],
                "poll": i + 1,
            },
        )
        print(json.dumps({"poll": i + 1, "stage": a.stage, "stocked": rows[:6]}), flush=True)
        if rows:
            if meta:
                code = meta_launch(a, ctx, rows)
                if code == EXIT_NO_STOCK:  # stocked, but the picked size vanished: poll on
                    continue
                return code
            if a.confirm:
                return launch(
                    ctx,
                    st.name,
                    a.commit,
                    shards=a.shards,
                    confirm=True,
                    attempt=a.attempt,
                    review=a.lane_stop_reviewed,
                )
            rst, _only, attempt, problems = resolve_stage(
                ctx, st.name, a.commit, a.shards, a.attempt
            )
            if problems:
                print("stock found but refusing: " + "; ".join(problems), file=sys.stderr)
                return 2
            print(
                "stock found; launch with: "
                + stage_report(ctx, rst, a.commit, False, attempt)[0]["launch_command"]
            )
            return 0
    print(f"no stock after {a.max_polls} polls: pause and report")
    return EXIT_NO_STOCK


STOCK_DCS = ("EU-RO-1", "EU-SE-1", "EUR-IS-1", "US-CA-2", "US-NE-1")  # NOTES 2026-10-06


def cmd_stock(a, ctx: Ctx) -> int:
    """Read-only: the stage's stocked sizes in several data centers (pods can only run in the
    volume's DC today; this measures what a second volume would buy). Never creates."""
    if a.stage in stages.META_STAGES:
        st = meta_probe_stage(a.stage, a.shards)
    else:
        st = resolve_stage(ctx, a.stage, a.commit, a.shards, a.attempt)[0]
    dcs = [d.strip() for d in (a.dcs or ",".join(STOCK_DCS)).split(",") if d.strip()]
    out = {
        "stage": a.stage,
        "vcpu_prefs": list(st.vcpu_prefs),
        "volume_dc": ctx.sp["data_center"],
        "read_only": True,
        "by_dc": {dc: probe_stock(ctx.rp, st, ctx.fp, dc) for dc in dcs},
    }
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def cmd_status(a, ctx: Ctx) -> int:
    """Reports only: a balance stop that would trip is shown, never enforced here."""
    state = ctx.lanes.read()
    out: Dict[str, Any] = {
        "baseline_balance": state.get("baseline_balance"),
        "rebaselines": state.get("rebaselines"),
        "lanes": ctx.lanes.totals(state, ctx.clock()),
        "pods": state["pods"],
    }
    path = poll_log_path(ctx.root)
    out["poll_log_tail"] = (
        [json.loads(line) for line in path.read_text().splitlines()[-10:]] if path.exists() else []
    )
    out["receipts"] = sorted(str(p) for p in (ctx.root / "runs").glob("*/*/receipt.json"))
    if not a.offline:
        balance = float(ctx.rp.balance())
        out["balance_usd"] = balance
        out["balance_stops_would_trip"] = ctx.lanes.balance_stops(balance)
        out["live_frp4_pods"] = [
            {k: p.get(k) for k in ("id", "name", "desiredStatus", "costPerHr")}
            for p in ctx.rp.list_pods()
            if str(p.get("name", "")).startswith(NAME_PREFIX)
        ]
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def cmd_fetch(a, ctx: Ctx, rels: Sequence[str]) -> int:
    if not rels:
        print("refusing: fetch needs at least one --rel SUBTREE", file=sys.stderr)
        return 2
    rels = [task_agent.validate_rel(r, allow_empty=False) for r in rels]
    return launch(
        ctx,
        "fetch",
        a.commit,
        confirm=a.confirm,
        attempt=1,
        extra_pull=rels,
        review=a.lane_stop_reviewed,
    )


def cmd_pull(a, ctx: Ctx) -> int:
    st = stages.stage(a.stage, shards=a.shards, attempt=a.attempt)
    return cmd_fetch(a, ctx, list(st.pull))


def cmd_stop(a, ctx: Ctx) -> int:
    live = ctx.lanes.live_pods(a.lane)
    out = {
        "lane": a.lane,
        "reason": a.reason,
        "live_pods": [p["name"] for p in live],
        "delete": bool(a.delete),
        "confirm": bool(a.confirm),
    }
    print(json.dumps(out))
    if not a.confirm:
        print(
            "dry run: --confirm writes the stop request (the running launch raises the pod "
            "stop flag); --delete also deletes the lane's pods now",
            file=sys.stderr,
        )
        return 0
    path = ctx.root / STOP_REQUESTS / f"{a.lane}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"lane": a.lane, "reason": a.reason, "epoch": ctx.clock(), "utc": utc_now()})
    )
    bad = []
    if a.delete:
        # the running launch raises the stop flag at its next loop (it holds the token):
        # give it about one heartbeat, then delete what is still live
        print(f"waiting {OWNER_WAIT_SECONDS:.0f} s for the owning runners", file=sys.stderr)
        ctx.sleep(OWNER_WAIT_SECONDS)
        live = ctx.lanes.live_pods(a.lane)
        with no_interrupts():
            for p in live:
                if not p.get("id"):
                    bad.append(p["name"])
                    continue
                try:
                    ctx.rp.delete_pod(p["id"], confirm=True)
                    ctx.lanes.release(p["name"])
                except RunPodError as exc:
                    bad.append(p["name"])
                    print(f"!!! delete of {p['id']} failed: {exc}", file=sys.stderr)
    return 0 if not bad else 5


def cmd_baseline(a, ctx: Ctx, rebase: bool) -> int:
    balance = float(ctx.rp.balance())
    state = ctx.lanes.read()
    print(json.dumps({"balance_usd": balance, "baseline": state.get("baseline_balance")}))
    if not a.confirm:
        print("dry run: add --confirm", file=sys.stderr)
        return 0
    if rebase:
        if not str(a.note or "").strip():
            print('refusing: rebaseline needs --note "<user top-up note>"', file=sys.stderr)
            return 2
        print(json.dumps(ctx.lanes.rebaseline(balance, a.note)))
        return 0
    if not ctx.lanes.set_baseline(balance, a.note or ""):
        print("refusing: the baseline is already set (rebaseline after a top-up)", file=sys.stderr)
        return 2
    return 0


def cmd_reconcile(a, ctx: Ctx) -> int:
    print(json.dumps(ctx.lanes.reconcile(ctx.rp), sort_keys=True))
    return 0


def cmd_cleanup(a, ctx: Ctx) -> int:
    peek = SharedLedger(ctx.fp).peek()
    live_jobs = [j for j in peek["live_jobs"] if str(j).startswith(JOB_PREFIX)]
    if live_jobs and a.confirm and not a.force:
        print(
            f"refusing: live frp4 runs would lose pods: {live_jobs} (use --force)", file=sys.stderr
        )
        return 2
    pods = [p for p in ctx.rp.list_pods() if str(p.get("name", "")).startswith(NAME_PREFIX)]
    print(
        json.dumps(
            {
                "prefix": NAME_PREFIX,
                "pods": [{"id": p["id"], "name": p["name"]} for p in pods],
                "confirm": bool(a.confirm),
            }
        )
    )
    if not a.confirm:
        return 0
    by_id = {p.get("id"): p["name"] for p in ctx.lanes.read()["pods"].values()}
    with no_interrupts():
        for p in pods:
            try:
                ctx.rp.delete_pod(p["id"], confirm=True)
                if p["id"] in by_id:
                    ctx.lanes.release(by_id[p["id"]])
            except RunPodError as exc:
                print(f"!!! delete of {p['id']} failed: {exc}", file=sys.stderr)
    left = [p for p in ctx.rp.list_pods() if str(p.get("name", "")).startswith(NAME_PREFIX)]
    print(json.dumps({"left": [p["id"] for p in left]}))
    return 0 if not left else 5


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp_, stage=True, commit=True):
        if stage:
            sp_.add_argument("stage")
        if commit:
            sp_.add_argument("--commit", required=True)
        sp_.add_argument("--shards", type=int, default=None)
        sp_.add_argument("--attempt", type=int, default=1)
        sp_.add_argument("--confirm", action="store_true")
        sp_.add_argument("--lane-stop-reviewed", default=None, metavar="NOTE")

    pl = sub.add_parser("plan")
    common(pl)
    pl.add_argument("--probe", action="store_true", help="read-only stock / $/hr / balance")
    common(sub.add_parser("launch"))
    po = sub.add_parser("poll")
    common(po)
    po.add_argument("--every", type=float, default=1800.0)
    po.add_argument("--max-polls", type=int, default=4)
    st = sub.add_parser("status")
    st.add_argument("--offline", action="store_true")
    sk = sub.add_parser("stock", help="read-only stock of a stage's sizes in several DCs")
    sk.add_argument("stage")
    sk.add_argument("--commit", required=True)
    sk.add_argument("--shards", type=int, default=None)
    sk.add_argument("--attempt", type=int, default=1)
    sk.add_argument("--dcs", default=None, help=f"comma list (default {','.join(STOCK_DCS)})")
    common(sub.add_parser("pull"))
    fe = sub.add_parser("fetch")
    common(fe, stage=False)
    fe.add_argument("--rel", action="append", default=[], help="subtree of the study tree")
    so = sub.add_parser("stop")
    so.add_argument("--lane", choices=sorted(spec.LANE_CAPS_USD), required=True)
    so.add_argument("--reason", required=True)
    so.add_argument("--confirm", action="store_true")
    so.add_argument("--delete", action="store_true")
    for name in ("baseline", "rebaseline"):
        b = sub.add_parser(name)
        b.add_argument("--note", default="")
        b.add_argument("--confirm", action="store_true")
    sub.add_parser("reconcile")
    cl = sub.add_parser("cleanup")
    cl.add_argument("--confirm", action="store_true")
    cl.add_argument("--force", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None, ctx: Optional[Ctx] = None) -> int:
    a = build_parser().parse_args(argv)
    ctx = ctx or Ctx()
    if getattr(a, "commit", None) and not task_agent.COMMIT_RE.match(a.commit):
        print("--commit must be the full 40-hex commit", file=sys.stderr)
        return 2
    if getattr(a, "attempt", 1) < 1:
        print("--attempt must be >= 1", file=sys.stderr)
        return 2
    try:
        handlers = {
            "plan": cmd_plan,
            "launch": cmd_launch,
            "poll": cmd_poll,
            "status": cmd_status,
            "stock": cmd_stock,
            "pull": cmd_pull,
            "fetch": lambda a_, c_: cmd_fetch(a_, c_, a_.rel),
            "stop": cmd_stop,
            "baseline": lambda a_, c_: cmd_baseline(a_, c_, rebase=False),
            "rebaseline": lambda a_, c_: cmd_baseline(a_, c_, rebase=True),
            "reconcile": cmd_reconcile,
            "cleanup": cmd_cleanup,
        }
        return handlers[a.cmd](a, ctx)
    except (stages.StageError, task_agent.PlanError, jobspec.JobError, ValueError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
