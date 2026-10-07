#!/usr/bin/env python3
"""Phase R pod runner (Mac CLI) of the generic pod path. Dry run unless ``--confirm``; never
prints secrets. A fork of FRP-v4's ``pods/podrun.py`` for ONE study profile (``--study``, default
this branch's: FRP-v5-S2), Phase R only (FRP-v5-H addendum P1; S2 addendum P1: per-hero speed
classes, several waves, a $30 stop under a $40 lane, and no identity / Phase R launch while
FRP-v5-H's ``rpf-frp5h-`` pods are listed).

One stage = ONE volume-mounted CPU pod (cpu3c, then cpu5c; SECURE; the data center of the
private network volume) running the stage's fixed task list with ``task_agent.py`` (shipped in
the start command). Code, checkpoints and the runtime venv are already on the volume
(``python -m research.runpod_fanout.serverless seed --commit P --only-ckpts ...``: the git
archive of ``P`` and the allow-listed checkpoints); the runner uploads only the sha-pinned
governance JSON files. Outputs land on the volume and are pulled create-only (sha-verified
against the pod's index) to the Mac; outputs of tasks that did not end ok go to
``pods/<pod>/quarantine/``, never into the study tree::

    podrun.py plan     STAGE --commit P [--probe]       # read-only (--probe: stock, $/hr, balance)
    podrun.py launch   identity --commit P --confirm    # the identity check's pod half
    podrun.py launch   phaser --commit P --confirm      # the next free Phase R block for the
                                                        #   stocked size (4x rule at launch)
    podrun.py launch   phaser-<lo>-<hi> --commit P [--attempt N] --confirm
    podrun.py poll     phaser --commit P [--every 600] [--max-polls 6] --confirm
    podrun.py status   [--offline]                      # reports only (never deletes)
    podrun.py stock    phaser --commit P [--dcs A,B]    # read-only stock in other DCs
    podrun.py pull     STAGE --commit P --confirm       # a fetch pod pulls STAGE's outputs
    podrun.py fetch    --commit P --rel SUBTREE ... --confirm
    podrun.py stop     --reason R --confirm [--delete]
    podrun.py baseline --confirm [--note N]             # BEFORE seeding (seeding counts)
    podrun.py rebaseline --confirm --note "<user top-up note>"
    podrun.py reconcile                                 # lane ledger vs GET /pods
    podrun.py cleanup  --confirm                        # delete ONLY rpf-<short>- pods
    podrun.py codeid   --commit P                       # decision-code byte identity report

Money safety (addendum P1 section 7): every launch reserves its worst case (rate x (max runtime +
delete grace + 1 min) x 1.02) in the study's lane ledger (``lanes.py``: one lane, $10, balance
delta attributed to this study after subtracting other studies' pods) AND in the account-level
SharedLedger (project cap, $5 floor). Each pod has an agent hard deadline, pod-side self-deletes
(epoch, done grace, 45 min without runner contact; a pod whose /health says it cannot
self-delete is deleted at once), a detached local watchdog and the runner's delete. A balance
stop (checked every runner loop; ``launch/poll --confirm`` enforce it too) marks the lane
stopped, raises the pods' stop flag and deletes the lane's pods; new pods are refused until
``--lane-stop-reviewed "<note>" --confirm``. No serverless fallback.
"""

from __future__ import annotations

import argparse
import contextlib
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

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.pod_phaser import lanes as lanes_mod  # noqa: E402
from research.pod_phaser import profile as profiles  # noqa: E402
from research.pod_phaser import rule4x, stages, task_agent  # noqa: E402
from research.pod_phaser.profile import StudyProfile  # noqa: E402
from research.runpod_fanout import jobspec  # noqa: E402
from research.runpod_fanout import serverless  # noqa: E402
from research.runpod_fanout import runner as rmod  # noqa: E402
from research.runpod_fanout.ledger import SharedLedger  # noqa: E402
from research.runpod_fanout.rp_client import RpClient, RunPodError  # noqa: E402

AGENT_SOURCE = Path(task_agent.__file__).resolve()
EXIT_NO_STOCK = 7
PY = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"
STOP_REQUESTS = "stop-requests"
HOLD_SECONDS = 3600
PULL_TIMEOUT = 900.0
SPEED_REFUSE_FACTOR = 3.0  # P1 E4 (user 2026-10-07): refuse a host > 3x slower than identity's
POD_STARTUP_SECONDS = 900.0  # volume pods: image pull + archive extract + runtime probe
STOCK_WAIT_SECONDS = 900.0  # inside a launch: stock vanished since the pre-probe
SETUP_DEADLINE_SECONDS = 900.0  # the agent must be setup-ready this long after first health
STOP_TIMEOUT = 20.0
OWNER_WAIT_SECONDS = 45.0  # ~one runner heartbeat (30 s) + slack before deleting others' pods
STOCK_DCS = ("EU-RO-1", "EU-SE-1", "EUR-IS-1", "US-CA-2", "US-NE-1")


class PullError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_id_for(profile: StudyProfile, st: stages.Stage, commit: str, attempt: int = 1) -> str:
    jid = f"{profile.job_prefix}{st.name}-{commit[:8]}" + (
        f"-a{int(attempt)}" if attempt > 1 else ""
    )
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


def apply_pull(
    rel: str,
    index: Sequence[Mapping[str, Any]],
    blob: bytes,
    dest_root: Path,
    exclude: Sequence[str] = (),
):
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
    skipped = sorted(n for n in got if any(n == e or n.startswith(e + "/") for e in exclude))
    out = {
        "rel": rel,
        "files": len(got) - len(skipped),
        "written": [],
        "identical": [],
        "conflicts": [],
        "excluded": len(skipped),
    }
    for name in sorted(set(got) - set(skipped)):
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


def pull_subtree(
    agent: Any, rel: str, dest_root: Path, exclude: Sequence[str] = ()
) -> Dict[str, Any]:
    rel = task_agent.validate_rel(rel)
    q = urllib.parse.quote(rel, safe="")
    index = agent.get_json(f"/index?rel={q}")
    if not isinstance(index, list):
        raise PullError(f"bad index for {rel!r}")
    blob = agent.get_bytes_long(f"/tar?rel={q}")
    return apply_pull(rel, index, blob, dest_root, exclude)


# ---------------------------------------------------------------- pod body / probe


def volume_pod_body(
    profile: StudyProfile,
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
    if not name.startswith(profile.name_prefix) or stages.forbidden_fragment(name):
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
            "POD_PHASER_VOLUME_ROOT": serverless.volume_root(sp),
            "POD_PHASER_PLAN_JSON": json.dumps(plan, sort_keys=True, separators=(",", ":")),
        },
        "dockerStartCmd": serverless.start_command(AGENT_SOURCE, "/r/task_agent.py"),
    }


def redacted_body(body: Mapping[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(body))
    out["env"]["FANOUT_TOKEN_SHA256"] = "<sha256 of a fresh token>"
    out["env"]["POD_PHASER_PLAN_JSON"] = json.loads(out["env"]["POD_PHASER_PLAN_JSON"])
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
    """Trip the balance stop: mark the lane stopped (every live runner sees it on its next loop,
    raises its pods' stop flag and deletes them); pods this caller owns (``stop_fn`` True after
    its POST /stop) are deleted at once; for the others it waits ``wait_seconds`` for their
    runners, then deletes whatever is still live."""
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
        lanes.mark_stopped(tripped[0]["reason"])
        log(f"BALANCE STOP lane {lanes.lane}: {tripped[0]['reason']}")
        others = []
        for pod in lanes.live_pods():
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
        for pod in lanes.live_pods():
            delete(pod)
    return tripped


def stop_request(lane: str, root: Path) -> Optional[Dict[str, Any]]:
    path = Path(root) / STOP_REQUESTS / f"{lane}.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- seed state


def seed_command(commit: str, shas: Sequence[str]) -> str:
    return (
        f"{PY} -m research.runpod_fanout.serverless seed --commit {commit} "
        f"--only-ckpts {','.join(shas)}   # dry run; then add --budget <budget_needed> --confirm"
    )


def seed_state(
    profile: StudyProfile,
    commit: str,
    *,
    repo: Path,
    fp: Mapping[str, Any],
    sp: Mapping[str, Any],
    allowlist: Mapping[str, Any],
    registry: Optional[serverless.Registry] = None,
    rid: Optional[str] = None,
    artifact_ckpts: Optional[Sequence[Mapping[str, str]]] = None,
) -> Dict[str, Any]:
    """The volume must hold the commit archive, the plan's checkpoints (pool + incumbent) and the
    pinned trained marks, and the READY runtime; the archive sha is recomputed here from git."""
    reg = (registry or serverless.Registry(fp)).read()
    rid = rid or serverless.runtime_id(fp, sp)
    problems: List[str] = []
    try:
        ckpts = stages.plan_checkpoints(profile, allowlist)
    except stages.StageError as exc:
        ckpts, problems = [], [str(exc)]
    if artifact_ckpts is None:
        try:
            artifact_ckpts = stages.artifact_checkpoints(profile, allowlist)
        except (stages.StageError, OSError, ValueError) as exc:
            artifact_ckpts, problems = [], problems + [str(exc)]
    shas = [c["sha256"] for c in ckpts] + [c["sha256"] for c in artifact_ckpts]
    work = Path(tempfile.mkdtemp(prefix="pod-phaser-archive-"))
    try:
        archive_sha = jobspec.git_archive(Path(repo), commit, work / "repo.tar.gz")
    except jobspec.JobError as exc:
        archive_sha = None
        problems.append(f"git archive failed: {exc}")
    else:
        problems += serverless.seed_problems(reg, commit, archive_sha, shas, rid)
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
        "artifact_checkpoints": list(artifact_ckpts),
        "problems": problems,
        "seed_command": seed_command(commit, shas),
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
        profile: StudyProfile,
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
        dest_root: Optional[Path] = None,
        extra_pull: Sequence[str] = (),
        stop_root: Optional[Path] = None,
        job_id: Optional[str] = None,
        require_self_delete: bool = True,
        allowed_cpus: Optional[Sequence[str]] = None,
        speed_reference: Optional[float] = None,
        **kw: Any,
    ):
        self.profile = profile
        # P1 E4: the identity pod's speed-probe seconds; a Phase R host slower than
        # SPEED_REFUSE_FACTOR x this is refused before its /go
        self.speed_reference = None if speed_reference is None else float(speed_reference)
        self.allowed_cpus = None if allowed_cpus is None else sorted(set(allowed_cpus))
        self.st, self.sp, self.fp = st, sp, fp
        self.commit, self.seed = commit, dict(seed)
        self.governance = [dict(g) for g in governance]
        self.gov_blobs = dict(gov_blobs)
        self.lanes = lanes
        self.attempt, self.only = int(attempt), (None if only is None else tuple(only))
        self.dest_root = Path(dest_root or profile.artifact_root)
        self.extra_pull = [task_agent.validate_rel(r, allow_empty=False) for r in extra_pull]
        self.stop_root = Path(stop_root or profile.pods_root)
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
            "job_id": job_id or job_id_for(profile, st, commit, attempt),
            "repo_commit": commit,
            "episodes": [],
            "checkpoints": [c["sha256"] for c in seed["checkpoints"]]
            + [c["sha256"] for c in seed.get("artifact_checkpoints") or []],
            "max_wall_minutes": (st.max_runtime_seconds + 1800) / 60.0,
            "stage": st.name,
            "attempt": self.attempt,
            "study": profile.study_id,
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
            self.profile,
            self.st.name,
            commit=self.commit,
            created=now,
            attempt=self.attempt,
            only=self.only,
        )

    def pod_body_for(self, name, row, token_sha, now, until):
        st = self.stage_for(now)
        if st.max_runtime_seconds != self.st.max_runtime_seconds:  # P1 E3: one runtime source
            raise rmod.Abort(
                f"stage runtime changed: {st.max_runtime_seconds} != {self.st.max_runtime_seconds}"
            )
        plan = stages.build_plan(
            self.profile,
            st,
            commit=self.commit,
            archive_sha256=self.seed["archive_sha256"],
            runtime_id=self.seed["runtime_id"],
            checkpoints=self.seed["checkpoints"],
            artifact_checkpoints=self.seed.get("artifact_checkpoints") or [],
            governance=self.governance,
            vcpu=int(row["vcpu"]),
            pod_name=name,
            created=now,
        )
        self.plans[name] = plan
        return volume_pod_body(
            self.profile,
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
        returned = False
        try:
            ok = super().create_pod(row)
            returned = True
        finally:
            pod = next((p for p in self.pods.values() if p.name == name), None)
            if pod is not None:
                self.lanes.bind(name, pod.id, pod.rate)
                self.launched = True
            elif returned and name not in self.held:
                self.lanes.release(name, absent=True)  # a definite refusal: nothing exists
            # else: an unknown create keeps its reservation until proven absent
        return ok

    def check_pending_creates(self) -> None:
        before = set(self.pending_creates)
        super().check_pending_creates()
        for name in before - set(self.pending_creates):
            pod = next((p for p in self.pods.values() if p.name == name), None)
            if pod is not None:
                self.lanes.bind(name, pod.id, pod.rate)
            else:
                self.lanes.release(name, absent=True)

    def delete_pod(self, pod, why: str, tries: int = 3) -> None:
        super().delete_pod(pod, why, tries)
        if pod.deleted is not None:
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
            "artifact_checkpoints": self.seed.get("artifact_checkpoints") or [],
            "governance_uploads": self.governance,
            "nothing_else": "only the sha-pinned governance JSON files travel; no keys",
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
            "study": self.profile.study_id,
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
            "lane_totals": self.lanes.totals(self.lanes.read()),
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
        stopped = self.lanes.stopped()  # every loop: a stopped lane aborts its runs
        if stopped:
            self.abort_for_lane(f"lane {self.lanes.lane} is stopped: {stopped.get('reason')}")
        req = stop_request(self.lanes.lane, self.stop_root)  # every loop: operator stop requests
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

        try:
            tripped = enforce_balance_stops(
                self.lanes,
                self.rp,
                balance,
                log=lambda m: self.log("balance_stop", detail=m),
                stop_fn=stop_mine,
                sleep=self.sleep,
            )
        except (RunPodError, *rmod.NET_ERRORS) as exc:  # listing failed: skip this check
            self.log("attribution_unreadable", detail=str(exc)[:160])
            return
        if tripped:
            self.abort_for_lane(f"balance stop on lane {self.lanes.lane}")

    # ------------------------------------------------------------ pulls
    def pull_one(self, agent, rel: str, dest: Path, label: str, exclude=()) -> bool:
        try:
            out = pull_subtree(agent, rel, dest, exclude)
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
        and did not end ok go to ``pods/<pod>/quarantine/`` (never the study tree). A fetch pod
        routes each requested subtree by the newest pulled status row producing it."""
        try:
            agent.post_json("/hold", {"seconds": HOLD_SECONDS})
        except rmod.NET_ERRORS as exc:
            self.log("hold_failed", detail=str(exc)[:160])
        quarantine = quarantine_root(self.dest_root, pod.name)
        if self.extra_pull:  # fetch pod: status files first (never the identity key / snapshots)
            self.pull_one(agent, "pods", self.dest_root, "study", exclude=("identity",))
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
                volume_free_bytes=h.get("volume_free_bytes"),
            )
            if self.require_self_delete and not h.get("self_delete_capable"):
                raise rmod.Abort(
                    "pod cannot delete itself (no pod-scoped RunPod key): deleting it now"
                )
            if self.allowed_cpus is not None and pod.cpu_model not in self.allowed_cpus:
                # P1 E3: a Phase R plan starts no task before /go; forgive the attempt only if
                # this health shows no task started and no go (else the attempt is spent)
                tasks = h.get("tasks") or []
                if not h.get("go_epoch") and all(t.get("started") is None for t in tasks):
                    self.lanes.mark_cpu_rejected(pod.name, pod.cpu_model)
                raise rmod.Abort(
                    f"pod CPU {pod.cpu_model!r} is not one the identity check verified "
                    f"({self.allowed_cpus}): deleting it before any task starts (P1 E2)"
                )
        need = self.profile.volume_need_bytes(len(self.st.shards)) if self.st.shards else None
        if h.get("await_go") and not h.get("go_epoch") and need is not None:
            free = volume_free_for(self.profile, h)
            if free is None or int(free) < need:  # S2 P1 E3: the volume must hold the snapshots
                tasks = h.get("tasks") or []
                if all(t.get("started") is None for t in tasks):
                    self.lanes.mark_cpu_rejected(
                        pod.name, pod.cpu_model, reason=f"volume free {free} < {need} bytes"
                    )
                raise rmod.Abort(
                    f"network volume free {free} bytes < {need} needed for "
                    f"{len(self.st.shards)} shard(s): deleting the pod before any task starts "
                    "(S2 P1 E3; free space on the volume first)"
                )
        probe_ok = True
        if h.get("await_go") and not h.get("go_epoch") and self.speed_reference is not None:
            probe = ((h.get("setup") or {}).get("steps") or {}).get("speed_probe")
            secs = (probe or {}).get("seconds") if isinstance(probe, dict) else None
            probe_ok = secs is not None
            if probe is not None and (
                secs is None or float(secs) > SPEED_REFUSE_FACTOR * self.speed_reference
            ):
                tasks = h.get("tasks") or []
                if all(t.get("started") is None for t in tasks):
                    self.lanes.mark_cpu_rejected(
                        pod.name, pod.cpu_model, reason=f"speed probe {secs} s"
                    )
                raise rmod.Abort(
                    f"host speed probe {secs} s > {SPEED_REFUSE_FACTOR:.0f} x the identity "
                    f"pod's {self.speed_reference:.2f} s (or failed): deleting it before any "
                    "task starts (P1 E4)"
                )
        if (
            h.get("await_go")
            and not h.get("go_epoch")
            and pod.state == "ready"
            and probe_ok
            and (self.allowed_cpus is None or pod.cpu_model in self.allowed_cpus)
        ):
            out = agent.post_json("/go", {})  # P1 E3: only after the CPU-model check passed
            self.log("go_sent", pod=pod.id, cpu_model=pod.cpu_model, go_epoch=out.get("go_epoch"))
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
                            continue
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
        """Every abort: raise the stop flag first on every reachable pod (waiting for the 200,
        short timeout), then delete. A finished stage needs no stop flag."""
        if not self.finished:
            try:
                self.post_stop(f"runner exit: {self.stop_reason or 'abort'}")
            except Exception as exc:  # noqa: BLE001 - never skip the deletes below
                self.log("post_stop_failed", detail=repr(exc)[:200])
        return super().delete_everything(attempts)

    def run(self) -> int:
        self.episodes, self.order, self.pending, self.units = {}, ["stage"], [], {}
        return super().run()


# ---------------------------------------------------------------- context / selection


def default_complete_fn(profile: StudyProfile, run_root: Path, shard: int) -> Optional[Path]:
    return profile.mod("evaluate").complete_shard_attempt(run_root, shard)


class Ctx:
    """Everything a command touches (tests replace the parts)."""

    def __init__(self, **kw: Any):
        self.profile: StudyProfile = kw.get("profile") or profiles.get()
        self.fp = kw.get("fp") or jobspec.load_policy()
        self.sp = kw.get("sp") or serverless.load_sls_policy()
        self.allow = kw.get("allow") or jobspec.load_allowlist()
        self.registry = kw.get("registry") or serverless.Registry(self.fp)
        self._rp = kw.get("rp")
        self.clock = kw.get("clock") or time.time
        self.lanes = kw.get("lanes") or lanes_mod.Lanes(
            self.profile,
            clock=self.clock,
            others_fn=lanes_mod.shared_ledger_others(
                self.fp,
                self.profile.other_study_job_prefixes,
                listing_fn=lambda: {str(p.get("id")) for p in self.rp.list_pods()},
            ),
        )
        self.repo = Path(kw.get("repo") or REPO)
        self.checks = kw.get("checks") or stages.Checks(repo=self.repo)
        self.root = Path(kw.get("root") or self.profile.pods_root)
        self.dest_root = Path(kw.get("dest_root") or self.profile.artifact_root)
        self.sleep = kw.get("sleep") or time.sleep
        self.runner_kw = dict(kw.get("runner_kw") or {})
        self.gov_files = kw.get("gov_files")
        self.artifact_ckpts = kw.get("artifact_ckpts")
        self.complete_fn = kw.get("complete_fn") or (
            lambda run_root, shard: default_complete_fn(self.profile, run_root, shard)
        )
        self.rule4x_fn = kw.get("rule4x_fn") or rule4x.check

    @property
    def rp(self):
        if self._rp is None:
            self._rp = RpClient()
        return self._rp


def phaser_run_root(ctx: Ctx) -> Path:
    return ctx.dest_root / ctx.profile.rel_of(ctx.profile.phaser_run_root())


def phaser_mac_attempts(ctx: Ctx, shard: int) -> List[Path]:
    """Every Mac-side attempt dir of ``shard`` (study tree and every pod quarantine)."""
    rel_run = ctx.profile.rel_of(ctx.profile.phaser_run_root())
    roots = [phaser_run_root(ctx)] + sorted(ctx.dest_root.glob(f"pods/*/quarantine/{rel_run}"))
    return [d for r in roots for d in stages.phaser_attempt_dirs(r, shard)]


def dir_attempt(path) -> int:
    name = Path(path).name
    if ".recovery-" in name:
        tail = name.rsplit(".recovery-", 1)[1]
        return int(tail) + 1 if tail.isdigit() else 0
    return 1


def shard_history(ctx: Ctx, shard: int, held=None) -> Dict[str, Any]:
    held = held if held is not None else ctx.lanes.held_claims(ctx.lanes.read())
    prefix = stages.shard_claim(shard) + "/attempt-"
    return {
        "live": held["live"].get(stages.shard_claim(shard)),
        "attempts": sorted(int(k[len(prefix) :]) for k in held["once"] if k.startswith(prefix)),
        "dirs": [str(d) for d in phaser_mac_attempts(ctx, shard)],
    }


def phaser_free_shards(ctx: Ctx) -> List[int]:
    """Shards never launched: no pod ever held any attempt of them, no Mac-side attempt dir."""
    held = ctx.lanes.held_claims(ctx.lanes.read())
    out = []
    for k in range(int(ctx.profile.shards)):
        h = shard_history(ctx, k, held)
        if not (h["live"] or h["attempts"] or h["dirs"]):
            out.append(k)
    return out


def pick_block(free: Sequence[int], total: int, vcpu: int) -> Optional[Tuple[int, ...]]:
    """The first aligned block of free shards for a ``vcpu`` pod: the largest block its slot
    pool runs in one wave first; never a block that leaves more than half the pool idle."""
    free_set = set(int(k) for k in free)
    pool = stages.pool_of(vcpu)
    for n in sorted(stages.PHASER_BLOCKS, reverse=True):
        if n > pool:
            continue
        for block in stages.phaser_blocks(total, n):
            if set(block) <= free_set and 2 * len(block) >= pool:
                return block
    return None


def phaser_selection(ctx: Ctx, stage_name: str, attempt: int):
    """(only, problems) for a Phase R block (FRP-v4's rule): attempt 1 needs every shard never
    launched; attempt N > 1 takes the block's launched shards without a complete attempt (the
    study's ``complete_shard_attempt``) that never had an attempt >= N."""
    st = stages.stage(ctx.profile, stage_name)
    held = ctx.lanes.held_claims(ctx.lanes.read())
    hist = {k: shard_history(ctx, k, held) for k in st.shards}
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
        incomplete = [k for k in st.shards if ctx.complete_fn(run_root, k) is None]
    except Exception as exc:  # noqa: BLE001
        return None, problems + [f"shard completeness unreadable: {exc}"]
    only = [k for k in incomplete if hist[k]["attempts"] or hist[k]["dirs"]]
    if not only:
        return [], problems + [f"{stage_name}: no launched shard without a complete attempt"]
    known = {k: set(hist[k]["attempts"]) | {dir_attempt(d) for d in hist[k]["dirs"]} for k in only}
    stale = {k: max(v) for k, v in known.items() if v and max(v) >= attempt}
    if stale:
        k = sorted(stale)[0]
        problems.append(
            f"--attempt {attempt} is not after shard {k}'s attempt {stale[k]}; "
            f"use --attempt {max(stale.values()) + 1}"
        )
    return only, problems


def identity_selection(ctx: Ctx, commit: str) -> Tuple[Optional[List[int]], List[str]]:
    """The identity units whose pod half is not pulled yet (none left / a verdict = refused)."""
    from research.pod_phaser import identity

    if identity.verdict_path(ctx.profile, commit).exists():
        return None, ["the identity check has a verdict (it is never re-run)"]
    dest = ctx.dest_root
    todo = [
        i
        for i in range(len(ctx.profile.identity_units))
        if not (
            dest
            / ctx.profile.rel_of(stages.identity_output(ctx.profile, commit, i))
            / "digests.json"
        ).is_file()
    ]
    if not todo:
        return None, ["every identity unit's pod half is already pulled"]
    return todo, []


def resolve_stage(ctx: Ctx, stage_name: str, commit: str, attempt: int):
    """(stage, only, attempt, problems)."""
    if stage_name.startswith("phaser"):
        only, problems = phaser_selection(ctx, stage_name, attempt)
        st = stages.stage(ctx.profile, stage_name, attempt=attempt, only=only if only else None)
        return st, only, attempt, problems
    if stage_name == "identity":
        if int(attempt) != 1:
            return (
                stages.stage(ctx.profile, "identity", commit=commit),
                None,
                1,
                ["identity has no --attempt (it reruns the units not pulled yet)"],
            )
        only, problems = identity_selection(ctx, commit)
        st = stages.stage(ctx.profile, "identity", commit=commit, only=only)
        return st, only, 1, problems
    return stages.stage(ctx.profile, stage_name, commit=commit), None, attempt, []


def stage_succeeded(ctx: Ctx, st: stages.Stage, commit: str) -> Optional[str]:
    base = job_id_for(ctx.profile, st, commit, 1)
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
    profile = ctx.profile
    out: Dict[str, Any] = {"study": profile.study_id, "stage": st.public(), "commit": commit}
    seed = seed_state(
        profile,
        commit,
        repo=ctx.repo,
        fp=ctx.fp,
        sp=ctx.sp,
        allowlist=ctx.allow,
        registry=ctx.registry,
        artifact_ckpts=ctx.artifact_ckpts,
    )
    out["seed_state"] = {k: v for k, v in seed.items() if k not in ("checkpoints",)}
    gov_rows, blobs = [], {}
    try:
        files = ctx.gov_files or stages.governance_files(profile, commit, st.kind)
        gov_rows, blobs = stages.governance_pins(files)
    except (OSError, stages.StageError, ValueError) as exc:
        out["governance_error"] = str(exc)
    out["governance"] = gov_rows
    balance = None
    rows: List[Dict[str, Any]] = []
    if probe:
        rows = probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"])
        balance = float(ctx.rp.balance())
        out["stock"] = rows
        out["balance_usd"] = balance
    out["preconditions"] = stages.preconditions(profile, st, commit, ctx.checks)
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
    state = ctx.lanes.read()
    out["lane"] = {"baseline_balance": state.get("baseline_balance"), **ctx.lanes.totals(state)}
    if probe:
        out["balance_stops_would_trip"] = ctx.lanes.balance_stops(balance)  # report only
        out["lane"]["attributed_drop_usd"] = round(
            ctx.lanes.attributed(state, balance, ctx.clock()), 4
        )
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
    jid = job_id or job_id_for(profile, st, commit, attempt)
    if seed["volume"] and seed["archive_sha256"] and not out.get("governance_error"):
        now = ctx.clock()
        name = f"rpf-{jid}--run-{datetime.fromtimestamp(now, timezone.utc):%Y%m%dT%H%M%SZ}-1"
        try:
            plan = stages.build_plan(
                profile,
                stages.stage(
                    profile,
                    st.name,
                    commit=commit,
                    created=now,
                    attempt=st.attempt,
                    only=(st.shards if st.kind == "phaser" else None),
                ),
                commit=commit,
                archive_sha256=seed["archive_sha256"],
                runtime_id=seed["runtime_id"],
                checkpoints=seed["checkpoints"],
                artifact_checkpoints=seed["artifact_checkpoints"],
                governance=gov_rows,
                vcpu=st.vcpu_prefs[0],
                pod_name=name,
                created=now,
                tasks=st.tasks,
            )
            body = volume_pod_body(
                profile,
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
        f"{PY} -m research.pod_phaser.podrun launch {st.name} --commit {commit}"
        + (f" --attempt {attempt}" if attempt > 1 else "")
        + " --confirm"
    )
    return out, seed, gov_rows, blobs, rows


def meta_probe_stage(ctx: Ctx) -> stages.Stage:
    """A stand-in for probing the meta stage: every pod size, LARGEST first."""
    first = stages.phaser_blocks(ctx.profile.shards, stages.PHASER_BLOCKS[0])[0]
    st = stages.stage(ctx.profile, stages.phaser_name(first[0], first[-1]))
    return stages.dataclasses.replace(st, vcpu_prefs=tuple(sorted(stages.POD_SIZES, reverse=True)))


def resolve_meta(ctx: Ctx, rows: Sequence[Mapping[str, Any]]):
    free = phaser_free_shards(ctx)
    info: Dict[str, Any] = {
        "meta": "phaser",
        "shard_total": ctx.profile.shards,
        "free_shards": free,
    }
    for row in rows:
        block = pick_block(free, ctx.profile.shards, int(row["vcpu"]))
        if block:
            info["row"] = dict(row)
            return stages.phaser_name(block[0], block[-1]), info
    return None, info


def volume_free_for(profile: StudyProfile, h: Mapping[str, Any]) -> Optional[int]:
    """S2 P1 E3 rev: free bytes = min(statfs free, quota - bytes counted on the volume at
    setup); None (refuse) if the count is missing while a quota is set."""
    statfs = h.get("volume_free_bytes")
    quota = getattr(profile, "volume_quota_bytes", None)
    if not quota:
        return None if statfs is None else int(statfs)
    usage = ((h.get("setup") or {}).get("steps") or {}).get("volume_usage") or {}
    used = usage.get("used_bytes")
    if used is None:
        return None
    free = int(quota) - int(used)
    return free if statfs is None else min(free, int(statfs))


def exclusive_pod_problems(ctx: "Ctx", st: stages.Stage) -> List[str]:
    """S2 P1 section 7: no identity / Phase R launch while a pod named with one of the profile's
    ``exclusive_pod_prefixes`` (another study's lane, which would attribute this study's spend to
    itself) is listed; a failed listing refuses (fail closed). Fetch pods are exempt."""
    prefixes = tuple(getattr(ctx.profile, "exclusive_pod_prefixes", ()) or ())
    if not prefixes or st.kind == "fetch":
        return []
    try:
        names = [str(p.get("name", "")) for p in ctx.rp.list_pods()]
    except Exception as exc:  # noqa: BLE001 - fail closed
        return [f"pod listing unreadable for the overlap guard ({type(exc).__name__}: {exc})"]
    live = sorted(n for n in names if n.startswith(prefixes))
    if live:
        return [
            f"another study's pods are live ({live[:4]}{'...' if len(live) > 4 else ''}): "
            "S2 addendum P1 section 7 overlap guard; launch after they are gone"
        ]
    return []


def rule4x_gate(
    ctx: Ctx,
    st: stages.Stage,
    commit: str,
    rows: Sequence[Mapping[str, Any]],
    balance: float,
    write: bool = True,
) -> Dict[str, Any]:
    """The 4x rule at this block launch (recorded create-only); recoveries are exempt (the
    platform is already pods, addendum P1 section 4)."""
    row = rows[0] if rows else None
    free = phaser_free_shards(ctx)
    vcpu = int(row["vcpu"]) if row else None
    free_blocks = rule4x.blocks_free(free, ctx.profile.shards, vcpu) if vcpu else 0
    # P1 E3 review: one wave must fit the lane AND the account cap AND the balance floor; the
    # projected spend must stay under the $40 hard stop minus a margin
    money: Dict[str, Any] = {}
    try:
        peek = SharedLedger(ctx.fp).peek()
        money["account_headroom"] = (
            float(ctx.fp["project_cap_usd"]) - peek["spent_usd"] - peek["reserved_usd"]
        )
        money["balance_headroom"] = (
            float(balance) - float(ctx.fp["global_floor_usd"]) - peek["reserved_usd"]
        )
        state = ctx.lanes.read()
        money["attributed_drop"] = ctx.lanes.attributed(state, float(balance), ctx.clock())
        money["stop_usd"] = ctx.lanes.stop_usd
        money["live_pods"] = [p for p in state["pods"].values() if p.get("deleted") is None]
    except Exception as exc:  # noqa: BLE001 - fail closed: no money inputs, no launch
        return {"pass": False, "reasons": [f"money inputs unreadable: {exc}"], "path": None}
    return ctx.rule4x_fn(
        ctx.profile,
        commit,
        fp=ctx.fp,
        dest_root=ctx.dest_root,
        block_vcpu=vcpu,
        rate=float(row["usd_per_hr"]) if row else None,
        free_blocks=max(1, free_blocks),
        lane_headroom=ctx.lanes.headroom_for_new(balance),
        stage_name=st.name,
        write=write,
        stage_shards=list(st.shards),
        free_shards=list(free),
        **money,
    )


# ---------------------------------------------------------------- commands


def cmd_plan(a, ctx: Ctx) -> int:
    """Read-only: with --probe it reads stock and balance and REPORTS a balance stop that
    would trip (it never deletes; launch/poll --confirm and stop enforce)."""
    if a.stage == "phaser":
        free = phaser_free_shards(ctx)
        out: Dict[str, Any] = {
            "meta": "phaser",
            "dry_run": True,
            "shard_total": ctx.profile.shards,
            "free_shards": free,
            "block_by_vcpu": {
                v: (lambda b: stages.phaser_name(b[0], b[-1]) if b else None)(
                    pick_block(free, ctx.profile.shards, v)
                )
                for v in stages.POD_SIZES
            },
        }
        if a.probe:
            rows = usable(probe_stock(ctx.rp, meta_probe_stage(ctx), ctx.fp, ctx.sp["data_center"]))
            out["stock"] = rows
            out["next_block"] = resolve_meta(ctx, rows)[0]
        print(json.dumps(out, indent=1, sort_keys=True, default=str))
        return 0
    st, _only, attempt, problems = resolve_stage(ctx, a.stage, a.commit, a.attempt)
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
    confirm=False,
    attempt=1,
    extra_pull: Sequence[str] = (),
    review: Optional[str] = None,
) -> int:
    st, only, attempt, problems = resolve_stage(ctx, stage_name, commit, attempt)
    if problems:
        print("refusing: " + "; ".join(problems), file=sys.stderr)
        return 2
    if st.kind == "phaser" and attempt == 1:
        done = stage_succeeded(ctx, st, commit)
        if done:
            print(f"refusing: {st.name} already succeeded ({done})", file=sys.stderr)
            return 2
    if review and confirm:
        ctx.lanes.review(review)
    elif review:
        print("note: --lane-stop-reviewed takes effect only with --confirm", file=sys.stderr)
    jid = None
    if st.kind in ("fetch", "identity"):
        stamp = datetime.fromtimestamp(ctx.clock(), timezone.utc).strftime("%Y%m%dt%H%M%S")
        jid = f"{job_id_for(ctx.profile, st, commit, attempt)}-{stamp}"
    out, seed, gov_rows, blobs, _ = stage_report(
        ctx, st, commit, probe=False, attempt=attempt, job_id=jid
    )
    balance = float(ctx.rp.balance())
    try:
        if confirm:
            tripped = enforce_balance_stops(ctx.lanes, ctx.rp, balance, sleep=ctx.sleep)
            reconciled = ctx.lanes.reconcile(ctx.rp)
        else:
            tripped, reconciled = ctx.lanes.balance_stops(balance), None
    except (RunPodError, *rmod.NET_ERRORS) as exc:
        print(f"refusing: balance attribution unreadable ({exc})", file=sys.stderr)
        return 2
    state = ctx.lanes.read()
    problems = list(out["preconditions"])
    problems += [f"volume not seeded: {p}" for p in seed["problems"]]
    if out.get("governance_error"):
        problems.append(out["governance_error"])
    if state.get("stopped"):
        problems.append(
            f"lane {ctx.lanes.lane} is stopped ({state['stopped']['reason']}): pass "
            '--lane-stop-reviewed "<note>" --confirm after review'
        )
    topup = ctx.lanes.topup_problem(state, balance)
    if topup:
        problems.append(topup)
    if state.get("baseline_balance") is None:
        problems.append("no lane baseline yet: run 'podrun baseline --confirm' BEFORE seeding")
    else:
        early = [
            e
            for e in rule4x.seed_starts(commit, ctx.fp)
            if e < float(state.get("baseline_epoch") or 0)
        ]
        if early:
            problems.append(
                "the commit was seeded before the lane baseline (the seeding spend would not "
                "count against the lane): owner decision needed (P1 section 7)"
            )
    allowed_cpus = None
    speed_ref = None
    problems += exclusive_pod_problems(ctx, st)
    if st.kind == "phaser":
        from research.pod_phaser import identity

        verdict = identity.load_verdict(ctx.profile, commit) or {}
        allowed_cpus = ((verdict.get("timing") or {}).get("pod") or {}).get("cpu_models")
        if not allowed_cpus:
            problems.append("the identity verdict names no verified pod CPU model")
        speed_ref = speed_reference(ctx.profile, commit, ctx.dest_root)
        if speed_ref is None:
            problems.append("no identity-pod speed probe for this commit (P1 E4 reference)")
    rows = usable(probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"]))
    rule = None
    if st.kind == "phaser" and attempt == 1 and not problems:
        rule = rule4x_gate(ctx, st, commit, rows, balance, write=confirm)
        if not rule.get("pass"):
            problems.append(f"4x rule: {rule.get('reasons')} ({rule.get('path')})")
    top = st.max_usd_per_hr(max(st.vcpu_prefs))
    summary = {
        "study": ctx.profile.study_id,
        "stage": st.name,
        "lane": st.lane,
        "attempt": attempt,
        "shards": list(st.shards),
        "identity_units": [t["id"] for t in st.tasks] if st.kind == "identity" else None,
        "balance_usd": balance,
        "balance_stops": tripped,
        "lane_reconciled": reconciled,
        "stock": rows,
        "first_choice": rows[0] if rows else None,
        "usd_per_hr": rows[0]["usd_per_hr"] if rows else None,
        "worst_case_usd": st.worst_case_usd(rows[0]["usd_per_hr"]) if rows else None,
        "worst_case_cap_usd": st.worst_case_usd(top),
        "rule4x": None if rule is None else {k: rule.get(k) for k in ("pass", "speedup", "path")},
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
        print(
            "dry run: add --confirm to create the pod (spends money; a Phase R block also "
            "records the 4x rule then)",
            file=sys.stderr,
        )
        return 0
    stamp = datetime.fromtimestamp(ctx.clock(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jid = jid or job_id_for(ctx.profile, st, commit, attempt)
    runner = StageRunner(
        ctx.profile,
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
        dest_root=ctx.dest_root,
        extra_pull=extra_pull,
        stop_root=ctx.root,
        job_id=jid,
        allowed_cpus=allowed_cpus,
        speed_reference=speed_ref,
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
        rows = usable(probe_stock(ctx.rp, meta_probe_stage(ctx), ctx.fp, ctx.sp["data_center"]))
    name, info = resolve_meta(ctx, rows)
    print(json.dumps(info, sort_keys=True, default=str), flush=True)
    if name is None:
        if not info["free_shards"]:
            print("phaser: every shard was launched (recover per block)", file=sys.stderr)
            return 2
        print("no stocked pod within the price ceiling; nothing created", file=sys.stderr)
        return EXIT_NO_STOCK
    print(json.dumps({"meta": "phaser", "block": name}), flush=True)
    return launch(ctx, name, a.commit, confirm=a.confirm, attempt=1, review=a.lane_stop_reviewed)


def cmd_launch(a, ctx: Ctx) -> int:
    if a.stage == "phaser":
        return meta_launch(a, ctx)
    return launch(
        ctx, a.stage, a.commit, confirm=a.confirm, attempt=a.attempt, review=a.lane_stop_reviewed
    )


def append_poll(root: Path, row: Mapping[str, Any]) -> None:
    path = Path(root) / "poll-log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(dict(row), sort_keys=True) + "\n")


def cmd_poll(a, ctx: Ctx) -> int:
    """Probe every ``--every`` s (at most ``--max-polls``); on stock launch (with --confirm)."""
    meta = a.stage == "phaser"
    if meta:
        if a.attempt != 1:
            print("refusing: recovery is per block (phaser-<lo>-<hi> --attempt N)", file=sys.stderr)
            return 2
        st = meta_probe_stage(ctx)
    else:
        st, _only, _attempt, problems = resolve_stage(ctx, a.stage, a.commit, a.attempt)
        if problems:
            print("refusing: " + "; ".join(problems), file=sys.stderr)
            return 2
    for i in range(int(a.max_polls)):
        if i:
            ctx.sleep(float(a.every))
        rows = usable(probe_stock(ctx.rp, st, ctx.fp, ctx.sp["data_center"]))
        append_poll(
            ctx.root,
            {
                "stage": a.stage,
                "epoch": ctx.clock(),
                "utc": utc_now(),
                "stocked": bool(rows),
                "rows": rows[:6],
                "poll": i + 1,
            },
        )
        print(json.dumps({"poll": i + 1, "stage": a.stage, "stocked": rows[:6]}), flush=True)
        if rows:
            if meta:
                code = meta_launch(a, ctx, rows)
                if code == EXIT_NO_STOCK:
                    continue
                return code
            return launch(
                ctx,
                st.name,
                a.commit,
                confirm=a.confirm,
                attempt=a.attempt,
                review=a.lane_stop_reviewed,
            )
    print(f"no stock after {a.max_polls} polls: pause and report")
    return EXIT_NO_STOCK


def cmd_stock(a, ctx: Ctx) -> int:
    """Read-only: the stage's stocked sizes in several data centers. Never creates."""
    st = (
        meta_probe_stage(ctx)
        if a.stage == "phaser"
        else resolve_stage(ctx, a.stage, a.commit, a.attempt)[0]
    )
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
        "study": ctx.profile.study_id,
        "baseline_balance": state.get("baseline_balance"),
        "rebaselines": state.get("rebaselines"),
        "lane": ctx.lanes.totals(state, ctx.clock()),
        "pods": state["pods"],
        "free_shards": phaser_free_shards(ctx),
    }
    path = Path(ctx.root) / "poll-log.jsonl"
    out["poll_log_tail"] = (
        [json.loads(line) for line in path.read_text().splitlines()[-10:]] if path.exists() else []
    )
    out["receipts"] = sorted(str(p) for p in (ctx.root / "runs").glob("*/*/receipt.json"))
    if not a.offline:
        balance = float(ctx.rp.balance())
        out["balance_usd"] = balance
        out["attributed_drop_usd"] = round(ctx.lanes.attributed(state, balance, ctx.clock()), 4)
        out["balance_stops_would_trip"] = ctx.lanes.balance_stops(balance)
        out["live_study_pods"] = [
            {k: p.get(k) for k in ("id", "name", "desiredStatus", "costPerHr")}
            for p in ctx.rp.list_pods()
            if str(p.get("name", "")).startswith(ctx.profile.name_prefix)
        ]
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def cmd_fetch(a, ctx: Ctx, rels: Sequence[str]) -> int:
    if not rels:
        print("refusing: fetch needs at least one --rel SUBTREE", file=sys.stderr)
        return 2
    rels = [task_agent.validate_rel(r, allow_empty=False) for r in rels]
    return launch(
        ctx, "fetch", a.commit, confirm=a.confirm, extra_pull=rels, review=a.lane_stop_reviewed
    )


def cmd_pull(a, ctx: Ctx) -> int:
    if a.stage == "identity":
        rels = [
            ctx.profile.rel_of(stages.identity_output(ctx.profile, a.commit, i))
            for i in range(len(ctx.profile.identity_units))
        ]
    else:
        st = stages.stage(ctx.profile, a.stage, commit=a.commit, attempt=a.attempt)
        rels = list(st.pull)
    return cmd_fetch(a, ctx, rels)


def cmd_stop(a, ctx: Ctx) -> int:
    lane = ctx.lanes.lane
    live = ctx.lanes.live_pods()
    out = {
        "lane": lane,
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
    path = ctx.root / STOP_REQUESTS / f"{lane}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"lane": lane, "reason": a.reason, "epoch": ctx.clock(), "utc": utc_now()})
    )
    bad = []
    if a.delete:
        print(f"waiting {OWNER_WAIT_SECONDS:.0f} s for the owning runners", file=sys.stderr)
        ctx.sleep(OWNER_WAIT_SECONDS)
        with no_interrupts():
            for p in ctx.lanes.live_pods():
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


def cmd_raise_cap(a, ctx: Ctx) -> int:
    """P1 E3: move the lane ledger's cap up to the profile's (the user's decision note)."""
    path = ctx.lanes.path
    state = json.loads(path.read_text()) if path.exists() else None  # raw: the cap differs
    print(
        json.dumps(
            {
                "ledger_cap_usd": None if state is None else state.get("cap_usd"),
                "profile_cap_usd": ctx.lanes.cap,
                "balance_stop_usd": ctx.lanes.stop_usd,
            }
        )
    )
    if not a.confirm:
        print("dry run: add --confirm", file=sys.stderr)
        return 0
    print(json.dumps(ctx.lanes.raise_cap(a.note)))
    return 0


def cmd_reconcile(a, ctx: Ctx) -> int:
    print(json.dumps(ctx.lanes.reconcile(ctx.rp), sort_keys=True))
    return 0


def cmd_cleanup(a, ctx: Ctx) -> int:
    prefix = ctx.profile.name_prefix
    peek = SharedLedger(ctx.fp).peek()
    live_jobs = [j for j in peek["live_jobs"] if str(j).startswith(ctx.profile.job_prefix)]
    if live_jobs and a.confirm and not a.force:
        print(f"refusing: live runs would lose pods: {live_jobs} (use --force)", file=sys.stderr)
        return 2
    pods = [p for p in ctx.rp.list_pods() if str(p.get("name", "")).startswith(prefix)]
    print(
        json.dumps(
            {
                "prefix": prefix,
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
    left = [p for p in ctx.rp.list_pods() if str(p.get("name", "")).startswith(prefix)]
    print(json.dumps({"left": [p["id"] for p in left]}))
    return 0 if not left else 5


def cmd_codeid(a, ctx: Ctx) -> int:
    from research.pod_phaser import codeid

    out = codeid.report(ctx.profile, a.commit, ctx.repo)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 2


def speed_reference(profile: StudyProfile, commit: str, dest_root: Path) -> Optional[float]:
    """P1 E4: the identity pod's speed-probe seconds at ``commit`` (its pulled status.json; the
    slowest if several), or None."""
    vals = []
    for path in sorted((Path(dest_root) / "pods").glob("*/status.json")):
        try:
            st = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if st.get("study_id") != profile.study_id or st.get("commit") != commit:
            continue
        if not any(str(t.get("id", "")).startswith("identity-") for t in st.get("tasks") or []):
            continue
        probe = ((st.get("setup") or {}).get("steps") or {}).get("speed_probe") or {}
        if probe.get("status") == "ok" and probe.get("seconds"):
            vals.append(float(probe["seconds"]))
    return max(vals) if vals else None


def install_runtime_resolver(profile: StudyProfile, commit: str) -> None:
    """P1 E3: Phase R block runtimes come from ``commit``'s PASS identity verdict (the slowest
    measured pod unit); without one every phaser stage refuses (fail closed)."""
    from research.pod_phaser import identity

    def resolve(prof: StudyProfile, shards: Tuple[int, ...]) -> int:
        if identity.verdict_status(prof, commit) != "PASS":
            raise stages.StageError(
                f"phaser runtime needs the PASS identity verdict of {commit[:12]} (P1 E3)"
            )
        doc = identity.load_verdict(prof, commit) or {}
        pod = (doc.get("timing") or {}).get("pod") or {}
        # P1 E4: at least the profile's speed floor (S2 P1 section 3: per speed class)
        return stages.phaser_runtime_seconds(prof, shards, rule4x.sizing_speeds(prof, pod))

    stages.RUNTIME_RESOLVER = resolve


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--study", default=profiles.DEFAULT)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp_, stage=True, commit=True):
        if stage:
            sp_.add_argument("stage")
        if commit:
            sp_.add_argument("--commit", required=True)
        sp_.add_argument("--attempt", type=int, default=1)
        sp_.add_argument("--confirm", action="store_true")
        sp_.add_argument("--lane-stop-reviewed", default=None, metavar="NOTE")

    pl = sub.add_parser("plan")
    common(pl)
    pl.add_argument("--probe", action="store_true", help="read-only stock / $/hr / balance")
    common(sub.add_parser("launch"))
    po = sub.add_parser("poll")
    common(po)
    po.add_argument("--every", type=float, default=600.0)
    po.add_argument("--max-polls", type=int, default=6)
    st = sub.add_parser("status")
    st.add_argument("--offline", action="store_true")
    sk = sub.add_parser("stock", help="read-only stock of a stage's sizes in several DCs")
    sk.add_argument("stage")
    sk.add_argument("--commit", required=True)
    sk.add_argument("--attempt", type=int, default=1)
    sk.add_argument("--dcs", default=None, help=f"comma list (default {','.join(STOCK_DCS)})")
    common(sub.add_parser("pull"))
    fe = sub.add_parser("fetch")
    common(fe, stage=False)
    fe.add_argument("--rel", action="append", default=[], help="subtree of the study tree")
    so = sub.add_parser("stop")
    so.add_argument("--reason", required=True)
    so.add_argument("--confirm", action="store_true")
    so.add_argument("--delete", action="store_true")
    for name in ("baseline", "rebaseline"):
        b = sub.add_parser(name)
        b.add_argument("--note", default="")
        b.add_argument("--confirm", action="store_true")
    rc = sub.add_parser("raise-cap", help="P1 E3: raise the lane ledger's cap to the profile's")
    rc.add_argument("--note", required=True)
    rc.add_argument("--confirm", action="store_true")
    sub.add_parser("reconcile")
    cl = sub.add_parser("cleanup")
    cl.add_argument("--confirm", action="store_true")
    cl.add_argument("--force", action="store_true")
    ci = sub.add_parser("codeid")
    ci.add_argument("--commit", required=True)
    return p


def main(argv: Optional[Sequence[str]] = None, ctx: Optional[Ctx] = None) -> int:
    a = build_parser().parse_args(argv)
    if ctx is None and getattr(a, "commit", None):
        install_runtime_resolver(profiles.get(a.study), a.commit)
    ctx = ctx or Ctx(profile=profiles.get(a.study))
    if ctx.profile.study_id != a.study:
        print(
            f"refusing: --study {a.study} but the context is {ctx.profile.study_id}",
            file=sys.stderr,
        )
        return 2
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
            "raise-cap": cmd_raise_cap,
            "reconcile": cmd_reconcile,
            "cleanup": cmd_cleanup,
            "codeid": cmd_codeid,
        }
        return handlers[a.cmd](a, ctx)
    except (stages.StageError, task_agent.PlanError, jobspec.JobError, ValueError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
