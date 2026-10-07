"""FRP-v4 pod stage catalogue: data + validation only (no free-form commands).

A stage is one volume-mounted CPU pod in EU-RO-1 running a fixed task list of
``research.frp_v4_20261007.<module>`` invocations (README, "Platform"). Every task argv is
checked with the pod agent's own allow-list (``task_agent.validate_argv``), every pod plan with
``task_agent.validate_plan``. Mac-side preconditions are plain functions with injectable
readers (tests pass fakes); they fail closed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from research.frp_v4_20261007 import spec
from research.frp_v4_20261007.pods import task_agent

MOD = "research.frp_v4_20261007"
FLAVORS = ("cpu3c", "cpu5c")  # preference order (user decision 2026-10-06)
CLOUD = "SECURE"
# Price ceiling per pod: this x vCPU (cpu3c lists $0.03/vCPU-hr; cpu5c is accepted up to it).
USD_PER_VCPU_HR_MAX = 0.04
CPU3C_USD_PER_VCPU_HR = 0.03  # observed list price (fan-out probes 2026-10-03..05)
DELETE_GRACE_SECONDS = 300  # self-delete epoch = hard deadline + this
SOFT_MARGIN_SECONDS = 1200  # soft deadline (and Phase R --deadline-utc) = hard - 20 min
BILLING_SLACK_SECONDS = 60
SAFETY = 1.02
# Phase R shards are world groups (evaluate plan --shards 60: one group per shard, ~1.3-1.6 h
# on cpu3c); 15 shards per 32-vCPU pod (15 of 16 slots), 4 pods per tier set.
PHASER_SHARDS_PER_POD = 15
DEFAULT_PHASER_SHARDS = 60
DEFAULT_PHASER_B4_SHARDS = 60
PHASER_MAX_RUNTIME_SECONDS = 3 * 3600
# B4 shards are tier 3 only (~0.5-0.8 h each): 1.5 h pods let 3+ fit under the $8 lane
PHASER_B4_MAX_RUNTIME_SECONDS = int(1.5 * 3600)
PHASER_RUN = "run-v1"
FORBIDDEN = ("strict", "serving", "qualif", "gate", "promot", "tier2", "tier-2")
# The checks each fidelity stage runs before its verdict (fidelity.CHECKS / B4_CHECKS).
FIDELITY_STAGE_CHECKS = {
    "fidelity": ("f1", "f2", "f3", "f4", "f5", "f6", "hazard"),
    "fidelity-b4": ("b4cap",),
}
FIDELITY_MODES = ("run", "recovery", "skip")
STAGE_RE = re.compile(r"^(fidelity|fidelity-b4|fetch|train-(r4|b4)-(a|b)|phaser(-b4)?-\d{1,2})$")


class StageError(ValueError):
    """Unknown stage or a stage/plan outside the allow-list."""


@dataclass(frozen=True)
class Stage:
    name: str
    lane: str
    kind: str  # fidelity | train | phaser | fetch
    vcpu_prefs: Tuple[int, ...]
    max_runtime_seconds: int
    tasks: Tuple[Dict[str, Any], ...] = ()
    pull: Tuple[str, ...] = ()
    arm: Optional[str] = None
    seeds: Tuple[int, ...] = ()
    shards: Tuple[int, ...] = ()
    shard_total: Optional[int] = None
    attempt: int = 1
    modes: Tuple[Tuple[str, str], ...] = ()  # fidelity: (check, run|recovery|skip)
    done_grace_seconds: int = 900
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def max_usd_per_hr(self, vcpu: int) -> float:
        return round(USD_PER_VCPU_HR_MAX * int(vcpu), 4)

    def worst_case_usd(self, rate: float) -> float:
        """rate x (max runtime + delete grace + 1 min) x 1.02 (the reservation)."""
        secs = self.max_runtime_seconds + DELETE_GRACE_SECONDS + BILLING_SLACK_SECONDS
        return round(SAFETY * float(rate) * secs / 3600.0, 4)

    def public(self) -> Dict[str, Any]:
        return {
            "stage": self.name,
            "lane": self.lane,
            "kind": self.kind,
            "vcpu_prefs": list(self.vcpu_prefs),
            "flavors": list(FLAVORS),
            "max_runtime_seconds": self.max_runtime_seconds,
            "tasks": [dict(t) for t in self.tasks],
            "pull": list(self.pull),
            "shards": list(self.shards),
            "shard_total": self.shard_total,
            "attempt": self.attempt,
            "fidelity_modes": dict(self.modes),
            "notes": list(self.notes),
        }


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat(timespec="seconds")


def _task(
    tid: str, argv: Sequence[str], slots: int, timeout: int, after=(), output: Optional[str] = None
) -> Dict[str, Any]:
    row = {
        "id": tid,
        "argv": task_agent.validate_argv(list(argv)),
        "slots": int(slots),
        "after": list(after),
        "timeout_seconds": int(timeout),
    }
    if output:  # the task's output subtree (relative to the study root): pulled only if ok
        row["output"] = task_agent.validate_rel(output, allow_empty=False)
    return row


def fidelity_argv(check: str, arm: Optional[str] = None, recovery: bool = False) -> List[str]:
    return (
        ["-m", f"{MOD}.fidelity", check]
        + (["--arm", arm] if arm else [])
        + (["--recovery"] if recovery else [])
    )


def fidelity_modes(name: str, modes: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Every check of fidelity stage ``name`` -> run | recovery | skip (None = all ``run``: the
    catalogue). The modes come from the Mac-side study state (``podrun.fidelity_selection``)."""
    checks = FIDELITY_STAGE_CHECKS[name]
    if modes is None:
        return {c: "run" for c in checks}
    out = {str(k): str(v) for k, v in dict(modes).items()}
    if set(out) != set(checks):
        raise StageError(f"{name}: modes must cover exactly {list(checks)}, got {sorted(out)}")
    bad = {k: v for k, v in out.items() if v not in FIDELITY_MODES}
    if bad:
        raise StageError(f"{name}: unknown modes {bad} (allowed {list(FIDELITY_MODES)})")
    return {c: out[c] for c in checks}


def _fidelity_tasks(name: str, modes: Mapping[str, str], rt: int, slots_of) -> List[Dict]:
    """The checks still to run (an ok one is skipped: nothing to depend on, nothing to pull),
    then the verdict after them (it reads every check's latest attempt on the volume)."""
    tasks = [
        _task(
            c,
            fidelity_argv(c, recovery=m == "recovery"),
            slots_of(c),
            rt,
            output=rel_of(spec.FIDELITY_ROOT / c),
        )
        for c, m in modes.items()
        if m != "skip"
    ]
    ids = [t["id"] for t in tasks]
    if name == "fidelity":
        tasks.append(_task("verdict", fidelity_argv("verdict"), 1, 600, after=ids))
    else:
        tasks.append(_task("verdict-b4", fidelity_argv("verdict", spec.ARM_B4), 1, 600, after=ids))
    return tasks


def train_argv(seed: int, arm: str) -> List[str]:
    return ["-m", f"{MOD}.train_driver", "run", "--arm", arm, "--seed", str(int(seed))]


def evaluate_argv(tiers: str, shards: int, shard: int, out: Path, deadline_iso: str) -> List[str]:
    return [
        "-m",
        f"{MOD}.evaluate",
        "run",
        "--tiers",
        tiers,
        "--shards",
        str(int(shards)),
        "--shard",
        str(int(shard)),
        "--out",
        str(out),
        "--deadline-utc",
        deadline_iso,
    ]


def phaser_pods(shards: int) -> int:
    return int(math.ceil(int(shards) / PHASER_SHARDS_PER_POD))


def phaser_range(index: int, shards: int) -> Tuple[int, ...]:
    if shards < 1 or not 0 <= index < phaser_pods(shards):
        raise StageError(f"phaser pod {index} does not exist for {shards} shards")
    lo = index * PHASER_SHARDS_PER_POD
    return tuple(range(lo, min(lo + PHASER_SHARDS_PER_POD, shards)))


def phaser_out(shard: int, b4: bool = False, attempt: int = 1) -> Path:
    """Attempt 1 writes ``shard-K`` (B4: ``b4-shard-K``); attempt N > 1 (a whole-shard fresh
    rerun at the same commit) writes ``shard-K.recovery-{N-1}``."""
    base = f"b4-shard-{shard}" if b4 else f"shard-{shard}"
    if int(attempt) > 1:
        base += f".recovery-{int(attempt) - 1}"
    return spec.PHASE_R_ROOT / PHASER_RUN / base


def phaser_attempt_dirs(run_root: Path, shard: int, b4: bool = False) -> List[Path]:
    """Every attempt dir of one shard under ``run_root`` (``.../phaseR/run-v1``): ``<base>`` then
    every ``<base>.recovery-N`` sorted NUMERICALLY (recovery-10 after recovery-2), with no
    contiguity assumed (a failed attempt is quarantined, so recovery-2 may exist without
    recovery-1). Same rule as ``evaluate.shard_attempt_dirs``."""
    base = f"b4-shard-{shard}" if b4 else f"shard-{shard}"
    root = Path(run_root)
    out = [root / base] if (root / base).exists() else []
    rec = []
    for path in root.glob(f"{base}.recovery-*"):
        suffix = path.name[len(base) + len(".recovery-") :]
        if suffix.isdigit() and int(suffix) >= 1:
            rec.append((int(suffix), path))
    return out + [path for _, path in sorted(rec)]


def rel_of(path: Path) -> str:
    return str(Path(path).relative_to(spec.ARTIFACT_ROOT))


def stage(
    name: str,
    *,
    shards: Optional[int] = None,
    created: Optional[float] = None,
    attempt: int = 1,
    only: Optional[Sequence[int]] = None,
    modes: Optional[Mapping[str, str]] = None,
) -> Stage:
    """The catalogue entry for ``name`` (phaser stages need ``created`` for the deadline;
    ``attempt`` > 1 / ``only`` select the recovery dirs / the shards still missing; fidelity
    stages take per-check ``modes``, see :func:`fidelity_modes`)."""
    if not STAGE_RE.match(str(name)):
        raise StageError(f"unknown stage {name!r}")
    if int(attempt) < 1:
        raise StageError("attempt must be >= 1")
    slots_train = int(spec.TRAIN_SLOTS_POD)
    if name in FIDELITY_STAGE_CHECKS:
        b4 = name == "fidelity-b4"
        rt = 2 * 3600 if b4 else 3 * 3600
        m = fidelity_modes(name, modes)
        tasks = _fidelity_tasks(name, m, rt, lambda c: slots_train if c == "hazard" else 1)
        st = Stage(
            name,
            spec.ARM_B4 if b4 else spec.ARM_R4,
            "fidelity",
            (8, 16) if b4 else (32,),
            rt,
            tuple(tasks),
            attempt=int(attempt),
            modes=tuple(m.items()),
        )
    elif modes is not None:
        raise StageError(f"{name}: modes apply to fidelity stages only")
    elif name.startswith("train-"):
        arm = spec.ARM_R4 if "-r4-" in name else spec.ARM_B4
        seeds = tuple(spec.SEEDS[:4]) if name.endswith("-a") else (spec.SEEDS[4],)
        rt = int(6.75 * 3600)
        tasks = [
            _task(
                f"train-{arm.lower()}-s{s}",
                train_argv(s, arm),
                slots_train,
                rt,
                output=rel_of(spec.train_dir(s, arm=arm)),
            )
            for s in seeds
        ]
        # 8 vCPU = 4 slots = TRAIN_SLOTS_POD: every size in the list fits one run (validated)
        prefs = (32,) if name.endswith("-a") else (8, 16, 32)
        st = Stage(name, arm, "train", prefs, rt, tuple(tasks), arm=arm, seeds=seeds)
    elif name.startswith("phaser"):
        b4 = name.startswith("phaser-b4-")
        index = int(name.rsplit("-", 1)[1])
        total = int(shards or (DEFAULT_PHASER_B4_SHARDS if b4 else DEFAULT_PHASER_SHARDS))
        rng = phaser_range(index, total)
        if only is not None:
            only = tuple(sorted(set(int(k) for k in only)))
            if not only:
                raise StageError(
                    f"{name}: no shard left to run (every shard has a complete attempt)"
                )
            if not set(only) <= set(rng):
                raise StageError(
                    f"{name}: shards {sorted(set(only) - set(rng))} are not this pod's"
                )
            rng = only
        rt = PHASER_B4_MAX_RUNTIME_SECONDS if b4 else PHASER_MAX_RUNTIME_SECONDS
        created = time.time() if created is None else float(created)
        deadline = iso_utc(created + rt - SOFT_MARGIN_SECONDS)
        tiers = "3" if b4 else "1,2"
        tasks = [
            _task(
                f"shard-{k}",
                evaluate_argv(tiers, total, k, phaser_out(k, b4, attempt), deadline),
                1,
                rt,
                output=rel_of(phaser_out(k, b4, attempt)),
            )
            for k in rng
        ]
        st = Stage(
            name,
            spec.ARM_B4 if b4 else spec.ARM_R4,
            "phaser",
            (32,),  # Phase R pods: 32 vCPU only (15 shards in one wave)
            rt,
            tuple(tasks),
            arm=spec.ARM_B4 if b4 else spec.ARM_R4,
            shards=tuple(rng),
            shard_total=total,
            attempt=int(attempt),
            notes=(f"--deadline-utc {deadline} = created + max runtime - 20 min",),
        )
    else:  # fetch (lane R4)
        st = Stage(name, spec.ARM_R4, "fetch", (2,), 3600, (), done_grace_seconds=1800)
    st = dataclasses.replace(st, pull=tuple(t["output"] for t in st.tasks if t.get("output")))
    validate_stage(st)
    return st


def validate_stage(st: Stage) -> None:
    if st.lane not in spec.LANE_CAPS_USD:
        raise StageError(f"{st.name}: unknown lane {st.lane}")
    pool = min(st.vcpu_prefs) // 2
    ids = set()
    for t in st.tasks:
        task_agent.validate_argv(t["argv"])
        if t["id"] in ids or not task_agent.TASK_ID_RE.match(t["id"]):
            raise StageError(f"{st.name}: bad or duplicate task id {t['id']}")
        if not 1 <= t["slots"] <= pool:
            raise StageError(f"{st.name}: task {t['id']} needs {t['slots']} slots > pool {pool}")
        if any(a not in ids for a in t["after"]):
            raise StageError(f"{st.name}: task {t['id']} depends on a later/unknown task")
        ids.add(t["id"])
    for rel in st.pull:
        task_agent.validate_rel(rel, allow_empty=False)
    frag = forbidden_fragment(st.name)
    if frag:
        raise StageError(f"stage name {st.name} contains forbidden fragment {frag!r}")


def forbidden_fragment(text: str) -> Optional[str]:
    low = str(text).lower()
    return next((f for f in FORBIDDEN if f in low), None)


def all_stage_names(shards: int = DEFAULT_PHASER_SHARDS, b4_shards: int = DEFAULT_PHASER_B4_SHARDS):
    return (
        ["fidelity", "fidelity-b4", "train-r4-a", "train-r4-b", "train-b4-a", "train-b4-b"]
        + [f"phaser-{i}" for i in range(phaser_pods(shards))]
        + [f"phaser-b4-{i}" for i in range(phaser_pods(b4_shards))]
        + ["fetch"]
    )


# ---------------------------------------------------------------- pins


def governance_files(commit: str, kind: Optional[str] = None) -> List[Tuple[Path, str]]:
    """(Mac path, destination relative to the study artifact root) of every governance file.
    A train stage also needs the commit-equivalence certificate of ``commit`` (written on the
    Mac by ``pods.fidelity_equivalence write``; the pod's preflight re-verifies it)."""
    from research.frp_v4_20261007.pods import fidelity_equivalence

    extra = (
        [
            (
                fidelity_equivalence.certificate_path(commit),
                fidelity_equivalence.certificate_dest(commit),
            )
        ]
        if kind == "train"
        else []
    )
    return extra + [
        (spec.RATIFICATION_DIR / f"{commit}.json", f"ratifications/{commit}.json"),
        (
            spec.NAMESPACE_DIR / spec.NAMESPACE_REPORT_NAME,
            f"namespaces/{spec.NAMESPACE_REPORT_NAME}",
        ),
        (spec.NAMESPACE_DIR / spec.EXCLUSIONS_NAME, f"namespaces/{spec.EXCLUSIONS_NAME}"),
    ]


def governance_pins(
    commit: str, files=None, kind: Optional[str] = None
) -> Tuple[List[Dict[str, str]], Dict[str, bytes]]:
    """Plan rows ``{sha256, dest}`` and ``sha -> bytes`` (read on the Mac; missing = error)."""
    rows, blobs = [], {}
    for path, dest in files or governance_files(commit, kind):
        data = Path(path).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rows.append({"sha256": sha, "dest": dest})
        blobs[sha] = data
    return rows, blobs


def plan_checkpoints(allowlist: Mapping[str, Any]) -> List[Dict[str, str]]:
    """dev_screen.POOL (champion + 3 pool) and step 0; each must be allow-listed by sha."""
    from research.apex_safety_20260926 import dev_screen

    rows = [{"name": n, "sha256": s} for n, s in dev_screen.POOL]
    rows.append({"name": spec.STEP0_NAME, "sha256": spec.STEP0_SHA256})
    missing = [r["name"] for r in rows if r["sha256"] not in allowlist]
    if missing:
        raise StageError(f"checkpoints not on the RunPod allow-list: {missing}")
    return rows


def build_plan(
    st: Stage,
    *,
    commit: str,
    archive_sha256: str,
    runtime_id: str,
    checkpoints: Sequence[Mapping[str, str]],
    governance: Sequence[Mapping[str, str]],
    vcpu: int,
    pod_name: str,
    created: float,
    platform: str = "runpod-pod",
    tasks: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    hard = float(created) + st.max_runtime_seconds
    plan = {
        "schema": task_agent.PLAN_SCHEMA,
        "study_id": spec.STUDY_ID,
        "stage": st.name,
        "commit": commit,
        "archive_sha256": archive_sha256,
        "runtime_id": runtime_id,
        "checkpoints": [dict(c) for c in checkpoints],
        "governance": [dict(g) for g in governance],
        "tasks": [dict(t) for t in (st.tasks if tasks is None else tasks)],
        "vcpu": int(vcpu),
        "lane": st.lane,
        "platform": platform,
        "pod_name": pod_name,
        "created_epoch": int(created),
        "hard_deadline_epoch": int(hard),
        "soft_deadline_epoch": int(hard - SOFT_MARGIN_SECONDS),
        "self_delete_epoch": int(hard + DELETE_GRACE_SECONDS) if platform == "runpod-pod" else 0,
        "done_grace_seconds": st.done_grace_seconds,
    }
    task_agent.validate_plan(plan)
    if forbidden_fragment(pod_name):
        raise StageError(f"pod name {pod_name} contains a forbidden fragment")
    return plan


# ---------------------------------------------------------------- preconditions (Mac)


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip()[:200])
    return done.stdout


def git_state(repo: Path) -> Dict[str, Any]:
    head = _git(repo, "rev-parse", "HEAD").strip()
    dirty = [
        line
        for line in _git(repo, "status", "--porcelain", "--untracked-files=no").splitlines()
        if line
    ]
    return {"head": head, "dirty": dirty}


def default_fidelity_verdict() -> str:
    from research.frp_v4_20261007 import fidelity

    return str(fidelity.verdict_snapshot(spec.FIDELITY_ROOT).get("stage0_fidelity"))


def default_b4_verdict() -> str:
    from research.frp_v4_20261007 import fidelity

    # The B4 verdict covers F1-F6, hazard AND b4cap (fidelity.checks_for("B4")).
    snap = fidelity.verdict_snapshot(spec.FIDELITY_ROOT, arm=spec.ARM_B4)
    return str(snap.get("stage0_fidelity"))


def default_train_status(seed: int, arm: str) -> Optional[str]:
    from research.frp_v4_20261007 import train_driver

    return train_driver.run_status(seed, arm=arm)


def default_cap_problems() -> List[str]:
    """The owner's pre-Phase-R cap decision must exist (``evaluate.cap_decision_problems``)."""
    from research.frp_v4_20261007 import evaluate

    fn = getattr(evaluate, "cap_decision_problems", None)
    if fn is None:
        return ["evaluate.cap_decision_problems is unavailable (fail closed)"]
    return list(fn())


def default_train_fidelity_problems(commit: str, arm: str) -> List[str]:
    """``train_driver.preflight``'s fidelity gate, run on the Mac before a train launch: the
    pulled verdict matched against this commit's ratification, step 0 and exclusions, with the
    commit-equivalence certificate fully re-verified with git (the pod can only re-check it
    partially). [] = ok."""
    from research.frp_v4_20261007.fidelity import fidelity_problems, verdict_snapshot
    from research.frp_v4_20261007.namespaces import load_namespace_report
    from research.frp_v4_20261007.ratify import load_ratification
    from research.frp_v4_20261007.step0 import load_step0

    ratification = load_ratification()
    if ratification.get("commit") != commit:
        return [f"ratified commit {ratification.get('commit')} != {commit}"]
    snapshot = verdict_snapshot(spec.FIDELITY_ROOT, arm=arm)
    problems = fidelity_problems(
        snapshot, load_step0(), load_namespace_report(), ratification, arm=arm
    )
    if snapshot["stage0_fidelity"] != "PASS":
        problems.append(f"verdict {snapshot['stage0_fidelity']}")
    return problems


@dataclass
class Checks:
    repo: Path = spec.REPO
    git_fn: Callable[[Path], Dict[str, Any]] = git_state
    fidelity_fn: Callable[[], str] = default_fidelity_verdict
    b4_verdict_fn: Callable[[], str] = default_b4_verdict
    train_status_fn: Callable[[int, str], Optional[str]] = default_train_status
    train_fidelity_fn: Callable[[str, str], List[str]] = default_train_fidelity_problems
    cap_fn: Callable[[], List[str]] = default_cap_problems
    governance: Optional[Sequence[Tuple[Path, str]]] = None


def preconditions(
    st: Stage,
    commit: str,
    checks: Optional[Checks] = None,
    balance: Optional[float] = None,
    b4_floor_recorded: bool = False,
) -> List[str]:
    """Problems that block a launch of ``st`` at ``commit`` ([] = ok). The B4 balance floor is
    checked once, at B4's first launch (``b4_floor_recorded`` = the lane ledger has it); before
    that a ``balance`` of None means 'not read' and blocks B4 (fail closed)."""
    c = checks or Checks()
    out: List[str] = []
    try:
        g = c.git_fn(c.repo)
        if g["head"] != commit:
            out.append(f"HEAD {g['head'][:12]} != commit {commit[:12]}")
        if g["dirty"]:
            out.append(f"tracked files modified: {g['dirty'][:5]}")
    except Exception as exc:  # noqa: BLE001
        out.append(f"git state unreadable: {exc}")
    for path, dest in c.governance or governance_files(commit, st.kind):
        if not Path(path).is_file():
            out.append(f"governance file missing: {path}")
    if st.name == "fidelity-b4":  # verdict --arm B4 covers F1-F6 + hazard: R4 must PASS first
        try:
            v = c.fidelity_fn()
        except Exception as exc:  # noqa: BLE001
            v = f"unreadable: {exc}"
        if v != "PASS":
            out.append(f"pulled R4 fidelity verdict is {v}, not PASS (run stage fidelity first)")
    if st.kind == "train":
        try:
            v = c.fidelity_fn()
        except Exception as exc:  # noqa: BLE001
            v = f"unreadable: {exc}"
        if v != "PASS":
            out.append(f"pulled fidelity verdict is {v}, not PASS")
        try:
            out += [f"fidelity gate: {p}" for p in c.train_fidelity_fn(commit, st.arm)]
        except Exception as exc:  # noqa: BLE001
            out.append(f"fidelity gate unreadable: {exc}")
        if st.arm == spec.ARM_B4:
            try:
                v4 = c.b4_verdict_fn()
            except Exception as exc:  # noqa: BLE001
                v4 = f"unreadable: {exc}"
            if v4 != "PASS":
                out.append(f"pulled B4 fidelity verdict is {v4}, not PASS")
    if st.kind == "phaser":
        arms = [spec.ARM_R4] + ([spec.ARM_B4] if st.arm == spec.ARM_B4 else [])
        for arm in arms:
            for seed in spec.SEEDS:
                try:
                    s = c.train_status_fn(seed, arm)
                except Exception as exc:  # noqa: BLE001
                    s = f"unreadable: {exc}"
                if s != "ok":
                    out.append(f"train {arm} seed {seed} is {s}, not ok (pull it first)")
        try:
            out += [f"cap decision: {p}" for p in c.cap_fn()]
        except Exception as exc:  # noqa: BLE001
            out.append(f"cap decision unreadable: {exc}")
    if st.lane == spec.ARM_B4 and not b4_floor_recorded:
        if balance is None:
            out.append(f"B4 needs balance >= ${spec.B4_MIN_BALANCE_USD:.0f}: balance not read")
        elif float(balance) < spec.B4_MIN_BALANCE_USD:
            out.append(f"B4 needs balance >= ${spec.B4_MIN_BALANCE_USD:.0f}: balance {balance:.2f}")
    return out
