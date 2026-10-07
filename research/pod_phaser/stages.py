"""Stage catalogue of the generic Phase R pod path: data + validation only (no free commands).

A stage is one volume-mounted CPU pod in the volume's data center running a fixed task list of
the study's allowed entries (``task_agent.STUDIES``): ``identity`` (the Mac <-> pod identity
check's pod half, one task per sample unit), ``phaser-<lo>-<hi>`` (an aligned block of Phase R
shards, one shard per 2-vCPU slot, one wave) and ``fetch`` (no tasks; serves pulls). Every task
argv is checked with the pod agent's own allow-list, every pod plan with
``task_agent.validate_plan``. Mac-side preconditions are plain functions with injectable readers
(tests pass fakes); they fail closed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from research.pod_phaser import task_agent
from research.pod_phaser.profile import StudyProfile

FLAVORS = ("cpu3c", "cpu5c")  # preference order (user decision 2026-10-06)
CLOUD = "SECURE"
USD_PER_VCPU_HR_MAX = 0.04  # price ceiling per pod: this x vCPU
CPU3C_USD_PER_VCPU_HR = 0.03
DELETE_GRACE_SECONDS = 300  # self-delete epoch = hard deadline + this
SOFT_MARGIN_SECONDS = 600  # soft deadline (and Phase R --deadline-utc) = hard - 10 min (P1 E1)
BILLING_SLACK_SECONDS = 60
SAFETY = 1.02
POD_SIZES = (8, 16, 32)
PHASER_BLOCKS = (4, 8, 16)
PHASER_MAX_RUNTIME_SECONDS = 5400  # addendum P1: 1.5 h (E1); superseded by E3's sizing below
IDENTITY_MAX_RUNTIME_SECONDS = 9000  # P1 E3: 2.5 h (was 1.25 h; 4 of 6 units did not finish)
# P1 E3: a Phase R block's max runtime is sized from the identity verdict's SLOWEST measured unit
# (seconds per frame-world, pod side): the study's own shard stop rule is replayed for every shard
# of the block at s_slowest x CONTENTION x TAIL from a setup allowance on, + the 10-min soft
# margin, rounded up to 5 min; more than 12 h refuses the block.
PHASER_RUNTIME_CAP_SECONDS = 43200
PHASER_SETUP_ALLOWANCE_SECONDS = 900
PHASER_RUNTIME_ROUND_SECONDS = 300
# Set by podrun from the identity verdict of the commit (fail closed: a resolver that raises).
# None = the legacy fixed PHASER_MAX_RUNTIME_SECONDS (tests and read-only reports only).
RUNTIME_RESOLVER: Optional[Callable[["StudyProfile", Tuple[int, ...]], int]] = None
FETCH_MAX_RUNTIME_SECONDS = 3600
MAX_POD_ATTEMPTS_PER_SHARD = 2  # addendum P1 section 3 (then the Mac completion)
FORBIDDEN = ("strict", "serving", "qualif", "gate", "promot", "tier2", "tier-2")
STAGE_RE = re.compile(r"^(identity|fetch|phaser-\d{1,3}-\d{1,3})$")
PHASER_RE = re.compile(r"^phaser-(\d{1,3})-(\d{1,3})$")
META_STAGES = ("phaser",)  # pick the next free block by stock (podrun)
IDENTITY_MODULE = "research.pod_phaser.identity"


class StageError(ValueError):
    """Unknown stage or a stage/plan outside the allow-list."""


@dataclass(frozen=True)
class Stage:
    name: str
    lane: str
    kind: str  # identity | phaser | fetch
    vcpu_prefs: Tuple[int, ...]
    max_runtime_seconds: int
    tasks: Tuple[Dict[str, Any], ...] = ()
    pull: Tuple[str, ...] = ()
    shards: Tuple[int, ...] = ()
    shard_total: Optional[int] = None
    attempt: int = 1
    done_grace_seconds: int = 900
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def max_usd_per_hr(self, vcpu: int) -> float:
        return round(USD_PER_VCPU_HR_MAX * int(vcpu), 4)

    def worst_case_usd(self, rate: float) -> float:
        """rate x (max runtime + delete grace + 1 min) x 1.02 (the reservation)."""
        secs = self.max_runtime_seconds + DELETE_GRACE_SECONDS + BILLING_SLACK_SECONDS
        return round(SAFETY * float(rate) * secs / 3600.0, 4)

    def claims(self) -> Dict[str, List[str]]:
        """Ledger claims: ``live`` keys are exclusive while a pod holding them may exist (one
        identity pod / one pod per Phase R shard at a time); ``once`` keys never repeat once a
        pod holding them may have existed (one pod per Phase R shard attempt, ever)."""
        if self.kind == "identity":
            return {"live": ["identity"], "once": []}
        if self.kind == "phaser":
            return {
                "live": [shard_claim(k) for k in self.shards],
                "once": [shard_claim(k, self.attempt) for k in self.shards],
            }
        return {"live": [], "once": []}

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
            "claims": self.claims(),
            "notes": list(self.notes),
        }


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat(timespec="seconds")


def _task(
    profile: StudyProfile,
    tid: str,
    argv: Sequence[str],
    slots: int,
    timeout: int,
    output: Optional[str] = None,
) -> Dict[str, Any]:
    row = {
        "id": tid,
        "argv": task_agent.validate_argv(list(argv), profile.study_id),
        "slots": int(slots),
        "after": [],
        "timeout_seconds": int(timeout),
    }
    if output:  # the task's output subtree (relative to the study root): pulled only if ok
        row["output"] = task_agent.validate_rel(output, allow_empty=False)
    return row


def evaluate_argv(
    profile: StudyProfile, shards: int, shard: int, out: Path, deadline_iso: str
) -> List[str]:
    return [
        "-m",
        f"{profile.module}.evaluate",
        "run",
        "--tiers",
        profile.tiers,
        "--shards",
        str(int(shards)),
        "--shard",
        str(int(shard)),
        "--out",
        str(out),
        "--deadline-utc",
        deadline_iso,
    ]


def identity_argv(profile: StudyProfile, commit: str, index: int) -> List[str]:
    return [
        "-m",
        IDENTITY_MODULE,
        "unit",
        "--study",
        profile.study_id,
        "--commit",
        commit,
        "--index",
        str(int(index)),
        "--side",
        "pod",
    ]


def identity_output(profile: StudyProfile, commit: str, index: int) -> Path:
    return profile.identity_root(commit) / "pod" / f"unit-{int(index)}"


def pool_of(vcpu: int) -> int:
    return int(vcpu) // 2


def sizes_for(slots: int) -> Tuple[int, ...]:
    """Pod sizes whose slot pool runs ``slots`` slots at once (one wave), smallest first."""
    out = tuple(v for v in POD_SIZES if pool_of(v) >= int(slots))
    if not out:
        raise StageError(f"no pod size runs {slots} slots in one wave (max {POD_SIZES[-1]})")
    return out


def shard_claim(shard: int, attempt: Optional[int] = None) -> str:
    key = f"phaser/shard-{int(shard)}"
    return key if attempt is None else f"{key}/attempt-{int(attempt)}"


def phaser_name(lo: int, hi: int) -> str:
    return f"phaser-{int(lo)}-{int(hi)}"


def phaser_block(name: str, shards: int) -> Tuple[int, ...]:
    """The shards of ``phaser-<lo>-<hi>``: an aligned block of 4, 8 or 16 shards."""
    m = PHASER_RE.match(str(name))
    if not m:
        raise StageError(f"{name} is not a Phase R block stage")
    lo, hi, total = int(m.group(1)), int(m.group(2)), int(shards)
    for n in PHASER_BLOCKS:
        if lo % n == 0 and lo < total and hi == min(lo + n, total) - 1:
            return tuple(range(lo, hi + 1))
    raise StageError(f"{name}: not an aligned block of {list(PHASER_BLOCKS)} shards in {total}")


def phaser_blocks(shards: int, n: int) -> List[Tuple[int, ...]]:
    return [tuple(range(lo, min(lo + n, int(shards)))) for lo in range(0, int(shards), int(n))]


def phaser_out(profile: StudyProfile, shard: int, attempt: int = 1) -> Path:
    """Attempt 1 writes ``shard-K``; attempt N > 1 writes ``shard-K.recovery-{N-1}`` (the study's
    ``evaluate.shard_attempt_dirs`` naming)."""
    base = f"shard-{int(shard)}"
    if int(attempt) > 1:
        base += f".recovery-{int(attempt) - 1}"
    return profile.phaser_run_root() / base


def phaser_attempt_dirs(run_root: Path, shard: int) -> List[Path]:
    """``shard-K`` then every ``shard-K.recovery-N`` sorted numerically (gaps allowed)."""
    base = f"shard-{int(shard)}"
    root = Path(run_root)
    out = [root / base] if (root / base).exists() else []
    rec = []
    for path in root.glob(f"{base}.recovery-*"):
        suffix = path.name[len(base) + len(".recovery-") :]
        if suffix.isdigit() and int(suffix) >= 1:
            rec.append((int(suffix), path))
    return out + [path for _, path in sorted(rec)]


_SPLIT_CACHE: Dict[Tuple[str, int], List[Any]] = {}


def shard_rows(profile: StudyProfile) -> List[Any]:
    """The study's own tier units split into ``profile.shards`` shards (cached)."""
    key = (profile.study_id, int(profile.shards))
    if key not in _SPLIT_CACHE:
        ev = profile.mod("evaluate")
        units = ev.select_tiers(ev.build_units(), ev.parse_tiers(profile.tiers))
        _SPLIT_CACHE[key] = ev.shard_units(units, int(profile.shards))
    return _SPLIT_CACHE[key]


Speed = Union[float, Mapping[str, float]]


def unit_speed(profile: StudyProfile, unit: Any, s: Speed) -> float:
    """Seconds per frame-world of ``unit``: ``s`` itself, or (S2 P1 section 3, per-hero speed
    classes) ``s[profile.speed_class(unit.hero)]``."""
    if isinstance(s, Mapping):
        return float(s[profile.speed_class(unit.hero)])
    return float(s)


def scale_speed(s: Speed, factor: float) -> Speed:
    if isinstance(s, Mapping):
        return {k: float(v) * float(factor) for k, v in s.items()}
    return float(s) * float(factor)


def speed_ok(s: Optional[Speed]) -> bool:
    if isinstance(s, Mapping):
        return bool(s) and all(v and float(v) > 0 for v in s.values())
    return bool(s) and float(s) > 0


def runtime_cap_seconds(profile: StudyProfile) -> int:
    """The block runtime cap: the profile's (S2: 14 h) or P1 E3's 12 h."""
    cap = getattr(profile, "phaser_runtime_cap_seconds", None)
    return int(cap) if cap else PHASER_RUNTIME_CAP_SECONDS


def shard_window_needed(
    profile: StudyProfile, rows: Sequence[Any], s_eff: Speed, tail: float, setup_s: float
) -> float:
    """Seconds after pod create a shard's ``--deadline-utc`` must leave so the study's own stop
    rule (a unit starts only if >= max(its cloud budget, 2 x the slowest unit so far) is left)
    starts every unit and the last one ends, each unit taking cost x s_eff x tail (``s_eff`` per
    speed class if a mapping)."""
    ev = profile.mod("evaluate")
    table = ev.MIN_UNIT_BUDGET_SECONDS_CLOUD
    t, walls, need = float(setup_s), [], 0.0
    for u in rows:
        budget = table.get(u.horizon, 240.0) * len(u.worlds) / ev.BATCH_WORLDS
        budget = max(budget, 2 * max(walls) if walls else 0.0)
        need = max(need, t + budget)
        wall = u.cost() * unit_speed(profile, u, s_eff) * float(tail)
        t += wall
        walls.append(wall)
    return max(need, t)


def phaser_runtime_seconds(
    profile: StudyProfile,
    shards: Sequence[int],
    s_slowest: Speed,
    setup_s: float = PHASER_SETUP_ALLOWANCE_SECONDS,
) -> int:
    """P1 E3: the max runtime of a block running ``shards`` (see the constants above)."""
    from research.pod_phaser import rule4x  # lazy: rule4x imports this module

    if not speed_ok(s_slowest):
        raise StageError("phaser runtime: no measured slowest pod unit (identity verdict)")
    split = shard_rows(profile)
    s_eff = scale_speed(s_slowest, rule4x.CONTENTION_FACTOR)
    window = max(
        shard_window_needed(profile, split[int(k)], s_eff, rule4x.TAIL_FACTOR, setup_s)
        for k in shards
    )
    step = PHASER_RUNTIME_ROUND_SECONDS
    rt = int(-(-(window + SOFT_MARGIN_SECONDS) // step) * step)
    cap = runtime_cap_seconds(profile)
    if rt > cap:
        raise StageError(
            f"phaser runtime {rt} s for shards {list(shards)[:4]}... exceeds the "
            f"{cap} s cap (P1 E3; S2 P1 section 3)"
        )
    return rt


def stage(
    profile: StudyProfile,
    name: str,
    *,
    commit: Optional[str] = None,
    created: Optional[float] = None,
    attempt: int = 1,
    only: Optional[Sequence[int]] = None,
) -> Stage:
    """The catalogue entry for ``name`` (phaser stages need ``created`` for the deadline, the
    identity stage the ``commit``; ``attempt`` > 1 / ``only`` select a shard recovery)."""
    if not STAGE_RE.match(str(name)):
        raise StageError(f"unknown stage {name!r}")
    if int(attempt) < 1:
        raise StageError("attempt must be >= 1")
    if name == "identity":
        if not commit or not task_agent.COMMIT_RE.match(commit):
            raise StageError("the identity stage needs the 40-hex commit")
        if int(attempt) != 1:
            raise StageError("identity: no attempts")
        indices = list(range(len(profile.identity_units)))
        if only is not None:
            only = sorted(set(int(i) for i in only))
            if not only or not set(only) <= set(indices):
                raise StageError(f"identity: units {only} not in {indices}")
            indices = only
        rt = IDENTITY_MAX_RUNTIME_SECONDS
        tasks = [
            _task(
                profile,
                f"identity-{i}",
                identity_argv(profile, commit, i),
                1,
                rt,
                output=profile.rel_of(identity_output(profile, commit, i)),
            )
            for i in indices
        ]
        st = Stage(name, profile.lane, "identity", sizes_for(len(tasks))[:2], rt, tuple(tasks))
    elif name.startswith("phaser"):
        total = int(profile.shards)
        rng = phaser_block(name, total)
        if only is not None:
            only = tuple(sorted(set(int(k) for k in only)))
            if not only:
                raise StageError(f"{name}: no shard left to run")
            if not set(only) <= set(rng):
                raise StageError(
                    f"{name}: shards {sorted(set(only) - set(rng))} are not this pod's"
                )
            rng = only
        if int(attempt) > MAX_POD_ATTEMPTS_PER_SHARD:
            raise StageError(
                f"{name}: at most {MAX_POD_ATTEMPTS_PER_SHARD} pod attempts per shard "
                "(addendum P1 section 3); complete the shard on the Mac"
            )
        rt = PHASER_MAX_RUNTIME_SECONDS if RUNTIME_RESOLVER is None else None
        if rt is None:
            rt = int(RUNTIME_RESOLVER(profile, tuple(rng)))
            if not 0 < rt <= runtime_cap_seconds(profile):
                raise StageError(
                    f"{name}: resolved runtime {rt} s outside (0, {runtime_cap_seconds(profile)}] s"
                )
        created = time.time() if created is None else float(created)
        deadline = iso_utc(created + rt - SOFT_MARGIN_SECONDS)
        tasks = [
            _task(
                profile,
                f"shard-{k}",
                evaluate_argv(profile, total, k, phaser_out(profile, k, attempt), deadline),
                1,
                rt,
                output=profile.rel_of(phaser_out(profile, k, attempt)),
            )
            for k in rng
        ]
        st = Stage(
            name,
            profile.lane,
            "phaser",
            sizes_for(len(tasks))[:2],
            rt,
            tuple(tasks),
            shards=tuple(rng),
            shard_total=total,
            attempt=int(attempt),
            notes=(f"--deadline-utc {deadline} = created + max runtime ({rt} s) - 10 min",),
        )
    else:  # fetch
        if int(attempt) != 1 or only is not None:
            raise StageError("fetch: no attempts / shard selection")
        st = Stage(
            name, profile.lane, "fetch", (8,), FETCH_MAX_RUNTIME_SECONDS, done_grace_seconds=1800
        )
    st = dataclasses.replace(st, pull=tuple(t["output"] for t in st.tasks if t.get("output")))
    validate_stage(profile, st)
    return st


def validate_stage(profile: StudyProfile, st: Stage) -> None:
    if st.lane != profile.lane:
        raise StageError(f"{st.name}: lane {st.lane} is not the study's {profile.lane}")
    pool = min(st.vcpu_prefs) // 2
    ids = set()
    for t in st.tasks:
        task_agent.validate_argv(t["argv"], profile.study_id)
        if t["id"] in ids or not task_agent.TASK_ID_RE.match(t["id"]):
            raise StageError(f"{st.name}: bad or duplicate task id {t['id']}")
        if not 1 <= t["slots"] <= pool:
            raise StageError(f"{st.name}: task {t['id']} needs {t['slots']} slots > pool {pool}")
        ids.add(t["id"])
    if tuple(sorted(st.vcpu_prefs)) != tuple(st.vcpu_prefs) or any(
        v not in POD_SIZES for v in st.vcpu_prefs
    ):
        raise StageError(f"{st.name}: vcpu_prefs {st.vcpu_prefs} not ascending pod sizes")
    if sum(int(t["slots"]) for t in st.tasks) > pool:
        raise StageError(f"{st.name}: tasks need two waves on {min(st.vcpu_prefs)} vCPU")
    for rel in st.pull:
        task_agent.validate_rel(rel, allow_empty=False)
    frag = forbidden_fragment(st.name)
    if frag:
        raise StageError(f"stage name {st.name} contains forbidden fragment {frag!r}")


def forbidden_fragment(text: str) -> Optional[str]:
    low = str(text).lower()
    return next((f for f in FORBIDDEN if f in low), None)


def all_stage_names(profile: StudyProfile) -> List[str]:
    smallest = PHASER_BLOCKS[0]
    blocks = phaser_blocks(profile.shards, smallest)
    return ["identity"] + [phaser_name(b[0], b[-1]) for b in blocks] + ["fetch"]


# ---------------------------------------------------------------- training results (Mac)


def run_result_chain(profile: StudyProfile, arm: str, seed: int) -> List[Path]:
    """The ``result.json`` of every attempt of one run, up to and including the first ``ok``
    one (the study's ``completed_run_dir`` walks the same chain). Fail closed: no ok attempt, or
    an earlier attempt without a ``result.json``, is a :class:`StageError`."""
    common = profile.mod("common")
    base = profile.spec.train_dir(seed, arm=arm)
    out: List[Path] = []
    for attempt in common.attempt_dirs(base):
        result = attempt / "result.json"
        if not result.is_file():
            raise StageError(f"{attempt}: an attempt without result.json (cannot be uploaded)")
        out.append(result)
        if common.run_attempt_status(attempt) == "ok":
            return out
    raise StageError(f"{arm} seed {seed}: no ok attempt under {base}")


def marks_of(profile: StudyProfile, arm: str, seed: int) -> Dict[str, Any]:
    common = profile.mod("common")
    ok = run_result_chain(profile, arm, seed)[-1]
    return common.read_json(ok).get("marks") or {}


def artifact_checkpoints(
    profile: StudyProfile, allowlist: Mapping[str, Any]
) -> List[Dict[str, str]]:
    """``{sha256, dest}`` of every pinned trained mark (dest = its path under the study's
    artifact root, where the study's hero resolution reads it); each must be on the upload
    allow-list at that very path (``pin`` first)."""
    rows, missing = [], []
    art = Path(profile.spec.ARTIFACTS)
    for arm, seed, mark in profile.run_cells():
        row = marks_of(profile, arm, seed).get(str(int(mark)))
        if not row:
            raise StageError(f"{arm} seed {seed}: mark {mark} missing in result.json")
        dest = profile.rel_of(Path(row["path"]))
        entry = allowlist.get(row["sha256"])
        want = str(Path(row["path"]).relative_to(art))
        if entry is None or entry.get("root") != "artifacts_root" or entry.get("path") != want:
            missing.append(f"{arm}@{mark}/s{seed}")
            continue
        rows.append({"sha256": row["sha256"], "dest": dest})
    if missing:
        raise StageError(f"trained checkpoints not pinned on the allow-list (pin first): {missing}")
    return rows


# ---------------------------------------------------------------- pins


def governance_files(
    profile: StudyProfile, commit: str, kind: Optional[str] = None
) -> List[Tuple[Path, str]]:
    """(Mac path, destination relative to the study artifact root) of every governance JSON a
    stage's pod needs: the ratification of ``commit``, the namespace report and its training
    exclusion file, every pinned run's ``result.json`` chain, the profile's extra files, and (the
    identity stage) the identity key."""
    spec = profile.spec
    files = [
        (Path(spec.RATIFICATION_DIR) / f"{commit}.json", None),
        (Path(spec.NAMESPACE_DIR) / spec.NAMESPACE_REPORT_NAME, None),
        (Path(spec.NAMESPACE_DIR) / spec.EXCLUSIONS_NAME, None),
    ]
    if kind in ("identity", "phaser"):
        for arm, seed in profile.run_dirs():
            files += [(p, None) for p in run_result_chain(profile, arm, seed)]
    files += list(profile.extra_governance_files())
    if kind == "identity":
        files.append((profile.identity_root(commit) / "key.json", None))
    return [(Path(p), dest or profile.rel_of(Path(p))) for p, dest in files]


def governance_pins(
    files: Sequence[Tuple[Path, str]],
) -> Tuple[List[Dict[str, str]], Dict[str, bytes]]:
    """Plan rows ``{sha256, dest}`` and ``sha -> bytes`` (read on the Mac; missing = error)."""
    rows, blobs = [], {}
    for path, dest in files:
        data = Path(path).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in blobs:
            raise StageError(f"two governance files with one sha256 ({dest})")
        rows.append({"sha256": sha, "dest": dest})
        blobs[sha] = data
    return rows, blobs


def plan_checkpoints(profile: StudyProfile, allowlist: Mapping[str, Any]) -> List[Dict[str, str]]:
    """``dev_screen.POOL`` (champion + 3 opponents) and the incumbent (frp3-s12, read in place:
    the profile's ``incumbent_checkpoint``), copied to ``saved_snakes``; each must be allow-listed
    by sha."""
    from research.apex_safety_20260926 import dev_screen

    rows = [{"name": n, "sha256": s} for n, s in dev_screen.POOL]
    name, sha = profile.incumbent_checkpoint()
    rows.append({"name": name, "sha256": sha})
    missing = [r["name"] for r in rows if r["sha256"] not in allowlist]
    if missing:
        raise StageError(f"checkpoints not on the RunPod allow-list: {missing}")
    return rows


def build_plan(
    profile: StudyProfile,
    st: Stage,
    *,
    commit: str,
    archive_sha256: str,
    runtime_id: str,
    checkpoints: Sequence[Mapping[str, str]],
    artifact_checkpoints: Sequence[Mapping[str, str]],
    governance: Sequence[Mapping[str, str]],
    vcpu: int,
    pod_name: str,
    created: float,
    tasks: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    hard = float(created) + st.max_runtime_seconds
    plan = {
        "schema": task_agent.PLAN_SCHEMA,
        "study_id": profile.study_id,
        "stage": st.name,
        "commit": commit,
        "archive_sha256": archive_sha256,
        "runtime_id": runtime_id,
        "checkpoints": [dict(c) for c in checkpoints],
        "artifact_checkpoints": [dict(c) for c in artifact_checkpoints],
        "governance": [dict(g) for g in governance],
        "discard_after_finish": [
            g["dest"]
            for g in governance
            if st.kind == "identity" and g["dest"].endswith("/key.json")
        ],
        "tasks": [dict(t) for t in (st.tasks if tasks is None else tasks)],
        "vcpu": int(vcpu),
        "lane": st.lane,
        "platform": "runpod-pod",
        "pod_name": pod_name,
        "created_epoch": int(created),
        "hard_deadline_epoch": int(hard),
        "soft_deadline_epoch": int(hard - SOFT_MARGIN_SECONDS),
        "self_delete_epoch": int(hard + DELETE_GRACE_SECONDS),
        "done_grace_seconds": st.done_grace_seconds,
        # P1 E3: Phase R tasks start only after the runner's /go (sent after its CPU check)
        "await_go": st.kind == "phaser",
        # S2 P1 E3 rev: the agent counts the volume's bytes at setup (quota-bound profiles)
        "count_volume": bool(getattr(profile, "volume_quota_bytes", None)),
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


def default_code_problems(profile: StudyProfile, commit: str, repo: Path) -> List[str]:
    from research.pod_phaser import codeid

    return codeid.code_problems(profile, commit, repo)


def default_ratification_problems(profile: StudyProfile, commit: str, repo: Path) -> List[str]:
    """The study's own ``load_ratification`` (this clean checkout = ``commit``; re-verifies README,
    rule, package, acks, time box) plus the addendum citation (``codeid``)."""
    from research.pod_phaser import codeid

    ratify = profile.mod("ratify")
    try:
        doc = ratify.load_ratification()
    except Exception as exc:  # noqa: BLE001 - RatificationError and anything unexpected
        return [f"ratification: {exc}"]
    return codeid.ratification_problems(profile, commit, doc, repo)


def default_train_status(profile: StudyProfile, arm: str, seed: int) -> Optional[str]:
    return profile.mod("train_driver").run_status(seed, arm=arm)


def default_identity_verdict(profile: StudyProfile, commit: str) -> str:
    from research.pod_phaser import identity

    return identity.verdict_status(profile, commit)


@dataclass
class Checks:
    repo: Path
    git_fn: Callable[[Path], Dict[str, Any]] = git_state
    code_fn: Callable[[StudyProfile, str, Path], List[str]] = default_code_problems
    ratification_fn: Callable[[StudyProfile, str, Path], List[str]] = default_ratification_problems
    train_status_fn: Callable[[StudyProfile, str, int], Optional[str]] = default_train_status
    identity_fn: Callable[[StudyProfile, str], str] = default_identity_verdict
    governance: Optional[Sequence[Tuple[Path, str]]] = None


def preconditions(profile: StudyProfile, st: Stage, commit: str, checks: Checks) -> List[str]:
    """Problems that block a launch of ``st`` at ``commit`` ([] = ok)."""
    c = checks
    out: List[str] = []
    try:
        g = c.git_fn(c.repo)
        if g["head"] != commit:
            out.append(f"HEAD {g['head'][:12]} != commit {commit[:12]} (run from a checkout at P)")
        if g["dirty"]:
            out.append(f"tracked files modified: {g['dirty'][:5]}")
    except Exception as exc:  # noqa: BLE001
        out.append(f"git state unreadable: {exc}")
    try:
        out += [f"code identity: {p}" for p in c.code_fn(profile, commit, c.repo)]
    except Exception as exc:  # noqa: BLE001
        out.append(f"code identity unreadable: {exc}")
    if st.kind != "fetch":
        want = getattr(profile, "plan_digest", None)
        if want:  # S2 P1 section 1: the study's own full plan, unchanged
            try:
                ev = profile.mod("evaluate")
                got = ev.plan_digest(ev.build_units())
            except Exception as exc:  # noqa: BLE001
                got = f"unreadable: {exc}"
            if got != want:
                out.append(f"plan digest {got} != the addendum's {want}")
        try:
            out += c.ratification_fn(profile, commit, c.repo)
        except Exception as exc:  # noqa: BLE001
            out.append(f"ratification unreadable: {exc}")
        for arm, seed in profile.run_dirs():
            try:
                s = c.train_status_fn(profile, arm, seed)
            except Exception as exc:  # noqa: BLE001
                s = f"unreadable: {exc}"
            if s != "ok":
                out.append(f"train {arm} seed {seed} is {s}, not ok")
        try:
            files = c.governance or governance_files(profile, commit, st.kind)
        except (StageError, OSError, ValueError) as exc:
            files = []
            out.append(f"governance files: {exc}")
        for path, _dest in files:
            if not Path(path).is_file():
                out.append(f"governance file missing: {path}")
    if st.kind == "phaser":
        try:
            verdict = c.identity_fn(profile, commit)
        except Exception as exc:  # noqa: BLE001
            verdict = f"unreadable: {exc}"
        if verdict != "PASS":
            out.append(f"identity check is {verdict}, not PASS (addendum P1 section 5)")
    return out
