#!/usr/bin/env python3
"""LH-1 long-horizon screen and its shared calibration: job, local shards, analysis.

Pre-registration: ``research/longh_screen/protocol.md``; governance:
``docs/research/governance_amendment_long_horizon_screen_2026-10-04.md`` (draft).
Tier-1, non-authoritative, Mac SIMD, $0. Never a promotion result.

Usage (from a clean commit of this branch; AC power, lid open)::

  # 0. disjointness preflight only (read-only, about 10 s)
  ./venv/bin/python research/longh_screen/lh1.py preflight --domain apex-lh1-calibration-v1 \\
      --worlds 32
  # 1. job + intent (create-only; refuses a dirty tree), then commit both files
  ./venv/bin/python research/longh_screen/lh1.py make-job --kind calibration \\
      --out research/longh_screen/calibration_v1.json
  #    (a real screen applies the rules an ADOPTABLE calibration summary froze; it refuses
  #    without one -- --calibration-summary PATH, default the calibration's summary.json)
  ./venv/bin/python research/longh_screen/lh1.py make-job --kind screen --screen-id frp-c60k \\
      --candidate C1=path/to/candidate_spec.json --out research/longh_screen/screens/frp-c60k.json
  # 2. one shard per CPU slot (3 shards, slot pool 3, thermal guard), in tmux + caffeinate
  caffeinate -dimsu env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
      ./venv/bin/python research/longh_screen/lh1.py run --job JOB --shard 1   # and 2, 3
  # 3. analysis -> summary.json (calibration) or receipt.json (screen), create-only
  ./venv/bin/python research/longh_screen/lh1.py analyze --job JOB
  # smoke: make-job --smoke --horizon 400 --prefix-frames 200 --worlds-per-mix 2 ... --out
  #        /tmp/x/job.json; run --smoke --job /tmp/x/job.json --root /tmp/x/root --shard 1
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
REQUIRED_ENV = {"SNAKE_DQN_DEVICE": "cpu", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.longh_screen import analyze as analyze_mod  # noqa: E402
from research.longh_screen import arms as arms_mod  # noqa: E402
from research.longh_screen import jobs  # noqa: E402

PROTOCOL = Path(__file__).resolve().parent / "protocol.md"
AMENDMENT = REPO / "docs" / "research" / "governance_amendment_long_horizon_screen_2026-10-04.md"
SLOT_ROOT = jobs.ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
MAX_SHARDS = 3  # compute policy: Tier-1 uses at most 3 slots x 2 threads
MAX_SHARD_WALL_SECONDS = 2 * 3600  # in-operation rule: a run over 2 h wall stops and resizes
DECISION_RULE = (
    "C1: stratified_mean_of_means of paired mass_integral@H5000 (exact prefixes of the nested "
    "H10000 episodes, valid only if every prefix control matched) at 90%: pooled upper < 0 "
    "BLOCK, a mix's upper < 0 REASON_REQUIRED. C2: the same on paired mass_integral@H10000: "
    "pooled upper < 0 BLOCK, a mix's upper < 0 REASON_REQUIRED. C3: Mantel-Haenszel all-cause "
    "death-rate ratio (candidate/reference) at mass >= 500, strata world x mass band "
    "(500-1k, 1k-1.5k, >=1.5k) x window (frames <=5000, >5000), Greenland-Robins 95% CI: lower "
    "> 1 BLOCK when C2's pooled point <= 0, else REASON_REQUIRED; not estimable "
    "REASON_REQUIRED. Outcome BLOCK > INCOMPLETE > REASON_REQUIRED > CLEAR; label 'screen "
    "(non-authoritative)'. Outputs the candidate's paired SDs at H5000 and H10000. Rule set "
    "(job 'rules'): C2/C3 binding or descriptive and C3's bands, as the calibration's G3/G4 "
    "froze them; a descriptive rule is reported (verdict DROPPED) and never blocks or flags; "
    "a descriptive C2's pooled point still gates C3."
)
# Files whose content decides the analysis: `analyze` refuses a real job when any differs
# from the job's commit (the pre-registered rules must be applied by the registered code).
DECISION_FILES = (
    "research/longh_screen/analyze.py",
    "research/longh_screen/arms.py",
    "research/longh_screen/calibrate.py",
    "research/longh_screen/decide.py",
    "research/longh_screen/hazard.py",
    "research/longh_screen/jobs.py",
    "research/longh_screen/protocol.md",
    "src/evaluation/screen_stats.py",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def dirty_paths(allowed: Sequence[Path] = ()) -> List[str]:
    out = _git("status", "--porcelain", "--untracked-files=all")
    keep = set()
    for path in allowed:
        try:
            keep.add(str(Path(path).resolve().relative_to(REPO)))
        except ValueError:
            pass
    return [line[3:] for line in out.splitlines() if line.strip() and line[3:] not in keep]


def head_matches_job_commit(commit: str, job_path: Path) -> Optional[str]:
    try:
        changed = _git("diff", "--name-only", commit, "HEAD").splitlines()
    except subprocess.CalledProcessError:
        return f"commit {commit} not found"
    allowed = set()
    for p in (job_path, jobs.intent_path(job_path)):
        try:
            allowed.add(str(Path(p).resolve().relative_to(REPO)))
        except ValueError:
            pass
    extra = [c for c in changed if c not in allowed]
    return f"HEAD differs from the job commit in {extra}" if extra else None


def decision_code_drift(commit: str) -> Optional[List[str]]:
    """Decision files that differ (committed or not) from ``commit``; ``None`` if unknown."""
    try:
        changed = _git("diff", "--name-only", commit, "--", *DECISION_FILES).splitlines()
    except subprocess.CalledProcessError:
        return None
    return sorted(c for c in changed if c)


def write_new_json(path: Path, value: Any) -> None:
    from research.apex_safety_20260926 import dev_screen as ds

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.write_new_json(Path(path), value)


# ---------------------------------------------------------------------------- make-job


def adopted_rules_from_summary(path: Path) -> Dict[str, Any]:
    """``{"rules", "rules_source"}`` from an ADOPTABLE calibration summary (else SystemExit)."""
    from research.longh_screen import decide

    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"refusing: no calibration summary at {path}: LH-1 is not adopted until the "
            "shared calibration says ADOPTABLE"
        )
    summary = json.loads(path.read_text(encoding="utf-8"))
    verdicts = ((summary.get("calibration") or {}).get("verdicts")) or {}
    if summary.get("kind") != "calibration" or summary.get("missing") or summary.get("problems"):
        raise SystemExit(f"refusing: {path} is not a complete, valid calibration summary")
    if verdicts.get("lh1") != "ADOPTABLE":
        raise SystemExit(f"refusing: the calibration verdict is {verdicts.get('lh1')!r}")
    rules = verdicts.get("lh1_rules")
    problems = decide.validate_rules(rules)
    if problems or not decide.binding_rules(rules):
        raise SystemExit(f"refusing: the summary's adopted rules are unusable: {problems}")
    return {"rules": rules, "rules_source": f"calibration-summary:{jobs.file_sha256(path)}"}


def candidate_specs(values: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for value in values:
        label, _, path = value.partition("=")
        if not path or label in out:
            raise SystemExit(f"--candidate must be LABEL=SPEC.json with distinct labels: {value}")
        out[label] = json.loads(Path(path).read_text(encoding="utf-8"))
    return out


def verify_arm_files(arms: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Checkpoint files exist, match their sha256 and are vector61 (make-job and run)."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.simd_env.vector61_policy import checkpoint_is_vector61

    problems = []
    for label, arm in arms.items():
        source = arms_mod.checkpoint_source(arm, ds.DEFAULT_CHECKPOINT_DIR)
        if not source.is_file():
            problems.append(f"arm {label}: checkpoint {source} missing")
            continue
        if ds.sha256_file(source) != arms_mod.checkpoint_sha256(arm):
            problems.append(f"arm {label}: {source} does not match its sha256")
            continue
        if not checkpoint_is_vector61(str(source)):
            problems.append(f"arm {label}: {source} is not a vector61 checkpoint")
    return problems


def intent_document(job: Mapping[str, Any], job_path: Path, report: Mapping[str, Any]) -> Dict:
    from research.apex_safety_20260926 import dev_screen as ds

    calibration = job["kind"] == "calibration"
    arms = {}
    for label, arm in job["arms"].items():
        source = arms_mod.checkpoint_source(arm, ds.DEFAULT_CHECKPOINT_DIR)
        arms[label] = {
            "spec": arm,
            "checkpoint_source": str(source),
            "checkpoint_sha256": arms_mod.checkpoint_sha256(arm),
            "veto_method": arms_mod.arm_method(arm),
        }
        if arm["kind"] == "growth":
            from research.growth_ceiling_20261003 import growth

            arms[label]["growth_module_sha256"] = jobs.file_sha256(Path(growth.__file__))
    return {
        "schema": jobs.INTENT_SCHEMA,
        "authority": jobs.AUTHORITY[job["kind"]],
        "screen_id": job["job_id"],
        "owner": "research loop owner (Apex lane), under the user's standing delegation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_path": str(job_path),
        "job_sha256": jobs.file_sha256(job_path),
        "repo_commit": job["repo_commit"],
        "dirty_tree": bool(dirty_paths((job_path,))),
        "smoke": job["smoke"],
        "hypothesis": (
            "LH-1, as adjusted by G3/G4, discriminates: the v8-vs-v7 promotion comes out CLEAR "
            "and the growth-ceiling front-loading arm T is BLOCKed by a C2 or C3 that still "
            "decides; the measured paired H10000 SDs, "
            "prefix identity and live parity decide template v3"
            if calibration
            else "each candidate is not a clear long-horizon or big-body loser vs the released "
            "champion+v8(8) (LH-1 C1-C3)"
        ),
        "decision_informs": (
            "adopt LH-1 (freeze N=48 and the rule set G3/G4 adopt) or kill/demote it (G1/G2 "
            "on that adopted LH-1); build template v3 and in which "
            "mode (K1-K6)"
            if calibration
            else "CLEAR/REASON_REQUIRED: the candidate may enter Tier-2 preparation (record this "
            "receipt's sha256 in the strict intent's screen_binding; size N_max from its paired "
            "H5000 SD); BLOCK: stop or redesign"
        ),
        "arms": arms,
        "contrasts": job["contrasts"],
        "evaluation_profile": {
            "name": job["profile_name"],
            "digests": job["profile_digests"],
            "horizon": job["horizon"],
            "prefix_frames": job["prefix_frames"],
            "observation_progress_horizon": 5000,
        },
        "engine": "SIMD (vector61 rowwise bit-exact); live only for the calibration parity",
        "platform": "this Mac only, one declared platform (checked from every episode's stamp)",
        "mixes": job["mixes"],
        "worlds": {
            "domain": job["domain"],
            "namespace": job["namespace"],
            "recipe": "uint32 big-endian prefix of sha256('<domain>|<namespace>|<i>')",
            "worlds_per_mix": job["worlds_per_mix"],
            "seeds": job["seeds"],
            "rosters": "dev_screen._design_rows (strict balanced), shared by mixes and arms",
            "disjointness": report,
        },
        "primary_metric": "paired mass_integral@H10000 (C2); C1 on the exact H5000 prefixes",
        "estimator": "stratified mean of mix means, 90% Welch-Satterthwaite CI "
        "(screen_stats.stratified_mean_of_means); C3 screen_stats.mh_rate_ratio",
        "decision_rule": DECISION_RULE,
        "rules": {"rules": job["rules"], "source": job["rules_source"]},
        "calibration_kill_rules": (
            "gate-1 K1-K6 and gate-2 G1-G5 (protocol.md section 6): G3/G4 fix the adopted "
            "rule set from measurements, then G1 (v8 vs v7 CLEAR on every rule that still "
            "decides) and G2 (T BLOCKed by a C2 or C3 that still decides) are judged on that "
            "adopted LH-1; ADOPTABLE only if both hold"
            if calibration
            else None
        ),
        "compute_cap": {
            "episodes": jobs.job_counts(job),
            "max_wall_minutes_per_shard": job["max_wall_minutes"],
            "slots": f"<= {MAX_SHARDS} slots x 2 threads (pool 3), thermal guard, AC + lid",
            "runpod": False,
        },
        "protocol_sha256": jobs.file_sha256(PROTOCOL),
        "amendment_sha256": jobs.file_sha256(AMENDMENT) if AMENDMENT.is_file() else None,
    }


def make_job_main(a: argparse.Namespace) -> int:
    from research.longh_screen import preflight

    commit = _git("rev-parse", a.commit)
    if not a.smoke and dirty_paths():
        print("refusing: working tree is dirty", file=sys.stderr)
        return 2
    overrides: Dict[str, Any] = {}
    if a.smoke:
        for name in ("horizon", "prefix_frames", "worlds_per_mix", "trajectory_stride"):
            value = getattr(a, name)
            if value is not None:
                overrides[name] = value
        if a.mixes:
            overrides["mixes"] = tuple(a.mixes.split(","))
    elif (
        any(
            getattr(a, n) is not None
            for n in ("horizon", "prefix_frames", "worlds_per_mix", "trajectory_stride")
        )
        or a.mixes
    ):
        print("refusing: design overrides are smoke-only", file=sys.stderr)
        return 2
    if a.kind == "calibration":
        if a.smoke and a.control_worlds is not None:
            other = min(int(a.control_worlds), jobs.CALIBRATION_OTHER_PREFIX_CONTROL_WORLDS)
            overrides["prefix_control_worlds"] = {
                arms_mod.INCUMBENT_LABEL: a.control_worlds,
                **({"V7": other, "T": other} if other > 0 else {}),
            }
        if a.smoke and a.live_worlds is not None:
            overrides["live_parity_worlds"] = {arms_mod.INCUMBENT_LABEL: a.live_worlds}
        job = jobs.calibration_job(commit, smoke=a.smoke, **overrides)
    else:
        if not a.screen_id or not a.candidate:
            print("refusing: a screen needs --screen-id and --candidate", file=sys.stderr)
            return 2
        candidates = candidate_specs(a.candidate)
        if a.smoke and a.control_worlds is not None:
            labels = [arms_mod.INCUMBENT_LABEL, *candidates]
            overrides["prefix_control_worlds"] = {k: a.control_worlds for k in labels}
        if not a.smoke or a.calibration_summary is not None:
            summary_path = a.calibration_summary or (jobs.CALIBRATION_ROOT / "summary.json")
            overrides.update(adopted_rules_from_summary(summary_path))
        else:
            overrides["rules_source"] = f"{jobs.RULES_SOURCE_REGISTERED} [smoke]"
        job = jobs.screen_job(commit, a.screen_id, candidates, smoke=a.smoke, **overrides)
    errors = jobs.validate_job(job)
    if errors:
        print(f"refusing: {errors}", file=sys.stderr)
        return 2
    problems = verify_arm_files(job["arms"])
    if problems:
        print(f"refusing: {problems}", file=sys.stderr)
        return 2
    own_domains = [job["domain"]]
    report = preflight.build_report(
        job["domain"],
        job["worlds_per_mix"],
        own_domains=own_domains,
        own_output=jobs.default_root(job),
    )
    if not report["disjoint"]:
        print(f"refusing: worlds overlap earlier banks: {report['overlaps']}", file=sys.stderr)
        return 2
    out = Path(a.out)
    write_new_json(out, job)
    write_new_json(jobs.intent_path(out), intent_document(job, out, report))
    print(
        json.dumps(
            {
                "out": str(out),
                "intent": str(jobs.intent_path(out)),
                "counts": jobs.job_counts(job),
                "domain": job["domain"],
                "worlds_per_mix": job["worlds_per_mix"],
                "excluded_seed_total": report["excluded_seed_total"],
            },
            indent=1,
        )
    )
    return 0


# ---------------------------------------------------------------------------- run


def run_refusal(a: argparse.Namespace, job: Mapping[str, Any]) -> Optional[str]:
    """Pre-flight refusals of a local shard (no side effects)."""
    from research.death_census_v8_20261003 import census

    if not 1 <= int(a.shards) <= MAX_SHARDS:
        return f"--shards must be in 1..{MAX_SHARDS} (compute policy: at most 3 slots)"
    if not 1 <= int(a.shard) <= int(a.shards):
        return f"--shard must be in 1..{a.shards}"
    if bool(a.smoke) != bool(job["smoke"]):
        return "--smoke must match the job's smoke flag"
    if not a.smoke:
        if a.max_episodes is not None:
            return "--max-episodes is smoke-only"
        if dirty_paths((Path(a.job), jobs.intent_path(Path(a.job)))):
            return "working tree is dirty (real shards run from a clean commit)"
        mismatch = head_matches_job_commit(job["repo_commit"], Path(a.job))
        if mismatch:
            return mismatch
        intent = jobs.intent_path(Path(a.job))
        if not intent.is_file():
            return f"job intent missing: {intent}"
        meta = json.loads(intent.read_text())
        if meta["job_sha256"] != jobs.file_sha256(Path(a.job)):
            return "job file differs from its intent's sha256"
        if meta["worlds"]["domain"] != job["domain"] or not meta["worlds"]["disjointness"].get(
            "disjoint"
        ):
            return "job intent is not a disjoint LH-1 bank"
    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        return f"environment must have {REQUIRED_ENV}, got {wrong}"
    if not census.on_ac_power():
        return "`pmset -g batt` does not show 'AC Power'"
    if not census.lid_open():
        return "lid is closed (or AppleClamshellState unreadable)"
    return None


def deterministic_view(entry: Mapping[str, Any]) -> Any:
    """``entry`` minus timing (keys containing ``seconds``) and platform/provider stamps."""

    def strip(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: strip(v) for k, v in value.items() if "seconds" not in str(k)}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip({k: v for k, v in entry.items() if k not in ("platform", "provider")})


def entry_bytes(entry: Mapping[str, Any]) -> bytes:
    return (json.dumps(entry, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def write_entry(out_root: Path, key: str, entry: Mapping[str, Any]) -> str:
    """Create-only write (atomic link); an existing file must match deterministically."""
    dest = Path(out_root) / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_bytes(entry_bytes(entry))
    try:
        os.link(tmp, dest)
        return "written"
    except FileExistsError:
        old = json.loads(dest.read_text(encoding="utf-8"))
        same = json.dumps(deterministic_view(old), sort_keys=True) == json.dumps(
            deterministic_view(json.loads(entry_bytes(entry))), sort_keys=True
        )
        return "duplicate-verified" if same else "DIVERGENT"
    finally:
        tmp.unlink(missing_ok=True)


def snapshot_arm_checkpoints(job: Mapping[str, Any], target: Path) -> Dict[str, str]:
    """Pool snapshots (``dev_screen.snapshot_checkpoints``) plus candidate checkpoints."""
    from research.apex_safety_20260926 import dev_screen as ds

    lookup = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, target)
    for label, arm in job["arms"].items():
        sha = arms_mod.checkpoint_sha256(arm)
        if sha in lookup:
            continue
        source = arms_mod.checkpoint_source(arm, ds.DEFAULT_CHECKPOINT_DIR)
        if ds.sha256_file(source) != sha:
            raise ValueError(f"arm {label}: {source} does not match {sha}")
        copy = target / "checkpoints" / f"{sha}.pth"
        shutil.copyfile(source, copy)
        if ds.sha256_file(copy) != sha:
            raise ValueError(f"arm {label}: snapshot of {source} changed during copy")
        lookup[sha] = str(copy)
    return lookup


def run_main(a: argparse.Namespace) -> int:
    from research.apex_safety_20260926 import dev_screen as ds

    job = jobs.load_job(Path(a.job))
    refusal = run_refusal(a, job)
    if refusal:
        print(f"refusing: {refusal}", file=sys.stderr)
        return 2
    root = Path(a.root).resolve() if a.root else jobs.default_root(job)
    if root is None:
        print("refusing: smoke jobs need --root", file=sys.stderr)
        return 2
    shard_dir = root / f"shard-{int(a.shard)}"
    if shard_dir.exists() and not a.resume:
        print(f"refusing: {shard_dir} exists (pass --resume to continue it)", file=sys.stderr)
        return 2
    try:
        slots = ds.acquire_cpu_slots(SLOT_ROOT, 1, float(a.slot_timeout), pool=SLOT_POOL)
    except (FileNotFoundError, TimeoutError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    try:
        return run_shard(a, job, root, shard_dir, Path(slots[0].name).name)
    finally:
        ds.release_cpu_slots(slots)


def run_shard(
    a: argparse.Namespace, job: Mapping[str, Any], root: Path, shard_dir: Path, slot: str
) -> int:
    from research.apex_safety_20260926 import dev_screen as ds
    from research.compute.thermal_guard import ThermalGuard, admit_next_episode
    from research.death_census_v8_20261003 import census
    from research.longh_screen import episode as episode_mod
    from research.runpod_fanout.episode import platform_stamp

    ds._configure_torch()
    shard_dir.mkdir(parents=True, exist_ok=True)
    log = census.EventLog(shard_dir / "events.jsonl")
    monitor = census.SafetyMonitor(max_pause=float(a.max_pause_seconds), log=log).start()
    guard = ThermalGuard(ac_reader=census.on_ac_power)
    ckpt_dir = shard_dir / f"checkpoints-{os.getpid()}"
    ckpt_dir.mkdir()
    lookup = ds.agent_lookup(snapshot_arm_checkpoints(job, ckpt_dir))
    platform = platform_stamp(f"local:{slot}")
    profiles: Dict[int, Any] = {}
    episodes = jobs.shard_episodes(job, a.shard, a.shards)
    if a.max_episodes is not None:
        episodes = episodes[: int(a.max_episodes)]
    out_root = root / "episodes"
    cap = min(float(job["max_wall_minutes"]) * 60.0, MAX_SHARD_WALL_SECONDS)
    started = time.monotonic()
    log(
        {
            "event": "start",
            "slot": slot,
            "episodes": len(episodes),
            "smoke": bool(a.smoke),
            "git": _git("rev-parse", "HEAD"),
            "job": str(a.job),
            "job_sha256": jobs.file_sha256(Path(a.job)),
            "wall_cap_seconds": cap,
            "platform": platform,
            "thermal_guard": guard.config(),
            **monitor.state,
        }
    )
    done = skipped = 0
    try:
        for ep in episodes:
            key = jobs.episode_key(ep)
            if (out_root / key).is_file():
                skipped += 1
                continue
            monitor.wait_if_unsafe()
            if time.monotonic() - started > cap:
                reason = f"wall cap {cap:.0f} s reached: stop and resize (protocol.md)"
                log({"event": "stop", "reason": reason})
                print(f"stopped: {reason}", file=sys.stderr)
                return 3
            ok, reason, _counts = admit_next_episode(
                guard,
                backoff_seconds=float(a.thermal_backoff_seconds),
                max_backoffs=int(a.thermal_max_backoffs),
                seconds_left=lambda: math.inf,
                budget_seconds=0.0,
                log=log,
                sleep=time.sleep,
            )
            if not ok:
                log({"event": "stop", "reason": reason})
                print(f"stopped: {reason}", file=sys.stderr)
                return 3
            horizon = int(ep["horizon"])
            if horizon not in profiles:
                profiles[horizon] = jobs.load_profile(horizon, smoke=bool(job["smoke"]))
            arm = job["arms"][ep["arm"]]
            paused_before = monitor.paused_seconds
            if ep["engine"] == "live":
                entry = episode_mod.play_live(
                    ep,
                    arm,
                    lookup,
                    profiles[horizon],
                    prefix_frames=int(job["prefix_frames"]),
                    monitor=monitor,
                )
            else:
                entry = episode_mod.play_simd(
                    ep,
                    arm,
                    lookup,
                    profiles[horizon],
                    prefix_frames=int(job["prefix_frames"]),
                    stride=int(job["trajectory_stride"]),
                    monitor=monitor,
                )
            paused = monitor.paused_seconds - paused_before
            entry.update(
                {
                    "schema_version": jobs.ENTRY_SCHEMA,
                    "authority": jobs.AUTHORITY[job["kind"]],
                    "study": job["study"],
                    "job_id": job["job_id"],
                    "repo_commit": job["repo_commit"],
                    "arm": ep["arm"],
                    "role": ep["role"],
                    "episode_key": key,
                    "spec_sha256": jobs.spec_sha256(ep),
                    "platform": platform,
                    "provider": f"local:{slot}",
                    "safety_paused_seconds": paused,
                }
            )
            status = write_entry(out_root, key, entry)
            guard.record_episode(
                f"{ep['arm']}/{ep['mix']}/{ep['engine']}-h{horizon}",
                max(0.0, float(entry["wall_seconds"]) - paused),
            )
            log({"event": "episode", "key": key, "status": status, "wall": entry["wall_seconds"]})
            print(
                json.dumps(
                    {
                        "key": key,
                        "status": status,
                        "mi": round(float(entry["record"]["mass_integral"]), 1),
                        "deaths": entry["record"]["deaths"],
                        "wall": round(float(entry["wall_seconds"]), 1),
                    }
                ),
                flush=True,
            )
            if status == "DIVERGENT":
                return 3
            done += 1
    finally:
        monitor.stop()
        log(
            {
                "event": "done",
                "played": done,
                "skipped": skipped,
                "safety_pauses": monitor.pauses,
                "safety_paused_seconds": monitor.paused_seconds,
                "wall_seconds": time.monotonic() - started,
            }
        )
    return 0


# ---------------------------------------------------------------------------- analyze


def analyze_main(a: argparse.Namespace) -> int:
    job = jobs.load_job(Path(a.job))
    root = Path(a.root) if a.root else jobs.default_root(job)
    if root is None:
        print("refusing: smoke jobs need --root", file=sys.stderr)
        return 2
    drift = decision_code_drift(job["repo_commit"])
    if drift is None or (drift and not job["smoke"]):
        print(
            "refusing: the decision code differs from the job's commit "
            f"{job['repo_commit']}: {drift if drift is not None else 'commit not found'} "
            "(analyze from the job's commit)",
            file=sys.stderr,
        )
        return 2
    summary = analyze_mod.analyze(job, root, allow_missing=a.allow_missing)
    summary.update(
        {
            "job_path": str(a.job),
            "job_sha256": jobs.file_sha256(Path(a.job)),
            "intent_sha256": analyze_mod.intent_sha256(Path(a.job)),
            "analysis_commit": _git("rev-parse", "HEAD"),
            "decision_code_drift": drift,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    name = "summary.json" if job["kind"] == "calibration" else "receipt.json"
    if summary["missing"]:
        name = name.replace(".json", ".partial.json")
    out = analyze_mod.write_summary(root, name, summary)
    print(json.dumps(analyze_mod.headline(summary), indent=1, default=str))
    print(f"wrote {out}")
    return 0 if summary.get("outcome") != "INVALID" else 3


def preflight_main(a: argparse.Namespace) -> int:
    from research.longh_screen import preflight

    report = preflight.build_report(
        a.domain, a.worlds, own_domains=[a.domain], own_output=a.own_output
    )
    if a.out:
        write_new_json(Path(a.out), report)
    print(
        json.dumps(
            {
                "domain": report["domain"],
                "count": report["count"],
                "disjoint": report["disjoint"],
                "overlaps": report["overlaps"],
                "excluded_seed_total": report["excluded_seed_total"],
                "scan_roots": len(report["scan"]),
            },
            indent=1,
        )
    )
    return 0 if report["disjoint"] else 1


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    pf = sub.add_parser("preflight", help="world-seed disjointness only (read-only)")
    pf.add_argument("--domain", required=True)
    pf.add_argument("--worlds", type=int, required=True)
    pf.add_argument("--out", type=Path, default=None)
    pf.add_argument("--own-output", type=Path, default=None, help="this bank's run root")
    mk = sub.add_parser("make-job")
    mk.add_argument("--kind", choices=jobs.KINDS, required=True)
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--commit", default="HEAD")
    mk.add_argument("--screen-id", default=None)
    mk.add_argument("--candidate", action="append", default=[], help="LABEL=SPEC.json")
    mk.add_argument("--smoke", action="store_true", help="smoke domain; overrides allowed")
    mk.add_argument("--horizon", type=int, default=None)
    mk.add_argument("--prefix-frames", type=int, default=None)
    mk.add_argument("--worlds-per-mix", type=int, default=None)
    mk.add_argument("--trajectory-stride", type=int, default=None)
    mk.add_argument("--mixes", default=None)
    mk.add_argument("--control-worlds", type=int, default=None)
    mk.add_argument("--live-worlds", type=int, default=None)
    mk.add_argument(
        "--calibration-summary",
        type=Path,
        default=None,
        help="screens: the ADOPTABLE calibration summary whose frozen rules the screen applies "
        "(real screens default to the calibration's summary.json; smoke screens use the "
        "registered rules unless given)",
    )
    run = sub.add_parser("run", help="one local shard (one CPU slot)")
    run.add_argument("--job", type=Path, required=True)
    run.add_argument("--root", type=Path, default=None)
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--shards", type=int, default=3)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--max-episodes", type=int, default=None, help="smoke only")
    run.add_argument("--slot-timeout", type=float, default=600.0)
    run.add_argument("--max-pause-seconds", type=float, default=3600.0)
    run.add_argument("--thermal-backoff-seconds", type=float, default=60.0)
    run.add_argument("--thermal-max-backoffs", type=int, default=5)
    an = sub.add_parser("analyze")
    an.add_argument("--job", type=Path, required=True)
    an.add_argument("--root", type=Path, default=None)
    an.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    return {
        "preflight": preflight_main,
        "make-job": make_job_main,
        "run": run_main,
        "analyze": analyze_main,
    }[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
