#!/usr/bin/env python3
"""Completing a wall-capped fan-out run under the per-world platform rule (Amendment 1).

Read-only or write-once, never spends money, never touches a run directory it reads::

  status          per run dir: worlds complete on one platform / partial / untouched, the
                  platform signatures, and what ``runner.py run JOB --resume-from DIR...``
                  would dispatch (the runner's own resume logic, no RunPod client)
  complete-units  write-once copy of a run dir holding ONLY its complete one-platform worlds
                  (``job.json`` + those records + ``manifest.json``). Resuming from it re-runs
                  every partial world IN FULL on one worker, and its partial records can
                  neither be mixed into that world nor abort the resumed run as a
                  cross-platform duplicate (``runner.accept_record``)
  plan-job        PLAN-ONLY job file holding just the episodes a resume would dispatch, for
                  ``runner.py plan`` sizing (dispatch the ORIGINAL job with ``--resume-from``)

A world (unit) is every arm of one ``(wrapper, mix, world_seed)``
(``research/runpod_fanout/platform_rule.py``). Works for any fan-out job, not only this screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobspec, platform_rule  # noqa: E402
from research.runpod_fanout import runner as rmod  # noqa: E402

MANIFEST_SCHEMA = "apex-veto-v9-complete-units/v1"


def canonical_job(job: Mapping[str, Any]) -> str:
    """The runner's resume identity (``Runner.apply_resume``: sorted-key JSON)."""
    return json.dumps(job, sort_keys=True)


def job_keys(job: Mapping[str, Any]) -> List[str]:
    return [jobspec.episode_key(ep) for ep in job["episodes"]]


def unit_census(job: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Worlds of ``job`` in ``run_dir``: complete on one platform signature, partial, untouched.

    Same completeness test as the runner's resume (all keys present, one signature)."""
    prior = json.loads((Path(run_dir) / "job.json").read_text(encoding="utf-8"))
    if canonical_job(prior) != canonical_job(job):
        raise ValueError(f"{run_dir} ran a different job file")
    recs = rmod.load_records(Path(run_dir))
    unknown = sorted(set(recs) - set(job_keys(job)))
    if unknown:
        raise ValueError(f"{run_dir} has records outside the job: {unknown[:3]}")
    units = platform_rule.group_units(job_keys(job))
    complete, mixed, partial, untouched = [], [], {}, []
    for unit, keys in units.items():
        have = [k for k in keys if k in recs]
        if not have:
            untouched.append(unit)
        elif len(have) < len(keys):
            partial[unit] = {"have": have, "missing": [k for k in keys if k not in recs]}
        elif len({platform_rule.platform_signature(recs[k]) for k in keys}) == 1:
            complete.append(unit)
        else:
            mixed.append(unit)
    signatures: Dict[str, int] = {}
    for entry in recs.values():
        sig = platform_rule.platform_signature(entry)
        signatures[sig] = signatures.get(sig, 0) + 1
    return {
        "run_dir": str(run_dir),
        "records": len(recs),
        "units": len(units),
        "complete_units": sorted(complete),
        "partial_units": dict(sorted(partial.items())),
        "multi_platform_units": sorted(mixed),
        "untouched_units": len(untouched),
        "platform_signatures": signatures,
        "per_world_problems": platform_rule.check_per_world(recs),
        "_records": recs,
        "_units": units,
    }


def resume_probe(job: Mapping[str, Any], resume_from: Sequence[Path]) -> rmod.Runner:
    """The runner's own resume (as ``serverless.run_serverless`` sizes it); no RunPod client."""
    policy, allow = jobspec.load_policy(), jobspec.load_allowlist()
    work = Path(tempfile.mkdtemp(prefix="v9-completion-probe-"))
    try:
        return rmod.Runner(
            dict(job), policy, allow, work / "unused", rp=rmod._NoRunPod(), resume_from=resume_from
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def status(job: Mapping[str, Any], runs: Sequence[Path]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"job_id": job["job_id"], "episodes": len(job["episodes"]), "runs": []}
    for run in runs:
        c = unit_census(job, run)
        out["runs"].append({k: v for k, v in c.items() if not k.startswith("_")})
    if runs:
        probe = resume_probe(job, runs)
        partial_prior = sorted(
            u for u, keys in probe.units.items() if any(k in probe.seen for k in keys)
        )
        out["resume_from_these_runs"] = {
            **(probe.resume_info or {}),
            "units_by_size": _sizes(probe.units),
            "partial_units_rerun_in_full": partial_prior,
            "note": "prior records of these units stay duplicate references in the runner: a "
            "re-run that differs on another platform ABORTS the run; resume from "
            "complete-units copies instead to re-run them independently",
        }
    return out


def _sizes(units: Mapping[str, Sequence[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for keys in units.values():
        out[str(len(keys))] = out.get(str(len(keys)), 0) + 1
    return dict(sorted(out.items()))


def complete_units(job: Mapping[str, Any], run: Path, out: Path) -> Dict[str, Any]:
    """Write-once: ``out/job.json`` (the run's bytes), ``out/records/...`` of the complete
    one-platform worlds (byte copies) and ``out/manifest.json``. No receipt/state file, so it is
    never mistaken for a run (the runner's ledger looks for ``receipt.json``)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    c = unit_census(job, run)
    keep = [k for u in c["complete_units"] for k in c["_units"][u]]
    dropped = {u: v["have"] for u, v in c["partial_units"].items()}
    dropped.update({u: list(c["_units"][u]) for u in c["multi_platform_units"]})
    out.mkdir(parents=True)
    (out / "job.json").write_bytes((Path(run) / "job.json").read_bytes())
    shas = {}
    for key in sorted(keep):
        data = (Path(run) / "records" / key).read_bytes()
        dest = out / "records" / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as fh:
            fh.write(data)
        shas[key] = hashlib.sha256(data).hexdigest()
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "source_run_dir": str(Path(run).resolve()),
        "job_id": job["job_id"],
        "job_sha256_canonical": hashlib.sha256(canonical_job(job).encode()).hexdigest(),
        "rule": "per world (platform_rule): only worlds whose every arm is recorded on one "
        "platform signature are kept; partial worlds are re-run in full elsewhere",
        "units_kept": len(c["complete_units"]),
        "records_kept": len(keep),
        "units_dropped": len(dropped),
        "records_dropped": sum(len(v) for v in dropped.values()),
        "dropped": dict(sorted(dropped.items())),
        "record_sha256s": shas,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with (out / "manifest.json").open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return {k: v for k, v in manifest.items() if k not in ("record_sha256s",)}


def plan_job(job: Mapping[str, Any], resume_from: Sequence[Path]) -> Dict[str, Any]:
    """The episodes ``run JOB --resume-from ...`` would dispatch, as a runner-valid job for
    ``runner.py plan`` only (checkpoints narrowed to the ones those episodes use)."""
    probe = resume_probe(job, resume_from)
    episodes = [probe.episodes[k] for k in probe.order]
    if not episodes:
        raise ValueError("nothing left to run")
    used = {jobspec.HERO_SHA256}
    for ep in episodes:
        used.update(s for s in ep["roster_member_sha256s"] if s not in jobspec.SCRIPTED_SHA256)
    out = dict(job)
    out["purpose"] = f"PLAN ONLY (remainder of {job['job_id']}; run the original job file with "
    out["purpose"] += "--resume-from): " + str(job["purpose"])
    out["checkpoints"] = [s for s in job["checkpoints"] if s in used]
    out["episodes"] = episodes
    jobspec.validate_job(out, jobspec.load_policy(), jobspec.load_allowlist())
    return out


def _load_job(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status")
    st.add_argument("--job", required=True, type=Path)
    st.add_argument("--run", action="append", default=[], type=Path)
    cu = sub.add_parser("complete-units")
    cu.add_argument("--job", required=True, type=Path)
    cu.add_argument("--run", required=True, type=Path)
    cu.add_argument("--out", required=True, type=Path, help="new dir (must not exist)")
    pj = sub.add_parser("plan-job")
    pj.add_argument("--job", required=True, type=Path)
    pj.add_argument("--resume-from", action="append", required=True, type=Path)
    pj.add_argument("--out", required=True, type=Path, help="new file (must not exist)")
    args = parser.parse_args(argv)
    try:
        job = _load_job(args.job)
        if args.command == "status":
            result: Any = status(job, args.run)
        elif args.command == "complete-units":
            result = complete_units(job, args.run, args.out)
        else:
            if args.out.exists():
                raise FileExistsError(f"{args.out} exists")
            remainder = plan_job(job, args.resume_from)
            with args.out.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(remainder, indent=1) + "\n")
            result = {"out": str(args.out), "episodes": len(remainder["episodes"])}
    except (OSError, ValueError, jobspec.JobError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
