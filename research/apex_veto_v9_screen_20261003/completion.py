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
  gate            pre-decision gate (exit 0 pass, 1 fail, 2 refused): the sources (the
                  complete-units copy + every completion run, in order) cover EVERY world of
                  the job, each complete on one platform in one source; the last completion
                  run finished cleanly (receipt exit 0, every episode, no failed unit, no
                  per-world problem); with ``--merged``, the merged tree is exactly the job's
                  records, each world byte-for-byte from one source. Run it before
                  ``runner.py merge`` and again (with ``--merged``) before the decision, so a
                  partial tree never reaches the write-once decision output. Reads record
                  keys, bytes (sha256) and platform stamps only, never an outcome.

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


def _record_bytes(run_dir: Path) -> Dict[str, bytes]:
    """Raw record bytes by runner key (the runner's ``load_records`` file set)."""
    root = Path(run_dir) / "records"
    if not root.is_dir():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*.json"))
        if not p.name.startswith(".")
    }


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_report(
    job: Mapping[str, Any], src: Path, units: Mapping[str, Sequence[str]]
) -> Dict[str, Any]:
    """One gate source: its kind, its integrity problems and the worlds it holds complete."""
    src = Path(src)
    info: Dict[str, Any] = {"dir": str(src), "problems": [], "complete_units": []}
    problems: List[str] = info["problems"]
    try:
        prior = json.loads((src / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"{src}: no readable job.json ({exc.__class__.__name__})")
        prior = None
    if prior is not None and canonical_job(prior) != canonical_job(job):
        problems.append(f"{src}: ran a different job file")
    raw = _record_bytes(src)
    recs = {k: json.loads(v) for k, v in raw.items()}
    info["records"] = len(recs)
    unknown = sorted(set(recs) - {k for keys in units.values() for k in keys})
    if unknown:
        problems.append(f"{src}: {len(unknown)} records outside the job, e.g. {unknown[0]}")
    manifest, receipt = src / "manifest.json", src / "receipt.json"
    if manifest.is_file():
        info["kind"] = "complete-units copy"
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        shas = doc.get("record_sha256s") or {}
        if doc.get("schema") != MANIFEST_SCHEMA:
            problems.append(f"{src}: manifest is not {MANIFEST_SCHEMA}")
        if set(shas) != set(raw) or any(_sha(raw[k]) != shas[k] for k in raw):
            problems.append(f"{src}: records differ from its manifest (edited after the copy?)")
    elif receipt.is_file():
        info["kind"] = "run"
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        info["receipt"] = {
            "backend": doc.get("backend"),
            "exit_code": doc.get("exit_code"),
            "episodes": doc.get("episodes"),
            "completed": doc.get("completed"),
            "failed": len(doc.get("failed") or {}),
            "units_failed": doc.get("units_failed"),
            "per_world_problems": len(doc.get("per_world_problems") or []),
            "stop_reason": doc.get("stop_reason"),
            "leftovers": len(doc.get("final_endpoints_runner_owned") or [])
            + len(doc.get("final_get_pods_runner_owned") or []),
        }
        if doc.get("job_id") != job["job_id"]:
            problems.append(f"{src}: receipt is for job {doc.get('job_id')!r}")
        if doc.get("per_world_problems"):
            problems.append(f"{src}: receipt lists per-world problems")
    else:
        info["kind"] = "unknown"
        problems.append(
            f"{src}: neither a finished run (receipt.json) nor a complete-units copy "
            "(manifest.json); a run without a receipt may still be running"
        )
    for unit, keys in units.items():
        have = [k for k in keys if k in recs]
        if not have:
            continue
        if len(have) < len(keys):
            problems.append(f"{src}: world {unit} is partial ({len(have)} of {len(keys)} arms)")
        elif len({platform_rule.platform_signature(recs[k]) for k in keys}) > 1:
            problems.append(f"{src}: world {unit} spans platforms")
        else:
            info["complete_units"].append(unit)
    info["_raw"] = raw
    return info


def _last_run_problems(info: Mapping[str, Any]) -> List[str]:
    """The last completion run must have finished cleanly (else resume again, new run dir)."""
    r, src = info["receipt"], info["dir"]
    out = []
    if r["exit_code"] != 0:
        out.append(f"{src}: last completion run exit_code {r['exit_code']} ({r['stop_reason']})")
    if r["completed"] != r["episodes"]:
        out.append(f"{src}: last completion run completed {r['completed']} of {r['episodes']}")
    if r["failed"] or r["units_failed"]:
        out.append(f"{src}: last completion run failed {r['failed']} episodes")
    return out


def gate(
    job: Mapping[str, Any], sources: Sequence[Path], merged: Path | None = None
) -> Dict[str, Any]:
    """Pre-decision gate (Amendment 1). ``ok`` iff every world of ``job`` is complete on one
    platform signature in one of ``sources`` (no source holds a partial or split world), the
    last source that is a run finished cleanly, the runner's own resume from ``sources`` would
    dispatch nothing, and (with ``merged``) the merged tree holds exactly the job's records,
    each world byte-for-byte from one source that holds it complete, on one platform."""
    if not sources:
        raise ValueError("gate needs at least one --from source")
    keys = job_keys(job)
    units = platform_rule.group_units(keys)
    problems: List[str] = []
    infos = [_source_report(job, Path(s), units) for s in sources]
    for info in infos:
        problems.extend(info["problems"])
    runs = [info for info in infos if info["kind"] == "run"]
    if not runs:
        problems.append("no completion run (a dir with receipt.json) among the sources")
    else:
        problems.extend(_last_run_problems(runs[-1]))
    holders: Dict[str, List[int]] = {}
    for i, info in enumerate(infos):
        for unit in info["complete_units"]:
            holders.setdefault(unit, []).append(i)
    missing = [u for u in units if u not in holders]
    if missing:
        problems.append(
            f"{len(missing)} of {len(units)} worlds are complete in no source, e.g. {missing[0]}"
        )
    keys_to_run = None
    try:
        keys_to_run = len(resume_probe(job, [Path(s) for s in sources]).order)
    except (jobspec.JobError, OSError, ValueError) as exc:
        problems.append(f"the runner's resume refuses these sources: {exc}")
    if keys_to_run:
        problems.append(f"the runner's resume would still dispatch {keys_to_run} episodes")
    out: Dict[str, Any] = {
        "job_id": job["job_id"],
        "records_expected": len(keys),
        "worlds_expected": len(units),
        "worlds_covered": len(units) - len(missing),
        "resume_keys_to_run": keys_to_run,
        "sources": [
            {
                **{k: v for k, v in info.items() if k[0] != "_" and k != "complete_units"},
                "complete_units": len(info["complete_units"]),
                "problems": len(info["problems"]),
            }
            for info in infos
        ],
    }
    if merged is not None:
        mraw = _record_bytes(Path(merged))
        mrecs = {k: json.loads(v) for k, v in mraw.items()}
        absent, extra = sorted(set(keys) - set(mraw)), sorted(set(mraw) - set(keys))
        if absent:
            problems.append(f"merged tree lacks {len(absent)} of {len(keys)} records")
        if extra:
            problems.append(f"merged tree has {len(extra)} records outside the job")
        per_world = platform_rule.check_per_world(mrecs)
        problems.extend(f"merged tree: {p}" for p in per_world)
        foreign = []
        for unit, ukeys in units.items():
            if not all(k in mraw for k in ukeys):
                continue
            if not any(
                all(infos[i]["_raw"].get(k) == mraw[k] for k in ukeys)
                for i in holders.get(unit, [])
            ):
                foreign.append(unit)
        if foreign:
            problems.append(
                f"merged tree: {len(foreign)} worlds are not byte-for-byte one source's "
                f"complete world, e.g. {foreign[0]}"
            )
        out["merged"] = {
            "dir": str(merged),
            "records": len(mraw),
            "worlds": len({platform_rule.unit_of_key(k) for k in mraw}),
            "platform_signatures": len(
                {platform_rule.platform_signature(e) for e in mrecs.values()}
            ),
        }
    out["problems"] = problems
    out["ok"] = not problems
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
    gt = sub.add_parser("gate", help="exit 0 pass, 1 fail (do not decide), 2 refused")
    gt.add_argument("--job", required=True, type=Path)
    gt.add_argument(
        "--from",
        dest="sources",
        action="append",
        required=True,
        type=Path,
        help="complete-units copy, then each completion run dir in order (repeat)",
    )
    gt.add_argument("--merged", type=Path, default=None, help="runner.py merge --out dir")
    args = parser.parse_args(argv)
    try:
        job = _load_job(args.job)
        if args.command == "status":
            result: Any = status(job, args.run)
        elif args.command == "complete-units":
            result = complete_units(job, args.run, args.out)
        elif args.command == "gate":
            result = gate(job, args.sources, args.merged)
            print(json.dumps(result, indent=1, sort_keys=True))
            return 0 if result["ok"] else 1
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
