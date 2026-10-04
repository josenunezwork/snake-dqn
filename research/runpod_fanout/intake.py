#!/usr/bin/env python3
"""Study-level INTAKE of fan-out records from several run dirs (local, read-only, no network).

A study's records may come from several runs of ONE pre-registered job: an old pod-runner
run (through its resume base, see ``resume_base.py``), remainder or resumed serverless runs,
or a ``runner.py merge`` tree. Before any statistic is computed, the intake

* selects each world unit (wrapper, mix, world_seed: every arm and horizon of one world)
  WHOLE from ONE directory, as ``runner.py merge`` does (the directory with most of the
  unit's records, ties to the later one); a key present in several directories must be
  deterministic-equal (:func:`jobspec.deterministic_bytes`); a unit whose records would span
  platform signatures is refused (:func:`platform_rule.check_per_world`);
* checks COVERAGE against the pre-registered job: the record keys must equal the job's
  episode keys exactly, and every record's episode key, spec hash, repo commit and pairing
  fields must be the job's. A remainder job's records carry another job id but identical
  specs (``resume_base.remainder_job`` copies episodes verbatim), so they count;
* (``--canary``) checks a run of the CURRENT runner while or after it runs: every record has
  the worker's CPU model, ISA flags and worker id, the expected backend, and proof that the
  episode process really ran with the runner's numerics env (``platform.mkl_cbwr`` is
  ``numerics_env.MKL_CBWR``; torch threads as the policy), and at least N whole units exist.

Usage::

    python -m research.runpod_fanout.intake JOB.json RUN_DIR... [--wrapper W]
    python -m research.runpod_fanout.intake JOB.json RUN_DIR... --canary [--min-units N] \\
        [--backend serverless]

Exit 0: the per-world rule holds and the records are exactly the job's episodes
(``--canary``: a subset of the job with at least N complete units and clean stamps);
1: coverage not exact / canary problems; 2: refused (a divergent duplicate, a unit spanning
platforms, records that are not the job's, no records).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobspec, platform_rule  # noqa: E402
from research.runpod_fanout.runner import numerics_env, spec_sha256  # noqa: E402

PAIRING_FIELDS = ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s")


class IntakeError(ValueError):
    """The record set is refused (divergent duplicate, unit spanning platforms, ...)."""


def read_dir(run_dir: Path, wrapper: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """key -> entry of ``RUN_DIR/records`` (one wrapper or all); dot files are skipped."""
    root = Path(run_dir) / "records"
    if not root.is_dir():
        raise IntakeError(f"{run_dir}: no records/ directory")
    pattern = f"{wrapper}__h*__*/*.json" if wrapper else "*/*.json"
    return {
        str(p.relative_to(root)): json.loads(p.read_bytes())
        for p in sorted(root.glob(pattern))
        if not p.name.startswith(".")
    }


def select_per_world(
    runs: Sequence[Tuple[str, Mapping[str, Mapping[str, Any]]]],
) -> Dict[str, Dict[str, Any]]:
    """key -> entry over labelled runs, each world unit taken whole from ONE run."""
    first: Dict[str, Mapping[str, Any]] = {}
    for _label, recs in runs:
        for key, entry in recs.items():
            if key in first and jobspec.deterministic_bytes(
                first[key]
            ) != jobspec.deterministic_bytes(entry):
                raise IntakeError(f"duplicate {key} differs between run directories")
            first.setdefault(key, entry)
    if not first:
        raise IntakeError("no records found")
    source = platform_rule.choose_unit_sources(runs)
    out: Dict[str, Dict[str, Any]] = {}
    for label, recs in runs:
        for key, entry in recs.items():
            if source[platform_rule.unit_of_key(key)] == label:
                out[key] = dict(entry)
    for _label, recs in runs:  # keys of a unit only another run has (checked just below)
        for key, entry in recs.items():
            out.setdefault(key, dict(entry))
    problems = platform_rule.check_per_world(out)
    if problems:
        raise IntakeError(
            "per-world platform rule: "
            + "; ".join(problems[:5])
            + " (pass resume bases / complete runs, or a runner.py merge tree)"
        )
    return dict(sorted(out.items()))


def load(run_dirs: Sequence[Path], wrapper: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    runs = [(f"{i}:{d}", read_dir(d, wrapper)) for i, d in enumerate(run_dirs)]
    if not any(recs for _l, recs in runs):
        raise IntakeError(f"no {wrapper + ' ' if wrapper else ''}records found")
    return select_per_world(runs)


def job_coverage(
    job: Mapping[str, Any],
    entries: Mapping[str, Mapping[str, Any]],
    wrappers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """How the record set compares with the job's episodes (of ``wrappers``, default all)."""
    eps = {
        jobspec.episode_key(e): e
        for e in job["episodes"]
        if wrappers is None or e["wrapper"] in wrappers
    }
    if not eps:
        raise IntakeError(f"job {job.get('job_id')} has no episodes of {wrappers}")
    have = set(entries)
    missing = sorted(set(eps) - have)
    extra = sorted(have - set(eps))
    foreign: List[str] = []
    for key in sorted(have & set(eps)):
        entry, ep = entries[key], eps[key]
        stamp = entry.get("fanout") or {}
        why = [
            name
            for name, ok in (
                ("episode_key", stamp.get("episode_key") == key),
                ("spec_sha256", stamp.get("spec_sha256") == spec_sha256(ep)),
                ("repo_commit", stamp.get("repo_commit") == job["repo_commit"]),
            )
            if not ok
        ]
        why += [name for name in PAIRING_FIELDS if entry.get(name) != ep[name]]
        if why:
            foreign.append(f"{key}: {','.join(why)} differ from the job")
    units = platform_rule.group_units(eps)
    complete = [u for u, keys in units.items() if all(k in entries for k in keys)]
    partial = sorted(
        u
        for u, keys in units.items()
        if any(k in entries for k in keys) and not all(k in entries for k in keys)
    )
    return {
        "job_id": job["job_id"],
        "repo_commit": job["repo_commit"],
        "job_episodes": len(eps),
        "job_units": len(units),
        "found": len(have & set(eps)),
        "units_complete": len(complete),
        "missing": len(missing),
        "missing_units": len({platform_rule.unit_of_key(k) for k in missing}),
        "missing_examples": missing[:10],
        "partial_units": partial,
        "extra_count": len(extra),
        "extra": extra[:20],
        "foreign_count": len(foreign),
        "foreign": foreign[:20],
        "record_job_ids": sorted(
            {str((e.get("fanout") or {}).get("job_id")) for e in entries.values()}
        ),
        "exact": not missing and not extra and not foreign,
    }


def stamp_problems(
    entries: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
    backend: Optional[str] = None,
) -> List[str]:
    """Record stamps a run of the CURRENT runner must carry (old-runner records fail)."""
    want_env = numerics_env(policy)
    threads = int(policy["threads_per_episode"])
    problems: List[str] = []
    for key, entry in sorted(entries.items()):
        p = entry.get("platform") if isinstance(entry.get("platform"), Mapping) else {}
        env = p.get("numerics_env") or {}
        why = []
        for name in ("platform_id", "cpu_model", "worker_id"):
            if not p.get(name):
                why.append(f"no {name}")
        if not isinstance(p.get("isa_flags"), list) or not p.get("isa_flags"):
            why.append("no worker isa_flags")
        if backend and p.get("backend") != backend:
            why.append(f"backend {p.get('backend')!r} (want {backend!r})")
        if env != want_env:
            why.append(f"numerics_env {env} (want {want_env})")
        if p.get("mkl_cbwr") != want_env.get("MKL_CBWR"):
            why.append(f"episode ran with MKL_CBWR={p.get('mkl_cbwr')!r}")
        if p.get("torch_threads") != threads:
            why.append(f"torch_threads {p.get('torch_threads')!r} (want {threads})")
        if why:
            problems.append(f"{key}: " + "; ".join(why))
    return problems


def canary(
    job: Mapping[str, Any],
    run_dirs: Sequence[Path],
    policy: Mapping[str, Any],
    wrapper: Optional[str] = None,
    min_units: int = 1,
    backend: Optional[str] = "serverless",
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(report, entries) for a run that may still be live: a subset of the job, at least
    ``min_units`` whole units, every record stamped by the current runner/worker."""
    entries = load(run_dirs, wrapper)
    cov = job_coverage(job, entries, [wrapper] if wrapper else None)
    problems = stamp_problems(entries, policy, backend)
    problems += cov["extra"] + cov["foreign"]
    if cov["units_complete"] < min_units:
        problems.append(f"{cov['units_complete']} complete units < --min-units {min_units}")
    cpus: Dict[str, int] = {}
    for e in entries.values():
        cpu = str((e.get("platform") or {}).get("cpu_model"))
        cpus[cpu] = cpus.get(cpu, 0) + 1
    report = {
        "canary": True,
        "records": len(entries),
        "units_complete": cov["units_complete"],
        "partial_units_now": len(cov["partial_units"]),
        "job_episodes": cov["job_episodes"],
        "records_by_cpu_model": dict(sorted(cpus.items())),
        "workers_seen": len(
            {(e.get("platform") or {}).get("worker_id") for e in entries.values()} - {None}
        ),
        "problems": problems[:30],
        "problem_count": len(problems),
        "ok": not problems,
    }
    return report, entries


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("job", type=Path, help="the pre-registered job (e.g. <old run>/job.json)")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--wrapper", default=None)
    p.add_argument("--canary", action="store_true")
    p.add_argument("--min-units", type=int, default=1)
    p.add_argument("--backend", default="serverless", help="--canary: expected backend")
    a = p.parse_args(argv)
    job = json.loads(a.job.read_text())
    try:
        if a.canary:
            report, _ = canary(
                job, a.runs, jobspec.load_policy(), a.wrapper, a.min_units, a.backend or None
            )
            print(json.dumps(report, indent=1, sort_keys=True))
            return 0 if report["ok"] else 1
        entries = load(a.runs, a.wrapper)
        cov = job_coverage(job, entries, [a.wrapper] if a.wrapper else None)
    except IntakeError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    by: Dict[str, int] = {}
    for unit, sigs in platform_rule.unit_signatures(entries).items():
        pid = json.loads(next(iter(sigs)))[0]
        by[str(pid)] = by.get(str(pid), 0) + 1
    print(
        json.dumps(
            {
                "records": len(entries),
                "units": len({platform_rule.unit_of_key(k) for k in entries}),
                "units_by_platform_id": dict(sorted(by.items())),
                "coverage": cov,
            },
            indent=1,
            sort_keys=True,
        )
    )
    if cov["extra_count"] or cov["foreign_count"]:
        return 2
    return 0 if cov["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
