#!/usr/bin/env python3
"""Complete-units-only RESUME BASE from an earlier run dir (any runner era), plus the
REMAINDER job. Local and read-only on the source: no RunPod call, no network.

Why: ``runner.py run JOB --resume-from DIR`` skips the world units DIR completed on one
platform, but it also loads DIR's records of PARTIAL units as duplicate references: the
re-run of such a unit must then be byte-identical (``jobspec.deterministic_bytes``) or the
WHOLE run aborts as DIVERGENT. ``runner.py merge`` and study intakes apply the same rule to
any key two runs share. Across CPU models / numerics envs that equality is empirical, not
guaranteed (docs/research/runpod_x86_consistency_2026-10-03.md; the old pod runner pinned
one CPU model per run, wrote per-episode records with no MKL_CBWR / ATEN_CPU_CAPABILITY, and
leaves partial units when it stops). Under the per-world rule a stale copy of one arm of an
unfinished world is never used anyway, so the base simply leaves it out:

* the base holds ``job.json`` (byte copy) and byte copies of the records of every unit the
  source completed on ONE platform signature, plus ``resume_base.json`` (what was kept, what
  was dropped and why, with each dropped record's sha256);
* ``run JOB --resume-from BASE`` / ``merge BASE NEW...`` / an analysis over ``BASE NEW...``
  then see disjoint units: each dropped world re-runs in full on one worker and its partial
  old records are never mixed in nor compared.

The same holds for a NEW-runner run dir that stopped early (exit 3/4): ``publish_unit``
links a unit's records one key at a time, so a kill between two links leaves a partial unit
there too. Continue any stopped run through a base of it (``units_dropped`` is then usually
0 and the base is a plain copy), never through the raw directory; a run that published no
unit gives an empty base (a ``records/`` directory without records). Either run its CHAINED
remainder (``--remainder-job`` of that run dir: a new job id, any wall cap and size; no
``--resume-from``, so the ledger's "already completed" rule and duplicate references never
apply), or ``runner.py run SAME_JOB --resume-from BASE``.

Studies read the bases and the new runs together through :mod:`research.runpod_fanout.intake`
(per-world selection + EXACT coverage of the original job), never the raw source dirs.

``--remainder-job`` also writes the REMAINDER job: the source job with only the episodes of
the units not in the base (episode objects copied verbatim, so every ``spec_sha256`` is
unchanged), the same repo commit and checkpoints actually used, a new job id and wall cap.
A remainder job is a separate job (no ``--resume-from`` against the source needed); its
smaller wall cap shrinks the serverless worst-case reservation, which scales with the wall
cap.

Usage::

    python -m research.runpod_fanout.resume_base SRC_RUN_DIR --out BASE_DIR \\
        [--remainder-job JOB.json --job-id ID --max-wall-minutes M] [--dry-run]

The source must have a ``receipt.json`` (its runner has finished; refuse a live run) unless
``--allow-no-receipt`` (a runner that died without one). Outputs are create-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobspec, platform_rule  # noqa: E402
from research.runpod_fanout.runner import spec_sha256  # noqa: E402
from research.runpod_fanout.wrappers import HERO_SHA256, SCRIPTED_SHA256  # noqa: E402

MANIFEST_SCHEMA = "runpod-fanout-resume-base/v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scan(src: Path) -> Dict[str, Any]:
    """Classify the source's records per world unit (no writes).

    Refuses records that are not this job's (key, job id, commit, spec hash, fields) or
    carry no platform id: such a directory is not a run of the job and must be inspected.
    """
    src = Path(src)
    job_bytes = (src / "job.json").read_bytes()
    job = json.loads(job_bytes)
    episodes = {jobspec.episode_key(e): e for e in job["episodes"]}
    units = platform_rule.group_units(list(episodes))
    root = src / "records"
    raw: Dict[str, bytes] = {}
    if root.is_dir():
        for p in sorted(root.rglob("*.json")):
            if not p.name.startswith("."):
                raw[str(p.relative_to(root))] = p.read_bytes()
    problems: List[str] = []
    entries: Dict[str, Dict[str, Any]] = {}
    for key, data in raw.items():
        ep = episodes.get(key)
        if ep is None:
            problems.append(f"{key}: not an episode of job {job['job_id']}")
            continue
        entry = json.loads(data)
        stamp = entry.get("fanout") or {}
        if stamp.get("episode_key") != key or stamp.get("job_id") != job["job_id"]:
            problems.append(f"{key}: wrong fanout stamp")
        if stamp.get("repo_commit") != job["repo_commit"]:
            problems.append(f"{key}: ran commit {stamp.get('repo_commit')}")
        if stamp.get("spec_sha256") != spec_sha256(ep):
            problems.append(f"{key}: spec hash differs from the job's episode")
        for name in ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s"):
            if entry.get(name) != ep[name]:
                problems.append(f"{key}: field {name} differs from the job")
        if not (entry.get("platform") or {}).get("platform_id"):
            problems.append(f"{key}: no platform stamp")
        entries[key] = entry
    if problems:
        raise jobspec.JobError(f"{src}: " + "; ".join(problems[:8]))
    complete: Dict[str, List[str]] = {}
    dropped: Dict[str, Dict[str, Any]] = {}
    for unit, keys in units.items():
        have = [k for k in keys if k in entries]
        if not have:
            continue
        sigs = {platform_rule.platform_signature(entries[k]) for k in have}
        if len(have) == len(keys) and len(sigs) == 1:
            complete[unit] = keys
            continue
        dropped[unit] = {
            "reason": "partial" if len(have) < len(keys) else "spans platforms",
            "kept_none_of": {k: _sha(raw[k]) for k in have},
            "missing": [k for k in keys if k not in entries],
        }
    kept = {k for keys in complete.values() for k in keys}
    remaining = [k for k in episodes if k not in kept]
    sig_units: Dict[str, int] = {}
    for unit, keys in complete.items():
        sig = platform_rule.platform_signature(entries[keys[0]])
        sig_units[sig] = sig_units.get(sig, 0) + 1
    return {
        "job": job,
        "job_bytes": job_bytes,
        "raw": raw,
        "complete": complete,
        "dropped": dropped,
        "remaining_keys": remaining,
        "summary": {
            "source": str(src),
            "job_id": job["job_id"],
            "repo_commit": job["repo_commit"],
            "job_sha256": _sha(job_bytes),
            "source_receipt": (src / "receipt.json").is_file(),
            "episodes": len(episodes),
            "units": len(units),
            "records_in_source": len(raw),
            "units_complete": len(complete),
            "keys_kept": len(kept),
            "units_dropped": len(dropped),
            "keys_dropped": sum(len(d["kept_none_of"]) for d in dropped.values()),
            "units_remaining": len({platform_rule.unit_of_key(k) for k in remaining}),
            "keys_remaining": len(remaining),
            "units_by_platform_signature": sig_units,
        },
    }


def remainder_job(
    job: Mapping[str, Any], remaining_keys: Sequence[str], job_id: str, max_wall: float, src: str
) -> Dict[str, Any]:
    """The source job restricted to ``remaining_keys`` (episode objects copied verbatim)."""
    want = set(remaining_keys)
    episodes = [
        json.loads(json.dumps(e)) for e in job["episodes"] if jobspec.episode_key(e) in want
    ]
    if not episodes:
        raise jobspec.JobError("nothing remains: every unit of the source job is complete")
    used = {HERO_SHA256} | {
        s for e in episodes for s in e["roster_member_sha256s"] if s not in SCRIPTED_SHA256
    }
    out = dict(job)
    out.update(
        {
            "job_id": job_id,
            "max_wall_minutes": max_wall,
            "checkpoints": [c for c in job["checkpoints"] if c in used],
            "episodes": episodes,
            "purpose": f"{job['purpose']} [remainder of {job['job_id']} after {src}: "
            f"{len(episodes)} episodes, identical specs]",
        }
    )
    return out


def write_base(scanned: Mapping[str, Any], out: Path) -> Dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True)  # create-only: refuses an existing directory
    (out / "job.json").write_bytes(scanned["job_bytes"])
    (out / "records").mkdir()  # even when no unit was complete (an empty base is valid)
    for keys in scanned["complete"].values():
        for key in keys:
            dest = out / "records" / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as fh:
                fh.write(scanned["raw"][key])
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **scanned["summary"],
        "rule": "only units complete on ONE platform signature are kept (byte copies); "
        "partial units are dropped whole and re-run in full on one worker",
        "kept_records_sha256": {
            k: _sha(scanned["raw"][k]) for keys in scanned["complete"].values() for k in keys
        },
        "dropped_units": scanned["dropped"],
    }
    with (out / "resume_base.json").open("x") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", type=Path, help="earlier run dir of the job (read-only)")
    p.add_argument("--out", type=Path, help="new resume-base directory (create-only)")
    p.add_argument("--remainder-job", type=Path, help="write the remainder job here")
    p.add_argument("--job-id", help="the remainder job's id")
    p.add_argument("--max-wall-minutes", type=float, help="the remainder job's wall cap")
    p.add_argument("--allow-no-receipt", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
    a = p.parse_args(argv)
    scanned = scan(a.source)
    summary = dict(scanned["summary"])
    summary["dropped_units"] = {
        u: {"reason": d["reason"], "had": sorted(d["kept_none_of"]), "missing": d["missing"]}
        for u, d in scanned["dropped"].items()
    }
    policy, allow = jobspec.load_policy(), jobspec.load_allowlist()
    jobspec.validate_job(scanned["job"], policy, allow)  # this runner knows the job's wrappers
    rem = None
    if a.remainder_job or a.job_id or a.max_wall_minutes:
        if not (a.remainder_job and a.job_id and a.max_wall_minutes):
            p.error("--remainder-job needs --job-id and --max-wall-minutes")
        rem = remainder_job(
            scanned["job"],
            scanned["remaining_keys"],
            a.job_id,
            a.max_wall_minutes,
            Path(a.source).name,
        )
        jobspec.validate_job(rem, policy, allow)
        summary["remainder_job"] = {
            "path": str(a.remainder_job),
            **jobspec.summarize_job(rem),
            "units": len(
                platform_rule.group_units(jobspec.episode_key(e) for e in rem["episodes"])
            ),
        }
    if a.dry_run:
        print(json.dumps({"dry_run": True, **summary}, indent=1, sort_keys=True))
        return 0
    if not a.out:
        p.error("--out is required (or --dry-run)")
    if not summary["source_receipt"] and not a.allow_no_receipt:
        print(
            f"refusing: {a.source} has no receipt.json (is its runner still live? stop it "
            "first, or --allow-no-receipt for a runner that died)",
            file=sys.stderr,
        )
        return 2
    if rem is not None and a.remainder_job.exists():
        print(f"refusing: {a.remainder_job} exists", file=sys.stderr)
        return 2
    write_base(scanned, a.out)
    if rem is not None:
        a.remainder_job.parent.mkdir(parents=True, exist_ok=True)
        with a.remainder_job.open("x") as fh:
            json.dump(rem, fh, indent=1)
            fh.write("\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
