"""Intake: runner run dirs of an exported FRP-v3 Phase R job -> frp-v3's Phase R shard layout,
then frp-v3's UNCHANGED ``evaluate merge`` writes ``merged/summary.json`` (the decision).

Steps (all local, no network; create-only outputs under ``--out``):

1. The job file and its sidecar (``<job>.frp.json``, written by ``cli export``) must match
   (sha256), every episode must be exactly its frp-v3 unit (``jobs.resolve_episode_unit``),
   and the plan digest must be frp-v3's.
2. Provenance (non-smoke): the job commit's ratification file (the loop owner's, in frp-v3's
   ratification dir) must be valid for that commit's bytes (README sha, pinned decision rule,
   package hashes computed from the commit's blobs), equal to the one recorded at export, and
   the commit must run the ratified training commit's code (``jobs.code_identity``: decision
   files and the episode's trees identical to 41a1608). The heroes are re-resolved from the
   training results and re-hashed.
3. Records: every run dir must have run THIS job; per world unit the runner's per-world rule
   picks one complete copy (``platform_rule.reconcile_runs``; a key two copies disagree on is
   refused), every record must carry this job's fanout stamp (commit, spec hash), a platform
   stamp, and one platform signature per world unit (``platform_rule.check_per_world``).
4. Each bundle is unpacked into frp-v3 entries (checked field by field against the unit) and
   written with frp-v3's ``common.write_new_json`` under ``<out>/shard-rp/records/`` with
   frp-v3's record names; ``<out>/shard-rp/intent.json`` carries what ``evaluate merge``
   reads (plan digest, heroes, git commit, ratification, package hashes, decision-rule hash)
   plus the RunPod provenance (platform per world, runs, receipts, spend).
5. ``evaluate merge --shard-dirs <out>/shard-rp --out <out>/merged`` (frp-v3's code, unchanged)
   and ``<out>/intake.json`` (this report).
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

from research.frp_v3_phaser_rp import jobs  # noqa: E402
from research.runpod_fanout import jobspec, platform_rule, runner  # noqa: E402

INTAKE_SCHEMA = "frp-v3-phaser-rp/intake/v1"
SHARD_NAME = "shard-rp"


class IntakeError(ValueError):
    """The record set or its provenance is refused (nothing is merged)."""


# ----------------------------------------------------------------- job + sidecar
def load_job(job_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    job_path = Path(job_path)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    side_path = jobs.sidecar_path(job_path)
    if not side_path.is_file():
        raise IntakeError(f"{side_path} missing (export the job with 'cli export')")
    side = json.loads(side_path.read_text(encoding="utf-8"))
    if side.get("schema") != jobs.SIDECAR_SCHEMA:
        raise IntakeError("unknown sidecar schema")
    if side.get("job_sha256") != jobs.file_sha256(job_path):
        raise IntakeError("the job file changed after export (sidecar job_sha256 differs)")
    if side.get("repo_commit") != job.get("repo_commit") or side.get("job_id") != job.get("job_id"):
        raise IntakeError("sidecar and job disagree on job id / commit")
    return job, side


def job_units(job: Mapping[str, Any]) -> Dict[str, Tuple[Mapping[str, Any], Any]]:
    """episode key -> (episode, frp-v3 Unit); every episode must be exactly its unit."""
    out: Dict[str, Tuple[Mapping[str, Any], Any]] = {}
    for ep in job["episodes"]:
        try:
            unit, _rows = jobs.resolve_episode_unit(ep)
        except jobs.EpisodeMismatch as exc:
            raise IntakeError(str(exc)) from exc
        out[jobspec.episode_key(ep)] = (ep, unit)
    return out


# ----------------------------------------------------------------- provenance
def ratification_at(commit: str, repo: Path = REPO, root: Optional[Path] = None) -> Dict[str, Any]:
    """The loop owner's ratification of ``commit`` re-verified against ``commit``'s bytes
    (frp-v3 ``ratify.load_ratification`` semantics, without needing that checkout); returns
    ``ratify.ratification_record`` form."""
    import hashlib

    from research.frp_v3_20261005 import common, ratify, spec

    path = ratify.ratification_path(commit, Path(root) if root else spec.RATIFICATION_DIR)
    if not path.is_file():
        raise IntakeError(
            f"no ratification for the job commit {commit} ({path}); the loop owner runs "
            "'python -m research.frp_v3_20261005.ratify write ...' in this checkout first"
        )
    doc = common.read_json(path)
    readme = jobs.blob_bytes(repo, commit, f"{jobs.PACKAGE_DIR}/README.md")
    problems = []
    if doc.get("schema") != ratify.SCHEMA or doc.get("commit") != commit:
        problems.append("schema/commit")
    if doc.get("exploration_filter") not in spec.EXPLORATION_FILTERS:
        problems.append("exploration_filter")
    if sorted(doc.get("acknowledgements") or {}) != sorted(spec.RATIFICATION_ACKS):
        problems.append("acknowledgements")
    if readme is None or doc.get("protocol_sha256") != hashlib.sha256(readme).hexdigest():
        problems.append("README.md at the commit differs from the ratified one")
    rule = spec.decision_rule_sha256(readme.decode("utf-8")) if readme is not None else None
    if doc.get("decision_rule_sha256") != rule or rule != spec.DECISION_RULE_SHA256:
        problems.append("the pre-registered decision rule is not the pinned one")
    if doc.get("package") != jobs.package_hashes_at(commit, repo):
        problems.append("package files at the commit differ from the ratified ones")
    if problems:
        raise IntakeError(f"{path} is not valid for {commit}: {problems}")
    return ratify.ratification_record(
        {**doc, "path": str(path), "sha256": common.sha256_file(path)}
    )


def verify_heroes(
    side: Mapping[str, Any], smoke: bool, train_root: Optional[Path]
) -> Dict[str, Any]:
    """The sidecar's heroes re-hashed, and (non-smoke) re-resolved from the training results."""
    from research.frp_v3_20261005 import common, evaluate, spec

    heroes = side.get("heroes") or {}
    for key, row in sorted(heroes.items()):
        if common.sha256_file(row["path"]) != row["sha256"]:
            raise IntakeError(f"hero {key} {row['path']} does not hash to {row['sha256']}")
    if not smoke:
        again = evaluate.resolve_heroes(spec.SEEDS, None, train_root)
        want = {f"{h}|s{s}": {"path": p, "sha256": sha} for (h, s), (p, sha) in again.items()}
        if want != heroes:
            raise IntakeError("the sidecar's heroes differ from the training results now")
    return dict(heroes)


# ----------------------------------------------------------------- records
def read_runs(run_dirs: Sequence[Path], job: Mapping[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    want = json.dumps(job, sort_keys=True)
    runs = []
    for d in run_dirs:
        d = Path(d)
        try:
            ran = json.loads((d / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IntakeError(f"{d}: no readable job.json ({exc})") from exc
        if json.dumps(ran, sort_keys=True) != want:
            raise IntakeError(f"{d} ran a different job file")
        runs.append((str(d), runner.load_records(d)))
    return runs


def select_records(
    runs: Sequence[Tuple[str, Mapping[str, Mapping[str, Any]]]],
    keys: Sequence[str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Per world unit one COMPLETE copy (the runner's per-world rule); missing units are
    reported (frp-v3's merge then says INCOMPLETE if tier 1 lacks any)."""
    expected = platform_rule.group_units(keys)
    for label, recs in runs:
        unknown = sorted(set(recs) - set(keys))
        if unknown:
            raise IntakeError(f"{label} has records outside the job: {unknown[:3]}")
    rec = platform_rule.reconcile_runs(runs, jobspec.deterministic_bytes, expected)
    if rec["conflicts"]:
        raise IntakeError(f"two copies of {rec['conflicts'][0]} disagree; refused")
    chosen: Dict[str, str] = {}
    for unit in expected:
        labels = [label for label, _ in runs if (label, unit) in rec["complete"]]
        if labels:
            src = rec["source"].get(unit)
            chosen[unit] = src if src in labels else labels[-1]
    selected: Dict[str, Dict[str, Any]] = {}
    for label, recs in runs:
        for key, entry in recs.items():
            if chosen.get(platform_rule.unit_of_key(key)) == label:
                selected[key] = dict(entry)
    missing = sorted(u for u in expected if u not in chosen)
    return selected, {
        "world_units_expected": len(expected),
        "world_units_complete": len(chosen),
        "world_units_missing": missing,
        "source_by_world_unit": chosen,
        "superseded_divergent": rec["superseded_divergent"],
    }


def check_stamps(
    key: str, entry: Mapping[str, Any], ep: Mapping[str, Any], job: Mapping[str, Any]
) -> None:
    stamp = entry.get("fanout") or {}
    if stamp.get("episode_key") != key or stamp.get("job_id") != job["job_id"]:
        raise IntakeError(f"{key}: wrong fanout stamp")
    if stamp.get("repo_commit") != job["repo_commit"]:
        raise IntakeError(f"{key}: ran commit {stamp.get('repo_commit')}, not the job's")
    if stamp.get("spec_sha256") != runner.spec_sha256(ep):
        raise IntakeError(f"{key}: produced from a different spec")
    if not (entry.get("platform") or {}).get("platform_id"):
        raise IntakeError(f"{key}: no platform stamp")
    for name in ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s", "unit"):
        if entry.get(name) != ep[name]:
            raise IntakeError(f"{key}: field {name} differs from the job")


def bundle_entries(
    entry: Mapping[str, Any], ep: Mapping[str, Any], unit: Any
) -> List[Tuple[str, Dict[str, Any]]]:
    """``[(frp-v3 record name, frp-v3 entry)]`` of one bundle, checked against its unit."""
    from research.frp_v3_20261005 import evaluate

    if entry.get("schema") != jobs.BUNDLE_SCHEMA:
        raise IntakeError(f"{unit.unit_id}: not an frp-v3 unit bundle")
    names = evaluate.unit_record_names(unit)
    entries = list(entry.get("entries") or [])
    if entry.get("record_names") != names or len(entries) != len(names):
        raise IntakeError(f"{unit.unit_id}: bundle records are not the unit's {len(names)}")
    out = []
    for name, world, e in zip(names, unit.worlds, entries):
        want = {
            "schema": evaluate.RECORD_SCHEMA,
            "unit_id": unit.unit_id,
            "hero": unit.hero,
            "seed": unit.seed,
            "mix": unit.mix,
            "world_seed": int(world),
            "horizon": int(unit.horizon),
            "control": bool(unit.control),
            "tier": int(unit.tier),
            "unit_worlds": len(unit.worlds),
            "hero_sha256": ep["unit"]["hero_sha256"],
        }
        bad = sorted(k for k, v in want.items() if e.get(k) != v)
        if bad or evaluate.record_name(e) != name:
            raise IntakeError(f"{name}: entry fields {bad} differ from the unit")
        if (e.get("prefix_h5000") is None) != (unit.prefix is None):
            raise IntakeError(f"{name}: prefix block does not match the unit's prefix")
        if not isinstance(e.get("record"), Mapping):
            raise IntakeError(f"{name}: no record")
        out.append((name, dict(e)))
    return out


def platform_view(
    selected: Mapping[str, Mapping[str, Any]], units: Mapping[str, Tuple[Any, Any]]
) -> Dict[str, Any]:
    """Platform per world unit, and per frp-v3 world (``s<seed>|<mix>|<world_seed>``)."""
    by_unit: Dict[str, Dict[str, Any]] = {}
    by_world: Dict[str, Dict[str, Any]] = {}
    for key, entry in sorted(selected.items()):
        p = entry.get("platform") or {}
        row = {
            "platform_id": p.get("platform_id"),
            "cpu_model": p.get("cpu_model"),
            "isa_flags": p.get("isa_flags"),
            "worker_id": p.get("worker_id"),
            "backend": p.get("backend"),
            "provider": p.get("provider"),
            "numerics_env": p.get("numerics_env"),
            "signature": platform_rule.platform_signature(entry),
        }
        by_unit.setdefault(platform_rule.unit_of_key(key), row)
        _ep, unit = units[key]
        for world in unit.worlds:
            by_world.setdefault(f"s{unit.seed}|{unit.mix}|{int(world)}", {**row, "keys": []})
            by_world[f"s{unit.seed}|{unit.mix}|{int(world)}"]["keys"].append(key)
    models: Dict[str, int] = {}
    for row in by_unit.values():
        models[str(row["cpu_model"])] = models.get(str(row["cpu_model"]), 0) + 1
    return {"by_world_unit": by_unit, "by_world": by_world, "world_units_by_cpu_model": models}


def receipts(run_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    out = []
    for d in run_dirs:
        path = Path(d) / "receipt.json"
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.append({"run_dir": str(d), "receipt": None})
            continue
        out.append(
            {
                "run_dir": str(d),
                "backend": r.get("backend"),
                "exit_code": r.get("exit_code"),
                "stop_reason": r.get("stop_reason"),
                "completed": r.get("completed"),
                "episodes": r.get("episodes"),
                "balance_delta_usd": r.get("actual_cost_usd_balance_delta"),
                "ledger_upper_bound_usd": r.get("ledger_cost_usd_upper_bound"),
                "spend_cap": r.get("spend_cap"),
                "leftover_endpoints": r.get("final_endpoints_runner_owned"),
                "runtime_id": r.get("runtime_id"),
                "endpoints": r.get("endpoints"),
            }
        )
    return out


# ----------------------------------------------------------------- shard + merge
def write_shard(
    out: Path,
    selected: Mapping[str, Mapping[str, Any]],
    units: Mapping[str, Tuple[Mapping[str, Any], Any]],
) -> List[str]:
    """frp-v3 record files under ``<out>/records`` (frp-v3's writer); returns the unit ids."""
    from research.frp_v3_20261005 import common

    (out / "records").mkdir(parents=True)
    done = []
    for key in sorted(selected):
        ep, unit = units[key]
        for name, entry in bundle_entries(selected[key], ep, unit):
            common.write_new_json(out / "records" / name, entry)
        done.append(unit.unit_id)
    return done


def shard_intent(
    job: Mapping[str, Any],
    side: Mapping[str, Any],
    unit_ids: Sequence[str],
    ratification: Optional[Mapping[str, Any]],
    package: Mapping[str, str],
    provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    """What ``evaluate merge`` reads from a shard intent (same keys as a Mac shard's) plus the
    RunPod provenance. ``git.commit`` is the code the workers ran (the job commit)."""
    from research.frp_v3_20261005 import common, evaluate, spec

    smoke = side.get("smoke_frames")
    intent = {
        "schema": evaluate.SCHEMA,
        "authority": spec.AUTHORITY,
        "smoke_frames": smoke,
        "shard": 0,
        "shards": 1,
        "plan_digest": side["plan_digest"],
        "planned_units": len(jobs.plan_units(smoke)),
        "my_units": list(unit_ids),
        "heroes": dict(side["heroes"]),
        "engine": {
            "engine": "simd",
            "vector61_forward": spec.VECTOR61_FORWARD,
            "veto": spec.VETO,
            "veto_lambda": spec.VETO_LAMBDA,
            "both_arms_vetoed": True,
        },
        "profile": {"name": spec.PROFILE_NAME, "h5000_digest": spec.PROFILE_DIGEST},
        "rules": spec.summary_rules(),
        "decision_rule_sha256": spec.decision_rule_sha256(),
        "created_utc": common.utc_now(),
        "git": {"commit": job["repo_commit"], "dirty_paths": "", "source": "runner job commit"},
        "package": dict(package),
        "argv": sys.argv,
        "deadline_utc": None,
        "threads": {"torch_intraop": 2, "torch_interop": 1},
        "platform": "runpod-serverless (fan-out runner); per-world platform rule",
        "runpod": dict(provenance),
    }
    if ratification is not None:
        intent["ratification"] = dict(ratification)
    return intent


def intake(
    job_path: Path,
    run_dirs: Sequence[Path],
    out: Path,
    *,
    repo: Path = REPO,
    train_root: Optional[Path] = None,
    ratification_root: Optional[Path] = None,
    merge: bool = True,
) -> Dict[str, Any]:
    from research.frp_v3_20261005 import evaluate

    out = Path(out)
    if out.exists():
        raise IntakeError(f"{out} exists (create-only)")
    job, side = load_job(job_path)
    smoke = side.get("smoke_frames")
    if side.get("plan_digest") != jobs.plan_digest(smoke):
        raise IntakeError("the sidecar's plan digest is not frp-v3's")
    units = job_units(job)
    commit = str(job["repo_commit"])
    identity = jobs.code_identity(commit, repo)
    package = jobs.package_hashes_at(commit, repo)
    ratification = None
    if smoke is None:
        if not identity["ok"]:
            raise IntakeError(
                f"the job commit does not run the ratified code: {identity['problems']}"
            )
        ratification = ratification_at(commit, repo, ratification_root)
        if (side.get("ratification") or {}).get("sha256") != ratification["sha256"]:
            raise IntakeError("the ratification differs from the one recorded at export")
    heroes = verify_heroes(side, smoke is not None, train_root)
    runs = read_runs(run_dirs, job)
    selected, selection = select_records(runs, list(units))
    for key, entry in selected.items():
        check_stamps(key, entry, units[key][0], job)
    problems = platform_rule.check_per_world(selected)
    if problems:
        raise IntakeError("per-world platform rule: " + "; ".join(problems[:5]))
    platforms = platform_view(selected, units)
    provenance = {
        "job_id": job["job_id"],
        "job_sha256": side["job_sha256"],
        "run_dirs": [str(d) for d in run_dirs],
        "selection": selection,
        "platform": platforms,
        "receipts": receipts(run_dirs),
        "code_identity": identity,
        "owner_decision": "2026-10-05: train on the Mac, run Phase R on RunPod serverless "
        "(README 'Compute and safety' says Mac only; the decision rule is unchanged)",
    }
    out.mkdir(parents=True)
    shard = out / SHARD_NAME
    unit_ids = write_shard(shard, selected, units)
    intent = shard_intent(job, side, unit_ids, ratification, package, provenance)
    from research.frp_v3_20261005 import common

    common.write_new_json(shard / "intent.json", intent)
    merged = out / "merged"
    rc = None
    if merge:
        argv = ["merge", "--shard-dirs", str(shard), "--out", str(merged)]
        if smoke is not None:
            argv += ["--smoke-frames", str(smoke), "--smoke-candidate", "-"]
        if train_root is not None:
            argv += ["--train-root", str(train_root)]
        rc = evaluate.main(argv)
    summary = json.loads((merged / "summary.json").read_text()) if merge else None
    report = {
        "schema": INTAKE_SCHEMA,
        "created_utc": jobs.utc_now(),
        "job": str(job_path),
        "shard_dir": str(shard),
        "merged_summary": str(merged / "summary.json") if merge else None,
        "merge_exit_code": rc,
        "decision": None if summary is None else summary.get("decision"),
        "tier1_complete": None if summary is None else summary.get("tier1_complete"),
        "tier2_complete": None if summary is None else summary.get("tier2_complete"),
        "records_written": sum(len(units[k][1].worlds) for k in selected),
        "bundles": len(selected),
        "heroes": heroes,
        "ratification": ratification,
        "package": package,
        **provenance,
    }
    jobs.write_create_only(out / "intake.json", jobs.json_bytes(report))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-root", type=Path, default=None)
    a = p.parse_args(argv)
    try:
        report = intake(a.job, a.runs, a.out, train_root=a.train_root)
    except IntakeError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("decision", "merged_summary", "bundles")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
