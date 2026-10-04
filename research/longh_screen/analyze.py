"""Load an LH-1 run's episode files, validate them, and build the receipt / calibration report.

Validation (fail closed; any failure makes the outcome ``INVALID`` with reasons):

* every loaded file was played from its job episode (``spec_sha256``, key, schema, study);
* one declared platform: every entry carries the same ``platform.platform_id`` (Mac);
* every record's evaluation-profile digest is the pinned digest of its horizon (real jobs);
* the observer saw no pre/post mass mismatch, the hero's checkpoint and veto method are the
  arm's, and the H10000 entries carry their H5000 prefix.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from research.longh_screen import arms as arms_mod
from research.longh_screen import calibrate, decide, jobs


def load_entries(
    job: Mapping[str, Any], root: Path
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, str]], List[str]]:
    """``(entries, missing_keys, files, problems)`` for every planned episode."""
    entries: List[Dict[str, Any]] = []
    missing: List[str] = []
    files: List[Dict[str, str]] = []
    problems: List[str] = []
    for ep in job["episodes"]:
        key = jobs.episode_key(ep)
        path = Path(root) / "episodes" / key
        if not path.is_file():
            missing.append(key)
            continue
        data = path.read_bytes()
        entry = json.loads(data)
        files.append({"key": key, "sha256": hashlib.sha256(data).hexdigest()})
        if entry.get("spec_sha256") != jobs.spec_sha256(ep) or entry.get("episode_key") != key:
            problems.append(f"{key}: played from a different spec")
            continue
        entries.append(entry)
    return entries, missing, files, problems


def entry_problems(job: Mapping[str, Any], entry: Mapping[str, Any]) -> List[str]:
    key = entry.get("episode_key")
    out: List[str] = []
    if entry.get("schema_version") != jobs.ENTRY_SCHEMA or entry.get("study") != job["study"]:
        out.append(f"{key}: schema/study")
    if entry.get("job_id") != job["job_id"] or entry.get("repo_commit") != job["repo_commit"]:
        out.append(f"{key}: job id / commit")
    arm = job["arms"].get(entry.get("arm"))
    if arm is None:
        return out + [f"{key}: unknown arm"]
    if entry.get("arm_spec") != dict(arm):
        out.append(f"{key}: arm spec differs from the job's")
    if entry.get("hero_sha256") != arms_mod.checkpoint_sha256(arm):
        out.append(f"{key}: hero checkpoint")
    if entry.get("safety_veto_method") != arms_mod.arm_method(arm):
        out.append(f"{key}: veto method")
    record = entry.get("record") or {}
    pinned = jobs.PINNED_PROFILE_DIGESTS.get(int(entry.get("horizon", -1)))
    if not job["smoke"] and record.get("evaluation_profile_digest") != pinned:
        out.append(f"{key}: profile digest {record.get('evaluation_profile_digest')}")
    if entry.get("engine") == "simd":
        if entry.get("pre_post_mass_mismatch") != 0:
            out.append(f"{key}: observer mass mismatch")
        if entry.get("role") == "main" and not (entry.get("prefix") or {}).get("record"):
            out.append(f"{key}: nested episode without its prefix record")
    return out


def platform_report(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ids = sorted({str((e.get("platform") or {}).get("platform_id")) for e in entries})
    return {"platform_ids": ids, "single_platform": len(ids) == 1 and ids[0] != "None"}


def receipt_counts(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    walls = [float(e["wall_seconds"]) for e in entries]
    by_kind: Dict[str, Dict[str, float]] = {}
    for e in entries:
        tag = f"{e['role']}/{e['engine']}-h{e['horizon']}"
        row = by_kind.setdefault(tag, {"episodes": 0, "wall_seconds": 0.0, "frames": 0})
        row["episodes"] += 1
        row["wall_seconds"] += float(e["wall_seconds"])
        row["frames"] += int(e["horizon"])
    for row in by_kind.values():
        row["seconds_per_episode"] = row["wall_seconds"] / row["episodes"]
    return {
        "episodes": len(entries),
        "frames": sum(int(e["horizon"]) for e in entries),
        "slot_seconds": sum(walls),
        "by_kind": by_kind,
    }


def analyze(job: Mapping[str, Any], root: Path, *, allow_missing: bool = False) -> Dict:
    """The summary dict (calibration report or LH-1 receipt) of one run directory."""
    entries, missing, files, problems = load_entries(job, root)
    for entry in entries:
        problems.extend(entry_problems(job, entry))
    platform = platform_report(entries)
    if entries and not platform["single_platform"]:
        problems.append(f"episodes ran on more than one platform: {platform['platform_ids']}")
    if missing and not allow_missing:
        raise SystemExit(f"refusing: {len(missing)} episodes missing (e.g. {missing[:3]})")
    idx = decide.index_entries(entries)
    complete = not missing
    out: Dict[str, Any] = {
        "kind": job["kind"],
        "job_id": job["job_id"],
        "repo_commit": job["repo_commit"],
        "authority": jobs.AUTHORITY[job["kind"]],
        "label": "screen (non-authoritative)",
        "missing": missing,
        "problems": problems,
        "platform": platform,
        "counts": receipt_counts(entries),
        "files": files,
    }
    if problems:
        out["outcome"] = "INVALID"
        return out
    out["descriptives"] = decide.descriptives(job, idx)
    if job["kind"] == "calibration":
        out["calibration"] = calibrate.calibration_report(job, idx, complete)
        out["outcome"] = out["calibration"]["verdicts"]["lh1"]
        return out
    prefix = decide.prefix_control_report(job, idx)
    out["prefix_controls"] = prefix
    out["rules"] = {"rules": job["rules"], "source": job["rules_source"]}
    out["contrasts"] = [
        decide.contrast_report(
            job,
            idx,
            contrast,
            prefix_verified=prefix["verified"],
            complete=complete,
            rules=job["rules"],
        )
        for contrast in job["contrasts"]
    ]
    out["outcomes"] = {r["name"]: r["decision"]["outcome"] for r in out["contrasts"]}
    # One candidate: its outcome; several declared together: each has its own (see outcomes).
    values = list(out["outcomes"].values())
    out["outcome"] = values[0] if len(values) == 1 else "PER_CANDIDATE"
    return out


def headline(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """A short printable view of a summary."""
    out: Dict[str, Any] = {
        "kind": summary["kind"],
        "outcome": summary.get("outcome"),
        "missing": len(summary["missing"]),
        "problems": summary["problems"][:5],
    }
    if summary.get("calibration"):
        cal = summary["calibration"]
        out["verdicts"] = cal["verdicts"]
        out["kill_rules_firing"] = [k for k, v in cal["kill_rules"].items() if v.get("fires")]
        out["contrast_outcomes"] = {
            name: r["decision"]["outcome"] for name, r in cal["contrasts"].items()
        }
    if summary.get("outcomes"):
        out["outcomes"] = summary["outcomes"]
    return out


def write_summary(root: Path, name: str, summary: Mapping[str, Any]) -> Path:
    """Create-only write; an existing summary is never replaced (a timestamped twin is)."""
    import time

    from research.apex_safety_20260926 import dev_screen as ds

    out = Path(root) / name
    if out.exists():
        out = out.with_name(f"{out.stem}.{int(time.time())}.json")
    ds.write_new_json(out, ds.json_safe(summary))
    return out


def intent_sha256(job_path: Path) -> Optional[str]:
    path = jobs.intent_path(job_path)
    return jobs.file_sha256(path) if path.is_file() else None
