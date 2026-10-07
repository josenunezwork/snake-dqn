#!/usr/bin/env python3
"""Pin the study's trained Phase R checkpoints on the RunPod upload allow-list (after training).

The runner uploads only checkpoints listed by sha256 in
``research/runpod_fanout/checkpoint_allowlist.json`` (``serverless seed --only-ckpts``). This
derives the entries from the training results and refuses unless every pinned run is complete
and verified (addendum P1 section 4 step 1):

* the run's latest attempt is ``ok`` (the study's ``train_driver`` status) and its ``result.json``
  says ``ok``;
* the run's intent binds the profile's training commit and its ratification (the file still
  hashes as recorded);
* the study's ``train_driver.verify_run`` passes again now (exit cause, every mark saved and
  hashing to its sidecar, u0 equal to the step 0, the arm's contract);
* each pinned mark re-hashes to the sha256 in ``result.json`` and lies under the artifacts root.

A switch-bound profile (FRP-v5-S2) also requires the run's intent to carry the recorded horizon
switch (same sha256 as ``switch.load_switch()`` now) and verifies under that switch's value
(``verify_run(..., switch=...)`` against the arm's step 0 under it).

Only the profile's cells (FRP-v5-H: H5@60000 and C@60000 x seeds 30-37; FRP-v5-S2: S@60000 and
C@60000 x seeds 40-47; 16 checkpoints each) are pinned; the entries carry the user's approval
and their provenance. Dry run by default; ``--write`` updates the allow-list, ``--commit`` also
commits exactly that file (that commit is the Phase R commit ``P`` the owner then ratifies).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.pod_phaser import profile as profiles  # noqa: E402
from research.pod_phaser.profile import StudyProfile  # noqa: E402
from research.runpod_fanout import jobspec  # noqa: E402


class PinRefused(RuntimeError):
    """Training is not complete/verified, or the allow-list cannot take the entries."""


def training_entries(
    profile: StudyProfile, artifacts_root: Optional[Path] = None, verify: bool = True
) -> List[Dict[str, Any]]:
    """Allow-list entries for the profile's trained marks, or :class:`PinRefused`."""
    spec, common, td = profile.spec, profile.mod("common"), profile.mod("train_driver")
    art = Path(artifacts_root or jobspec.load_policy()["artifacts_root"]).resolve()
    out: List[Dict[str, Any]] = []
    problems: List[str] = []
    switch_doc = None
    if getattr(profile, "switch_bound", False):
        if not verify:  # S2 P1 section 4 step 1: verify_run must pass again (review fix)
            raise PinRefused("a switch-bound profile pins only with verify_run (verify=True)")
        try:
            switch_doc = profile.mod("switch").load_switch()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise PinRefused(f"the recorded horizon switch does not verify: {exc}") from exc
    cells_by_run: Dict[tuple, List[int]] = {}
    for arm, seed, mark in profile.run_cells():
        cells_by_run.setdefault((arm, seed), []).append(mark)
    for (arm, seed), marks in cells_by_run.items():
        label = f"{arm} seed {seed}"
        base = spec.train_dir(seed, arm=arm)
        summary = common.attempt_summary(base, common.run_attempt_status)
        if summary["latest"] != "ok":
            problems.append(f"{label}: training status {summary['latest']!r} (not ok)")
            continue
        run = td.completed_run_dir(seed, arm=arm)
        result = common.read_json(run / "result.json")
        if result.get("status") != "ok":
            problems.append(f"{label}: {run}/result.json status {result.get('status')!r}")
            continue
        intent = common.read_json(run / "intent.json")
        ratif = intent.get("ratification") or {}
        commit = (intent.get("git") or {}).get("commit")
        if commit != profile.train_commit or ratif.get("commit") != commit:
            problems.append(
                f"{label}: trained at {commit}, not the ratified {profile.train_commit}"
            )
            continue
        rpath = Path(str(ratif.get("path")))
        if not rpath.is_file() or common.sha256_file(rpath) != ratif.get("sha256"):
            problems.append(f"{label}: the training ratification file changed or is gone")
            continue
        if switch_doc is not None:
            ran = (intent.get("horizon_switch") or {}).get("sha256")
            if ran != switch_doc["sha256"]:
                problems.append(f"{label}: trained under another horizon switch record ({ran})")
                continue
        if verify and switch_doc is not None:
            value = switch_doc["value"]
            check = td.verify_run(
                run, spec.step0_path(arm, value), spec.SAVED_MARKS, arm=arm, switch=value
            )
            if not check["ok"]:
                problems.append(f"{label}: verify_run fails now: {check['reasons'][:3]}")
                continue
        elif verify:
            check = td.verify_run(run, spec.step0_path(arm=arm), spec.SAVED_MARKS, arm=arm)
            if not check["ok"]:
                problems.append(f"{label}: verify_run fails now: {check['reasons'][:3]}")
                continue
        for mark in marks:
            row = (result.get("marks") or {}).get(str(int(mark)))
            if not row:
                problems.append(f"{label}: mark {mark} missing in result.json")
                continue
            path = Path(row["path"]).resolve()
            if common.sha256_file(path) != row["sha256"]:
                problems.append(f"{label}: mark {mark} does not hash to result.json's sha")
                continue
            try:
                rel = path.relative_to(art)
            except ValueError:
                problems.append(f"{label}: {path} is not under the artifacts root {art}")
                continue
            out.append(
                {
                    "path": str(rel),
                    "root": "artifacts_root",
                    "sha256": row["sha256"],
                    "role": f"{profile.study_id} {spec.cell_label(mark, arm=arm)} seed {seed} "
                    "(Phase R hero)",
                    "approved": profile.approval,
                    "pinned_from": {
                        "train_result": str(run / "result.json"),
                        "result_sha256": common.sha256_file(run / "result.json"),
                        "train_commit": commit,
                        "train_ratification_sha256": ratif.get("sha256"),
                        "verify_run_ok": bool(verify),
                    },
                }
            )
    if problems:
        raise PinRefused("; ".join(problems))
    return out


def merged_allowlist(raw: Dict[str, Any], entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """``raw`` plus the new entries (an identical existing entry is kept, a sha already listed at
    another path is refused)."""
    rows = list(raw["checkpoints"])
    by_sha = {r["sha256"]: r for r in rows}
    for e in entries:
        old = by_sha.get(e["sha256"])
        if old is None:
            rows.append(dict(e))
            by_sha[e["sha256"]] = e
        elif old.get("path") != e["path"] or old.get("root", "checkpoint_root") != e["root"]:
            raise PinRefused(f"{e['sha256'][:12]} is already allow-listed at {old.get('path')}")
    return {**raw, "checkpoints": rows}


def write_allowlist(path: Path, raw: Dict[str, Any]) -> None:
    data = json.dumps(raw, indent=2) + "\n"
    tmp = Path(f"{path}.tmp-{os.getpid()}")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)
    jobspec.load_allowlist(path)  # it must still load


def commit_allowlist(repo: Path, path: Path, n: int, profile: StudyProfile) -> str:
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    others = [line for line in status if line.strip() and not line.endswith(rel)]
    if others:
        raise PinRefused(f"other tracked changes in the checkout: {others[:5]}")
    subprocess.run(["git", "-C", str(repo), "add", "--", rel], check=True)
    msg = (
        f"{profile.study_id} Phase R pods: pin {n} trained checkpoint(s) on the upload allow-list "
        "(verified from the training results; addendum P1)"
    )
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg, "--", rel], check=True)
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def allowlist_uncommitted(repo: Path, path: Path) -> bool:
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    out = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel])
    return out.returncode != 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--study", default=profiles.DEFAULT)
    p.add_argument("--write", action="store_true", help="update checkpoint_allowlist.json")
    p.add_argument("--commit", action="store_true", help="--write and commit that one file")
    a = p.parse_args(argv)
    profile = profiles.get(a.study)
    try:
        entries = training_entries(profile)
        raw = json.loads(jobspec.ALLOWLIST_PATH.read_text(encoding="utf-8"))
        new = merged_allowlist(raw, entries)
    except PinRefused as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    added = len(new["checkpoints"]) - len(raw["checkpoints"])
    print(json.dumps({"entries": entries, "new_entries": added}, indent=1))
    if not (a.write or a.commit):
        print("dry run: --write updates the allow-list, --commit also commits it", file=sys.stderr)
        return 0
    if added:
        write_allowlist(jobspec.ALLOWLIST_PATH, new)
    pending = a.commit and not added and allowlist_uncommitted(REPO, jobspec.ALLOWLIST_PATH)
    if a.commit and (added or pending):
        try:
            head = commit_allowlist(REPO, jobspec.ALLOWLIST_PATH, added or len(entries), profile)
        except (PinRefused, subprocess.CalledProcessError) as exc:
            print(f"refusing to commit: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"committed": head, "phase_r_commit": head}))
    elif a.commit:
        print(json.dumps({"committed": None, "note": "allow-list already committed"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
