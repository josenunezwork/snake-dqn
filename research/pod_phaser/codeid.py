"""Decision-code byte identity of the Phase R commit (addendum P1 section 1), checked with git.

* ``train_commit`` must be an ancestor of ``commit``, and every path that differs between them
  (``git diff --name-only``, renames as delete + add) must match the profile's ``allowed_diff``;
  nothing may exist under ``<study package>/pods/`` (it is part of the study's package hash).
* The study package hashes at ``commit`` (computed from git blobs over exactly the file set the
  study's ``common.package_hashes`` covers: ``*.py``, ``pods/*.py``, ``README.md``,
  ``configs/*.yaml``) must equal the ``package`` recorded in ``train_commit``'s ratification.
* The ratification of ``commit`` (the owner's, the study's own ``ratify`` format) must name the
  addendum's sha256 at ``commit`` in its note.

Fail closed: any git error is a problem. Nothing here imports the study's decision code.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from research.pod_phaser.profile import REPO, StudyProfile


def _git(repo: Path, *args: str, binary: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=not binary, check=False
    )


def git_bytes(repo: Path, commit: str, rel: str) -> Optional[bytes]:
    done = _git(repo, "show", f"{commit}:{rel}", binary=True)
    return done.stdout if done.returncode == 0 else None


def changed_paths(repo: Path, base: str, commit: str) -> List[str]:
    done = _git(repo, "diff", "--name-only", "--no-renames", base, commit)
    if done.returncode != 0:
        raise RuntimeError(f"git diff failed: {done.stderr.strip()[:200]}")
    return [line for line in done.stdout.splitlines() if line.strip()]


def is_ancestor(repo: Path, base: str, commit: str) -> bool:
    return _git(repo, "merge-base", "--is-ancestor", base, commit).returncode == 0


def package_files(repo: Path, commit: str, package_rel: str) -> List[str]:
    """The study package files ``common.package_hashes`` covers, at ``commit`` (from git)."""
    done = _git(repo, "ls-tree", "-r", "--name-only", commit, "--", package_rel)
    if done.returncode != 0:
        raise RuntimeError(f"git ls-tree failed: {done.stderr.strip()[:200]}")
    pats = [f"{package_rel}/*.py", f"{package_rel}/pods/*.py", f"{package_rel}/README.md"]
    pats.append(f"{package_rel}/configs/*.yaml")
    out = []
    for rel in done.stdout.splitlines():
        tail = rel[len(package_rel) + 1 :]
        depth_ok = tail.count("/") == 0 or (
            tail.count("/") == 1 and tail.split("/")[0] in ("pods", "configs")
        )
        if depth_ok and any(fnmatch.fnmatchcase(rel, p) for p in pats):
            out.append(rel)
    return sorted(out)


def package_hashes_at(repo: Path, commit: str, package_rel: str) -> Dict[str, str]:
    out = {}
    for rel in package_files(repo, commit, package_rel):
        data = git_bytes(repo, commit, rel)
        if data is None:
            raise RuntimeError(f"cannot read {rel} at {commit[:12]}")
        out[rel] = hashlib.sha256(data).hexdigest()
    return out


def addendum_sha256(profile: StudyProfile, commit: str, repo: Path = REPO) -> Optional[str]:
    data = git_bytes(repo, commit, profile.addendum)
    return None if data is None else hashlib.sha256(data).hexdigest()


def train_ratification(profile: StudyProfile) -> Dict[str, Any]:
    path = Path(profile.spec.RATIFICATION_DIR) / f"{profile.train_commit}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def code_problems(
    profile: StudyProfile,
    commit: str,
    repo: Path = REPO,
    train_package: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Why ``commit`` is not allowed to run the study's Phase R ([] = byte-identical)."""
    problems: List[str] = []
    base = profile.train_commit
    try:
        if not is_ancestor(repo, base, commit):
            return [f"training commit {base[:12]} is not an ancestor of {commit[:12]}"]
        changed = changed_paths(repo, base, commit)
    except RuntimeError as exc:
        return [str(exc)]
    bad = [rel for rel in changed if not profile.allowed(rel)]
    if bad:
        problems.append(
            f"{len(bad)} path(s) differ from {base[:12]} outside the allow-list: {bad[:6]}"
        )
    package_rel = profile.module.replace(".", "/")
    pods = [rel for rel in changed if rel.startswith(f"{package_rel}/pods/")]
    if pods:
        problems.append(f"files under {package_rel}/pods/ changed: {pods[:4]}")
    try:
        want = dict(train_package) if train_package is not None else None
        if want is None:
            want = train_ratification(profile).get("package")
        got = package_hashes_at(repo, commit, package_rel)
    except (OSError, ValueError, RuntimeError) as exc:
        return problems + [f"package hashes unreadable: {exc}"]
    if not want:
        problems.append("the training ratification records no package hashes")
    elif got != want:
        diff = sorted(set(got) ^ set(want)) + sorted(
            k for k in set(got) & set(want) if got[k] != want[k]
        )
        problems.append(
            f"package hashes at {commit[:12]} differ from the training ratification's: {diff[:6]}"
        )
    return problems


def ratification_problems(
    profile: StudyProfile, commit: str, ratification: Mapping[str, Any], repo: Path = REPO
) -> List[str]:
    """The owner's ratification of ``commit`` must bind it and cite the addendum's sha256."""
    problems = []
    if ratification.get("commit") != commit:
        problems.append(f"ratification commit {ratification.get('commit')} != {commit}")
    sha = addendum_sha256(profile, commit, repo)
    if sha is None:
        problems.append(f"{profile.addendum} missing at {commit[:12]}")
    elif sha not in str(ratification.get("note") or ""):
        problems.append(
            f"the ratification note of {commit[:12]} does not cite the addendum sha256 {sha}"
        )
    return problems


def report(profile: StudyProfile, commit: str, repo: Path = REPO) -> Dict[str, Any]:
    problems = code_problems(profile, commit, repo)
    return {
        "study": profile.study_id,
        "commit": commit,
        "train_commit": profile.train_commit,
        "addendum": profile.addendum,
        "addendum_sha256": addendum_sha256(profile, commit, repo),
        "allowed_diff": list(profile.allowed_diff),
        "changed": (
            changed_paths(repo, profile.train_commit, commit)
            if is_ancestor(repo, profile.train_commit, commit)
            else None
        ),
        "problems": problems,
        "ok": not problems,
    }
