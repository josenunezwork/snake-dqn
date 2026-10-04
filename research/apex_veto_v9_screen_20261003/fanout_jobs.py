"""Fan-out job files and record intake shared by the v9 screen and the soft-k mini-sweep.

A package registers a wrapper id in ``research/runpod_fanout/wrappers.py`` and exports an
episode list plus a ``runpod-fanout-job/v1`` job at one commit; the runner plays it; the
package then reads the runner's records back with :func:`intake`, which refuses (rather than
silently merges) anything whose fan-out stamp does not match the exported plan, and any
WORLD whose records ran on more than one platform (``platform_rule.check_per_world``: all arms
and controls of one ``(wrapper, mix, world_seed)`` on one platform; different worlds may run on
different platforms). Amendment 1 (2026-10-04, :data:`AMENDMENT_PATH`) replaced the original
one-platform-per-run rule; :func:`package_refusal` lets a merge use the amended package files
for the job commits the amendment names, and nothing else. Stdlib + git only (plus the
runner's own validator and platform rule, both stdlib).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from research.runpod_fanout import jobspec, platform_rule

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
AMENDMENT_PATH = HERE / "amendment_per_world_platform_2026-10-04.json"
AMENDMENT_SCHEMA = "apex-veto-v9-merge-amendment/v1"
RUNNER_KEYS = ("arm", "mix", "world_seed", "world_index", "horizon", "engine")
RUNNER_FILES = (
    "research/runpod_fanout/episode.py",
    "research/runpod_fanout/jobspec.py",
    "research/runpod_fanout/wrappers.py",
)
FANOUT_STAMPS = ("platform", "fanout")


def git(*args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=text)


def resolve_commit(rev: str) -> str:
    done = git("rev-parse", "--verify", f"{rev}^{{commit}}")
    if done.returncode != 0:
        raise ValueError(f"unknown commit {rev!r}")
    return done.stdout.strip()


def tree_state() -> Dict[str, Any]:
    """The worktree's HEAD and ``git status --porcelain --untracked-files=all``."""
    head = git("rev-parse", "HEAD").stdout.strip()
    porcelain = git("status", "--porcelain", "--untracked-files=all").stdout
    return {"head": head, "porcelain": porcelain, "clean": porcelain.strip() == ""}


def export_refusal(commit: str) -> str | None:
    """Export only from a clean tree whose HEAD is the job commit (so what was tested and
    hashed locally is exactly what the pods archive)."""
    state = tree_state()
    if not state["clean"]:
        return f"refusing to export from a dirty tree:\n{state['porcelain']}"
    if state["head"] != commit:
        return f"--commit {commit[:12]} is not HEAD {state['head'][:12]}"
    return None


def source_sha256s(paths: Sequence[str], commit: str) -> Dict[str, str]:
    """sha256 of each file as committed at ``commit`` (raises if one is missing)."""
    out = {}
    for path in paths:
        done = git("show", f"{commit}:{path}", text=False)
        if done.returncode != 0:
            raise ValueError(f"{path} is not in commit {commit[:12]}")
        out[path] = hashlib.sha256(done.stdout).hexdigest()
    return out


def runner_episode(wrapper: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """One job-file episode (exactly the runner's keys)."""
    return {
        "wrapper": wrapper,
        **{k: spec[k] for k in RUNNER_KEYS},
        "roster_member_sha256s": list(spec["roster_member_sha256s"]),
    }


def runner_spec_sha256(wrapper: str, spec: Mapping[str, Any]) -> str:
    """The runner's ``fanout.spec_sha256`` (episode.py: sorted-key compact JSON)."""
    payload = json.dumps(runner_episode(wrapper, spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def runner_problems(commit: str, wrapper: str, package_files: Sequence[str]) -> List[str]:
    """Why the runner would refuse a job at ``commit``: missing pod code or package files,
    or a registry that does not name ``wrapper`` (byte-equality of the pinned runner files
    is the runner's own ``jobspec.check_commit``, run at plan/run time)."""
    problems = []
    for path in (*RUNNER_FILES, *package_files):
        if git("cat-file", "-e", f"{commit}:{path}").returncode != 0:
            problems.append(f"commit {commit[:12]} lacks {path}")
    if not problems:
        registry = git("show", f"{commit}:{RUNNER_FILES[2]}").stdout
        if f'"{wrapper}"' not in registry:
            problems.append(f"{RUNNER_FILES[2]} at {commit[:12]} does not register {wrapper}")
    return problems


def build_job(
    wrapper: str,
    specs: Sequence[Mapping[str, Any]],
    *,
    job_id: str,
    commit: str,
    purpose: str,
    max_wall_minutes: float,
    hero_sha256: str,
    scripted_sha256s: Sequence[str],
) -> Dict[str, Any]:
    """The ``runpod-fanout-job/v1`` document (validated by :func:`validate_with_runner`)."""
    used = {hero_sha256}
    for spec in specs:
        used.update(s for s in spec["roster_member_sha256s"] if s not in set(scripted_sha256s))
    return {
        "schema": "runpod-fanout-job/v1",
        "job_id": job_id,
        "tier": "tier1",
        "purpose": purpose,
        "repo_commit": commit,
        "max_wall_minutes": max_wall_minutes,
        "checkpoints": sorted(used),
        "episodes": [runner_episode(wrapper, spec) for spec in specs],
    }


def validate_with_runner(job: Mapping[str, Any]) -> None:
    """The runner's own job validator (raises ``jobspec.JobError``)."""
    jobspec.validate_job(job, jobspec.load_policy(), jobspec.load_allowlist())


def runner_key(wrapper: str, spec: Mapping[str, Any]) -> str:
    """The runner's key / record path ``<wrapper>__h<H>__<engine>/<arm>-<mix>-<seed>.json``."""
    return jobspec.episode_key(runner_episode(wrapper, spec))


# ---------------------------------------------------------------- merge pinning + amendment


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def sha256_path(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_amendment(path: Path = AMENDMENT_PATH) -> Optional[Dict[str, Any]]:
    """The declared merge amendment (``None`` if the file is absent)."""
    if not Path(path).is_file():
        return None
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != AMENDMENT_SCHEMA:
        raise ValueError(f"{path} is not a {AMENDMENT_SCHEMA} document")
    return doc


def package_refusal(
    package_files: Sequence[str],
    doc: Mapping[str, Any],
    amendment_path: Path = AMENDMENT_PATH,
) -> str | None:
    """Why this tree must not merge ``doc``'s records (``None``: it may).

    The package files at the job commit must equal the exported ``package_sha256s``, and the
    merging tree must hold those bytes too, EXCEPT where a declared amendment that names this
    job commit re-pins a file: then that file must have exactly the amendment's pinned bytes
    (and so must every other file the amendment pins, e.g. the runner's platform rule). Any
    other difference is refused, so the amendment cannot carry an undeclared change.
    """
    current = source_sha256s(package_files, doc["repo_commit"])
    if current != doc.get("package_sha256s"):
        return "package files at the job commit differ from the exported ones"
    local = {path: sha256_path(REPO / path) for path in package_files}
    if local == current:
        return None
    amendment = load_amendment(amendment_path)
    if amendment is None or doc["repo_commit"] not in amendment.get("job_commits", []):
        return "the merging package differs from the one the job ran (merge from that commit)"
    pins = amendment.get("files_sha256") or {}
    for path in package_files:
        if local[path] != current[path] and path not in pins:
            return f"{path} differs from the job commit and is not covered by the amendment"
    for path, sha in sorted(pins.items()):
        if not (REPO / path).is_file() or sha256_path(REPO / path) != sha:
            return f"{path} differs from the bytes amendment {amendment.get('id')} pins"
    return None


def applied_amendment(
    package_files: Sequence[str],
    doc: Mapping[str, Any],
    amendment_path: Path = AMENDMENT_PATH,
) -> Dict[str, Any] | None:
    """What a merge records about the amendment (``None``: the job commit's own bytes merged).
    Call only after :func:`package_refusal` returned ``None``."""
    current = source_sha256s(package_files, doc["repo_commit"])
    local = {path: sha256_path(REPO / path) for path in package_files}
    if local == current:
        return None
    amendment = load_amendment(amendment_path) or {}
    return {
        "id": amendment.get("id"),
        "file": _repo_relative(Path(amendment_path)),
        "sha256": sha256_path(amendment_path),
        "job_commit": doc["repo_commit"],
        "package_files_amended": sorted(p for p in package_files if local[p] != current[p]),
        "change": amendment.get("change"),
    }


def load_records(root: Path, screen_id: str) -> List[Dict[str, Any]]:
    """Every record of ``screen_id`` under ``root`` (any depth), stamps kept."""
    out = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.name.startswith("."):
            continue  # the runner's in-flight temporaries
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(entry, Mapping) and entry.get("screen") == screen_id:
            out.append(dict(entry))
    return out


def intake(
    entries: Sequence[Mapping[str, Any]],
    doc: Mapping[str, Any],
    wrapper: str,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """``(stripped entries, problems, provenance report)`` for fan-out records vs a plan.

    Problems: a record without a ``fanout`` stamp, not in the plan, from another commit or
    wrapper, whose ``spec_sha256`` (or ``episode_key``) differs from the exported episode's,
    from another engine, duplicated, without a platform stamp, or a WORLD (all arms and
    controls of one wrapper/mix/world_seed) whose records span more than one platform
    signature (``platform_rule.check_per_world``; Amendment 1 — different worlds may come from
    different platforms, e.g. an old pod run plus a serverless completion).
    """
    specs = {(e["arm"], e["mix"], int(e["world_seed"])): e for e in doc["episodes"]}
    problems: List[str] = []
    platforms: Dict[str, int] = {}
    by_runner_key: Dict[str, Mapping[str, Any]] = {}
    seen = set()
    for entry in entries:
        try:
            seed = int(entry.get("world_seed"))
        except (TypeError, ValueError):
            problems.append(f"malformed record (world_seed {entry.get('world_seed')!r})")
            continue
        key = (entry.get("arm"), entry.get("mix"), seed)
        name = "-".join(map(str, key))
        stamp = entry.get("fanout") if isinstance(entry.get("fanout"), Mapping) else None
        platform = entry.get("platform") if isinstance(entry.get("platform"), Mapping) else {}
        pid = str(platform.get("platform_id"))
        platforms[pid] = platforms.get(pid, 0) + 1
        if key in seen:
            problems.append(f"{name}: duplicate record")
        elif key in specs:
            by_runner_key[runner_key(wrapper, specs[key])] = entry
        seen.add(key)
        if stamp is None:
            problems.append(f"{name}: no fanout stamp")
        elif key not in specs:
            problems.append(f"{name}: not in the plan")
        elif stamp.get("repo_commit") != doc["repo_commit"]:
            problems.append(f"{name}: ran at {stamp.get('repo_commit')}, plan {doc['repo_commit']}")
        elif stamp.get("wrapper") != wrapper:
            problems.append(f"{name}: wrapper {stamp.get('wrapper')!r}")
        elif stamp.get("spec_sha256") != runner_spec_sha256(wrapper, specs[key]):
            problems.append(f"{name}: spec_sha256 differs from the exported episode")
        elif stamp.get("engine") != doc["engine"]:
            problems.append(f"{name}: engine {stamp.get('engine')!r}, plan {doc['engine']!r}")
        elif "episode_key" in stamp and stamp["episode_key"] != runner_key(wrapper, specs[key]):
            problems.append(f"{name}: fanout episode_key {stamp['episode_key']!r}")
    problems.extend(platform_rule.check_per_world(by_runner_key))
    stripped = [
        {k: v for k, v in e.items() if k not in FANOUT_STAMPS}
        for e in entries
        if isinstance(e.get("world_seed"), int)
    ]
    signatures = platform_rule.unit_signatures(by_runner_key)
    report = {
        "platform_ids": platforms,
        "records": len(entries),
        "platform_rule": "per world (Amendment 1): one platform signature per wrapper/mix/seed",
        "worlds": len(signatures),
        "platform_signatures": len({s for sigs in signatures.values() for s in sigs}),
    }
    return stripped, problems, report
