"""Fail-closed world-seed disjointness preflight for LH-1 banks (read-only).

Reuses the existing preflights and widens them:

1. ``research.apex_veto_v8_strict_20261003.spec.excluded_seeds()`` -- the v8 strict
   package's exclusion set (first 1000 seeds of every earlier domain/purpose, the
   task-aligned challenger namespaces, the strict pilot's observed seeds, seeds 0..999 and
   the seeds saved in earlier v7/v8 artifacts);
2. :data:`NEWER_DOMAINS` -- the domains the v8 reference-bank preflight
   (``research/v8_refbank_longh_20261003/preflight.py``, rp-bank-long branch) added, plus
   the two RunPod banks it created and later Tier-0 studies (first 1000 seeds per purpose);
3. every ``*DOMAIN* = "..."`` literal under ``research/`` on **every local branch**
   (``git grep`` over ``refs/heads``), purposes ``worlds`` and the web purposes -- so a
   study on an unmerged branch is covered too;
4. every other LH-1 domain (the calibration and smoke domains, and the domain of every LH-1
   job file committed under ``research/longh_screen/``);
5. every world seed saved under any artifact root (JSON files under
   ``/Users/josenunez/Projects/ml/snake-dqn-artifacts``), except
   ``ongoing-research-20260913`` (its banks are the challenger namespaces and the strict
   pilot, both in item 1) and this bank's own output root.

The bank (``dev_screen.screen_seeds(count, domain, "worlds")``) must not intersect any of
them and must have no duplicate. :func:`build_report` returns the report; ``disjoint`` is
False on any overlap, any artifact file the scan could not read (too large or unparseable),
and any missing input raises (fail closed).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
NAMESPACE = "worlds"
EXCLUSION_PREFIX = 1000
WEB_PURPOSES = ("watch", "play", "parity", "worlds")
_W = ("worlds",)
NEWER_DOMAINS: Dict[str, Sequence[str]] = {
    "apex-veto-v8-strict-dev-v1": _W,
    "apex-veto-v8-strict-final-v1": _W,
    "apex-veto-v8-strict-smoke-v1": _W,
    "apex-veto-v8-web-serving-v1": WEB_PURPOSES,
    "apex-veto-v8-web-serving-smoke-v1": WEB_PURPOSES,
    "apex-veto-v8-census-v1": _W,
    "apex-veto-v8-census-smoke-v1": _W,
    "apex-veto-v9-dev-v1": _W,
    "apex-veto-v9-dev-smoke-v1": _W,
    "apex-veto-v9-screen-v1": _W,
    "apex-veto-v9-screen-smoke-v1": _W,
    "apex-growth-ceiling-v1": _W,
    "apex-growth-ceiling-smoke-v1": _W,
    "apex-v8-reference-bank-20261003": _W,
    "apex-v8-long-horizon-20261003": _W,
    "kill-opportunity-census-20261003-v1": _W,
    "opponent-robustness-20261003-v1": _W,
}
SKIP_ROOTS = ("ongoing-research-20260913",)
SCAN_KEYS = ("world_seed", "seeds", "paired_seeds", "world_seeds", "final_seeds", "seed")
SCAN_MAX_BYTES = 64 << 20
_DOMAIN_LITERAL = re.compile(r"^\s*[A-Z0-9_]*DOMAIN[A-Z0-9_]*\s*=\s*\"([^\"]+)\"", re.M)


def collect(value: Any, out: set, under: bool = False) -> None:
    """Every int found under a :data:`SCAN_KEYS` key, at any depth (the refbank rule)."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            collect(item, out, under or key in SCAN_KEYS)
    elif isinstance(value, list):
        for item in value:
            collect(item, out, under)
    elif under and isinstance(value, int) and not isinstance(value, bool):
        out.add(int(value))


def scan_artifacts(root: Path = ARTIFACTS, skip: Iterable[Path] = ()) -> Dict[str, Any]:
    """root name -> {"files", "seeds", "skipped"} for every root except :data:`SKIP_ROOTS`."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"artifact root {root} missing")
    skip_resolved = [Path(p).resolve() for p in skip]
    out: Dict[str, Any] = {}
    for base in sorted(p for p in root.iterdir() if p.is_dir()):
        if base.name in SKIP_ROOTS:
            continue
        seeds: set = set()
        files = 0
        skipped: List[str] = []
        for path in sorted(base.rglob("*.json")):
            resolved = path.resolve()
            if any(resolved.is_relative_to(s) for s in skip_resolved):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                skipped.append(f"unreadable: {path}")
                continue
            if size > SCAN_MAX_BYTES:
                skipped.append(f"too large: {path}")
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError):
                skipped.append(f"unparseable: {path}")
                continue
            files += 1
            collect(data, seeds)
        out[base.name] = {"files": files, "seeds": sorted(seeds), "skipped": skipped}
    return out


def branch_domain_literals(repo: Path = REPO) -> List[str]:
    """``*DOMAIN* = "..."`` literals under ``research/`` on every local branch."""
    refs = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found: set = set()
    for ref in refs:
        done = subprocess.run(
            ["git", "-C", str(repo), "grep", "-h", "-F", "DOMAIN", ref, "--", "research"],
            capture_output=True,
            text=True,
        )
        if done.returncode not in (0, 1):  # 1 = no match
            raise RuntimeError(f"git grep failed on {ref}: {done.stderr.strip()}")
        found.update(_DOMAIN_LITERAL.findall(done.stdout))
    if not found:
        raise RuntimeError("no domain literal found on any branch (git grep broken?)")
    return sorted(found)


def domain_prefixes(table: Mapping[str, Sequence[str]]) -> Dict[str, List[int]]:
    from research.apex_safety_20260926 import dev_screen as ds

    return {
        f"{domain}/{purpose}[0:{EXCLUSION_PREFIX}]": [
            ds.uint32_seed(domain, purpose, i) for i in range(EXCLUSION_PREFIX)
        ]
        for domain, purposes in table.items()
        for purpose in purposes
    }


def lh1_job_domains(repo: Path = REPO) -> List[str]:
    """Domains of every LH-1 job file committed under ``research/longh_screen/``."""
    out = set()
    for path in sorted((repo / "research" / "longh_screen").rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, Mapping) and str(data.get("schema", "")).startswith("lh1-job/"):
            out.add(str(data["domain"]))
    return sorted(out)


def build_report(
    domain: str,
    count: int,
    *,
    own_domains: Sequence[str] = (),
    own_output: Optional[Path] = None,
    artifacts: Path = ARTIFACTS,
) -> Dict[str, Any]:
    """Disjointness of ``screen_seeds(count, domain)`` from everything listed above.

    ``own_domains`` are LH-1 domains that are this bank's own name (never excluded);
    ``own_output`` is this bank's run root (skipped by the artifact scan).
    """
    from research.apex_safety_20260926 import dev_screen as ds
    from research.apex_veto_v8_strict_20261003 import spec as v8spec
    from research.longh_screen import jobs

    bank = ds.screen_seeds(int(count), domain, NAMESPACE)
    mine = {domain, *own_domains}
    excluded: Dict[str, List[int]] = dict(v8spec.excluded_seeds())
    table: Dict[str, Sequence[str]] = {k: v for k, v in NEWER_DOMAINS.items() if k not in mine}
    literals = [d for d in branch_domain_literals() if d not in mine]
    for name in literals:
        table.setdefault(name, WEB_PURPOSES)
    lh1 = sorted(set(jobs.LH1_FIXED_DOMAINS) | set(lh1_job_domains()))
    for name in lh1:
        if name not in mine:
            table.setdefault(name, _W)
    excluded.update(domain_prefixes(table))
    scanned = scan_artifacts(artifacts, skip=[own_output] if own_output else [])
    for name, row in scanned.items():
        excluded[f"saved:{name}"] = row["seeds"]
    hits = {label: sorted(set(bank) & set(values)) for label, values in excluded.items()}
    overlaps = {label: values for label, values in hits.items() if values}
    report = {
        "domain": domain,
        "namespace": NAMESPACE,
        "count": len(bank),
        "distinct": len(set(bank)),
        "seeds": list(bank),
        "recipe": "dev_screen.screen_seeds(count, domain, 'worlds') (uint32 sha256 prefix)",
        "exclusion_sets_checked": len(excluded),
        "excluded_seed_total": len({s for v in excluded.values() for s in v}),
        "domains_checked": sorted(table),
        "branch_domain_literals": literals,
        "lh1_domains_checked": [d for d in lh1 if d not in mine],
        "scan": {
            name: {
                "files": row["files"],
                "seeds": len(row["seeds"]),
                "skipped": len(row["skipped"]),
            }
            for name, row in scanned.items()
        },
        "scan_skipped_files": [f for row in scanned.values() for f in row["skipped"]],
        "scan_skip_roots": list(SKIP_ROOTS),
        "own_output_skipped": None if own_output is None else str(own_output),
        "overlaps": overlaps,
    }
    # Fail closed: an unscanned (too large / unreadable) artifact file could hold seeds.
    report["disjoint"] = bool(
        not overlaps and report["count"] == report["distinct"] and not report["scan_skipped_files"]
    )
    return report
