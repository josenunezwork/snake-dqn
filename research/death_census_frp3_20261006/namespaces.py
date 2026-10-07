#!/usr/bin/env python3
"""World namespace registration and fail-closed disjointness for the frp3 death census.

The census plays ``WORLDS_PER_MIX`` worlds of the fresh domain :data:`census.DOMAIN`
(recipe ``uint32 big-endian prefix of sha256('<domain>|worlds|<i>')``, shared by both arms
and all three mixes). Before any world is played:

1. the domain is registered in the campaign ledger (``--register-campaign`` adds only the
   entry :data:`CAMPAIGN_ENTRY`, atomically, refused if the ledger changes meanwhile), so
   disjointness rests on registration rather than on run order;
2. ``build`` writes ``<root>/namespaces/namespace_report.json`` (create-only) after checking
   the seeds against, fail closed:

   * the v8 census's own check (``census.disjointness``: v8 serving lane seed report, every
     earlier domain table, the v8 serving intent's observed seeds, plus the v8 census domains);
   * FRP-v3's written training-exclusion file (every bank known on 2026-10-05, FRP-v2's banks
     and streams and FRP-v3's evaluation banks), sha256 recorded;
   * the first :data:`STREAM_PREFIX` indices of every FRP-v3 and FRP-v2 training / hazard /
     fidelity stream (computed by those branches' own ``stream_prefixes`` in their worktrees);
   * the first 1000 seeds (``worlds`` and the web purposes) of every ``*DOMAIN*`` / ``*_ID``
     literal under ``research/`` on every local branch;
   * every integer saved under a seed key in every JSON file of every artifact root modified
     after the FRP-v3 exclusion file was written (LH-1, FRP-v3 Phase R, frp3 strict, frp3
     serving, ...), files over 8 MiB or unparseable by a streaming regex.

The run (``census.py run``) refuses unless this report exists, is disjoint, and names the
same domain and seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.death_census_frp3_20261006 import census as c  # noqa: E402

SCHEMA = "death-census-frp3/namespaces/v1"
CAMPAIGN_PATH = c.ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
CAMPAIGN_ENTRY = "death_census_frp3"
VENV_PYTHON = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"
STREAM_PREFIX = 2000
WEB_PURPOSES = ("watch", "play", "parity", "worlds")
EXCLUSION_PREFIX = 1000
SCAN_MAX_BYTES = 8 << 20
_BRANCH_LITERAL = re.compile(
    r"^\s*[A-Z0-9_]*(?:DOMAIN|_ID)[A-Z0-9_]*\s*=\s*\"([a-z0-9][a-z0-9./_-]*)\"", re.M
)
_KEY = rb'"[^"\\]*seed[^"\\]*"'
_SCALAR = re.compile(_KEY + rb"\s*:\s*(\d+)")
_LIST = re.compile(_KEY + rb"\s*:\s*\[([0-9,\s]*)\]")


def campaign_fragment() -> Dict[str, Any]:
    return {
        "namespaces": {
            "recipe": "uint32 big-endian prefix of sha256('<domain>|<purpose>|<index>')",
            "domains": [c.DOMAIN, c.SMOKE_DOMAIN],
            "purposes": [c.NAMESPACE],
            "excludes": "every earlier bank (namespaces.py): v8 census check, FRP-v3 training "
            "exclusion file, FRP-v2/v3 stream prefixes, all-branch domain literals, artifact "
            "seed scan of roots newer than the FRP-v3 exclusion file",
        }
    }


def register_campaign(path: Path = CAMPAIGN_PATH) -> Dict[str, Any]:
    raw = path.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    ledger = json.loads(raw.decode("utf-8"))
    fragment = campaign_fragment()
    entry = ledger.get(CAMPAIGN_ENTRY)
    if entry is not None:
        if entry.get("namespaces") != fragment["namespaces"]:
            raise ValueError(f"{CAMPAIGN_ENTRY}.namespaces exists and differs")
        return {"changed": False}
    for name, other in ledger.items():
        domains = (
            (other or {}).get("namespaces", {}).get("domains", [])
            if isinstance(other, dict)
            else []
        )
        if set(domains) & {c.DOMAIN, c.SMOKE_DOMAIN}:
            raise ValueError(f"domain already registered under {name}")
    ledger[CAMPAIGN_ENTRY] = {
        "status": "REGISTERED (Tier-1 diagnostic, non-authoritative)",
        "date": "2026-10-06",
        "study": "paired H10000 death census frp3-s12+v8 vs champion+v8 (branch census-frp3)",
        **fragment,
    }
    text = json.dumps(ledger, indent=2) + ("\n" if raw.endswith(b"\n") else "")
    descriptor, temporary = tempfile.mkstemp(prefix=".campaign-", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            raise RuntimeError(f"{path} changed during the edit; nothing was written")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return {"changed": True, "sha256_before": before}


def registered(path: Path = CAMPAIGN_PATH) -> bool:
    ledger = json.loads(path.read_text())
    entry = ledger.get(CAMPAIGN_ENTRY)
    return isinstance(entry, dict) and entry.get("namespaces") == campaign_fragment()["namespaces"]


def branch_domain_literals(repo: Path = REPO) -> List[str]:
    refs = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found: set = set()
    for ref in refs:
        done = subprocess.run(
            ["git", "-C", str(repo), "grep", "-h", "-E", "DOMAIN|_ID", ref, "--", "research"],
            capture_output=True,
            text=True,
        )
        if done.returncode not in (0, 1):
            raise RuntimeError(f"git grep failed on {ref}: {done.stderr.strip()}")
        found.update(_BRANCH_LITERAL.findall(done.stdout))
    if not found:
        raise RuntimeError("no domain literal found on any branch")
    return sorted(found - {c.DOMAIN, c.SMOKE_DOMAIN})


def stream_prefixes(worktree: Path, module: str) -> Dict[str, List[int]]:
    """``<module>.stream_prefixes(STREAM_PREFIX)`` evaluated in that study's own worktree."""
    code = (
        "import json,sys;sys.path.insert(0,'.');"
        f"from {module} import namespaces as n;"
        f"print(json.dumps(n.stream_prefixes({STREAM_PREFIX})))"
    )
    done = subprocess.run(
        [VENV_PYTHON, "-c", code], cwd=str(worktree), capture_output=True, text=True, check=True
    )
    out = json.loads(done.stdout.strip().splitlines()[-1])
    if not out:
        raise RuntimeError(f"no streams from {worktree}")
    return out


def _collect(value: Any, out: set, under: bool = False) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _collect(item, out, under or "seed" in str(key))
    elif isinstance(value, list):
        for item in value:
            _collect(item, out, under)
    elif under and isinstance(value, int) and not isinstance(value, bool):
        out.add(int(value))


def _regex_scan(path: Path) -> set:
    found: set = set()
    data = path.read_bytes()
    for match in _SCALAR.finditer(data):
        found.add(int(match.group(1)))
    for match in _LIST.finditer(data):
        found.update(int(v) for v in re.findall(rb"\d+", match.group(1)))
    return found


def newer_roots(after_epoch: float, skip: Iterable[Path]) -> List[Path]:
    skip = {Path(p).resolve() for p in skip}
    roots = []
    for root in sorted(c.ARTIFACTS.iterdir()):
        if not root.is_dir() or root.resolve() in skip:
            continue
        newest = max(
            (p.stat().st_mtime for p in root.rglob("*.json")), default=root.stat().st_mtime
        )
        if newest >= after_epoch:
            roots.append(root)
    return roots


def scan_roots(roots: Iterable[Path]) -> Dict[str, Any]:
    seeds: set = set()
    report: Dict[str, Any] = {}
    for root in roots:
        files = regex = 0
        found: set = set()
        for path in root.rglob("*.json"):
            files += 1
            if path.stat().st_size > SCAN_MAX_BYTES:
                found |= _regex_scan(path)
                regex += 1
                continue
            try:
                _collect(json.loads(path.read_text()), found)
            except (ValueError, UnicodeDecodeError):
                found |= _regex_scan(path)
                regex += 1
        report[root.name] = {"files": files, "regex_scanned": regex, "seeds": len(found)}
        seeds |= found
    return {"roots": report, "seeds": seeds}


def build(root: Path) -> Dict[str, Any]:
    if not registered():
        raise SystemExit(f"{c.DOMAIN} is not registered in {CAMPAIGN_PATH} ({CAMPAIGN_ENTRY})")
    out_dir = root / "namespaces"
    out_path = out_dir / "namespace_report.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists (create-only)")
    seeds = c.world_seeds(c.DOMAIN, c.WORLDS_PER_MIX)
    mine = set(int(s) for s in seeds)
    checks: Dict[str, List[int]] = {}
    v8 = c.disjointness(seeds, c.DOMAIN)
    excl_raw = c.FRP3_TRAINING_EXCLUSIONS.read_bytes()
    excl = set(int(v) for v in json.loads(excl_raw))
    checks["frp3_training_exclusions"] = sorted(mine & excl)
    streams: Dict[str, List[int]] = {}
    streams.update(stream_prefixes(c.FRP_V3_WORKTREE, "research.frp_v3_20261005"))
    streams.update(stream_prefixes(c.FRP_V2_WORKTREE, "research.frp_v2_20261004"))
    stream_hits = {k: sorted(mine & set(v)) for k, v in streams.items()}
    checks["frp_streams"] = sorted({s for v in stream_hits.values() for s in v})
    from research.apex_safety_20260926 import dev_screen as ds

    literals = branch_domain_literals()
    literal_hits: Dict[str, List[int]] = {}
    for name in literals:
        for purpose in WEB_PURPOSES:
            prefix = {ds.uint32_seed(name, purpose, i) for i in range(EXCLUSION_PREFIX)}
            hit = sorted(mine & prefix)
            if hit:
                literal_hits[f"{name}/{purpose}"] = hit
    checks["branch_literals"] = sorted({s for v in literal_hits.values() for s in v})
    roots = newer_roots(c.FRP3_TRAINING_EXCLUSIONS.stat().st_mtime - 3600, skip=[root.parent])
    scan = scan_roots(roots)
    checks["artifact_scan"] = sorted(mine & scan["seeds"])
    disjoint = bool(v8["disjoint"]) and not any(checks.values()) and len(mine) == len(seeds)
    report = {
        "schema_version": SCHEMA,
        "domain": c.DOMAIN,
        "namespace": c.NAMESPACE,
        "seeds": seeds,
        "worlds_per_mix": c.WORLDS_PER_MIX,
        "campaign": {"path": str(CAMPAIGN_PATH), "entry": CAMPAIGN_ENTRY, "registered": True},
        "v8_census_check": v8,
        "frp3_training_exclusions": {
            "path": str(c.FRP3_TRAINING_EXCLUSIONS),
            "sha256": hashlib.sha256(excl_raw).hexdigest(),
            "count": len(excl),
        },
        "stream_prefix": STREAM_PREFIX,
        "streams_checked": sorted(streams),
        "branch_literals_checked": literals,
        "branch_literal_hits": literal_hits,
        "artifact_roots_scanned": scan["roots"],
        "overlaps": checks,
        "disjoint": disjoint,
        "git": c._git(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    c.write_new_json(out_path, report)
    return report


def verify(root: Path, seeds: List[int]) -> Dict[str, Any]:
    path = root / "namespaces" / "namespace_report.json"
    if not path.is_file():
        raise SystemExit(f"namespace report missing: {path} (run namespaces.py build first)")
    report = json.loads(path.read_text())
    if report["domain"] != c.DOMAIN or [int(s) for s in report["seeds"]] != list(seeds):
        raise SystemExit("namespace report does not name this domain/seed list")
    if not report["disjoint"]:
        raise SystemExit(f"namespace report is not disjoint: {report['overlaps']}")
    if not registered():
        raise SystemExit("campaign registration missing")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "disjoint": True,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("register-campaign", "build", "fragment"))
    parser.add_argument("--root", type=Path, default=c.DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if args.command == "fragment":
        print(json.dumps(campaign_fragment(), indent=2))
    elif args.command == "register-campaign":
        print(json.dumps(register_campaign()))
    else:
        report = build(args.root)
        print(json.dumps({k: report[k] for k in ("domain", "overlaps", "disjoint")}, indent=1))
        return 0 if report["disjoint"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
