#!/usr/bin/env python3
"""Disjointness preflight for the v8 reference bank and v8 long-horizon worlds (Tier-1).

Reuses the v8 strict package's exclusion set
(:func:`research.apex_veto_v8_strict_20261003.spec.excluded_seeds`: first 1000 seeds of
every earlier domain/purpose, the task-aligned challenger namespaces, the strict pilot's
observed seeds, seeds 0..999 and the seeds saved in earlier v7/v8 artifacts) and adds:

* the domains created since: v8 strict dev/final banks, v8 web serving, the v8 death
  census, the v9 DEV sweep, the growth-ceiling study and their smoke domains (first 1000
  seeds each, purposes as their packages use them);
* every world seed actually saved under the newer artifact roots (v8 strict/serving,
  census, v9 dev, growth ceiling, RunPod fan-out and x-check, SIMD v7/v8 parity);
* the two new banks against each other.

Writes a JSON report (``--out``) and exits 1 unless everything is disjoint.

Usage::

    ./venv/bin/python -m research.v8_refbank_longh_20261003.preflight \\
        --refbank-worlds 150 --longh-worlds 40 --out preflight.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout.wrappers import LONGH_DOMAIN, REFBANK_DOMAIN  # noqa: E402

ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
NAMESPACE = "worlds"
EXCLUSION_PREFIX = 1000
WEB_PURPOSES = ("watch", "play", "parity", "worlds")
_W = ("worlds",)
# Domains created after the v8 strict package froze its EARLIER_DOMAINS table.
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
}
# Artifact roots whose saved world seeds are excluded (scanned recursively, JSON only).
SCAN_ROOTS = (
    "apex-veto-v8-strict-20261003",
    "apex-veto-v8-serving-20261003",
    "apex-veto-v8-screen-20261002",
    "apex-veto-v8-lambda-sweep-20261002",
    "apex-veto-v9-dev-sweep-20261003",
    "death-census-v8-20261003",
    "growth-ceiling-20261003",
    "runpod-fanout",
    "runpod-xcheck-20261003",
    "simd-v7v8-parity-20261003",
)
# This study's own job files, run directories, resume bases / remainder jobs and results
# (they necessarily list its seeds).
OWN_OUTPUTS = tuple(
    ARTIFACTS / "runpod-fanout" / name
    for name in (
        "rp-bank-long-jobs",
        "rp-bank-long-jobs-v2",
        "rp-bank-long-jobs-v3",
        "rp-bank-long-results",
        "v8refbank-a",
        "v8longh-b",
        "v8refbank-a-r1",
        "v8longh-b-r1",
    )
)
SCAN_KEYS = ("world_seed", "seeds", "paired_seeds", "world_seeds", "final_seeds", "seed")
SCAN_MAX_BYTES = 8 << 20


def collect(value: Any, out: set, under: bool = False) -> None:
    """Every int found under a :data:`SCAN_KEYS` key (any depth)."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            collect(item, out, under or key in SCAN_KEYS)
    elif isinstance(value, list):
        for item in value:
            collect(item, out, under)
    elif under and isinstance(value, int) and not isinstance(value, bool):
        out.add(int(value))


def scan_artifacts(
    root: Path = ARTIFACTS, names: Iterable[str] | None = None, skip: Iterable[Path] = ()
) -> Dict[str, Any]:
    """name -> {"files", "seeds", "skipped"}; missing roots are reported, not skipped."""
    names = SCAN_ROOTS if names is None else names
    skip_resolved = [Path(p).resolve() for p in skip]
    out: Dict[str, Any] = {}
    for name in names:
        base = Path(root) / name
        if not base.is_dir():
            out[name] = {"missing": True, "files": 0, "seeds": [], "skipped": []}
            continue
        seeds: set = set()
        files = 0
        skipped: List[str] = []
        for path in sorted(base.rglob("*.json")):
            resolved = path.resolve()
            if any(resolved.is_relative_to(s) for s in skip_resolved):
                continue
            if path.stat().st_size > SCAN_MAX_BYTES:
                skipped.append(f"too large: {path}")
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                skipped.append(f"unparseable: {path}")
                continue
            files += 1
            collect(data, seeds)
        out[name] = {"missing": False, "files": files, "seeds": sorted(seeds), "skipped": skipped}
    return out


def domain_prefixes(table: Mapping[str, Sequence[str]]) -> Dict[str, List[int]]:
    from research.apex_safety_20260926 import dev_screen as ds

    return {
        f"{domain}/{purpose}[0:{EXCLUSION_PREFIX}]": [
            ds.uint32_seed(domain, purpose, i) for i in range(EXCLUSION_PREFIX)
        ]
        for domain, purposes in table.items()
        for purpose in purposes
    }


def bank_seeds(domain: str, count: int) -> List[int]:
    from research.apex_safety_20260926 import dev_screen as ds

    return ds.screen_seeds(count, domain, NAMESPACE)


def disjointness(
    banks: Mapping[str, Sequence[int]], excluded: Mapping[str, Sequence[int]]
) -> Dict[str, Any]:
    """Overlaps of each bank with every exclusion and with each other bank."""
    report: Dict[str, Any] = {"banks": {}, "cross_bank_overlap": {}}
    names = list(banks)
    for name in names:
        bank = set(int(s) for s in banks[name])
        hits = {
            label: sorted(bank & set(int(v) for v in values)) for label, values in excluded.items()
        }
        report["banks"][name] = {
            "count": len(banks[name]),
            "distinct": len(bank),
            "overlaps": {k: v for k, v in hits.items() if v},
            "exclusion_sets_checked": len(excluded),
        }
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            report["cross_bank_overlap"][f"{a}|{b}"] = sorted(set(banks[a]) & set(banks[b]))
    report["disjoint"] = all(
        not row["overlaps"] and row["count"] == row["distinct"] for row in report["banks"].values()
    ) and not any(report["cross_bank_overlap"].values())
    return report


def build_report(
    refbank_worlds: int, longh_worlds: int, allow_missing: bool = False
) -> Dict[str, Any]:
    """``*_worlds`` are bank prefix lengths: every index jobgen may use (world_start + worlds)."""
    from research.apex_veto_v8_strict_20261003 import spec as v8spec

    excluded: Dict[str, List[int]] = dict(v8spec.excluded_seeds())
    excluded.update(domain_prefixes(NEWER_DOMAINS))
    scanned = scan_artifacts(skip=OWN_OUTPUTS)
    missing = [name for name, row in scanned.items() if row["missing"]]
    for name, row in scanned.items():
        excluded[f"saved:{name}"] = row["seeds"]
    banks = {
        f"{REFBANK_DOMAIN}/{NAMESPACE}[0:{refbank_worlds}]": bank_seeds(
            REFBANK_DOMAIN, refbank_worlds
        ),
        f"{LONGH_DOMAIN}/{NAMESPACE}[0:{longh_worlds}]": bank_seeds(LONGH_DOMAIN, longh_worlds),
    }
    report = disjointness(banks, excluded)
    report["scan"] = {
        name: {
            "files": row["files"],
            "seeds": len(row["seeds"]),
            "missing": row["missing"],
            "skipped": len(row["skipped"]),
        }
        for name, row in scanned.items()
    }
    report["scan_missing_roots"] = missing
    report["scan_skipped_files"] = [f for row in scanned.values() for f in row["skipped"]]
    if missing and not allow_missing:
        report["disjoint"] = False
        report["refused"] = f"scan roots missing: {missing} (pass --allow-missing to accept)"
    report["excluded_seed_total"] = len({s for v in excluded.values() for s in v})
    report["recipe"] = "dev_screen.screen_seeds(count, domain, 'worlds') (uint32 sha256 prefix)"
    return report


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--refbank-worlds", type=int, default=150, help="bank prefix length")
    p.add_argument("--longh-worlds", type=int, default=40, help="bank prefix length")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    report = build_report(a.refbank_worlds, a.longh_worlds, a.allow_missing)
    with a.out.open("x") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    summary = {
        "disjoint": report["disjoint"],
        "excluded_seed_total": report["excluded_seed_total"],
        "scan": report["scan"],
        "overlaps": {k: v["overlaps"] for k, v in report["banks"].items()},
    }
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if report["disjoint"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
