#!/usr/bin/env python3
"""Build the two fan-out job files (reference bank, long horizon) at one commit.

* ``v8refbank-a``: wrapper ``apex-veto-v8-refbank-v1``, arms A (v7 lambda 4) and B
  (released v8 lambda 8), 3 mixes x worlds [0, 150) of the reference-bank domain, H5000, SIMD.
* ``v8longh-b``: wrapper ``apex-veto-v8-longh-v1`` (v8 only, SIMD, trajectories):
  H20000 on worlds [0, 20), H10000 on the disjoint worlds [20, 40) (more data up to 10k)
  and H10000 on worlds [0, 3) (exact-prefix determinism check against H20000), 3 mixes.
  Longest episodes first.

Usage::

    ./venv/bin/python -m research.v8_refbank_longh_20261003.make_jobs --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.runpod_fanout import jobgen, jobspec  # noqa: E402

MIXES = "frozen,scripted,mixed"
REFBANK_WORLDS = 150
LONGH_PARTS = ((20000, 0, 20), (10000, 20, 20), (10000, 0, 3))  # (horizon, start, worlds)


def _args(**kw: Any) -> argparse.Namespace:
    base = dict(
        mixes=MIXES,
        domain=None,
        namespace="worlds",
        engine="simd",
        world_start=0,
        out=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def refbank_job(commit: str) -> Dict[str, Any]:
    return jobgen.build_job(
        _args(
            job_id="v8refbank-a",
            wrapper="apex-veto-v8-refbank-v1",
            arms="A,B",
            worlds=REFBANK_WORLDS,
            horizon="5000",
            commit=commit,
            max_wall_minutes=240,
            purpose="Tier-1 diagnostic: v8 reference bank (v8 vs v7 paired, H5000, 3 mixes, "
            "150 worlds/mix) for variance/skew planning; non-authoritative",
        )
    )


def longh_job(commit: str) -> Dict[str, Any]:
    episodes: List[Dict[str, Any]] = []
    job = None
    for horizon, start, worlds in LONGH_PARTS:
        job = jobgen.build_job(
            _args(
                job_id="v8longh-b",
                wrapper="apex-veto-v8-longh-v1",
                arms="B",
                worlds=worlds,
                world_start=start,
                horizon=str(horizon),
                commit=commit,
                max_wall_minutes=150,
                purpose="Tier-1 diagnostic: v8 long horizon (H10000/H20000, 3 mixes) growth "
                "plateau and late failure modes; non-authoritative",
            )
        )
        episodes.extend(job["episodes"])
    assert job is not None
    job["episodes"] = episodes
    job["checkpoints"] = sorted(
        {s for e in episodes for s in e["roster_member_sha256s"] if s in jobspec.load_allowlist()}
        | {jobgen.HERO_SHA256}
    )
    return job


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--commit", default="HEAD")
    a = p.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for job in (refbank_job(a.commit), longh_job(a.commit)):
        jobspec.validate_job(job, jobspec.load_policy(), jobspec.load_allowlist())
        dest = a.out_dir / f"{job['job_id']}-{job['repo_commit'][:7]}.json"
        with dest.open("x") as fh:
            json.dump(job, fh, indent=1)
            fh.write("\n")
        print(dest, json.dumps(jobspec.summarize_job(job)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
