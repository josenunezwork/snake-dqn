#!/usr/bin/env python3
"""Freeze the ``open_entry`` points (amendment A2) into ``open_entry_points.json``.

Read-only on its inputs. It was run once, before ``plan``, on the outputs of a read-only
diagnostic (``/private/tmp/claude-501/vision-check``: ``open_entry.json`` from
``open_entry.py``, the per-decision rows of ``death_windows.json`` from ``death_windows.py``,
and the long same-seed re-captures ``L_*.pkl`` from ``rerun_long.py``) and on the v8 death
census. The diagnostic inputs live in a temporary directory, so the frozen JSON (sha256
pinned in ``probe.OPEN_ENTRY_SHA256``) is the record; this script documents how it was made
and re-checks every point against the census.

A death's **last open moment** is the last decision at which some masked-legal move reached
open space: a v7-style tail-aware post-move area at v8's own area cap
``max(1, min(max(32, 2 L), 4096, open cells))``. Its decision frame is
``b = F - before_death`` (census decision frames are ``1 .. F`` without gaps; checked).

Classes (README section 3): ``decisive`` (the hero's move reached a region smaller than
1.5 times its fatal length while another move reached open space; the diagnostic's ``L`` is
the census fatal length), ``control`` (the hero's move reached open
space), ``other`` (neither), and ``censored`` (no open move within the captured decisions).

usage: build_open_entry.py [--diagnostic DIR] [--census-root DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.death_census_v8_20261003 import census  # noqa: E402

SCHEMA = "oracle-rescue-open-entry/v1"
DIAGNOSTIC = Path("/private/tmp/claude-501/vision-check")
CENSUS_ROOT = Path(
    "/Users/josenunez/Projects/ml/snake-dqn-artifacts/death-census-v8-20261003/run-v1"
)
OUT = Path(__file__).resolve().parent / "open_entry_points.json"
DECISIVE_FACTOR = 1.5
NUM_DIRECTIONS = 3
RECORD_FIELDS = ("base", "final", "mask", "length", "v2_counts", "q")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(areas: List[int], final: int, cap: int, length: int) -> Dict[str, Any]:
    """Open moves, the hero's area and the class of one last-open-moment decision."""
    chosen = int(areas[final])
    open_actions = [a for a in range(6) if a != final and int(areas[a]) >= cap]
    chosen_open = chosen >= cap
    if chosen_open:
        cls = "control"
    elif open_actions and chosen < DECISIVE_FACTOR * length:
        cls = "decisive"
    else:
        cls = "other"
    return {
        "chosen_area": chosen,
        "chosen_open": bool(chosen_open),
        "open_actions": open_actions,
        "class": cls,
        "final_mode": "boost" if final >= NUM_DIRECTIONS else "normal",
        "open_action_modes": {
            str(a): ("boost" if a >= NUM_DIRECTIONS else "normal") for a in open_actions
        },
        "open_only_in_other_mode": bool(open_actions)
        and all((a >= NUM_DIRECTIONS) != (final >= NUM_DIRECTIONS) for a in open_actions),
    }


def decision_from_window_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "frame": int(row["frame"]),
        "base": int(row["base"]),
        "final": int(row["final"]),
        "mask": [bool(x) for x in row["mask"]],
        "length": int(row["L"]),
        "v2_counts": [int(x) for x in row["v2_counts"]],
        "q": [float(np.float32(x)) for x in row["q"]],
    }


def decision_from_snap(snap: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "frame": int(snap["frame"]),
        "base": int(snap["base"]),
        "final": int(snap["final"]),
        "mask": [bool(x) for x in np.asarray(snap["mask"]).tolist()],
        "length": int(snap["length"]),
        "v2_counts": [int(x) for x in np.asarray(snap["v2_counts"]).tolist()],
        "q": [float(np.float32(x)) for x in np.asarray(snap["q"], dtype=np.float32).tolist()],
    }


def census_deaths(root: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for shard in sorted(Path(root).glob("shard-*")):
        for entry in json.loads((shard / "episodes.json").read_text()):
            if not entry["died"]:
                continue
            ident = f"{entry['mix']}-{int(entry['world_seed'])}"
            out[ident] = {"shard": shard.name, "entry": entry}
    return out


def census_series(root: Path, shard: str, ident: str) -> Dict[str, np.ndarray]:
    with np.load(Path(root) / shard / "trajectories" / f"{ident}.npz") as data:
        return {k: data[k] for k in data.files if k.startswith("dec_")}


def census_window(root: Path, shard: str, ident: str) -> Dict[int, Dict[str, Any]]:
    with np.load(Path(root) / shard / "windows" / f"{ident}.npz") as data:
        snaps = census.unpack_census_window({k: data[k] for k in data.files})
    return {int(s["frame"]): decision_from_snap(s) for s in snaps}


def check_against_census(
    point: Mapping[str, Any], series: Mapping[str, np.ndarray], window: Mapping[int, Any]
) -> List[str]:
    """Problems of one frozen point against the census (empty: it matches)."""
    problems: List[str] = []
    b = int(point["frame"])
    frames = np.asarray(series["dec_frame"])
    if not np.array_equal(frames, np.arange(1, frames.size + 1)):
        problems.append("census decision frames are not 1..F")
        return problems
    if not 2 <= b <= frames.size:
        problems.append(f"frame {b} outside 2..{frames.size}")
        return problems
    i = b - 1
    record = point["decision"]
    if bool(series["dec_changed"][i]) != (record["final"] != record["base"]):
        problems.append("census 'changed' flag")
    if bool(series["dec_boost"][i]) != (record["final"] >= NUM_DIRECTIONS):
        problems.append("census 'boost' flag")
    if b in window:
        for field in RECORD_FIELDS:
            if window[b][field] != record[field]:
                problems.append(f"census window {field}")
    return problems


def build(diagnostic: Path, census_root: Path) -> Dict[str, Any]:
    records = json.loads((diagnostic / "open_entry.json").read_text())
    windows = {d["id"]: d for d in json.loads((diagnostic / "death_windows.json").read_text())}
    rings: Dict[str, List[Dict[str, Any]]] = {}
    ring_sources: Dict[str, str] = {}
    for path in sorted(glob.glob(str(diagnostic / "L_*.pkl"))):
        with open(path, "rb") as stream:
            data = pickle.load(stream)  # the diagnostic's own output (local, read only)
        for env in data["envs"]:
            if env["ring"]:
                ident = f"{data['mix']}-{int(env['seed'])}"
                rings[ident] = list(env["ring"])
                ring_sources[ident] = Path(path).name
    deaths = census_deaths(census_root)
    if sorted(r["id"] for r in records) != sorted(deaths):
        raise SystemExit("open_entry.json does not cover exactly the census deaths")
    out: List[Dict[str, Any]] = []
    problems: Dict[str, List[str]] = {}
    for rec in sorted(records, key=lambda r: r["id"]):
        ident = rec["id"]
        mix, seed = ident.rsplit("-", 1)
        shard = deaths[ident]["shard"]
        series = census_series(census_root, shard, ident)
        fatal_frame = int(series["dec_frame"][-1])
        row: Dict[str, Any] = {
            "id": ident,
            "key": f"fatal-{mix}-{int(seed)}",
            "mix": mix,
            "world_seed": int(seed),
            "census_shard": shard,
            "F": fatal_frame,
            "type": rec["type"],
            "fatal_length": int(rec["L"]),
            "src": rec["src"],
            "captured_decisions": int(rec["n"]),
        }
        if rec.get("censored"):
            row.update({"censored": True, "class": "censored"})
            out.append(row)
            continue
        before = int(rec["before_death"])
        b = fatal_frame - before
        t = int(rec["n"]) - 1 - before
        window = census_window(census_root, shard, ident)
        if rec["src"] == "window":
            source_row = windows[ident]["rows"][t]
            decision = decision_from_window_row(source_row)
            if list(source_row["areas"]) != list(rec["areas"]) or int(source_row["v7cap"]) != int(
                rec["cap"]
            ):
                problems.setdefault(ident, []).append("window row areas/cap differ")
        else:
            decision = decision_from_snap(rings[ident][t])
            row["ring_source"] = ring_sources[ident]
            # The re-capture (1 torch thread) must equal the census (2 threads) bit for bit
            # wherever both recorded the decision (the census death window).
            overlap = [decision_from_snap(r) for r in rings[ident] if int(r["frame"]) in window]
            row["ring_overlap_checked"] = len(overlap)
            if not overlap or any(o != window[o["frame"]] for o in overlap):
                problems.setdefault(ident, []).append("re-capture differs from the census window")
        if decision.pop("frame") != b:
            problems.setdefault(ident, []).append(f"source frame differs from F - before = {b}")
        if decision["final"] != int(rec["final"]):
            problems.setdefault(ident, []).append("final action differs from open_entry.json")
        areas = [int(a) for a in rec["areas"]]
        if [a != -1 for a in areas] != decision["mask"]:
            problems.setdefault(ident, []).append("mask differs from the area row")
        row.update(
            {
                "censored": False,
                "frame": b,
                "before_death": before,
                "decision": decision,
                "areas": areas,
                "cap": int(rec["cap"]),
                "length_at_b": decision["length"],
                **classify(areas, decision["final"], int(rec["cap"]), int(rec["L"])),
                "diagnostic": {
                    "alt_open": bool(rec["alt_open"]),
                    "alt_open_same_mode": bool(rec["alt_open_same_mode"]),
                    "chosen_open": bool(rec["chosen_open"]),
                    "chosen_area": int(rec["chosen_area"]),
                    "fatal_length": int(rec["L"]),
                },
            }
        )
        row["in_census_window"] = b in window
        found = check_against_census(row, series, window)
        if found:
            problems.setdefault(ident, []).extend(found)
        out.append(row)
    if problems:
        raise SystemExit(f"open-entry points do not match their sources: {problems}")
    counts: Dict[str, int] = {}
    for row in out:
        counts[row["class"]] = counts.get(row["class"], 0) + 1
    sources = {"open_entry.json": sha256_file(diagnostic / "open_entry.json")}
    sources["death_windows.json"] = sha256_file(diagnostic / "death_windows.json")
    for name in sorted(set(ring_sources.values())):
        sources[name] = sha256_file(diagnostic / name)
    return {
        "schema_version": SCHEMA,
        "census_domain": "apex-veto-v8-census-v1",
        "census_root": str(census_root),
        "definition": (
            "last decision at which some masked-legal move reached a v7-style tail-aware "
            "post-move area >= v8's area cap max(1, min(max(32, 2L), 4096, open cells)); "
            "decisive: hero area < 1.5 x fatal length while another move reached the cap; "
            "control: hero "
            "area at the cap; other: neither; censored: no open move in the captured decisions"
        ),
        "decisive_factor": DECISIVE_FACTOR,
        "counts": dict(sorted(counts.items())),
        "sources_sha256": sources,
        "deaths": out,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--diagnostic", type=Path, default=DIAGNOSTIC)
    parser.add_argument("--census-root", type=Path, default=CENSUS_ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"refusing: {args.out} exists (create-only)", file=sys.stderr)
        return 2
    frozen = build(args.diagnostic, args.census_root)
    text = json.dumps(frozen, sort_keys=True, indent=1, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(json.dumps({"out": str(args.out), "sha256": sha256_file(args.out), **frozen["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
