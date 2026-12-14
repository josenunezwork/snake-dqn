"""Game-v3 replay bank and ladder data for the web app's v3 pages.

Live v3 inference does not fit the Mac's 24 fps budget on one thread (24-snake tick:
r3dqs about 47 ms, an M net like mdp1b/mfx2a about 139 ms, against 41.67 ms), so the
v3 pages play precomputed CPU rollouts written by ``tools/media/record_v3_replay.py``.
This module only reads those files; it imports no torch or simulator code. The bank
directory comes from ``SNAKE_V3_REPLAY_DIR``; without it the v3 routes report an
empty bank.
"""

from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

SCHEMA = "v3-web-replay/1"
SUFFIX = ".json.gz"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")

# docs/FINDINGS.md. Rungs: the six checkpoints of the v3 ladder. Steps: the paired
# result that promoted each rung (different tests and units, so each step names its
# own; ranges are 95% paired world-bootstrap).
_RUNGS = [
    {"key": "plateau", "label": "plateau", "run": "rwac5-a-005:u7868"},
    {"key": "g1", "label": "g1", "run": "g1a-002:u9075"},
    {"key": "run3", "label": "run 3", "run": "schc1t01-039:u12075"},
    {"key": "r3dqs", "label": "r3dqs", "run": "r3dqs1t01-034:u13684"},
    {"key": "mdp1b", "label": "mdp1b", "run": "mdp1b1t01-015:u6344"},
    {"key": "mfx2a", "label": "mfx2a", "run": "mfx2a1t03-005:u7434"},
]
_STEPS = [
    {
        "to": "g1",
        "vs": "plateau",
        "delta": 2.45,
        "lo": 1.10,
        "hi": 3.66,
        "unit": "pp",
        "test": "fixed-opponent test v2, 48 worlds × 6,000 ticks (2026-12-06)",
        "shares": [47.42, 49.87],
    },
    {
        "to": "run3",
        "vs": "g1",
        "delta": 1.63,
        "lo": 0.52,
        "hi": 2.76,
        "unit": "pp",
        "test": "fixed-opponent test v2, 48 worlds × 6,000 ticks (2026-12-06)",
        "shares": [49.87, 51.49],
    },
    {
        "to": "r3dqs",
        "vs": "run3",
        "delta": 5.15,
        "lo": 4.37,
        "hi": 5.93,
        "unit": "pp",
        "test": "head-to-head 12 v 12, 128 worlds × 6,000 ticks (2026-12-08); "
        "r3dqs holds 52.57% of the mass",
        "shares": [47.43, 52.57],
    },
    {
        "to": "mdp1b",
        "vs": "r3dqs",
        "delta": 1.11,
        "lo": 0.67,
        "hi": 1.57,
        "unit": "pp",
        "test": "head-to-head 12 v 12, 128 worlds × 6,000 ticks (2026-12-10); "
        "mdp1b holds 50.56% of the mass, just under the 50.6% bar",
        "shares": [49.44, 50.56],
    },
    {
        "to": "mfx2a",
        "vs": "r3dqs",
        "delta": 0.182,
        "lo": 0.126,
        "hi": 0.237,
        "unit": "share/seat",
        "test": "intruder v2 long leg, seat-paired, 128 worlds × 27,000 ticks "
        "(2026-12-13); share per seat mfx2a 1.965 vs r3dqs 1.782 vs mdp1b 1.717; "
        "dense leg (r=300) +0.150 [+0.077, +0.218]",
        "shares": [1.782, 1.965],
    },
]
_NOTE = (
    "The first four steps show paired gains in window share of mass (percentage "
    "points); r3dqs also passed the held-out check against a frozen pool (+1.19 pp "
    "[+0.54, +1.83] over run 3), and the 4.9M-parameter M net mdp1b narrowly beat "
    "r3dqs head to head (+1.11 pp). mfx2a — mdp1b trained further in a mixed field "
    "of frozen r3dqs/run 3 S nets and scripted bots — is featured on Watch v3 by "
    "owner decision (2026-12-13) after topping the seat-paired intruder v2 test in "
    "share of mass per seat (1.965 vs r3dqs 1.782 and mdp1b 1.717 on the 27,000-tick "
    "long leg, +0.182 [+0.126, +0.237] over r3dqs; dense r=300 leg +0.150 [+0.077, "
    "+0.218]), plotted on its own share/seat axis."
)


def ladder() -> dict[str, Any]:
    """Return the ladder rungs and promotion steps (numbers from docs/FINDINGS.md)."""
    return {"rungs": _RUNGS, "steps": _STEPS, "note": _NOTE, "source": "docs/FINDINGS.md"}


class ReplayBank:
    """A directory of ``*.json.gz`` v3 replays; headers are read once and cached."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._cache: dict[str, tuple[float, dict[str, Any] | None]] = {}

    def _summary(self, path: Path) -> dict[str, Any] | None:
        mtime = path.stat().st_mtime
        hit = self._cache.get(path.name)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                doc = json.load(fh)
            ok = doc.get("schema") == SCHEMA and isinstance(doc.get("frames"), list)
        except (OSError, ValueError, EOFError):
            ok = False
        summary = None
        if ok:
            summary = {
                "id": path.name[: -len(SUFFIX)],
                "field": doc.get("field"),
                "seed": doc.get("seed"),
                "ticks": len(doc["frames"]),
                "warmup_ticks": doc.get("warmup_ticks"),
                "fps": doc.get("fps", 24),
                "groups": doc.get("groups", []),
                "bytes": path.stat().st_size,
            }
        self._cache[path.name] = (mtime, summary)
        return summary

    def list(self) -> list[dict[str, Any]]:
        """Valid replays in the bank, sorted by id."""
        if self.root is None or not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.glob("*" + SUFFIX)):
            if _ID_RE.match(path.name[: -len(SUFFIX)]):
                s = self._summary(path)
                if s is not None:
                    out.append(s)
        return out

    def path(self, replay_id: str) -> Path:
        """Path of a valid replay; ``KeyError`` for unknown, unsafe or broken ids."""
        if self.root is None or not _ID_RE.match(replay_id):
            raise KeyError(replay_id)
        path = self.root / (replay_id + SUFFIX)
        if not path.is_file() or self._summary(path) is None:
            raise KeyError(replay_id)
        return path


def _bank_from_env() -> ReplayBank:
    raw = os.environ.get("SNAKE_V3_REPLAY_DIR")
    return ReplayBank(Path(raw) if raw else None)


BANK = _bank_from_env()
router = APIRouter(prefix="/api/v3")


@router.get("/replays")
async def list_replays() -> dict[str, Any]:
    """List the v3 replay bank."""
    return {"replays": BANK.list(), "configured": BANK.root is not None}


@router.get("/replays/{replay_id}")
async def get_replay(replay_id: str) -> Response:
    """Send one replay as gzip-encoded JSON (the browser inflates it)."""
    try:
        path = BANK.path(replay_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown replay") from None
    return Response(
        content=path.read_bytes(),
        media_type="application/json",
        headers={"Content-Encoding": "gzip", "Cache-Control": "public, max-age=3600"},
    )


@router.get("/ladder")
async def get_ladder() -> dict[str, Any]:
    """Ladder rungs and promotion steps for the ladder chart."""
    return ladder()
