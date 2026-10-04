"""Back-test of LH-1's C1 and C3 on the saved growth-ceiling records (Tier-0, read-only).

The growth-ceiling study (``research/growth_ceiling_20261003``, run-v1, H5000 SIMD, 20 paired
worlds per mix) is LH-1's positive-control evidence: its food-first (T) and greedy (G) arms
pass the existing H5000 check yet die more once the body is large. This module turns its
episode files into a compact fixture (``tests/fixtures/lh1_growth_ceiling_hazard_v1.json``)
and recomputes, per arm vs the released hero ``H``:

* C1: the governance H5000 check (``stratified_mean_of_means`` at 90%) on ``mass_integral``;
* C3: the Mantel-Haenszel death-rate ratio at mass >= 500 from
  :func:`research.longh_screen.hazard.table_from_mass_samples` (50-frame samples).

Two stratifications are reported. ``world`` (the >= 500 bands collapsed into one) is the
Tier-0 probe that produced the decision memo's T/G/N figures 2.13 / 3.28 / 1.34; ``world x
band x window`` is C3 as LH-1 specifies it (on H5000 data only the ``pre`` window exists).
Both block T and G and clear N.

Usage::

  ./venv/bin/python -m research.longh_screen.backtest            # print the back-test
  ./venv/bin/python -m research.longh_screen.backtest --write-fixture PATH
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from research.longh_screen import hazard

ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
GROWTH_EPISODES = (
    ARTIFACTS / "growth-ceiling-20261003" / "run-v1" / "episodes" / "growth-ceiling-v1__h5000__simd"
)
FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "lh1_growth_ceiling_hazard_v1.json"
)
FIXTURE_SCHEMA = "lh1-growth-ceiling-hazard-fixture/v1"
STRIDE = 50
HORIZON = 5000
REFERENCE_ARM = "H"
MIXES = ("frozen", "scripted", "mixed")


def build_fixture(episodes_dir: Path = GROWTH_EPISODES) -> Dict[str, Any]:
    """Compact per-episode fields plus a manifest of the source files' sha256s."""
    files = sorted(Path(episodes_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no growth-ceiling episodes under {episodes_dir}")
    manifest = hashlib.sha256()
    episodes: List[Dict[str, Any]] = []
    for path in files:
        data = path.read_bytes()
        manifest.update(f"{path.name}:{hashlib.sha256(data).hexdigest()}\n".encode())
        entry = json.loads(data)
        metrics = entry["metrics"]
        died = bool(metrics["died"])
        death = metrics["death_frame_index"] if died else None
        samples = list(metrics["mass_every"])
        if died:  # samples after the death are 0 and never read
            samples = samples[: int(death) // STRIDE + 1]
        episodes.append(
            {
                "arm": entry["arm"],
                "mix": entry["mix"],
                "world_seed": int(entry["world_seed"]),
                "mass_integral": float(entry["record"]["mass_integral"]),
                "died": died,
                "death_frame_index": death,
                "death_mass": int(metrics["final_alive_mass"]) if died else None,
                "mass_every": samples,
            }
        )
    return {
        "schema": FIXTURE_SCHEMA,
        "source": str(episodes_dir),
        "source_files": len(files),
        "source_manifest_sha256": manifest.hexdigest(),
        "stride": STRIDE,
        "horizon": HORIZON,
        "episodes": episodes,
    }


def tables(fixture: Mapping[str, Any]) -> Dict[tuple, Dict[str, Any]]:
    out = {}
    for ep in fixture["episodes"]:
        out[(ep["arm"], ep["mix"], ep["world_seed"])] = {
            "mass_integral": ep["mass_integral"],
            "table": hazard.table_from_mass_samples(
                ep["mass_every"],
                int(fixture["stride"]),
                ep["death_frame_index"],
                ep["death_mass"],
            ),
        }
    return out


def backtest(fixture: Mapping[str, Any], arms: Sequence[str] = ("T", "G", "N")) -> Dict[str, Any]:
    """C1 and both C3 stratifications for each arm vs ``H`` (pure)."""
    from src.evaluation.screen_stats import mh_rate_ratio, stratified_mean_of_means

    data = tables(fixture)
    out: Dict[str, Any] = {}
    for arm in arms:
        keys = sorted((mix, seed) for (a, mix, seed) in data if a == arm)
        deltas = {
            mix: [
                data[(arm, m, s)]["mass_integral"] - data[(REFERENCE_ARM, m, s)]["mass_integral"]
                for m, s in keys
                if m == mix
            ]
            for mix in MIXES
        }
        pairs = {
            key: (data[(arm, *key)]["table"], data[(REFERENCE_ARM, *key)]["table"]) for key in keys
        }
        row: Dict[str, Any] = {"c1": stratified_mean_of_means(deltas, confidence=0.90)}
        for name, collapse in (("world", True), ("world_band_window", False)):
            _keys, clusters = hazard.c3_clusters(pairs, collapse_bands=collapse)
            row[f"c3_{name}"] = mh_rate_ratio([r for rows in clusters for r in rows])
        out[arm] = row
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-fixture", type=Path, default=None)
    args = parser.parse_args(argv)
    fixture = build_fixture()
    if args.write_fixture is not None:
        with args.write_fixture.open("x", encoding="utf-8") as stream:
            json.dump(fixture, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
    for arm, row in backtest(fixture).items():
        c1 = row["c1"]
        print(
            json.dumps(
                {
                    "arm": arm,
                    "c1_mean": round(c1["mean_of_means"], 2),
                    "c1_ci90": [round(x, 2) for x in c1["ci"]],
                    "c1_upper_below_zero": c1["upper_below_zero"],
                    "c1_flags": c1["strata_upper_below_zero"],
                    **{
                        f"c3_{name}": [
                            round(row[f"c3_{name}"]["rate_ratio"], 3),
                            [round(x, 3) for x in row[f"c3_{name}"]["ci"]],
                        ]
                        for name in ("world", "world_band_window")
                    },
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
