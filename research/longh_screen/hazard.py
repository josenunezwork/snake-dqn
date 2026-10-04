"""Big-body hazard tables for LH-1's C3 rule (pure; no torch, no episodes).

A hazard table counts, for one hero episode, the frames at risk ("exposure") and the deaths
per (mass band, time window) cell:

* **mass band** of the hero's mass *at risk*, i.e. its mass before the frame's transition
  (the post-transition mass of the previous frame). A death is booked in the band of the
  mass the hero had when the fatal frame began, so exposure and the death share a cell.
* **time window** of the 1-based frame number: ``pre`` = frames ``1..split`` and ``post`` =
  frames ``split+1..horizon`` (LH-1: ``split = 5000``, "before / after frame 5000").

Bands are ``[0, 300)``, ``[300, 500)``, ``[500, 1000)``, ``[1000, 1500)`` and ``[1500, inf)``.
C3 uses the three bands at mass >= 500 (memo B); the ``300-500`` band exists so the
calibration's pre-declared fallback (C3 at mass >= 300 when deaths at >= 500 are too few)
can be computed from the same records.

The LH-1 recorder (:mod:`research.longh_screen.recorder`) fills tables exactly, frame by
frame. :func:`table_from_mass_samples` rebuilds an approximate table from saved records that
only kept the hero's mass every ``stride`` frames (the growth-ceiling study's ``mass_every``):
each ``stride``-frame interval is booked in the band of the mass at its start.
"""

from __future__ import annotations

from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

MASS_BAND_EDGES: Tuple[int, ...] = (0, 300, 500, 1000, 1500)
BANDS: Tuple[str, ...] = ("0-300", "300-500", "500-1000", "1000-1500", "1500+")
C3_BANDS: Tuple[str, ...] = ("500-1000", "1000-1500", "1500+")
C3_FALLBACK_BANDS: Tuple[str, ...] = ("300-500",) + C3_BANDS
WINDOWS: Tuple[str, ...] = ("pre", "post")
DEFAULT_SPLIT = 5000

Table = Dict[str, Dict[str, Dict[str, int]]]
Stratum = Tuple[int, int, int, int]


def band_of(mass: float) -> str:
    """The band label of a hero mass (negative masses are refused)."""
    if mass < 0:
        raise ValueError(f"mass must be >= 0, got {mass}")
    label = BANDS[0]
    for edge, name in zip(MASS_BAND_EDGES, BANDS):
        if mass >= edge:
            label = name
    return label


def window_of(frame: int, split: int = DEFAULT_SPLIT) -> str:
    """``pre`` for 1-based frames ``1..split``, ``post`` after."""
    if frame < 1:
        raise ValueError(f"frames are 1-based, got {frame}")
    return "pre" if frame <= split else "post"


def empty_table() -> Table:
    return {
        "exposure": {band: {w: 0 for w in WINDOWS} for band in BANDS},
        "deaths": {band: {w: 0 for w in WINDOWS} for band in BANDS},
    }


def validate_table(table: Any, *, exact: bool = True) -> List[str]:
    """Problems with a hazard table's shape and values (empty = valid).

    ``exact`` (recorder tables) also requires every death cell to have exposure;
    :func:`table_from_mass_samples` tables may book a death in a cell without it.
    """
    problems: List[str] = []
    if not isinstance(table, Mapping) or set(table) != {"exposure", "deaths"}:
        return ["table keys must be exactly {'exposure', 'deaths'}"]
    total_deaths = 0
    for part in ("exposure", "deaths"):
        cells = table[part]
        if not isinstance(cells, Mapping) or set(cells) != set(BANDS):
            problems.append(f"{part} bands must be exactly {BANDS}")
            continue
        for band in BANDS:
            row = cells[band]
            if not isinstance(row, Mapping) or set(row) != set(WINDOWS):
                problems.append(f"{part}[{band}] windows must be exactly {WINDOWS}")
                continue
            for window in WINDOWS:
                value = row[window]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    problems.append(f"{part}[{band}][{window}] must be an int >= 0")
                elif part == "deaths":
                    total_deaths += value
                    if exact and value and not table["exposure"].get(band, {}).get(window):
                        problems.append(f"death without exposure in {band}/{window}")
    if total_deaths > 1:
        problems.append("a terminal hero dies at most once")
    return problems


def table_from_mass_samples(
    mass_every: Sequence[int],
    stride: int,
    death_frame_index: Optional[int],
    death_mass: Optional[int],
    *,
    split: int = DEFAULT_SPLIT,
    initial_mass: int = 1,
) -> Table:
    """Approximate hazard table from ``stride``-frame mass samples (saved H5000 records).

    ``mass_every[i]`` is the hero's mass after 0-based frame ``stride * (i + 1) - 1`` (0
    when dead), as the growth-ceiling records store it. Interval ``i`` covers 0-based
    frames ``[stride*i, stride*(i+1))`` and is booked in the band of the mass at its start
    (``mass_every[i-1]``; ``initial_mass`` for the first interval). The death at 0-based
    frame ``death_frame_index`` ends the exposure after that frame (it counts as at risk)
    and is booked in ``death_mass``'s band (the last alive mass). This reproduces the
    Tier-0 probe that produced the T/G/N rate ratios 2.13 / 3.28 / 1.34.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if (death_frame_index is None) != (death_mass is None):
        raise ValueError("death_frame_index and death_mass go together")
    table = empty_table()
    previous = int(initial_mass)
    for index, sample in enumerate(mass_every):
        start = index * stride  # 0-based first frame of the interval
        if death_frame_index is not None and death_frame_index < start:
            break
        frames = stride
        if death_frame_index is not None and death_frame_index < start + stride:
            frames = death_frame_index + 1 - start
        band = band_of(previous)
        pre = max(0, min(start + frames, split) - start)
        table["exposure"][band]["pre"] += pre
        table["exposure"][band]["post"] += frames - pre
        previous = int(sample)
    if death_frame_index is not None:
        assert death_mass is not None
        # Booked in the death mass's band even when the sampled interval started in a
        # lower band (growth inside the interval): the cell may then lack exposure, and
        # the MH estimator drops it, exactly as the Tier-0 probe did.
        table["deaths"][band_of(death_mass)][window_of(death_frame_index + 1, split)] += 1
    return table


def paired_strata(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    bands: Sequence[str] = C3_BANDS,
    windows: Sequence[str] = WINDOWS,
    *,
    collapse_bands: bool = False,
) -> List[Stratum]:
    """One world's ``(events_c, exposure_c, events_b, exposure_b)`` rows, one per cell.

    ``collapse_bands=True`` sums the listed bands into one cell per window (a single
    ``mass >= threshold`` band).
    """
    unknown = [band for band in bands if band not in BANDS]
    if unknown or not bands:
        raise ValueError(f"unknown or empty bands {list(bands)}")
    groups = [list(bands)] if collapse_bands else [[band] for band in bands]
    rows: List[Stratum] = []
    for group in groups:
        for window in windows:
            rows.append(
                (
                    sum(int(candidate["deaths"][b][window]) for b in group),
                    sum(int(candidate["exposure"][b][window]) for b in group),
                    sum(int(baseline["deaths"][b][window]) for b in group),
                    sum(int(baseline["exposure"][b][window]) for b in group),
                )
            )
    return rows


def c3_clusters(
    pairs: Mapping[Hashable, Tuple[Mapping[str, Any], Mapping[str, Any]]],
    bands: Sequence[str] = C3_BANDS,
    windows: Sequence[str] = WINDOWS,
    *,
    collapse_bands: bool = False,
) -> Tuple[List[Hashable], List[List[Stratum]]]:
    """Per-world strata (clusters) for the MH rate ratio and its cluster bootstrap.

    ``pairs[world] = (candidate_table, baseline_table)``; worlds are taken in sorted key
    order so the bootstrap is reproducible.
    """
    keys = sorted(pairs, key=repr)
    clusters = [
        paired_strata(pairs[key][0], pairs[key][1], bands, windows, collapse_bands=collapse_bands)
        for key in keys
    ]
    return keys, clusters


def sum_tables(tables: Sequence[Mapping[str, Any]]) -> Table:
    out = empty_table()
    for table in tables:
        for part in ("exposure", "deaths"):
            for band in BANDS:
                for window in WINDOWS:
                    out[part][band][window] += int(table[part][band][window])
    return out


def rates_per_1000(table: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Deaths per 1000 frames at risk per band and window (``None`` without exposure)."""
    out: Dict[str, Dict[str, Any]] = {}
    for band in BANDS:
        out[band] = {}
        for window in WINDOWS:
            exposure = int(table["exposure"][band][window])
            deaths = int(table["deaths"][band][window])
            out[band][window] = {
                "exposure": exposure,
                "deaths": deaths,
                "rate_per_1000": (1000.0 * deaths / exposure) if exposure else None,
            }
    return out
