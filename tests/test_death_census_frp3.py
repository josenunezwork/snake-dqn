"""Hermetic checks of the frp3 death-census fork (no episodes are played)."""

from __future__ import annotations

import numpy as np

from research.death_census_frp3_20261006 import census as c
from research.death_census_frp3_20261006 import compare, namespaces


def _traj(horizon: int, death_at: int | None) -> dict:
    alive = np.ones(horizon, bool)
    if death_at is not None:
        alive[death_at:] = False
    alive_pre = np.ones(horizon, bool)
    if death_at is not None:
        alive_pre[death_at + 1 :] = False
    mass = np.where(alive, 100 + np.arange(horizon) // 10, 0).astype(np.int64)
    zeros = np.zeros(horizon, np.int64)
    return {
        "alive_post": alive,
        "alive_pre": alive_pre,
        "mass_post": mass,
        "frames_since_food": zeros,
        "nearest_food": zeros + 3,
        "ate": zeros,
        "boosted": np.zeros(horizon, bool),
        "kills": zeros,
        "food_count": zeros + 5,
    }


def test_prefix_metrics_match_the_first_5000_frames() -> None:
    tr = _traj(c.HORIZON, death_at=7000)
    out = c.trajectory_metrics(tr, c.HORIZON)
    mass = tr["mass_post"][: c.PREFIX_FRAMES]
    assert out["mass_integral_prefix"] == float(mass.sum()) / c.PREFIX_FRAMES
    assert out["alive_at_prefix"] is True
    assert out["died_by_prefix"] is False
    assert out["died"] is True
    early = c.trajectory_metrics(_traj(c.HORIZON, death_at=1200), c.HORIZON)
    assert early["alive_at_prefix"] is False and early["died_by_prefix"] is True


def test_short_smoke_horizon_has_no_prefix_fields() -> None:
    out = c.trajectory_metrics(_traj(1200, None), 1200)
    assert "mass_integral_prefix" not in out


def test_constants_pin_the_served_checkpoint_and_fresh_domain() -> None:
    assert c.FRP3_SHA256.startswith("eec144bf")
    assert c.HORIZON == 10000 and c.PREFIX_FRAMES == 5000
    assert c.DOMAIN not in c.NEWER_DOMAINS and "apex-veto-v8-census-v1" in c.NEWER_DOMAINS
    assert c.CHECKPOINT_FRAMES[-1] == 10000
    frag = namespaces.campaign_fragment()["namespaces"]
    assert frag["domains"] == [c.DOMAIN, c.SMOKE_DOMAIN]


def test_real_runs_refuse_overrides() -> None:
    args = c.parse_args(["run", "--arm", "frp3", "--shard", "1", "--worlds-per-mix", "3"])
    assert "smoke-only" in (c.run_refusal(args) or "")


def test_mass_bands_cover_lh1_c3_bands() -> None:
    assert compare.band_of(299) == "0-300"
    assert compare.band_of(300) == "300-500"
    assert compare.band_of(1499) == "1000-1500"
    assert compare.band_of(5000) == "1500-inf"
