"""Tests for the v8 reference-bank / long-horizon RunPod wrappers and analysis (no network)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest

from research.runpod_fanout import episode as episode_mod
from research.runpod_fanout import jobgen, jobspec
from research.runpod_fanout.wrappers import (
    HERO_SHA256,
    LONGH_DOMAIN,
    REFBANK_DOMAIN,
    WRAPPERS,
)
from research.v8_refbank_longh_20261003 import analyze, preflight

REFBANK = "apex-veto-v8-refbank-v1"
LONGH = "apex-veto-v8-longh-v1"
RANDOM = "ae30b423bef16f0cf99eae0322b6f19cf1eb1f24d2cf4c8c207a7551ffc045e4"
GREEDY = "e1202f168b09b1b5ca94dbdcfafb511206595f834b9af8110afaee06de78dd41"
CKPT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")


def policy():
    return jobspec.load_policy()


def ep(wrapper, arm="B", horizon=5000, engine="simd", seed=11):
    return {
        "wrapper": wrapper,
        "arm": arm,
        "mix": "scripted",
        "world_seed": seed,
        "world_index": 0,
        "horizon": horizon,
        "engine": engine,
        "roster_member_sha256s": [GREEDY, RANDOM, GREEDY, RANDOM, GREEDY],
    }


def job(episodes):
    return {
        "schema": jobspec.JOB_SCHEMA,
        "job_id": "unit-job",
        "tier": "tier1",
        "purpose": "unit test",
        "repo_commit": "0" * 40,
        "max_wall_minutes": 30,
        "checkpoints": [HERO_SHA256],
        "episodes": episodes,
    }


def validate(episodes):
    return jobspec.validate_job(job(episodes), policy(), jobspec.load_allowlist())


# ---------------------------------------------------------------- registry and guard


def test_new_wrappers_registered_tier1_and_mirror_v8_screen_arms():
    screen = WRAPPERS["apex-veto-v8-screen-v1"]["simd"]
    assert WRAPPERS[REFBANK]["simd"] == {"A": screen["A"], "B": screen["B"]}
    assert WRAPPERS[REFBANK]["simd"]["B"] == ("v8", 8.0, 4.0)
    assert WRAPPERS[REFBANK]["simd"]["A"] == ("v7", 4.0, None)
    assert WRAPPERS[LONGH]["simd"] == {"B": screen["B"]}
    for name in (REFBANK, LONGH):
        assert WRAPPERS[name]["tier"] == "tier1"
        assert jobspec.forbidden_fragment(name, policy()) is None
        assert WRAPPERS[name]["engines"] == ("simd",)
    assert REFBANK_DOMAIN != LONGH_DOMAIN
    # Original wrappers keep the defaults (no new keys).
    for name in ("apex-veto-v8-screen-v1", "apex-veto-v7-dev-v1"):
        assert not {"domain", "engines", "max_horizon", "trajectory_stride"} & set(WRAPPERS[name])


def test_horizon_limits_are_per_wrapper():
    validate([ep(LONGH, horizon=20000), ep(LONGH, horizon=10000)])
    validate([ep(REFBANK, "A"), ep(REFBANK, "B")])
    for bad in (
        ep(LONGH, horizon=20001),
        ep(REFBANK, horizon=5001),
        ep("apex-veto-v8-screen-v1", horizon=10000, engine="live"),
        ep("apex-veto-v8-screen-v1", horizon=10000),
    ):
        with pytest.raises(jobspec.JobError, match="horizon"):
            validate([bad])


def test_simd_only_wrappers_refuse_live():
    for bad in (ep(LONGH, engine="live"), ep(REFBANK, engine="live")):
        with pytest.raises(jobspec.JobError, match="does not run engine"):
            validate([bad])
    with pytest.raises(jobspec.JobError):
        validate([ep(LONGH, arm="A")])  # longh is v8 only


def _gen_args(tmp_path, **over):
    a = dict(
        job_id="unit-gen",
        wrapper=LONGH,
        arms="B",
        mixes="frozen,scripted,mixed",
        worlds=2,
        world_start=0,
        domain=None,
        namespace="worlds",
        horizon="10000,20000",
        engine="simd",
        commit="HEAD",
        max_wall_minutes=60,
        purpose="unit",
        out=tmp_path / "j.json",
    )
    a.update(over)
    return argparse.Namespace(**a)


def test_jobgen_uses_wrapper_domain_and_horizon_list(tmp_path):
    from research.apex_safety_20260926 import dev_screen as ds

    j = jobgen.build_job(_gen_args(tmp_path))
    jobspec.validate_job(j, policy(), jobspec.load_allowlist())
    seeds = ds.screen_seeds(2, LONGH_DOMAIN, "worlds")
    assert [e["horizon"] for e in j["episodes"]] == [10000] * 6 + [20000] * 6
    assert {e["world_seed"] for e in j["episodes"]} == set(seeds)
    assert {e["mix"] for e in j["episodes"]} == {"frozen", "scripted", "mixed"}
    # Rosters are the strict balanced rows of those seeds.
    rows = {(r["mix"], r["world_seed"]): r for r in ds._design_rows(seeds)}
    for e in j["episodes"]:
        row = rows[(e["mix"], e["world_seed"])]
        assert e["roster_member_sha256s"] == [s["member_sha256"] for s in row["slots"]]
    rb = jobgen.build_job(_gen_args(tmp_path, wrapper=REFBANK, arms="A,B", horizon="5000"))
    assert {e["world_seed"] for e in rb["episodes"]} == set(
        ds.screen_seeds(2, REFBANK_DOMAIN, "worlds")
    )
    # An explicit --domain still wins; the original wrappers keep their module DOMAIN.
    j2 = jobgen.build_job(_gen_args(tmp_path, domain="x-domain", horizon="5000"))
    assert {e["world_seed"] for e in j2["episodes"]} == set(ds.screen_seeds(2, "x-domain"))
    j3 = jobgen.build_job(
        _gen_args(tmp_path, wrapper="apex-veto-v8-screen-v1", arms="B", horizon="1000")
    )
    assert {e["world_seed"] for e in j3["episodes"]} == set(
        ds.screen_seeds(2, "apex-veto-v8-screen-v1")
    )


# ---------------------------------------------------------------- trajectory recorder


def _payload(frame, pre_alive, post_alive, mass_pre, mass_post, food=0, boost=False, kills=0):
    return {
        "frame": frame,
        "pre": {"alive": [pre_alive], "logical_mass": [mass_pre]},
        "post": {
            "alive": [post_alive],
            "logical_mass": [mass_post],
            "segment_count": [mass_post],
            "transition_valid": [pre_alive],
            "food_ate": [food],
            "boosted": [boost],
            "kills": [kills],
            "frames_since_food": [0 if food else frame],
        },
    }


def test_trajectory_recorder_samples_counts_and_death():
    rec = episode_mod.TrajectoryRecorder(2, 10)
    rec(_payload(0, True, True, 10, 11, food=1))
    rec(_payload(1, True, True, 11, 10, boost=True))  # boost burn
    rec(_payload(2, True, True, 10, 12, food=2, kills=1))
    rec(_payload(3, True, True, 12, 12))
    rec(_payload(4, True, False, 12, 0, food=1))  # dies at frame 5
    rec(_payload(5, False, False, 0, 0))
    out = rec.result()
    assert out["frames"] == [2, 4]
    assert out["mass"] == [10, 12]
    assert out["food"] == [1, 3] and out["boost"] == [1, 1] and out["kills"] == [0, 1]
    assert out["mass_lost"] == [1, 1]
    assert out["death_frame"] == 5 and out["death_mass"] == 12
    assert out["final_mass"] == 0 and out["initial_mass"] == 10
    assert out["final"] == {"food": 4, "boost": 1, "kills": 1, "mass_lost": 1}
    with pytest.raises(ValueError):
        episode_mod.TrajectoryRecorder(0, 10)


@pytest.mark.skipif(
    not (CKPT_DIR / "champion_a5_freespace_20260621.pth").is_file(), reason="needs champion"
)
def test_longh_episode_is_refbank_episode_plus_trajectory(tmp_path):
    """Same world, H120: the observer changes nothing; H60 trajectory is the H120 prefix."""
    ck = tmp_path / "ck"
    ck.mkdir()
    allow = jobspec.load_allowlist()
    for sha, row in allow.items():
        (ck / f"{sha}.pth").symlink_to(Path(policy()["checkpoint_root"]) / row["path"])
    j = jobgen.build_job(
        _gen_args(tmp_path, worlds=1, mixes="scripted", horizon="60,120", domain="unit-smoke")
    )
    e60, e120 = j["episodes"]
    long_entry = episode_mod.run(e120, ck)
    short_entry = episode_mod.run(e60, ck)
    ref_entry = episode_mod.run(dict(e120, wrapper=REFBANK), ck)
    assert "trajectory" not in ref_entry
    assert jobspec.deterministic_bytes(ref_entry["record"]) == jobspec.deterministic_bytes(
        long_entry["record"]
    )
    t60, t120 = short_entry["trajectory"], long_entry["trajectory"]
    assert t120["frames"][: len(t60["frames"])] == t60["frames"]
    for k in ("mass", "food", "boost", "kills", "mass_lost", "segments"):
        assert t120[k][: len(t60[k])] == t60[k]
    rec = long_entry["record"]
    if t120["death_frame"] is None:
        assert t120["final"]["food"] == rec["probes"]["food_eaten"]
        assert t120["final"]["boost"] == rec["denominators"]["boost_executed_frames"]
        assert t120["final_mass"] == rec["max_mass"] or t120["final_mass"] <= rec["max_mass"]


# ---------------------------------------------------------------- preflight


def test_disjointness_and_collect():
    out: set = set()
    preflight.collect({"a": {"world_seed": 5, "x": 7}, "seeds": [1, [2, True]], "seed": 9}, out)
    assert out == {1, 2, 5, 9}
    ok = preflight.disjointness({"a": [1, 2], "b": [3]}, {"old": [4, 5]})
    assert ok["disjoint"]
    hit = preflight.disjointness({"a": [1, 2], "b": [2]}, {"old": [4, 1]})
    assert not hit["disjoint"]
    assert hit["banks"]["a"]["overlaps"] == {"old": [1]}
    assert hit["cross_bank_overlap"]["a|b"] == [2]
    assert not preflight.disjointness({"a": [1, 1]}, {})["disjoint"]


def test_new_domains_are_not_earlier_domains():
    from research.apex_veto_v8_strict_20261003 import spec as v8spec

    for domain in (REFBANK_DOMAIN, LONGH_DOMAIN):
        assert domain not in v8spec.EARLIER_DOMAINS
        assert domain not in preflight.NEWER_DOMAINS


def test_scan_artifacts_reads_seeds_and_reports_missing(tmp_path):
    (tmp_path / "r1" / "sub").mkdir(parents=True)
    (tmp_path / "r1" / "sub" / "a.json").write_text(json.dumps({"world_seed": 42}))
    (tmp_path / "r1" / "bad.json").write_text("{not json")
    out = preflight.scan_artifacts(tmp_path, ("r1", "r2"))
    assert out["r1"]["seeds"] == [42] and out["r1"]["files"] == 1
    assert out["r2"]["missing"]


# ---------------------------------------------------------------- analysis


def test_moments_known_values():
    m = analyze.moments([1.0, 2.0, 3.0, 4.0, 10.0])
    assert m["n"] == 5 and m["mean"] == pytest.approx(4.0)
    assert m["sd"] == pytest.approx(np.std([1, 2, 3, 4, 10], ddof=1))
    assert m["skew"] > 1.0
    assert analyze.moments([3.0, 3.0, 3.0])["skew"] is None
    assert analyze.pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert analyze.spearman([1, 2, 3, 4], [1, 4, 9, 100]) == pytest.approx(1.0)


def test_group_sequential_theta_inflation_is_small():
    from src.evaluation.sequential_gate import sequential_gate_plan

    plan = sequential_gate_plan(243, mde=30.0)
    theta, infl = analyze.group_sequential_theta(plan, 0.8, reps=100_000)
    fixed = analyze._N.inv_cdf(1 - plan.efficacy_alpha_per_mix) + analyze._N.inv_cdf(0.8)
    assert theta > fixed  # OBF costs a little
    assert 1.0 < infl < 1.1


def _write(root, wrapper, h, arm, mix, seed, index, record, trajectory=None, pid="p1"):
    entry = {
        "arm": arm,
        "mix": mix,
        "world_seed": seed,
        "world_index": index,
        "record": record,
        "platform": {"platform_id": pid},
    }
    if trajectory is not None:
        entry["trajectory"] = trajectory
    path = root / "records" / f"{wrapper}__h{h}__simd" / f"{arm}-{mix}-{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry))


def _rec(h, mass, surv, cause=None):
    return {
        "mass_integral": mass,
        "max_mass": mass * 1.5,
        "survival_fraction": surv,
        "probes": {"death_cause": cause},
        "evaluation_profile": {"scored_horizon": h},
    }


def test_refbank_analysis_on_synthetic_records(tmp_path):
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    for i in range(30):
        seed = 1000 + i
        base = rng.normal(400, 100)
        for mix in analyze.MIXES:
            a = base + rng.normal(0, 50)
            b = a + 10 + rng.normal(0, 20)
            _write(
                run, analyze.REFBANK_WRAPPER, 5000, "A", mix, seed, i, _rec(5000, a, 0.6, "self")
            )
            _write(run, analyze.REFBANK_WRAPPER, 5000, "B", mix, seed, i, _rec(5000, b, 1.0))
    out = tmp_path / "out"
    out.mkdir()
    rep = analyze.refbank([run], out, reps=300)
    d = rep["paired_v8_minus_v7"]["frozen"]["mass_integral_delta"]
    assert d["n"] == 30 and 0 < d["mean"] < 25 and 10 < d["sd"] < 35
    assert rep["survival"]["B"]["mixed"]["survived_h5000"] == 30
    assert rep["survival"]["A"]["mixed"]["death_causes"] == {"self": 30}
    assert rep["cross_mix_correlation"]["v8_mass"]["frozen|mixed"]["pearson"] > 0.5
    assert json.loads((out / "deltas_scripted.json").read_text())
    plan = rep["sequential_planning"]
    n80 = plan["n_max_for_mde"]["scripted"]["5%"]["n_max_power_0.8"]
    theta = plan["theta_and_inflation"]["0.8"]["theta"]
    sd = rep["paired_v8_minus_v7"]["scripted"]["mass_integral_delta"]["sd"]
    mean_b = rep["per_arm"]["B"]["scripted"]["mass_integral"]["mean"]
    assert n80 == math.ceil((theta * sd / (0.05 * mean_b)) ** 2)
    assert "passes" in rep["skew_resample_check"]["per_mix"]["frozen@243"]
    assert rep["pooled_delta"]["n_worlds_all_mixes"] == 30


def test_refbank_refuses_divergent_duplicate(tmp_path):
    for name, mass in (("r1", 1.0), ("r2", 2.0)):
        _write(
            tmp_path / name, analyze.REFBANK_WRAPPER, 5000, "A", "frozen", 1, 0, _rec(5000, mass, 1)
        )
    with pytest.raises(SystemExit, match="differs"):
        analyze.load_entries([tmp_path / "r1", tmp_path / "r2"], analyze.REFBANK_WRAPPER)


def _traj(h, stride, death=None, growth=0.2):
    frames = [f for f in range(stride, h + 1, stride) if death is None or f < death]
    mass = [int(10 + growth * f) for f in frames]
    return {
        "stride": stride,
        "horizon": h,
        "frames": frames,
        "mass": mass,
        "segments": mass,
        "food": [int(0.25 * f) for f in frames],
        "boost": [f // 10 for f in frames],
        "kills": [0 for _ in frames],
        "mass_lost": [f // 30 for f in frames],
        "initial_mass": 10,
        "final": {"food": 0, "boost": 0, "kills": 0, "mass_lost": 0},
        "final_mass": 0 if death else mass[-1],
        "max_frames_since_food": 5,
        "death_frame": death,
        "death_mass": mass[-1] if death else None,
    }


def test_longh_analysis_on_synthetic_records(tmp_path):
    run = tmp_path / "run"
    deaths = {0: None, 1: 3000, 2: 12000}
    for i, death in deaths.items():
        for h in (10000, 20000):
            d = death if (death is None or death <= h) else None
            cause = "self" if d else None
            surv = (d / h) if d else 1.0
            _write(
                run,
                analyze.LONGH_WRAPPER,
                h,
                "B",
                "frozen",
                50 + i,
                i,
                _rec(h, 100.0, surv, cause),
                _traj(h, 50, d),
            )
    rep = analyze.longh([run], tmp_path)
    assert rep["prefix_consistency"]["pairs"] == 3 and not rep["prefix_consistency"]["mismatches"]
    curve = rep["survival_curve"]["frozen"]["alive_at"]
    assert curve["0"] == 1.0 and curve["5000"] == pytest.approx(2 / 3)
    assert curve["20000"] == pytest.approx(1 / 3)
    w = rep["deaths_by_window"]["frozen"]
    assert w["0-5000"]["died"] == 1 and w["10000-15000"]["died"] == 1
    assert w["10000-15000"]["causes"] == {"self": 1}
    r = rep["window_rates"]["frozen"]["0-1000"]
    assert r["growth_per_frame_mean"] == pytest.approx(0.2, abs=0.01)
    m = rep["mass_trajectory"]["frozen"]["20000"]
    assert m["n_alive"] == 1 and m["mean_mass_alive"] == pytest.approx(4010)


def test_longh_prefix_mismatch_detected(tmp_path):
    run = tmp_path / "run"
    _write(
        run, analyze.LONGH_WRAPPER, 10000, "B", "frozen", 7, 0, _rec(10000, 1, 1), _traj(10000, 50)
    )
    _write(
        run,
        analyze.LONGH_WRAPPER,
        20000,
        "B",
        "frozen",
        7,
        0,
        _rec(20000, 1, 1),
        _traj(20000, 50, growth=0.3),
    )
    rep = analyze.longh([run], tmp_path)
    assert rep["prefix_consistency"]["mismatches"]
