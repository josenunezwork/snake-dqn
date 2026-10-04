"""Tests for the v8 reference-bank / long-horizon RunPod wrappers and analysis (no network)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest

from research.runpod_fanout import episode as episode_mod
from research.runpod_fanout import jobgen, jobspec, runner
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
    assert [e["horizon"] for e in j["episodes"]] == [20000] * 6 + [10000] * 6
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
    rec(_payload(1, True, True, 11, 10, boost=True))  # boost burn 1
    rec(_payload(2, True, True, 10, 12, food=2, kills=1))
    rec(_payload(3, True, True, 12, 12, food=1, boost=True))  # eat 1 + burn 1 same frame
    rec(_payload(4, True, False, 12, 0, food=1))  # dies at frame 5
    rec(_payload(5, False, False, 0, 0))
    out = rec.result()
    assert out["frames"] == [2, 4]
    assert out["mass"] == [10, 12]
    assert out["food"] == [1, 4] and out["boost"] == [1, 2] and out["kills"] == [0, 1]
    assert out["mass_lost"] == [1, 2]
    assert out["mass_sum"] == [21, 45]
    assert out["death_frame"] == 5 and out["death_mass"] == 12
    assert out["final_mass"] == 0 and out["initial_mass"] == 10
    assert out["final"] == {
        "food": 5,
        "boost": 2,
        "kills": 1,
        "mass_lost": 2,
        "mass_sum": 45,
        "unexplained_gain": 0,
    }
    with pytest.raises(ValueError):
        episode_mod.TrajectoryRecorder(0, 10)


def test_trajectory_recorder_flags_unexplained_gain():
    rec = episode_mod.TrajectoryRecorder(1, 3)
    rec(_payload(0, True, True, 10, 13, food=1))
    assert rec.result()["final"]["unexplained_gain"] == 1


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
    e120, e60 = j["episodes"]  # longest horizon first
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
    # Totals equal the record's own counters whether or not the hero survived.
    assert t120["final"]["food"] == rec["probes"]["food_eaten"]
    assert t120["final"]["boost"] == rec["denominators"]["boost_executed_frames"]
    assert t120["final"]["mass_sum"] / 120 == pytest.approx(rec["mass_integral"], abs=1e-3)
    assert t120["final"]["unexplained_gain"] == 0
    assert analyze.record_checks([long_entry])["mismatches"] == []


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


def test_missing_scan_root_refuses(monkeypatch):
    monkeypatch.setattr(preflight, "SCAN_ROOTS", ("no-such-root-xyz",))
    rep = preflight.build_report(3, 3)
    assert not rep["disjoint"] and "refused" in rep
    assert preflight.build_report(3, 3, allow_missing=True)["disjoint"]


def test_scan_artifacts_reads_seeds_and_reports_missing(tmp_path):
    (tmp_path / "r1" / "sub").mkdir(parents=True)
    (tmp_path / "r1" / "sub" / "a.json").write_text(json.dumps({"world_seed": 42}))
    (tmp_path / "r1" / "bad.json").write_text("{not json")
    out = preflight.scan_artifacts(tmp_path, ("r1", "r2"))
    assert out["r1"]["seeds"] == [42] and out["r1"]["files"] == 1
    assert out["r1"]["skipped"] and "unparseable" in out["r1"]["skipped"][0]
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


def _rec(h, mass, surv, cause=None, food=0, boost=0):
    return {
        "mass_integral": mass,
        "max_mass": mass * 1.5,
        "survival_fraction": surv,
        "probes": {"death_cause": cause, "food_eaten": food},
        "denominators": {"boost_executed_frames": boost},
        "evaluation_profile": {"scored_horizon": h},
    }


ROSTER = [HERO_SHA256, GREEDY, RANDOM, GREEDY, RANDOM]


def _stamp_job(dirs, job_id="v8-unit-job", commit="5" * 40):
    """Give every synthetic record the fanout stamp of a job episode; return that job."""
    eps = {}
    for d in dirs:
        for p in sorted((Path(d) / "records").glob("*/*.json")):
            e = json.loads(p.read_text())
            wrapper, rest = p.parent.name.split("__h", 1)
            ep_ = {
                "wrapper": wrapper,
                "arm": e["arm"],
                "mix": e["mix"],
                "world_seed": e["world_seed"],
                "world_index": e["world_index"],
                "horizon": int(rest.split("__")[0]),
                "engine": "simd",
                "roster_member_sha256s": ROSTER,
            }
            key = jobspec.episode_key(ep_)
            assert key == str(p.relative_to(Path(d) / "records"))
            e["roster_member_sha256s"] = ROSTER
            e["fanout"] = {
                "episode_key": key,
                "spec_sha256": runner.spec_sha256(ep_),
                "repo_commit": commit,
                "job_id": job_id,
            }
            p.write_text(json.dumps(e))
            eps[key] = ep_
    return {"job_id": job_id, "repo_commit": commit, "episodes": list(eps.values())}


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
    job = _stamp_job([run])
    rep = analyze.refbank([run], out, reps=300, job=job)
    assert rep["coverage"]["exact"] and rep["coverage"]["found"] == 180
    d = rep["paired_v8_minus_v7"]["frozen"]["mass_integral_delta"]
    assert d["n"] == 30 and 0 < d["mean"] < 25 and 10 < d["sd"] < 35
    assert rep["survival"]["B"]["mixed"]["survived_h5000"] == 30
    assert rep["survival"]["A"]["mixed"]["death_causes"] == {"self": 30}
    assert rep["cross_mix_correlation"]["v8_mass"]["frozen|mixed"]["pearson"] > 0.5
    assert json.loads((out / "deltas_scripted.json").read_text())
    plan = rep["sequential_planning"]
    n80 = plan["n_max_for_mde"]["scripted"]["5%"]["n_max_power_0.8"]
    theta = plan["theta_and_inflation"]["243"]["0.8"]["theta"]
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
        "mass_sum": [f * 100 for f in frames],
        "initial_mass": 10,
        "final": {"food": 0, "boost": 0, "kills": 0, "mass_lost": 0, "mass_sum": 100 * h},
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
    # A disjoint H10000-only world that dies at 7000 counts up to frame 10000 only.
    _write(
        run,
        analyze.LONGH_WRAPPER,
        10000,
        "B",
        "frozen",
        99,
        9,
        _rec(10000, 100.0, 0.7, "head_on"),
        _traj(10000, 50, 7000),
    )
    rep = analyze.longh([run], tmp_path, job=_stamp_job([run]))
    assert rep["coverage"]["exact"] and rep["coverage"]["job_units"] == 4
    assert rep["prefix_consistency"]["pairs"] == 3 and not rep["prefix_consistency"]["mismatches"]
    assert rep["record_checks"]["checked"] == 7
    curve = rep["survival_curve"]["frozen"]
    assert curve["0"] == {"n": 4, "alive_fraction": 1.0}
    assert curve["5000"]["alive_fraction"] == pytest.approx(3 / 4)
    assert curve["10000"]["alive_fraction"] == pytest.approx(2 / 4)
    assert curve["20000"] == {"n": 3, "alive_fraction": pytest.approx(1 / 3)}
    w = rep["deaths_by_window"]["frozen"]
    assert w["0-5000"]["died"] == 1 and w["5000-10000"]["causes"] == {"head_on": 1}
    assert w["10000-15000"]["n"] == 3 and w["10000-15000"]["causes"] == {"self": 1}
    # 2 at risk over 10000-15000: one alive 5000 frames, one dies at 12000 (2000 frames).
    assert w["10000-15000"]["hazard_per_1000_alive_frames"] == pytest.approx(1000 / 7000)
    r = rep["window_rates"]["frozen"]["0-1000"]
    assert r["growth_per_frame_mean"] == pytest.approx(0.2, abs=0.01)
    m = rep["mass_trajectory"]["frozen"]["20000"]
    assert m["n"] == 3 and m["n_alive"] == 1 and m["mean_mass_alive"] == pytest.approx(4010)
    assert rep["final_by_horizon"]["20000"]["frozen"]["n"] == 3
    bands = rep["hazard_by_mass"]["bands"]
    assert sum(b["all"]["alive_frames"] for b in bands.values()) == 20000 + 3000 + 12000 + 7000
    assert sum(b["all"]["deaths"] for b in bands.values()) == 3
    assert bands["500-1000"]["<5000"]["deaths"] == 1  # dies at 3000, mass 600 at 2950
    assert bands["1000-1500"][">=5000"]["deaths"] == 1  # dies at 7000, mass 1400
    assert bands[">=2000"][">=5000"]["deaths"] == 1  # dies at 12000, mass 2400
    deaths = rep["deaths"]
    assert [d["death_frame"] for d in deaths] == [3000, 7000, 12000]
    assert [d["cause"] for d in deaths] == ["self", "head_on", "self"]
    assert deaths[0]["death_mass"] == 600 and deaths[0]["frames_since_last_sample"] == 50


def test_intervals_close_at_death_and_horizon():
    e = {
        "record": {"evaluation_profile": {"scored_horizon": 120}},
        "trajectory": {
            "stride": 50,
            "frames": [50, 100],
            "mass": [20, 30],
            "initial_mass": 10,
            "death_frame": None,
        },
    }
    assert analyze._intervals(e) == [
        (0, 50, 10.0, False),
        (50, 100, 20.0, False),
        (100, 120, 30.0, False),
    ]
    e["trajectory"].update(frames=[50], mass=[20], death_frame=73)
    assert analyze._intervals(e) == [(0, 50, 10.0, False), (50, 73, 20.0, True)]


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
    rep = analyze.longh([run], tmp_path, allow_incomplete=True)
    assert rep["prefix_consistency"]["mismatches"]
    assert rep["coverage"] == {"checked": False, "exact": None, "allow_incomplete": True}


def test_load_entries_takes_each_world_whole_from_one_dir_across_platforms(tmp_path):
    """Old run (platform "old") with world 1 complete and world 2 PARTIAL (arm A only, same
    content as the re-run), plus a new run (platform "new") with worlds 2 and 3 complete:
    world 2 comes whole from the new run whatever the directory order."""
    w = analyze.REFBANK_WRAPPER
    old, new = tmp_path / "old", tmp_path / "new"
    for arm in "AB":
        _write(old, w, 5000, arm, "frozen", 1, 0, _rec(5000, 10.0, 1.0), pid="old")
        for seed in (2, 3):
            _write(new, w, 5000, arm, "frozen", seed, seed, _rec(5000, 20.0, 1.0), pid="new")
    _write(old, w, 5000, "A", "frozen", 2, 2, _rec(5000, 20.0, 1.0), pid="old")
    for order in ([old, new], [new, old]):
        got = analyze.load_entries(order, w)
        pids = {k: e["platform"]["platform_id"] for k, e in got.items()}
        assert pids == {
            f"{w}__h5000__simd/A-frozen-1.json": "old",
            f"{w}__h5000__simd/B-frozen-1.json": "old",
            f"{w}__h5000__simd/A-frozen-2.json": "new",
            f"{w}__h5000__simd/B-frozen-2.json": "new",
            f"{w}__h5000__simd/A-frozen-3.json": "new",
            f"{w}__h5000__simd/B-frozen-3.json": "new",
        }
        assert analyze.per_world_summary(got)["units_by_platform_id"] == {"new": 2, "old": 1}


def test_load_entries_refuses_a_world_split_across_platforms(tmp_path):
    w = analyze.REFBANK_WRAPPER
    _write(tmp_path / "x", w, 5000, "A", "mixed", 4, 0, _rec(5000, 1.0, 1.0), pid="x")
    _write(tmp_path / "y", w, 5000, "B", "mixed", 4, 0, _rec(5000, 1.0, 1.0), pid="y")
    with pytest.raises(SystemExit, match="per-world"):
        analyze.load_entries([tmp_path / "x", tmp_path / "y"], w)
    # the long-horizon prefix pair (H10000 + H20000 of one world) is one unit too
    lw = analyze.LONGH_WRAPPER
    _write(tmp_path / "p", lw, 20000, "B", "frozen", 7, 0, _rec(20000, 1, 1), pid="old")
    _write(tmp_path / "q", lw, 10000, "B", "frozen", 7, 0, _rec(10000, 1, 1), pid="new")
    with pytest.raises(SystemExit, match="per-world"):
        analyze.load_entries([tmp_path / "p", tmp_path / "q"], lw)


def test_refbank_report_over_mixed_platform_dirs(tmp_path):
    rng = np.random.default_rng(1)
    w = analyze.REFBANK_WRAPPER
    for i in range(24):
        run, pid = (tmp_path / "old", "old") if i < 5 else (tmp_path / "sls", f"sls{i % 2}")
        for mix in analyze.MIXES:
            a = 400 + rng.normal(0, 50)
            b = a + 5 + rng.normal(0, 10)
            _write(run, w, 5000, "A", mix, 50 + i, i, _rec(5000, a, 1), pid=pid)
            _write(run, w, 5000, "B", mix, 50 + i, i, _rec(5000, b, 1), pid=pid)
    out = tmp_path / "out"
    out.mkdir()
    job = _stamp_job([tmp_path / "old", tmp_path / "sls"])
    rep = analyze.refbank([tmp_path / "old", tmp_path / "sls"], out, reps=200, job=job)
    assert rep["records"] == 144 and rep["platform_ids"] == ["old", "sls0", "sls1"]
    assert rep["coverage"]["exact"]
    pw = rep["per_world"]
    assert pw["units"] == 72
    assert pw["units_by_platform_id"] == {"old": 15, "sls0": 27, "sls1": 30}
    assert pw["units_by_mix_platform"]["frozen"] == {
        "old [old pod runner, MKL_CBWR=None]": 5,
        "sls0 [old pod runner, MKL_CBWR=None]": 9,
        "sls1 [old pod runner, MKL_CBWR=None]": 10,
    }
    assert (
        pw["records_by_mix_horizon_platform"]["mixed|H5000"]["old [old pod runner, MKL_CBWR=None]"]
        == 10
    )
    # every world ran all three mixes on one platform here: no cross-platform mix pairs
    assert pw["cross_mix_seed_pairs"]["frozen|scripted"] == {
        "shared_seeds": 24,
        "same_platform": 24,
        "cross_platform": 0,
    }
    assert rep["paired_v8_minus_v7"]["frozen"]["mass_integral_delta"]["n"] == 24


def test_refbank_refuses_an_arm_mix_without_records(tmp_path):
    run = tmp_path / "run"
    for arm in "AB":
        _write(run, analyze.REFBANK_WRAPPER, 5000, arm, "frozen", 1, 0, _rec(5000, 1.0, 1.0))
    with pytest.raises(SystemExit, match="every arm x mix"):
        analyze.refbank([run], tmp_path, reps=10, allow_incomplete=True)


def _serverless_stamp(run, cpu="AMD EPYC 7352 24-Core Processor", cbwr="COMPATIBLE"):
    """Rewrite each record's platform stamp as the current runner + a serverless worker."""
    for p in sorted((run / "records").glob("*/*.json")):
        e = json.loads(p.read_text())
        e["platform"] = {
            "platform_id": f"linux-x86_64|py3.12.15|torch-2.9.1+cpu|numpy-1.26.4|isa_cap-none|"
            f"cpu-{cpu}",
            "cpu_model": cpu,
            "backend": "serverless",
            "worker_id": "w1",
            "isa_flags": ["sse4_2", "avx", "avx2", "fma", "f16c"],
            "mkl_cbwr": cbwr,
            "torch_threads": 2,
            "numerics_env": runner.numerics_env(policy()),
        }
        p.write_text(json.dumps(e))


def _longh_world(run, seed, index, mix="frozen", death=None):
    for h in (10000, 20000):
        d = death if (death is None or death <= h) else None
        _write(
            run,
            analyze.LONGH_WRAPPER,
            h,
            "B",
            mix,
            seed,
            index,
            _rec(h, 100.0, (d / h) if d else 1.0, "self" if d else None),
            _traj(h, 50, d),
        )


def test_analysis_needs_the_job_and_exact_coverage(tmp_path):
    """The reviewer's case: a remainder run that ended early must not silently shrink the
    analysed set; records that are not the job's are refused even for a partial report."""
    full, part = tmp_path / "full", tmp_path / "part"
    for i in range(3):
        _longh_world(full, 70 + i, i)
    job = _stamp_job([full])
    for i in range(2):  # the same worlds, one missing (a run that hit its wall cap)
        _longh_world(part, 70 + i, i)
    _stamp_job([part])
    with pytest.raises(SystemExit, match="needs the pre-registered job"):
        analyze.longh([part], tmp_path)
    with pytest.raises(SystemExit, match=r"coverage: 4 of 6 episodes .*\(1 of 3 world units"):
        analyze.longh([part], tmp_path, job=job)
    rep = analyze.longh([part], tmp_path, job=job, allow_incomplete=True)
    cov = rep["coverage"]
    assert cov["checked"] and not cov["exact"] and cov["allow_incomplete"]
    assert (cov["found"], cov["missing"], cov["units_complete"]) == (4, 2, 2)
    assert analyze.longh([full], tmp_path, job=job)["coverage"]["exact"]
    # a record of another spec (e.g. another commit's job) is refused even when partial
    other = dict(job, repo_commit="6" * 40)
    with pytest.raises(SystemExit, match="not job .* episodes.*repo_commit"):
        analyze.longh([part], tmp_path, job=other, allow_incomplete=True)
    # a record outside the job is refused too
    _longh_world(part, 99, 9)
    _stamp_job([part])
    with pytest.raises(SystemExit, match="not job"):
        analyze.longh([part], tmp_path, job=job, allow_incomplete=True)


def test_cli_job_out_and_canary(tmp_path, capsys):
    run = tmp_path / "sls-run1"
    for i in range(2):
        _longh_world(run, 80 + i, i, death=12000 if i else None)
    job = _stamp_job([run], job_id="v8longh-b-r1")
    jpath = tmp_path / "job.json"
    jpath.write_text(json.dumps(job))
    # an old-runner record set fails the canary (no worker / numerics stamps)
    assert analyze.main(["longh", str(run), "--job", str(jpath), "--canary"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert not rep["ok"] and "episode ran with MKL_CBWR=None" in rep["problems"][0]
    _serverless_stamp(run)
    assert analyze.main(["longh", str(run), "--job", str(jpath), "--canary"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] and rep["units_complete"] == 2 and not rep["record_checks"]["mismatches"]
    assert analyze.main(["longh", str(run), "--job", str(jpath), "--canary", "--min-units", "3"])
    assert "--min-units 3" in json.loads(capsys.readouterr().out)["problems"][-1]
    # a canary with the ORIGINAL job (a superset) passes too: a subset is fine
    big = tmp_path / "big"
    for i in range(3):
        _longh_world(big, 80 + i, i, death=12000 if i == 1 else None)
    bigjob = tmp_path / "orig.json"
    bigjob.write_text(json.dumps(_stamp_job([big], job_id="v8longh-b")))
    assert analyze.main(["longh", str(run), "--job", str(bigjob), "--canary"]) == 0
    capsys.readouterr()
    # an episode that ran WITHOUT the numerics env fails even if the runner stamped it
    _serverless_stamp(run, cbwr=None)
    assert analyze.main(["longh", str(run), "--job", str(jpath), "--canary"]) == 1
    capsys.readouterr()
    _serverless_stamp(run)
    # the full analysis: --out required, coverage exact, create-only stats file
    with pytest.raises(SystemExit):
        analyze.main(["longh", str(run), "--job", str(jpath)])
    with pytest.raises(SystemExit):
        analyze.main(["longh", str(run), "--canary"])  # canary needs --job
    capsys.readouterr()
    out = tmp_path / "out"
    assert analyze.main(["longh", str(run), "--job", str(jpath), "--out", str(out)]) == 0
    stats = json.loads((out / "longh_stats.json").read_text())
    assert stats["coverage"]["exact"] and stats["coverage"]["job_id"] == "v8longh-b-r1"
    assert stats["per_world"]["units_by_mix_platform"] == {
        "frozen": {"AMD EPYC 7352 24-Core Processor [serverless, MKL_CBWR=COMPATIBLE]": 2}
    }
    with pytest.raises(SystemExit):  # missing worlds of the original job: refused
        analyze.main(["longh", str(run), "--job", str(bigjob), "--out", str(tmp_path / "o2")])
    with pytest.raises(FileExistsError):
        analyze.main(["longh", str(run), "--job", str(jpath), "--out", str(out)])


def test_rescue_only_planning_formula_and_positive_part():
    d = [0.0] * 70 + [100.0] * 10 + [300.0] * 10 + [-50.0] * 10
    out = analyze.rescue_only_planning({"frozen": d})["per_mix"]["frozen"]
    gains = np.array([100.0] * 10 + [300.0] * 10)
    g, sg = gains.mean(), gains.std(ddof=1)
    assert out["gains"]["n"] == 20 and out["gains"]["mean"] == pytest.approx(g)
    from src.evaluation.sequential_gate import sequential_gate_plan

    theta = analyze.group_sequential_theta(sequential_gate_plan(243, mde=30.0), 0.8)[0]
    row = out["by_rescue_rate"]["0.05"]
    assert row["mean_delta"] == pytest.approx(0.05 * g)
    assert row["n_max_power_0.8"] == math.ceil(theta**2 * ((1 + (sg / g) ** 2) / 0.05 - 1))
    assert "0.2" in out["by_rescue_rate"]  # the observed gain rate 20/100 is included
    pos = np.maximum(np.array(d), 0)
    assert out["positive_part"]["mean"] == pytest.approx(pos.mean())
    # Removing the losses lowers N_max at the respective means.
    assert (
        out["positive_part"]["n_max_at_its_mean_power_0.8"]
        < out["two_sided_bank"]["n_max_at_observed_mean_power_0.8"]
    )


def test_paired_section_reports_ties_and_non_tied(tmp_path):
    run = tmp_path / "run"
    for i in range(25):
        for mix in analyze.MIXES:
            a = 100.0 + i
            b = a if i < 15 else a + (20 if i % 2 else -10)
            _write(run, analyze.REFBANK_WRAPPER, 5000, "A", mix, 500 + i, i, _rec(5000, a, 1.0))
            _write(run, analyze.REFBANK_WRAPPER, 5000, "B", mix, 500 + i, i, _rec(5000, b, 1.0))
    out = tmp_path / "out"
    out.mkdir()
    rep = analyze.refbank([run], out, reps=200, allow_incomplete=True)
    p = rep["paired_v8_minus_v7"]["frozen"]
    assert p["identical_worlds"] == 15 and p["tie_fraction"] == pytest.approx(0.6)
    assert p["non_tied"]["n"] == 10
    assert p["gains"]["n"] == 5 and p["losses"]["n"] == 5
