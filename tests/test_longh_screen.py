"""research/longh_screen: LH-1 long-horizon screen and its shared calibration.

Every test runs with both episode runners (``run_simd_eval`` and ``rollout``) fatal
(autouse fixture); decision logic is tested on synthetic entries and on the saved
growth-ceiling records (compact fixture). One tiny opt-in integration test plays short
episodes under a shared CPU slot lock and runs only with ``LH1_TINY_ROLLOUT=1``.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.longh_screen import analyze as an
from research.longh_screen import arms as arms_mod
from research.longh_screen import backtest, calibrate, decide
from research.longh_screen import hazard as hz
from research.longh_screen import jobs, lh1
from research.longh_screen.recorder import (
    LH1Recorder,
    hero_veto_snapshot,
    prefix_tee,
    vector61_policy_registry,
)

TINY = os.environ.get("LH1_TINY_ROLLOUT") == "1"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "lh1_growth_ceiling_hazard_v1.json"
COMMIT = "a" * 40


def _local_artifacts_available() -> bool:
    """This Mac's artifact tree, strict pilot and checkpoints (absent in CI)."""
    from research.apex_safety_20260926 import dev_screen as ds

    return (
        jobs.ARTIFACTS.is_dir()
        and Path(ds.DEFAULT_PILOT_OUTPUT).is_dir()
        and (ds.DEFAULT_CHECKPOINT_DIR / "champion_a5_freespace_20260621.pth").is_file()
        and backtest.GROWTH_EPISODES.is_dir()
    )


needs_artifacts = pytest.mark.skipif(
    not _local_artifacts_available(), reason="needs this Mac's artifacts and checkpoints"
)


def _git_ok(*args: str, cwd: Path) -> None:
    import subprocess

    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture(autouse=True)
def runners_fatal(request, monkeypatch):
    if request.node.name.startswith("test_tiny_"):  # the opt-in episode test
        yield
        return
    from src.scripts import tournament_eval as te
    from src.simd_env import eval_engine as ee

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in an LH-1 unit test")

    monkeypatch.setattr(ee, "run_simd_eval", boom)
    monkeypatch.setattr(te, "rollout", boom)
    yield


def test_runners_are_fatal():
    from src.simd_env import eval_engine as ee

    with pytest.raises(AssertionError):
        ee.run_simd_eval()


# ---------------------------------------------------------------------------
# Hazard tables
# ---------------------------------------------------------------------------
def test_band_and_window_edges():
    assert [hz.band_of(m) for m in (0, 299, 300, 499, 500, 999, 1000, 1499, 1500, 9000)] == [
        "0-300",
        "0-300",
        "300-500",
        "300-500",
        "500-1000",
        "500-1000",
        "1000-1500",
        "1000-1500",
        "1500+",
        "1500+",
    ]
    assert hz.window_of(5000) == "pre" and hz.window_of(5001) == "post"
    assert hz.window_of(3, split=2) == "post"
    with pytest.raises(ValueError):
        hz.window_of(0)
    with pytest.raises(ValueError):
        hz.band_of(-1)


def test_table_from_mass_samples_books_intervals_at_their_start_mass():
    # stride 10: interval 0 at the initial mass, then at the previous sample.
    t = hz.table_from_mass_samples([400, 600, 700, 0], 10, 34, 700, split=20, initial_mass=5)
    exp = t["exposure"]
    assert exp["0-300"] == {"pre": 10, "post": 0}
    assert exp["300-500"] == {"pre": 10, "post": 0}  # frames 11-20 at mass 400
    # frames 21-30 at 600 (post), death at 0-based 34 -> frames 31-35 at 700 (5 frames)
    assert exp["500-1000"] == {"pre": 0, "post": 15}
    assert t["deaths"]["500-1000"] == {"pre": 0, "post": 1}
    assert hz.validate_table(t) == []
    survivor = hz.table_from_mass_samples([100, 200], 50, None, None)
    assert survivor["exposure"]["0-300"]["pre"] == 100
    assert not any(v for row in survivor["deaths"].values() for v in row.values())
    with pytest.raises(ValueError):
        hz.table_from_mass_samples([1], 10, 3, None)


def test_validate_table_and_paired_strata():
    t = hz.empty_table()
    t["exposure"]["500-1000"]["pre"] = 10
    t["deaths"]["1500+"]["post"] = 1
    assert any("without exposure" in p for p in hz.validate_table(t))
    assert hz.validate_table(t, exact=False) == []
    t["deaths"]["500-1000"]["pre"] = 1
    assert any("at most once" in p for p in hz.validate_table(t, exact=False))
    a, b = hz.empty_table(), hz.empty_table()
    a["exposure"]["500-1000"]["pre"], a["deaths"]["500-1000"]["pre"] = 30, 1
    a["exposure"]["1500+"]["post"] = 7
    b["exposure"]["1000-1500"]["pre"] = 20
    rows = hz.paired_strata(a, b)
    assert len(rows) == 6 and rows[0] == (1, 30, 0, 0)
    assert hz.paired_strata(a, b, collapse_bands=True) == [(1, 30, 0, 20), (0, 7, 0, 0)]
    with pytest.raises(ValueError):
        hz.paired_strata(a, b, bands=("nope",))


# ---------------------------------------------------------------------------
# Back-test on the saved growth-ceiling records (memo: T/G/N 2.13 / 3.28 / 1.34)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def growth_fixture():
    return json.loads(FIXTURE.read_text())


def test_fixture_reproduces_the_memo_rate_ratios(growth_fixture):
    assert growth_fixture["schema"] == backtest.FIXTURE_SCHEMA
    assert growth_fixture["source_files"] == 240
    out = backtest.backtest(growth_fixture)
    expected = {  # world-stratified, mass >= 500 (the Tier-0 probe behind the memo)
        "T": (2.134, 1.119, 4.069),
        "G": (3.277, 1.709, 6.285),
        "N": (1.336, 0.750, 2.379),
    }
    for arm, (rr, lo, hi) in expected.items():
        c3 = out[arm]["c3_world"]
        assert c3["rate_ratio"] == pytest.approx(rr, abs=5e-4)
        assert c3["ci"][0] == pytest.approx(lo, abs=5e-4)
        assert c3["ci"][1] == pytest.approx(hi, abs=5e-4)
    # LH-1's own strata (world x band x window) keep every verdict.
    full = {arm: out[arm]["c3_world_band_window"] for arm in out}
    assert full["T"]["rate_ratio"] == pytest.approx(1.969, abs=5e-4)
    assert full["G"]["rate_ratio"] == pytest.approx(3.096, abs=5e-4)
    assert full["N"]["rate_ratio"] == pytest.approx(1.336, abs=5e-4)
    assert full["T"]["lower_above_one"] and full["G"]["lower_above_one"]
    assert not full["N"]["lower_above_one"]
    # The existing H5000 check (C1) clears all three; T raises only a scripted flag.
    for arm in out:
        assert not out[arm]["c1"]["upper_below_zero"]
    assert out["T"]["c1"]["strata_upper_below_zero"] == ["scripted"]
    assert out["T"]["c1"]["mean_of_means"] < 0  # so C3 is a BLOCK under C2's sign rule


@pytest.mark.skipif(not backtest.GROWTH_EPISODES.is_dir(), reason="growth-ceiling records absent")
def test_fixture_equals_a_rebuild_from_the_saved_records(growth_fixture):
    assert backtest.build_fixture() == growth_fixture


# ---------------------------------------------------------------------------
# Recorder seams
# ---------------------------------------------------------------------------
def payload(frame, alive_pre, alive_post, mass_pre, mass_post, food=0, boosted=False, kills=0):
    return {
        "frame": frame,
        "pre": {"alive": np.array([alive_pre]), "logical_mass": np.array([mass_pre])},
        "post": {
            "alive": np.array([alive_post]),
            "logical_mass": np.array([mass_post]),
            "transition_valid": np.array([alive_pre]),
            "food_ate": np.array([food]),
            "boosted": np.array([boosted]),
            "kills": np.array([kills]),
            "segment_count": np.array([mass_post]),
            "frames_since_food": np.array([3]),
        },
    }


def test_recorder_trajectory_hazard_and_prefix():
    hooks = []
    monitor = SimpleNamespace(calls=0)
    monitor.wait_if_unsafe = lambda: setattr(monitor, "calls", monitor.calls + 1)
    rec = LH1Recorder(
        2, 6, 3, on_prefix=lambda: hooks.append(1) or {"x": 1}, monitor=monitor, monitor_every=2
    )
    rec(payload(0, True, True, 499, 500, food=1))
    rec(payload(1, True, True, 500, 499, boosted=True))  # boost burn 1
    rec(payload(2, True, True, 499, 501, food=1, kills=1))  # +2 on one pellet: unexplained
    rec(payload(3, True, True, 501, 502, food=1))
    rec(payload(4, True, False, 502, 0, food=1))  # dies at frame 5 at mass 502
    rec(payload(5, False, False, 0, 0))
    out = rec.result()
    traj = out["trajectory"]
    assert traj["schema"] == "runpod-fanout-trajectory/v2"
    assert traj["frames"] == [2, 4] and traj["mass"] == [499, 502]
    assert traj["final"] == {
        "food": 4,
        "boost": 1,
        "kills": 1,
        "mass_lost": 1,
        "mass_sum": 500 + 499 + 501 + 502,
        "unexplained_gain": 1,
    }
    assert (traj["death_frame"], traj["death_mass"], traj["final_mass"]) == (5, 502, 0)
    assert traj["initial_mass"] == 499
    table = out["hazard"]
    assert table["exposure"]["300-500"] == {"pre": 2, "post": 0}  # frames 1, 3 (mass 499)
    assert table["exposure"]["500-1000"] == {"pre": 1, "post": 2}  # frames 2 | 4, 5
    assert table["deaths"]["500-1000"] == {"pre": 0, "post": 1}
    assert hz.validate_table(table) == []
    prefix = out["prefix_observer"]
    assert prefix["frame"] == 3 and prefix["alive"] and prefix["mass"] == 501
    assert prefix["mass_sum"] == 1500 and prefix["hooks"] == {"x": 1} and hooks == [1]
    assert prefix["hazard"]["exposure"]["500-1000"]["pre"] == 1
    assert out["frames_observed"] == 6 and out["pre_post_mass_mismatch"] == 0
    assert monitor.calls == 3


def test_recorder_refuses_out_of_order_frames_and_counts_mass_mismatch():
    rec = LH1Recorder(50, 10, 5)
    with pytest.raises(RuntimeError):
        rec(payload(1, True, True, 10, 11))
    rec(payload(0, True, True, 10, 11))
    rec(payload(1, True, True, 12, 13))
    assert rec.pre_post_mass_mismatch == 1
    two = payload(2, True, True, 13, 14)
    two["post"]["alive"] = np.array([True, True])
    with pytest.raises(ValueError):
        rec(two)
    with pytest.raises(ValueError):
        LH1Recorder(50, 10, 11)


def test_prefix_tee_feeds_an_exact_prefix_and_restores():
    from src.evaluation.metrics import EvaluationMetricsAccumulator, PostStepState, StepEvents

    module = SimpleNamespace(EvaluationMetricsAccumulator=EvaluationMetricsAccumulator)
    frames = [(True, 10.0 + i, i % 2, False) for i in range(6)] + [(True, 0.0, 0, True)]
    frames += [(False, 0.0, 0, False)] * 3

    def feed(acc, rows):
        for alive_pre, mass, food, death in rows:
            post_alive = alive_pre and not death
            acc.observe(
                alive_pre,
                PostStepState(alive=post_alive, logical_mass=mass if post_alive else 0.0),
                StepEvents(food_eaten=food, death=death, death_cause="self" if death else None),
                acted=alive_pre,
            )

    with prefix_tee(module, 4, clock=lambda: 42.0) as built:
        outer = module.EvaluationMetricsAccumulator(10)
        short = module.EvaluationMetricsAccumulator(4)
    assert module.EvaluationMetricsAccumulator is EvaluationMetricsAccumulator
    feed(outer, frames)
    ref = EvaluationMetricsAccumulator(4)
    feed(ref, frames[:4])
    assert built[0] is outer and outer.prefix.result() == ref.result()
    assert outer.prefix_clock == 42.0
    assert short.prefix is None and len(built) == 2
    full = EvaluationMetricsAccumulator(10)
    feed(full, frames)
    assert outer.result() == full.result()
    # on_frame sees every outer frame (the live engine's safety-monitor seam).
    seen = []
    with prefix_tee(module, 4, on_frame=seen.append):
        hooked = module.EvaluationMetricsAccumulator(10)
    feed(hooked, frames)
    assert seen == list(range(1, len(frames) + 1)) and hooked.result() == full.result()


def test_policy_registry_subclasses_the_installed_class_and_restores():
    from src.simd_env import eval_engine

    original = eval_engine.Vector61SimdPolicy
    with vector61_policy_registry() as built:
        patched = eval_engine.Vector61SimdPolicy
        assert issubclass(patched, original) and patched is not original
        assert built == []
    assert eval_engine.Vector61SimdPolicy is original
    hero = SimpleNamespace(
        veto_slots=frozenset({0}),
        veto_record=lambda env: {"method": "m", "counters": {"decisions": 3}},
        veto_diagnostics=lambda env: {"decisions": 3, "apply_seconds_total": 0.1},
    )
    other = SimpleNamespace(veto_slots=frozenset())
    snap = hero_veto_snapshot([other, hero], "v8")
    assert snap["safety_veto"]["counters"] == {"decisions": 3}
    assert snap["veto_diagnostics"]["decisions"] == 3
    assert hero_veto_snapshot([other], None) == {}
    with pytest.raises(RuntimeError):
        hero_veto_snapshot([other], "v8")


# ---------------------------------------------------------------------------
# Arms and jobs
# ---------------------------------------------------------------------------
def test_fixed_arms_validate_and_resolve():
    for arm in (arms_mod.INCUMBENT, arms_mod.V7_ARM, arms_mod.T_ARM):
        assert arms_mod.validate_arm(arm) == []
    assert arms_mod.veto_triplet(arms_mod.INCUMBENT) == ("v8", 8.0, 4.0)
    assert arms_mod.veto_triplet(arms_mod.V7_ARM) == ("v7", 4.0, None)
    assert arms_mod.veto_triplet(arms_mod.T_ARM) == ("v8", 8.0, None)
    assert arms_mod.arm_method(arms_mod.INCUMBENT) == (
        "free-space-veto/v8-space-and-head(lambda=8.0)"
    )
    assert arms_mod.checkpoint_sha256(arms_mod.T_ARM) == arms_mod.CHAMPION_SHA256
    assert arms_mod.checkpoint_source(arms_mod.V7_ARM, Path("/x")) == Path(
        "/x/champion_a5_freespace_20260621.pth"
    )
    assert callable(arms_mod.live_installer(arms_mod.INCUMBENT))
    with pytest.raises(ValueError):
        arms_mod.live_installer(arms_mod.T_ARM)


def test_candidate_arm_specs_are_checked():
    good = {
        "kind": "vector61",
        "description": "FRP C @ 60k + v8",
        "checkpoint_sha256": "b" * 64,
        "checkpoint_path": "/tmp/frp.pth",
        "veto": {"variant": "v8", "lambda": 8.0, "reference_lambda": None},
    }
    assert arms_mod.validate_arm(good) == []
    assert arms_mod.checkpoint_source(good, Path("/x")) == Path("/tmp/frp.pth")
    bad = dict(good, checkpoint_path=None)
    assert any("required" in e for e in arms_mod.validate_arm(bad))
    bad = dict(good, veto={"variant": "v7", "lambda": 4.0, "reference_lambda": 4.0})
    assert any("does not resolve" in e for e in arms_mod.validate_arm(bad))
    bad = dict(good, veto={"variant": "v99", "lambda": None, "reference_lambda": None})
    assert any("does not resolve" in e for e in arms_mod.validate_arm(bad))
    assert arms_mod.validate_arm({"kind": "raster"})
    assert arms_mod.validate_arm(dict(arms_mod.T_ARM, growth_arm="X"))
    assert arms_mod.validate_arm(dict(good, extra=1))


@pytest.fixture(scope="module")
def cal_job():
    return jobs.calibration_job(COMMIT)


def test_calibration_job_is_the_memo_design(cal_job):
    assert jobs.validate_job(cal_job) == []
    assert jobs.job_counts(cal_job) == {
        "live_parity/live-h10000": 12,
        "main/simd-h10000": 288,
        "prefix_control/simd-h5000": 30,
        "total": 330,
    }
    controls = [e for e in cal_job["episodes"] if e["role"] == "prefix_control"]
    assert sum(e["arm"] == "I" for e in controls) == 24  # gate-1 b: first 8 worlds per mix
    assert sum(e["arm"] == "V7" for e in controls) == 3 and sum(e["arm"] == "T" for e in controls)
    assert cal_job["rules"] == decide.REGISTERED_RULES
    assert cal_job["rules_source"] == jobs.RULES_SOURCE_REGISTERED
    assert cal_job["domain"] == jobs.CALIBRATION_DOMAIN and cal_job["worlds_per_mix"] == 32
    assert set(cal_job["arms"]) == {"I", "V7", "T"}
    assert cal_job["contrasts"][0] == {
        "name": "negative_control",
        "candidate": "I",
        "reference": "V7",
    }
    assert [e["role"] for e in cal_job["episodes"][:12]] == ["live_parity"] * 12
    first4 = set(cal_job["seeds"][:4])
    assert {e["world_seed"] for e in cal_job["episodes"][:12]} == first4
    assert cal_job["profile_digests"] == {
        "10000": jobs.PROFILE_DIGEST_H10000,
        "5000": jobs.PROFILE_DIGEST_H5000,
    }
    shards = [jobs.shard_episodes(cal_job, k, 3) for k in (1, 2, 3)]
    assert sum(len(s) for s in shards) == 330 and [len(s) for s in shards] == [110] * 3
    assert all(sum(e["role"] == "live_parity" for e in s) == 4 for s in shards)
    for k, shard in enumerate(shards):
        # A shard is one paired row set (3 shards x 3 mixes: one mix), every arm on it ...
        assert {e["mix"] for e in shard} == {jobs.MIXES[k]}
        for arm in ("I", "V7", "T"):
            mains = [e for e in shard if e["role"] == "main" and e["arm"] == arm]
            # ... with all 32 main episodes of each (arm, mix) key: the slowdown detector arms.
            assert len(mains) == 32
    # Two shards: rows alternate, each arm still split evenly.
    halves = [jobs.shard_episodes(cal_job, k, 2) for k in (1, 2)]
    assert sum(len(h) for h in halves) == 330 and abs(len(halves[0]) - len(halves[1])) <= 2
    for arm in ("I", "V7", "T"):
        assert [sum(e["role"] == "main" and e["arm"] == arm for e in h) for h in halves] == [48, 48]


FROZEN = {
    "rules": {"c2": "descriptive", "c3": "binding", "c3_bands": list(hz.C3_FALLBACK_BANDS)},
    "rules_source": "calibration-summary:" + "c" * 64,
}


def test_screen_job_declares_up_to_three_candidates():
    spec = dict(arms_mod.V7_ARM, description="candidate")
    job = jobs.screen_job(COMMIT, "frp-c60k", {"C1": spec}, **FROZEN)
    assert jobs.validate_job(job) == []
    assert job["rules"] == FROZEN["rules"]
    # A real screen needs rules frozen by a calibration summary, with a binding C2 or C3.
    unfrozen = jobs.screen_job(COMMIT, "frp-c60k", {"C1": spec})
    assert any("ADOPTABLE calibration" in e for e in jobs.validate_job(unfrozen))
    demoted = jobs.screen_job(
        COMMIT,
        "frp-c60k",
        {"C1": spec},
        **dict(FROZEN, rules=dict(FROZEN["rules"], c3="descriptive")),
    )
    assert any("binding C2 or C3" in e for e in jobs.validate_job(demoted))
    smoke = jobs.screen_job(COMMIT, "frp-c60k", {"C1": spec}, smoke=True, worlds_per_mix=2)
    assert jobs.validate_job(smoke) == [] and smoke["rules"] == decide.REGISTERED_RULES
    assert jobs.job_counts(job) == {
        "main/simd-h10000": 288,
        "prefix_control/simd-h5000": 18,
        "total": 306,
    }
    assert job["domain"] == "apex-lh1-screen-frp-c60k-v1"
    assert jobs.default_root(job) == jobs.ARTIFACTS / "lh1-screen-frp-c60k" / "run-v1"
    with pytest.raises(ValueError):
        jobs.screen_job(COMMIT, "x", {f"C{i}": spec for i in range(4)})
    with pytest.raises(ValueError):
        jobs.screen_job(COMMIT, "Bad_Id", {"C1": spec})
    with pytest.raises(ValueError):
        jobs.screen_job(COMMIT, "frp", {"I": spec})


def test_validate_job_rejects_tampering(cal_job):
    job = copy.deepcopy(cal_job)
    job["episodes"].pop(20)
    assert any("cover every" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["arms"]["I"]["veto"]["lambda"] = 4.0
    assert any("incumbent" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["horizon"] = 20000
    assert jobs.validate_job(job)
    job = copy.deepcopy(cal_job)
    job["episodes"].append(dict(job["episodes"][-1]))
    assert any("duplicate" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["episodes"][0]["engine"] = "simd"
    assert jobs.validate_job(job)
    # Real jobs: seeds re-derived from the domain, controls and live counts pinned, rules
    # as registered for the calibration.
    job = copy.deepcopy(cal_job)
    job["seeds"][0] += 1
    assert any("screen_seeds" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["prefix_control_worlds"]["T"] = 2
    assert any("pre-registered design" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["rules"] = dict(job["rules"], c2="descriptive")
    assert any("as registered" in e for e in jobs.validate_job(job))
    job = copy.deepcopy(cal_job)
    job["rules"] = dict(job["rules"], c3_bands=["1500+"])
    assert any("c3_bands" in e for e in jobs.validate_job(job))
    smoke = jobs.calibration_job(
        COMMIT,
        smoke=True,
        horizon=400,
        prefix_frames=200,
        worlds_per_mix=2,
        prefix_control_worlds={"I": 1},
        live_parity_worlds={"I": 1},
    )
    assert jobs.validate_job(smoke) == [] and jobs.job_counts(smoke)["total"] == 24
    assert smoke["domain"] == jobs.CALIBRATION_SMOKE_DOMAIN


def test_load_profile_pins_both_digests(setup_config):
    assert jobs.load_profile(10000).digest == jobs.PROFILE_DIGEST_H10000
    assert jobs.load_profile(10000).observation_progress_horizon == 5000
    assert jobs.load_profile(5000).digest == jobs.PROFILE_DIGEST_H5000
    assert jobs.load_profile(400, smoke=True).scored_horizon == 400
    with pytest.raises(SystemExit):
        jobs.load_profile(400)


@needs_artifacts
def test_calibration_worlds_are_fresh_and_disjoint_from_every_earlier_bank():
    from research.longh_screen import preflight

    # The calibration's own run root is skipped: after the run it holds these seeds.
    report = preflight.build_report(
        jobs.CALIBRATION_DOMAIN,
        jobs.CALIBRATION_WORLDS_PER_MIX,
        own_domains=[jobs.CALIBRATION_DOMAIN],
        own_output=jobs.CALIBRATION_ROOT,
    )
    assert report["disjoint"], report["overlaps"]
    assert report["seeds"] == jobs.calibration_job(COMMIT)["seeds"]
    assert "apex-growth-ceiling-v1" in report["domains_checked"]
    assert "apex-v8-long-horizon-20261003" in report["domains_checked"]
    assert report["scan"]["growth-ceiling-20261003"]["seeds"] == 20


def test_preflight_collect_and_branch_literals(tmp_path):
    from research.longh_screen import preflight

    out = set()
    preflight.collect({"a": {"world_seed": 5, "x": 6}, "seeds": [7, [8]], "n": 9}, out)
    assert out == {5, 7, 8}
    # Machine-independent: a throwaway repo with a domain literal on each of two branches.
    repo = tmp_path / "repo"
    (repo / "research").mkdir(parents=True)
    _git_ok("init", "-q", "-b", "main", ".", cwd=repo)
    (repo / "research" / "a.py").write_text('STUDY_DOMAIN = "dom-main-v1"\n')
    _git_ok("add", ".", cwd=repo)
    _git_ok("commit", "-q", "-m", "a", cwd=repo)
    _git_ok("checkout", "-q", "-b", "side", cwd=repo)
    (repo / "research" / "b.py").write_text('    SMOKE_DOMAIN = "dom-side-v1"\nX = "nope"\n')
    _git_ok("add", ".", cwd=repo)
    _git_ok("commit", "-q", "-m", "b", cwd=repo)
    _git_ok("checkout", "-q", "main", cwd=repo)
    assert preflight.branch_domain_literals(repo) == ["dom-main-v1", "dom-side-v1"]
    empty = tmp_path / "empty"
    empty.mkdir()
    _git_ok("init", "-q", ".", cwd=empty)
    with pytest.raises(RuntimeError):
        preflight.branch_domain_literals(empty)  # no branch, no literal: fail closed


@needs_artifacts
def test_branch_literals_of_this_repo():
    from research.longh_screen import preflight

    literals = preflight.branch_domain_literals()
    assert "apex-growth-ceiling-v1" in literals and "apex-safety-screen-v1" in literals


# ---------------------------------------------------------------------------
# Decision rules on synthetic entries
# ---------------------------------------------------------------------------
def table(exposure=1000, died=False, band="500-1000", window="pre"):
    t = hz.empty_table()
    t["exposure"][band][window] = exposure
    t["deaths"][band][window] = int(died)
    return t


def entry(arm, mix, seed, mi10, mi5, tab, *, role="main", horizon=10000, death=None):
    return {
        "arm": arm,
        "role": role,
        "engine": "simd",
        "mix": mix,
        "world_seed": seed,
        "horizon": horizon,
        "record": {
            "mass_integral": mi10,
            "deaths": int(death is not None),
            "max_mass": 600.0,
            "probes": {"death_cause": "self" if death else None},
        },
        "prefix": {"record": {"mass_integral": mi5}},
        "hazard": tab,
        "trajectory": {"death_frame": death, "final": {"food": 10, "mass_lost": 2}},
        "prefix_observer": {"food": 6, "mass_lost": 1},
        "wall_seconds": 1.0,
    }


def toy_job(n=32, arms=("C", "R")):
    return {
        "horizon": 10000,
        "prefix_frames": 5000,
        "mixes": list(jobs.MIXES),
        "seeds": list(range(1, n + 1)),
        "arms": {a: {} for a in arms},
        "episodes": [],
    }


def build_idx(job, effect5, effect10, cand_death, ref_death, rng_seed=0, mix_effect=None):
    rng = np.random.default_rng(rng_seed)
    entries = []
    for mix in job["mixes"]:
        shift = (mix_effect or {}).get(mix, 0.0)
        for i, seed in enumerate(job["seeds"]):
            base5, base10 = 300 + rng.normal(0, 50), 380 + rng.normal(0, 80)
            noise5, noise10 = rng.normal(0, 40), rng.normal(0, 60)
            c_died, r_died = i % cand_death == 0, i % ref_death == 0
            entries.append(
                entry(
                    "R",
                    mix,
                    seed,
                    base10,
                    base5,
                    table(died=r_died),
                    death=9000 if r_died else None,
                )
            )
            entries.append(
                entry(
                    "C",
                    mix,
                    seed,
                    base10 + effect10 + shift + noise10,
                    base5 + effect5 + noise5,
                    table(died=c_died),
                    death=9000 if c_died else None,
                )
            )
    return decide.index_entries(entries)


def decision(job, idx, verified=True, complete=True):
    rows, missing = decide.contrast_rows(job, idx, "C", "R")
    assert not missing
    return decide.lh1_decision(rows, prefix_verified=verified, complete=complete)


def test_clear_candidate():
    job = toy_job()
    out = decision(job, build_idx(job, 30, 60, cand_death=5, ref_death=5))
    assert out["outcome"] == decide.CLEAR, out["reasons"]
    assert out["c3"]["verdict"] == decide.CLEAR
    assert out["paired_sds"]["per_mix"]["frozen"]["n"] == 32
    assert set(out["paired_sds"]["stratified_se_d10_at_n"]) == {str(n) for n in decide.SE_SIZES}
    assert out["label"] == "screen (non-authoritative)"


def test_c2_blocks_a_long_horizon_loser():
    job = toy_job()
    out = decision(job, build_idx(job, 10, -150, cand_death=5, ref_death=5))
    assert out["c2"]["verdict"] == decide.BLOCK and out["outcome"] == decide.BLOCK
    assert out["flags"]["front_loading"]


def test_c3_blocks_only_when_c2_point_is_not_positive():
    job = toy_job()
    # Candidate dies 3x as often at mass >= 500; C2 point slightly negative -> BLOCK.
    out = decision(job, build_idx(job, 0, -10, cand_death=2, ref_death=6))
    assert out["c3"]["mh"]["lower_above_one"]
    assert out["c2"]["statistic"]["mean_of_means"] <= 0
    assert out["c3"]["verdict"] == decide.BLOCK and out["outcome"] == decide.BLOCK
    # Same hazard but a clearly positive C2 point -> REASON_REQUIRED, not BLOCK.
    out = decision(job, build_idx(job, 0, 80, cand_death=2, ref_death=6))
    assert out["c3"]["verdict"] == decide.REASON_REQUIRED
    assert out["outcome"] == decide.REASON_REQUIRED
    assert out["c3"]["cluster_bootstrap"]["resamples"] == decide.BOOTSTRAP_RESAMPLES


def test_c3_not_estimable_requires_a_reason():
    job = toy_job()
    out = decision(job, build_idx(job, 30, 60, cand_death=10**6, ref_death=10**6))
    # i % 10**6 == 0 only for i == 0: one death per arm per mix -> estimable
    assert out["c3"]["mh"]["estimable"]
    idx = build_idx(job, 30, 60, cand_death=5, ref_death=5)
    for key, e in idx.items():
        e["hazard"] = table(died=False)
    out = decision(job, idx)
    assert out["c3"]["verdict"] == decide.REASON_REQUIRED
    assert out["outcome"] == decide.REASON_REQUIRED


def test_mix_flags_and_prefix_failure():
    job = toy_job()
    idx = build_idx(job, 30, 60, cand_death=5, ref_death=5, mix_effect={"scripted": -220})
    out = decision(job, idx)
    assert out["c2"]["statistic"]["strata_upper_below_zero"] == ["scripted"]
    assert out["c2"]["verdict"] == decide.REASON_REQUIRED
    out = decision(job, build_idx(job, 30, 60, cand_death=5, ref_death=5), verified=False)
    assert out["c1"]["verdict"] == decide.SEPARATE_CHECK_REQUIRED
    assert out["outcome"] == decide.INCOMPLETE
    out = decision(job, build_idx(job, -200, 60, cand_death=5, ref_death=5))
    assert out["c1"]["verdict"] == decide.BLOCK and out["outcome"] == decide.BLOCK


def test_big_body_signature_flag():
    job = toy_job()
    idx = build_idx(job, 0, 120, cand_death=5, ref_death=5)
    for (role, arm, mix, seed), e in idx.items():
        if arm == "C":
            e["prefix"]["record"]["mass_integral"] = idx[(role, "R", mix, seed)]["prefix"][
                "record"
            ]["mass_integral"]
    out = decision(job, idx)
    assert out["tie_fraction_h5000_pooled"] == 1.0
    assert out["flags"]["big_body_signature_escalate_template_v3"]


def test_too_few_worlds_is_incomplete():
    job = toy_job(n=1)
    rows, _ = decide.contrast_rows(job, build_idx(job, 1, 1, 5, 5), "C", "R")
    assert decide.lh1_decision(rows, prefix_verified=True, complete=True)["outcome"] == (
        decide.INCOMPLETE
    )


# ---------------------------------------------------------------------------
# Prefix identity and live parity
# ---------------------------------------------------------------------------
def nested_pair():
    acc = {
        "mass_integral": 12.5,
        "max_mass": 30.0,
        "mean_mass_alive": 25.0,
        "survival_fraction": 0.5,
        "kills": 0,
        "deaths": 1,
        "probes": {"food_eaten": 3, "death_cause": "self"},
        "probe_unavailable_reasons": {},
        "denominators": {"scored_frames": 4},
    }
    veto = {"method": "m", "counters": {"decisions": 2}}
    diag = {"decisions": 2, "apply_seconds_total": 0.5}
    tab = table(exposure=2)
    main = {
        "prefix": {"record": copy.deepcopy(acc)},
        "prefix_observer": {
            "hooks": {"safety_veto": veto, "veto_diagnostics": dict(diag, apply_seconds_total=9)},
            "hazard": copy.deepcopy(tab),
        },
        "trajectory": {
            "death_frame": 3,
            "frames": [2],
            **{k: [1] for k in decide.TRAJECTORY_SERIES},
        },
    }
    control = {
        "record": {
            **copy.deepcopy(acc),
            "seed": 1,
            "probes": {**acc["probes"], "safety_veto": veto},
            "veto_diagnostics": diag,
        },
        "hazard": copy.deepcopy(tab),
        "trajectory": copy.deepcopy(main["trajectory"]),
    }
    return main, control


def test_prefix_identity_detects_any_difference():
    main, control = nested_pair()
    assert decide.prefix_identity(main, control, 4) == []
    bad = copy.deepcopy(main)
    bad["prefix"]["record"]["deaths"] = 0
    assert decide.prefix_identity(bad, control, 4)[0][0] == "record.deaths"
    bad = copy.deepcopy(main)
    bad["prefix_observer"]["hooks"]["safety_veto"]["counters"]["decisions"] = 3
    assert decide.prefix_identity(bad, control, 4)
    bad = copy.deepcopy(main)
    bad["trajectory"]["death_frame"] = 7  # died after the prefix: control must show None
    assert any(d[0] == "death_frame" for d in decide.prefix_identity(bad, control, 4))
    assert decide.prefix_identity({"prefix": None}, control, 4)


def test_live_parity_compares_record_diagnostics_and_prefix():
    simd = {
        "record": {"a": 1, "vector61_policy": {}, "veto_diagnostics": {"d": 1, "x_seconds": 2}},
        "prefix": {"record": {"m": 1}},
    }
    live = {
        "record": {"a": 1},
        "veto_diagnostics": {"d": 1, "x_seconds": 9},
        "prefix": {"record": {"m": 1}},
    }
    assert not any(decide.live_parity(live, simd).values())
    live["prefix"]["record"]["m"] = 2
    parts = decide.live_parity(live, simd)
    assert parts["prefix"] and not parts["record"]


def test_live_cost_ratio_excludes_safety_pauses():
    job = {"episodes": [{"role": "live_parity", "arm": "I", "mix": "frozen", "world_seed": 1}]}
    simd = {"record": {"a": 1}, "prefix": {"record": {"m": 1}}, "wall_seconds": 5.0}
    live = {
        "record": {"a": 1},
        "veto_diagnostics": None,
        "prefix": {"record": {"m": 1}, "wall_seconds_at_prefix": 40.0},
        "wall_seconds": 100.0,
    }
    idx = {("main", "I", "frozen", 1): simd, ("live_parity", "I", "frozen", 1): live}
    assert decide.live_parity_report(job, idx)["live_h_over_prefix_cost_ratio"] == 2.5
    # 20 s paused before frame 5000 and 30 s in total: active 70 / 20.
    live["prefix"]["paused_seconds_at_prefix"] = 20.0
    live["paused_seconds"] = 30.0
    assert decide.live_parity_report(job, idx)["live_h_over_prefix_cost_ratio"] == 3.5


# ---------------------------------------------------------------------------
# Calibration kill rules
# ---------------------------------------------------------------------------
def fake_report(
    outcome,
    c2="CLEAR",
    c3="CLEAR",
    sd=200.0,
    corr=0.7,
    mean5=30.0,
    mean10=60.0,
    deaths=60,
    c1="CLEAR",
):
    per_mix = {
        mix: {
            "n": 32,
            "mean_d5": mean5,
            "mean_d10": mean10,
            "sd_d5": sd / 2,
            "sd_d10": sd,
            "corr_d5_d10": corr,
        }
        for mix in jobs.MIXES
    }
    return {
        "missing_pairs": [],
        "decision": {
            "outcome": outcome,
            "c1": {"verdict": c1},
            "c2": {"verdict": c2},
            "c3": {"verdict": c3, "mh": {"events_candidate": deaths, "events_baseline": deaths}},
            "paired_sds": {
                "per_mix": per_mix,
                "stratified_se_d10_at_n": {"48": sd * math.sqrt(3) / (3 * math.sqrt(48))},
            },
        },
    }


PREFIX_OK = {"verified": True, "identical": 24, "planned": 24}
PARITY_OK = {
    "rows": [{"prefix_identical": True}] * 12,
    "missing": [],
    "all_identical": True,
    "identical": 12,
    "planned": 12,
    "live_h_over_prefix_cost_ratio": 1.6,
}


def test_k_rules_pass_on_a_benign_calibration():
    neg = fake_report(decide.CLEAR, sd=250.0, mean10=50.0)
    rules = calibrate.k_rules(neg, PREFIX_OK, PARITY_OK)
    assert not any(r["fires"] for name, r in rules.items() if name != "K6_model_miss")
    assert rules["K2_variance"]["stratified_se_d10_at_63"] == pytest.approx(
        250.0 * math.sqrt(3) / (3 * math.sqrt(63))
    )


def test_k_rules_fire_on_their_triggers():
    neg = fake_report(decide.CLEAR, sd=420.0, corr=0.95, mean5=30.0, mean10=60.0)
    parity = dict(PARITY_OK, all_identical=False, live_h_over_prefix_cost_ratio=2.5)
    parity["rows"] = [{"prefix_identical": False}]
    prefix = dict(PREFIX_OK, verified=False)
    rules = calibrate.k_rules(neg, prefix, parity)
    for name in ("K1_prefix_identity", "K2_variance", "K3_parity", "K4_live_cost", "K5_redundancy"):
        assert rules[name]["fires"], name
    assert "abandon template v3" in rules["K3_parity"]["action"]
    near = fake_report(decide.CLEAR)
    for mix, (m, s) in {"frozen": (93, 268), "scripted": (20, 251), "mixed": (38, 213)}.items():
        near["decision"]["paired_sds"]["per_mix"][mix].update(mean_d10=m * 1.1, sd_d10=s * 0.9)
    assert not calibrate.k_rules(near, PREFIX_OK, PARITY_OK)["K6_model_miss"]["fires"]


def test_g_rules_on_fixed_reports():
    neg, pos = fake_report(decide.CLEAR), fake_report(decide.BLOCK, c3=decide.BLOCK)
    rules = calibrate.g_rules(neg, pos, PREFIX_OK)
    assert not any(r["fires"] for r in rules.values())
    rules = calibrate.g_rules(
        fake_report(decide.REASON_REQUIRED, c2="REASON_REQUIRED"), pos, PREFIX_OK
    )
    assert rules["G1_negative_control_clear"]["fires"]
    # A descriptive (DROPPED) rule is not judged by G1.
    rules = calibrate.g_rules(fake_report(decide.CLEAR, c2=decide.DROPPED), pos, PREFIX_OK)
    assert not rules["G1_negative_control_clear"]["fires"]
    # A prefix mismatch alone does not fail the negative control (G5 handles it).
    neg_sep = fake_report(decide.INCOMPLETE, c1=decide.SEPARATE_CHECK_REQUIRED)
    rules = calibrate.g_rules(neg_sep, pos, dict(PREFIX_OK, verified=False))
    assert not rules["G1_negative_control_clear"]["fires"] and rules["G5_prefix_control"]["fires"]
    rules = calibrate.g_rules(
        neg, fake_report(decide.REASON_REQUIRED, c3="REASON_REQUIRED"), PREFIX_OK
    )
    assert rules["G2_positive_control_blocked"]["fires"]
    # A C1 BLOCK of T does not count: G2 needs C2 or C3.
    rules = calibrate.g_rules(neg, fake_report(decide.BLOCK, c1=decide.BLOCK), PREFIX_OK)
    assert rules["G2_positive_control_blocked"]["fires"]
    rules = calibrate.g_rules(fake_report(decide.CLEAR, sd=450.0), pos, PREFIX_OK)
    assert rules["G3_paired_sd10"]["fires"]
    rules = calibrate.g_rules(neg, fake_report(decide.BLOCK, c2=decide.BLOCK, deaths=30), PREFIX_OK)
    assert rules["G4_c3_informative_deaths"]["fires"]
    kills = {
        **calibrate.k_rules(neg, PREFIX_OK, PARITY_OK),
        **calibrate.g_rules(neg, pos, PREFIX_OK),
    }
    verdict = calibrate.lh1_verdict(True, True, kills)
    assert verdict == calibrate.ADOPTABLE
    frozen = calibrate.freeze(neg, pos, kills, lh1_verdict=verdict, rules=decide.REGISTERED_RULES)
    assert frozen["lh1_worlds_per_mix"] == 48 and frozen["lh1_rules"] == decide.REGISTERED_RULES
    assert frozen["measured"]["negative_control"]["c2_deficit_blocked_80pct_at_48"] > 0
    assert frozen["measured"]["positive_control"]["c3_informative_deaths_per_arm"] == 60
    killed = calibrate.freeze(neg, pos, kills, lh1_verdict="KILLED", rules=decide.REGISTERED_RULES)
    assert killed["lh1_worlds_per_mix"] is None and killed["lh1_rules"] is None


def _kills(**fires):
    neg = fake_report(decide.CLEAR, sd=250.0, mean10=50.0)
    kills = {
        **calibrate.k_rules(neg, PREFIX_OK, PARITY_OK),
        **calibrate.g_rules(neg, fake_report(decide.BLOCK, c2=decide.BLOCK), PREFIX_OK),
    }
    for name in kills:
        if name.startswith("K"):
            kills[name]["fires"] = bool(fires.get(name.split("_")[0], False))
    return kills


@pytest.mark.parametrize(
    "fires, verdict, modes",
    [
        ({}, calibrate.BUILD, ["S", "L"]),
        ({"K3": True}, calibrate.BUILD, ["L"]),
        ({"K2": True}, calibrate.BUILD, ["S"]),
        ({"K4": True}, calibrate.BUILD, ["S"]),
        ({"K3": True, "K4": True}, calibrate.KILLED, []),  # no mode survives (K2 not firing)
        ({"K2": True, "K3": True}, calibrate.KILLED, []),
        ({"K1": True}, calibrate.KILLED, []),
        ({"K5": True}, calibrate.KILLED, []),
        ({"K6": True}, calibrate.PENDING_OC_RERUN, ["S", "L"]),
        ({"K6": True, "K3": True, "K4": True}, calibrate.KILLED, []),
    ],
)
def test_template_v3_needs_a_surviving_mode(fires, verdict, modes):
    out = calibrate.template_v3_verdict(True, True, _kills(**fires))
    assert out == {"verdict": verdict, "modes": modes}
    assert calibrate.template_v3_verdict(True, False, _kills(**fires))["verdict"] == "INCOMPLETE"


def test_k6_follow_up_is_pending_not_silent():
    neg, pos = fake_report(decide.CLEAR), fake_report(decide.BLOCK, c2=decide.BLOCK)
    kills = _kills(K6=True)
    frozen = calibrate.freeze(neg, pos, kills, lh1_verdict="ADOPTABLE", rules=REG)
    assert frozen["m10"] is None and frozen["oc_rerun"]["status"] == "PENDING"
    assert "0.75" in frozen["oc_rerun"]["stop_rule"]
    assert kills["K6_model_miss"]["projected_fire_probability_if_model_true"] == 0.75
    frozen = calibrate.freeze(neg, pos, _kills(), lh1_verdict="ADOPTABLE", rules=REG)
    assert frozen["m10"] == 40.0 and frozen["oc_rerun"]["status"] == "NOT_REQUIRED"


# ---------------------------------------------------------------------------
# The calibration report end to end on synthetic entries: G3/G4 fix the rule set, then
# G1/G2 are judged on the adopted LH-1 (protocol section 6)
# ---------------------------------------------------------------------------
REG = decide.REGISTERED_RULES


def zvec(n, seed):
    z = np.random.default_rng(seed).standard_normal(n)
    return (z - z.mean()) / z.std(ddof=1)


def every(k, band="500-1000", other=None):
    """Death plan: world g dies in ``band`` when g % k == 0 (else in ``other`` if given)."""
    return lambda g: band if g % k == 0 else other


def cal_index(
    *, n=32, neg10=60.0, neg_sd10=200.0, pos10=-120.0, pos_sd10=200.0, neg_mix10=None, deaths=None
):
    """Main entries of I, V7, T with exact per-mix paired means/SDs of D10 and death plans."""
    plans = {"I": every(2), "V7": every(2), "T": every(1)}
    plans.update(deaths or {})
    job = toy_job(n, arms=("I", "V7", "T"))
    job["contrasts"] = [dict(c) for c in jobs.CALIBRATION_CONTRASTS]
    job["rules"] = dict(REG)
    entries = []
    for k, mix in enumerate(job["mixes"]):
        za, zb, zc, zd = (zvec(n, 10 * k + j) for j in range(4))
        for i, seed in enumerate(job["seeds"]):
            i10, i5 = 2000 + 300 * za[i], 1000 + 150 * zb[i]
            arms = {
                "I": (i10, i5),
                "V7": (
                    i10 - ((neg_mix10 or {}).get(mix, neg10) + neg_sd10 * zc[i]),
                    i5 - (30 + 60 * zc[i]),
                ),
                "T": (i10 + pos10 + pos_sd10 * zd[i], i5 + 10 + 60 * zd[i]),
            }
            for arm, (mi10, mi5) in arms.items():
                band = plans[arm](i + n * k)
                tab = hz.empty_table()
                tab["exposure"]["300-500"]["pre"] = 1000
                tab["exposure"]["500-1000"]["pre"] = 1000
                if band:
                    tab["deaths"][band]["pre"] = 1
                entries.append(entry(arm, mix, seed, mi10, mi5, tab, death=4000 if band else None))
    return job, decide.index_entries(entries)


@pytest.fixture
def controls_ok(monkeypatch):
    monkeypatch.setattr(decide, "prefix_control_report", lambda job, idx: dict(PREFIX_OK))
    monkeypatch.setattr(decide, "live_parity_report", lambda job, idx: dict(PARITY_OK))


def report_of(**kw):
    job, idx = cal_index(**kw)
    return calibrate.calibration_report(job, idx, True)


def test_calibration_as_registered_is_adoptable(controls_ok):
    rep = report_of()
    v, k = rep["verdicts"], rep["kill_rules"]
    assert not k["G3_paired_sd10"]["fires"] and not k["G4_c3_informative_deaths"]["fires"]
    assert rep["rules_adopted"] == REG and rep["contrasts_as_registered"] is None
    assert v["lh1"] == "ADOPTABLE" and v["lh1_rules"] == REG and v["lh1_c3"] == "keep (mass >= 500)"
    assert k["G2_positive_control_blocked"]["blocked_by"] == ["c2", "c3"]
    assert rep["freeze"]["lh1_worlds_per_mix"] == 48


def test_g3_drops_c2_and_t_must_be_blocked_by_c3(controls_ok):
    rep = report_of(pos_sd10=450.0)
    v, k = rep["verdicts"], rep["kill_rules"]
    assert k["G3_paired_sd10"]["fires"] and v["lh1_c2_dropped"]
    pos = rep["contrasts"]["positive_control"]["decision"]
    assert pos["c2"]["verdict"] == decide.DROPPED and pos["c2"]["verdict_if_binding"] == "BLOCK"
    assert pos["c3"]["verdict"] == decide.BLOCK  # C2's pooled point (<= 0) still gates C3
    assert k["G2_positive_control_blocked"]["blocked_by"] == ["c3"]
    assert v["lh1"] == "ADOPTABLE" and v["lh1_rules"]["c2"] == decide.DESCRIPTIVE
    assert rep["contrasts_as_registered"]["positive_control"]["decision"]["c2"]["verdict"] == (
        decide.BLOCK
    )


def test_g3_with_t_blocked_only_by_c2_demotes(controls_ok):
    # T dies no more than v8 once big: only C2 could block it, and G3 drops C2.
    rep = report_of(pos_sd10=450.0, deaths={"T": every(2)})
    v, k = rep["verdicts"], rep["kill_rules"]
    assert k["G2_positive_control_blocked"]["fires"] and v["lh1"] == "DEMOTED"
    assert rep["g1_g2_as_registered"]["G2_fires"] is False  # the blocker the old code missed
    assert v["lh1_rules"] is None and rep["freeze"]["lh1_worlds_per_mix"] is None


def test_g4_switches_c3_to_mass_300_when_both_contrasts_reach_40(controls_ok):
    def big_or_mid(g):  # I and V7: 24 deaths at mass >= 500, 24 more at 300-500
        return "500-1000" if g % 4 == 0 else ("300-500" if g % 4 == 1 else None)

    plans = {"I": big_or_mid, "V7": big_or_mid, "T": every(2, other="300-500")}
    rep = report_of(deaths=plans)
    v, k = rep["verdicts"], rep["kill_rules"]
    g4 = k["G4_c3_informative_deaths"]
    assert g4["fires"] and g4["min_informative_deaths_per_arm"]["positive_control"] == 24
    assert g4["fallback"]["switch_to_mass_300"]
    assert v["lh1_c3"] == "switch to mass >= 300"
    pos = rep["contrasts"]["positive_control"]["decision"]
    assert pos["c3"]["bands"] == list(hz.C3_FALLBACK_BANDS) and pos["c3"]["verdict"] == "BLOCK"
    assert v["lh1"] == "ADOPTABLE" and v["lh1_rules"]["c3_bands"] == list(hz.C3_FALLBACK_BANDS)


def test_g4_drops_c3_and_t_must_be_blocked_by_c2(controls_ok):
    rep = report_of(deaths={"I": every(6), "V7": every(6)})
    v, k = rep["verdicts"], rep["kill_rules"]
    assert k["G4_c3_informative_deaths"]["fallback"]["drop_c3"] and v["lh1_c3"] == "drop"
    pos = rep["contrasts"]["positive_control"]["decision"]
    assert pos["c3"]["verdict"] == decide.DROPPED and pos["c2"]["verdict"] == decide.BLOCK
    assert v["lh1"] == "ADOPTABLE" and v["lh1_rules"]["c3"] == decide.DESCRIPTIVE


def test_g3_and_g4_drop_both_long_horizon_rules_demotes(controls_ok):
    rep = report_of(pos_sd10=450.0, deaths={"I": every(6), "V7": every(6)})
    v, k = rep["verdicts"], rep["kill_rules"]
    assert v["lh1_c2_dropped"] and v["lh1_c3"] == "drop"
    g2 = k["G2_positive_control_blocked"]
    assert g2["fires"] and g2["binding_long_horizon_rules"] == [] and "C1" in g2["action"]
    assert v["lh1"] == "DEMOTED" and not k["G1_negative_control_clear"]["fires"]


def test_g1_is_judged_on_the_adopted_rules(controls_ok):
    # v8 - v7 carries a scripted-mix C2 flag; G3 (from T's SD) drops C2, so it no longer counts.
    rep = report_of(pos_sd10=450.0, neg_mix10={"scripted": -150.0})
    assert rep["contrasts_as_registered"]["negative_control"]["decision"]["c2"]["verdict"] == (
        decide.REASON_REQUIRED
    )
    assert rep["g1_g2_as_registered"]["G1_fires"] is True
    assert not rep["kill_rules"]["G1_negative_control_clear"]["fires"]
    assert rep["verdicts"]["lh1"] == "ADOPTABLE"
    # The same flag with C2 binding kills LH-1.
    rep = report_of(neg_mix10={"scripted": -150.0})
    assert rep["kill_rules"]["G1_negative_control_clear"]["fires"]
    assert rep["verdicts"]["lh1"] == "KILLED"


def test_g1_block_kills_even_when_t_is_blocked(controls_ok):
    rep = report_of(neg10=-150.0)
    assert rep["kill_rules"]["G1_negative_control_clear"]["blocked_by_c2_or_c3"]
    assert rep["verdicts"]["lh1"] == "KILLED"
    assert rep["freeze"]["lh1_worlds_per_mix"] is None


def test_incomplete_calibration_has_no_verdict(controls_ok):
    job, idx = cal_index()
    rep = calibrate.calibration_report(job, idx, False)
    assert rep["verdicts"]["lh1"] == "INCOMPLETE"
    assert rep["verdicts"]["template_v3"] == "INCOMPLETE"


# ---------------------------------------------------------------------------
# Analysis loading and the CLI's refusals / writer
# ---------------------------------------------------------------------------
def test_entry_validation_and_platform(cal_job):
    ep = next(e for e in cal_job["episodes"] if e["role"] == "main" and e["arm"] == "T")
    good = {
        "schema_version": jobs.ENTRY_SCHEMA,
        "study": cal_job["study"],
        "job_id": cal_job["job_id"],
        "repo_commit": cal_job["repo_commit"],
        "arm": "T",
        "arm_spec": dict(arms_mod.T_ARM),
        "hero_sha256": arms_mod.CHAMPION_SHA256,
        "safety_veto_method": "free-space-veto/v8-space-and-head(lambda=8.0)",
        "horizon": 10000,
        "engine": "simd",
        "role": "main",
        "episode_key": jobs.episode_key(ep),
        "pre_post_mass_mismatch": 0,
        "prefix": {"record": {"mass_integral": 1.0}},
        "record": {"evaluation_profile_digest": jobs.PROFILE_DIGEST_H10000},
    }
    assert an.entry_problems(cal_job, good) == []
    assert an.entry_problems(cal_job, dict(good, safety_veto_method="x"))
    assert an.entry_problems(cal_job, dict(good, arm_spec=dict(arms_mod.V7_ARM)))
    assert an.entry_problems(cal_job, dict(good, pre_post_mass_mismatch=2))
    assert an.entry_problems(cal_job, dict(good, record={"evaluation_profile_digest": "x"}))
    assert an.platform_report([{"platform": {"platform_id": "a"}}] * 2)["single_platform"]
    assert not an.platform_report(
        [{"platform": {"platform_id": "a"}}, {"platform": {"platform_id": "b"}}]
    )["single_platform"]


def test_write_entry_is_create_only_and_verifies_duplicates(tmp_path):
    e = {"a": 1, "wall_seconds": 3.0, "platform": {"p": 1}}
    assert lh1.write_entry(tmp_path, "x/y.json", e) == "written"
    assert lh1.write_entry(tmp_path, "x/y.json", dict(e, wall_seconds=9.0)) == "duplicate-verified"
    assert lh1.write_entry(tmp_path, "x/y.json", dict(e, a=2)) == "DIVERGENT"
    assert json.loads((tmp_path / "x" / "y.json").read_text())["a"] == 1


def run_args(*extra):
    return lh1.parse_args(["run", *extra])


def test_run_refusals(tmp_path, monkeypatch, cal_job):
    from research.death_census_v8_20261003 import census

    job_path = tmp_path / "job.json"
    for k, v in lh1.REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    monkeypatch.setattr(lh1, "dirty_paths", lambda *_a: [])
    monkeypatch.setattr(lh1, "head_matches_job_commit", lambda *_a: None)
    a = run_args("--job", str(job_path), "--shard", "1")
    assert "intent missing" in lh1.run_refusal(a, cal_job)
    assert "smoke" in lh1.run_refusal(
        run_args("--job", str(job_path), "--shard", "1", "--smoke"), cal_job
    )
    assert "shards" in lh1.run_refusal(
        run_args("--job", "j", "--shard", "1", "--shards", "4"), cal_job
    )
    smoke = dict(cal_job, smoke=True)
    s = run_args("--job", "j", "--shard", "1", "--smoke")
    assert lh1.run_refusal(s, smoke) is None
    monkeypatch.setattr(census, "on_ac_power", lambda: False)
    assert "AC Power" in lh1.run_refusal(s, smoke)
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: False)
    assert "lid" in lh1.run_refusal(s, smoke)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    assert "environment" in lh1.run_refusal(s, smoke)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(lh1, "dirty_paths", lambda *_a: ["x.py"])
    assert "dirty" in lh1.run_refusal(a, cal_job)
    assert "smoke-only" in lh1.run_refusal(
        run_args("--job", str(job_path), "--shard", "1", "--max-episodes", "2"), cal_job
    )


def test_make_job_refuses_a_dirty_tree_and_real_overrides(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lh1, "dirty_paths", lambda *_a: ["x.py"])
    args = lh1.parse_args(["make-job", "--kind", "calibration", "--out", str(tmp_path / "j.json")])
    assert lh1.make_job_main(args) == 2
    monkeypatch.setattr(lh1, "dirty_paths", lambda *_a: [])
    args = lh1.parse_args(
        ["make-job", "--kind", "calibration", "--horizon", "400", "--out", str(tmp_path / "j.json")]
    )
    assert lh1.make_job_main(args) == 2
    assert "smoke-only" in capsys.readouterr().err
    assert not (tmp_path / "j.json").exists()


# ---------------------------------------------------------------------------
# Opt-in: tiny real episodes (LH1_TINY_ROLLOUT=1), one shared CPU slot, AC + lid
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not TINY, reason="plays episodes; set LH1_TINY_ROLLOUT=1")
def test_tiny_episodes_match_plain_runs_growth_t_and_live(setup_config):
    from research.apex_safety_20260926 import dev_screen as ds
    from research.death_census_v8_20261003 import census
    from research.growth_ceiling_20261003 import growth
    from research.longh_screen import episode as ep_mod
    from src.simd_env.eval_engine import run_simd_eval

    if not (census.on_ac_power() and census.lid_open()):
        pytest.skip("needs AC power and an open lid")
    slots = ds.acquire_cpu_slots(lh1.SLOT_ROOT, 1, 600.0, pool=3)
    try:
        ds._configure_torch()
        horizon, prefix = 300, 150
        job = jobs.calibration_job(
            COMMIT,
            smoke=True,
            horizon=horizon,
            prefix_frames=prefix,
            worlds_per_mix=1,
            mixes=("frozen",),
            prefix_control_worlds={"I": 1, "V7": 1, "T": 1},
            live_parity_worlds={"I": 1},
        )
        lookup = ds.agent_lookup({sha: str(ds.DEFAULT_CHECKPOINT_DIR / n) for n, sha in ds.POOL})
        prof_h = jobs.load_profile(horizon, smoke=True)
        prof_p = jobs.load_profile(prefix, smoke=True)
        by = {(e["role"], e["arm"]): e for e in job["episodes"]}
        inc = ep_mod.play_simd(
            by[("main", "I")], arms_mod.INCUMBENT, lookup, prof_h, prefix_frames=prefix, stride=50
        )
        # The seams change nothing: the record equals a plain run_simd_eval record.
        ep = by[("main", "I")]
        seed = ep["world_seed"]
        roster = [lookup[s] for s in ep["roster_member_sha256s"]]
        plain = run_simd_eval(
            lookup[arms_mod.CHAMPION_SHA256],
            roster,
            horizon,
            [seed],
            profile=prof_h,
            opponent_specs_by_world={seed: roster},
            mix_id=ep["mix"],
            vector61=True,
            hero_safety_veto="v8",
            vector61_forward="rowwise",
            hero_safety_veto_lambda=8.0,
            hero_safety_veto_reference_lambda=4.0,
        )[0]
        assert decide.strip_timing(ep_mod.normalize(plain)) == decide.strip_timing(inc["record"])
        # Prefix control: an H150 run equals the first 150 frames of the H300 run.
        ctl = ep_mod.play_simd(
            by[("prefix_control", "I")],
            arms_mod.INCUMBENT,
            lookup,
            prof_p,
            prefix_frames=prefix,
            stride=50,
        )
        assert decide.prefix_identity(inc, ctl, prefix) == []
        # Arm T equals the growth-ceiling study's own arm T on the same world.
        t_entry = ep_mod.play_simd(
            by[("main", "T")], arms_mod.T_ARM, lookup, prof_h, prefix_frames=prefix, stride=50
        )
        g_ep = {
            "wrapper": growth.WRAPPER,
            "arm": "T",
            "mix": ep["mix"],
            "world_seed": seed,
            "world_index": 0,
            "horizon": horizon,
            "engine": "simd",
            "roster_member_sha256s": ep["roster_member_sha256s"],
        }
        g_entry = growth.play_episode(g_ep, lookup, prof_h)
        assert growth.deterministic_view(g_entry["record"]) == growth.deterministic_view(
            t_entry["record"]
        )
        # The calibration's V7 and T prefix controls equal their nested prefixes too.
        t_ctl = ep_mod.play_simd(
            by[("prefix_control", "T")],
            arms_mod.T_ARM,
            lookup,
            prof_p,
            prefix_frames=prefix,
            stride=50,
        )
        assert decide.prefix_identity(t_entry, t_ctl, prefix) == []
        v7_main = ep_mod.play_simd(
            by[("main", "V7")], arms_mod.V7_ARM, lookup, prof_h, prefix_frames=prefix, stride=50
        )
        v7_ctl = ep_mod.play_simd(
            by[("prefix_control", "V7")],
            arms_mod.V7_ARM,
            lookup,
            prof_p,
            prefix_frames=prefix,
            stride=50,
        )
        assert decide.prefix_identity(v7_main, v7_ctl, prefix) == []
        # Live parity at this horizon, with the safety monitor polled every 50 frames.
        polls = []
        monitor = SimpleNamespace(paused_seconds=0.0, wait_if_unsafe=lambda: polls.append(1))
        live = ep_mod.play_live(
            by[("live_parity", "I")],
            arms_mod.INCUMBENT,
            lookup,
            prof_h,
            prefix_frames=prefix,
            monitor=monitor,
        )
        assert len(polls) == horizon // 50
        assert live["paused_seconds"] == 0.0 and live["prefix"]["paused_seconds_at_prefix"] == 0.0
        assert not any(decide.live_parity(live, inc).values())
    finally:
        ds.release_cpu_slots(slots)


# ---------------------------------------------------------------------------
# analyze() end to end on synthetic episode files
# ---------------------------------------------------------------------------
def synthetic_entry(job, ep):
    arm = job["arms"][ep["arm"]]
    h, p = int(ep["horizon"]), int(job["prefix_frames"])
    bump = {"I": 0.0, "V7": -5.0, "T": -40.0}.get(ep["arm"], -5.0) + (int(ep["world_seed"]) % 7)
    acc = {
        "mass_integral": 100.0 + bump,
        "max_mass": 600.0,
        "mean_mass_alive": 200.0,
        "survival_fraction": 0.5,
        "kills": 0,
        "deaths": 1,
        "probes": {"food_eaten": 9, "death_cause": "self"},
        "probe_unavailable_reasons": {},
        "denominators": {"scored_frames": p},
    }
    tab = table(exposure=100, died=True, window="pre")
    traj = {"death_frame": 150, "frames": [50, 100], "final": {"food": 9, "mass_lost": 1}}
    traj.update({k: [1, 2] for k in decide.TRAJECTORY_SERIES})
    veto = {"method": arms_mod.arm_method(arm), "counters": {"decisions": 150}}
    entry = {
        "schema_version": jobs.ENTRY_SCHEMA,
        "authority": jobs.AUTHORITY[job["kind"]],
        "study": job["study"],
        "job_id": job["job_id"],
        "repo_commit": job["repo_commit"],
        "arm": ep["arm"],
        "arm_spec": dict(arm),
        "role": ep["role"],
        "engine": ep["engine"],
        "mix": ep["mix"],
        "world_seed": ep["world_seed"],
        "world_index": ep["world_index"],
        "horizon": h,
        "hero_sha256": arms_mod.checkpoint_sha256(arm),
        "safety_veto_method": arms_mod.arm_method(arm),
        "episode_key": jobs.episode_key(ep),
        "spec_sha256": jobs.spec_sha256(ep),
        "platform": {"platform_id": "mac"},
        "pre_post_mass_mismatch": 0,
        "wall_seconds": 2.0 if ep["engine"] == "live" else 1.0,
        "hazard": tab,
        "trajectory": traj,
        "prefix_observer": {
            "food": 9,
            "mass_lost": 1,
            "hazard": tab,
            "hooks": {"safety_veto": veto},
        },
    }
    record = {**copy.deepcopy(acc), "seed": ep["world_seed"], "evaluation_profile_digest": "x"}
    record["probes"]["safety_veto"] = veto
    if ep["role"] == "prefix_control":
        entry.update(record=record, prefix=None)
    else:
        record["mass_integral"] = 90.0 + 2 * bump
        entry.update(record=record, prefix={"record": acc, "wall_seconds_at_prefix": 1.0})
    if ep["engine"] == "live":
        entry["veto_diagnostics"] = None
    return entry


def test_analyze_end_to_end_on_synthetic_files(tmp_path):
    job = jobs.calibration_job(
        COMMIT,
        smoke=True,
        horizon=400,
        prefix_frames=200,
        worlds_per_mix=3,
        prefix_control_worlds={"I": 1},
        live_parity_worlds={"I": 1},
    )
    for ep in job["episodes"]:
        lh1.write_entry(tmp_path / "episodes", jobs.episode_key(ep), synthetic_entry(job, ep))
    out = an.analyze(job, tmp_path)
    assert out["problems"] == [] and out["missing"] == []
    cal = out["calibration"]
    assert cal["prefix_controls"]["verified"] and cal["live_parity"]["all_identical"]
    assert cal["live_parity"]["live_h_over_prefix_cost_ratio"] == pytest.approx(2.0)
    assert set(cal["contrasts"]) == {"negative_control", "positive_control"}
    assert cal["verdicts"]["lh1"] in ("ADOPTABLE", "KILLED", "DEMOTED")
    assert cal["rules_registered"] == decide.REGISTERED_RULES
    assert set(out["descriptives"]) == {"I", "V7", "T"}
    assert out["counts"]["episodes"] == len(job["episodes"])
    written = an.write_summary(tmp_path, "summary.json", out)
    again = an.write_summary(tmp_path, "summary.json", out)
    assert written.name == "summary.json" and again != written
    # A tampered file is reported, and a missing one refuses without --allow-missing.
    key = jobs.episode_key(job["episodes"][-1])
    (tmp_path / "episodes" / key).unlink()
    with pytest.raises(SystemExit):
        an.analyze(job, tmp_path)
    partial = an.analyze(job, tmp_path, allow_missing=True)
    assert partial["missing"] == [key]
    bad = synthetic_entry(job, job["episodes"][-1])
    bad["spec_sha256"] = "0" * 64
    lh1.write_entry(tmp_path / "episodes", key, bad)
    assert an.analyze(job, tmp_path)["outcome"] == "INVALID"


def test_analyze_screen_applies_the_jobs_frozen_rules(tmp_path):
    spec = dict(arms_mod.V7_ARM, description="candidate")
    job = jobs.screen_job(
        COMMIT,
        "frp-c60k",
        {"C1": spec},
        smoke=True,
        horizon=400,
        prefix_frames=200,
        worlds_per_mix=3,
        prefix_control_worlds={"I": 1, "C1": 1},
        **FROZEN,
    )
    assert jobs.validate_job(job) == []
    for ep in job["episodes"]:
        lh1.write_entry(tmp_path / "episodes", jobs.episode_key(ep), synthetic_entry(job, ep))
    out = an.analyze(job, tmp_path)
    assert out["problems"] == [] and out["rules"]["rules"] == FROZEN["rules"]
    decision = out["contrasts"][0]["decision"]
    assert decision["rules"] == FROZEN["rules"] and decision["c2"]["verdict"] == decide.DROPPED
    assert decision["c3"]["bands"] == list(hz.C3_FALLBACK_BANDS)


def test_adopted_rules_come_only_from_an_adoptable_summary(tmp_path):
    path = tmp_path / "summary.json"
    with pytest.raises(SystemExit):
        lh1.adopted_rules_from_summary(path)
    good = {
        "kind": "calibration",
        "missing": [],
        "problems": [],
        "calibration": {"verdicts": {"lh1": "ADOPTABLE", "lh1_rules": FROZEN["rules"]}},
    }
    path.write_text(json.dumps(good))
    out = lh1.adopted_rules_from_summary(path)
    assert out["rules"] == FROZEN["rules"]
    assert out["rules_source"] == f"calibration-summary:{jobs.file_sha256(path)}"
    for bad in (
        {**good, "calibration": {"verdicts": {"lh1": "DEMOTED", "lh1_rules": None}}},
        {**good, "missing": ["x"]},
        {
            **good,
            "calibration": {
                "verdicts": {
                    "lh1": "ADOPTABLE",
                    "lh1_rules": dict(REG, c2="descriptive", c3="descriptive"),
                }
            },
        },
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            lh1.adopted_rules_from_summary(path)


def test_analyze_refuses_decision_code_drift(tmp_path, monkeypatch, capsys, cal_job):
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(cal_job))
    monkeypatch.setattr(
        lh1, "decision_code_drift", lambda commit: ["research/longh_screen/decide.py"]
    )
    args = lh1.parse_args(["analyze", "--job", str(job_path), "--root", str(tmp_path)])
    assert lh1.analyze_main(args) == 2
    assert "decision code differs" in capsys.readouterr().err
    monkeypatch.setattr(lh1, "decision_code_drift", lambda commit: None)
    assert lh1.analyze_main(args) == 2
    assert set(lh1.DECISION_FILES) >= {
        "research/longh_screen/decide.py",
        "research/longh_screen/calibrate.py",
        "src/evaluation/screen_stats.py",
    }


def test_decision_code_drift_reads_git_diff(monkeypatch):
    calls = []

    def fake_git(*args):
        calls.append(args)
        return "research/longh_screen/decide.py\n"

    monkeypatch.setattr(lh1, "_git", fake_git)
    assert lh1.decision_code_drift("b" * 40) == ["research/longh_screen/decide.py"]
    assert calls[0][:3] == ("diff", "--name-only", "b" * 40)
    assert set(calls[0][4:]) == set(lh1.DECISION_FILES)
