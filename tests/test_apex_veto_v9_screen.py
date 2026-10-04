"""Tests for the v9 K8S screen and the exploratory soft-k mini-sweep (fan-out packages).

Nothing here plays an episode: every runner is fatal for the whole module.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from research.apex_safety_20260926 import dev_screen
from research.apex_veto_v9_screen_20261003 import fanout_jobs
from research.apex_veto_v9_screen_20261003 import screen as scr
from research.apex_veto_v9_softk_sweep_20261003 import sweep as softk

REPO = Path(__file__).resolve().parents[1]
COMMIT = "c" * 40
PLATFORM = {"platform_id": "linux-x86_64|py3.12|torch-2.9.1|numpy-1.26.4|isa_cap-none"}


@pytest.fixture(autouse=True)
def no_episodes(monkeypatch):
    from src.scripts import tournament_eval
    from src.simd_env import eval_engine

    def fatal(*args, **kwargs):
        raise AssertionError("a fan-out package test must never play an episode")

    monkeypatch.setattr(tournament_eval, "rollout", fatal)
    monkeypatch.setattr(dev_screen, "run_episode", fatal)
    monkeypatch.setattr(eval_engine, "run_simd_eval", fatal)


def local_hashes(paths, commit):
    return {p: dev_screen.sha256_file(REPO / p) for p in paths}


def _preflight_ok(monkeypatch, module):
    ok = {"disjoint": True, "strict_pilot_observed": {}, "recipe_reproduces_pilot": True}
    monkeypatch.setattr(module, "disjointness", lambda *a: ok)
    monkeypatch.setattr(dev_screen, "preflight_failures", lambda *a: [])
    monkeypatch.setattr(dev_screen, "roster_parity_report", lambda *a: {})
    monkeypatch.setattr(fanout_jobs, "runner_problems", lambda *a: [])
    monkeypatch.setattr(fanout_jobs, "source_sha256s", local_hashes)
    monkeypatch.setattr(fanout_jobs, "export_refusal", lambda commit: None)


# ---------------------------------------------------------------- arms and registry


class TestArmsAndRegistry:
    def test_runners_are_fatal(self):
        with pytest.raises(AssertionError):
            dev_screen.run_episode()

    def test_screen_arms(self):
        from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
        from src.evaluation.safety_veto_v9 import OpponentForecastVeto

        assert scr.INSTALLERS["C"] is scr.INSTALLERS["A"]
        assert scr.INSTALLERS["D"] is scr.INSTALLERS["B"]
        assert scr.arm_method("A") == "free-space-veto/v8-space-and-head(lambda=8.0)"
        assert scr.arm_method("D") == (
            "free-space-veto/v9-opponent-forecast(lambda=8.0,k=8,hazard=soft)"
        )
        assert scr.expected_descriptor("C") == SpaceAndHeadVeto(8.0).descriptor()
        assert scr.expected_descriptor("B") == OpponentForecastVeto(8.0, 8, "soft").descriptor()

    def test_softk_arms(self):
        assert softk.V9_ARMS == ("K4S", "K12S", "K16S")
        assert softk.INSTALLERS["R"] is softk.INSTALLERS["K12S"]
        for arm in softk.V9_ARMS:
            veto = softk.make_veto(arm)
            assert (veto.k, veto.hazard, veto.lam, veto.reference_lambda) == (
                *softk.ARMS[arm],
                8.0,
                8.0,
            )
        assert "K8S" not in softk.ARMS  # the screen's arm is not re-tested here

    def test_wrappers_registered_live_only(self):
        from research.runpod_fanout import episode
        from research.runpod_fanout.wrappers import WRAPPERS

        for wrapper, module, arms in (
            (scr.WRAPPER, scr, scr.ALL_ARMS),
            (softk.WRAPPER, softk, softk.ALL_ARMS),
        ):
            entry = WRAPPERS[wrapper]
            assert entry["module"] == module.__name__ and entry["spec"] == "SPEC"
            assert tuple(entry["arms"]) == tuple(arms) and entry["simd"] is None
            assert entry["tier"] == "tier1"
            assert episode.build_spec(wrapper) is module.SPEC
            assert set(module.SPEC.arm_vetoes) == set(arms)
        assert WRAPPERS["apex-veto-v9-dev-v1"]["spec"] == "SPEC"

    def test_spec_namespaces_exclude_each_other(self):
        screen_seeds = set(scr.screen_seeds())
        softk_seeds = set(softk.sweep_seeds())
        assert not screen_seeds & softk_seeds
        assert any(k.startswith("apex-veto-v9-softk-dev-v1/") for k in scr.SPEC.extra_namespaces)
        assert any(k.startswith("apex-veto-v9-screen-v1/") for k in softk.SPEC.extra_namespaces)
        assert not any(k.startswith(f"{scr.DOMAIN}/") for k in scr.SPEC.extra_namespaces)
        for spec, seeds in ((scr.SPEC, screen_seeds), (softk.SPEC, softk_seeds)):
            for name, banned in spec.extra_namespaces.items():
                assert not seeds & set(banned), name


# ---------------------------------------------------------------- plans


class TestPlans:
    def test_screen_plan(self):
        seeds = scr.screen_seeds()
        keys = scr.plan_keys(seeds)
        assert len(keys) == len({tuple(k) for k in keys}) == 372
        counts = {arm: sum(1 for k in keys if k[0] == arm) for arm in scr.ALL_ARMS}
        assert counts == {"A": 180, "B": 180, "C": 6, "D": 6}
        rows = dev_screen._design_rows(seeds)
        for mix in dev_screen.MIXES:
            first = [r["world_seed"] for r in rows if r["mix"] == mix][:2]
            for control in ("C", "D"):
                assert sorted(k[2] for k in keys if k[0] == control and k[1] == mix) == sorted(
                    first
                )
        assert keys[:2] == [["A", "frozen", seeds[0]], ["B", "frozen", seeds[0]]]

    def test_softk_plan(self):
        seeds = softk.sweep_seeds()
        keys = softk.plan_keys(seeds)
        assert len(keys) == len({tuple(k) for k in keys}) == 99
        replays = [k for k in keys if k[0] == "R"]
        assert len(replays) == 3 and all(k[2] == seeds[0] for k in replays)

    def test_sweep_binding(self, tmp_path):
        if not scr.SWEEP_SUMMARY.is_file():
            pytest.skip("v9 DEV sweep summary not available")
        assert scr.check_sweep_binding()["ok"]
        doc = json.loads(scr.SWEEP_SUMMARY.read_text())
        assert not scr.check_sweep_binding(scr.SWEEP_SUMMARY, "0" * 64)["ok"]
        doc["selection"]["selected_arm"] = "K4H"
        fake = tmp_path / "s.json"
        fake.write_text(json.dumps(doc))
        assert not scr.check_sweep_binding(fake, dev_screen.sha256_file(fake))["ok"]
        assert not scr.check_sweep_binding(tmp_path / "missing.json")["ok"]

    def test_real_disjointness_when_the_artifacts_exist(self):
        from research.death_census_v8_20261003 import census

        if not census.V8_SERVING_INTENT.is_file():
            pytest.skip("v8 serving artifacts not available")
        for module, seeds in ((scr, scr.screen_seeds()), (softk, softk.sweep_seeds())):
            report = module.disjointness(seeds, None)
            assert report["v8_census_check"]["disjoint"], module.__name__
            assert report["disjoint"] or not report["dev_screen"]["disjoint"]


# ---------------------------------------------------------------- export


class TestExport:
    def test_export_refuses_a_dirty_tree_or_a_non_head_commit(self, monkeypatch):
        head = fanout_jobs.resolve_commit("HEAD")
        clean = {"head": head, "porcelain": "", "clean": True}
        monkeypatch.setattr(fanout_jobs, "tree_state", lambda: clean)
        assert fanout_jobs.export_refusal(head) is None
        assert "not HEAD" in fanout_jobs.export_refusal("0" * 40)
        dirty = {"head": head, "porcelain": " M x.py\n", "clean": False}
        monkeypatch.setattr(fanout_jobs, "tree_state", lambda: dirty)
        assert "dirty" in fanout_jobs.export_refusal(head)

    def test_decision_code_is_pinned(self):
        for module in (scr, softk):
            for path in (
                "research/apex_veto_v8_screen_20261002/screen.py",
                "src/scripts/eval_stats.py",
                "src/evaluation/strict_promotion.py",
                "research/apex_safety_20260926/dev_screen.py",
            ):
                assert path in module.PACKAGE_FILES

    def test_export_refuses_without_a_runner_ready_commit(self, tmp_path):
        if not scr.SWEEP_SUMMARY.is_file():
            pytest.skip("v9 DEV sweep summary not available")
        # 6d13fec predates the runner: refused before anything is written.
        assert scr.main(["export-jobs", "--out-dir", str(tmp_path / "j"), "--commit", "6d13fec"])
        assert not (tmp_path / "j").exists()
        problems = fanout_jobs.runner_problems("6d13fec", scr.WRAPPER, scr.PACKAGE_FILES)
        assert any("runpod_fanout" in p for p in problems)
        assert scr.main(["export-jobs", "--out-dir", str(tmp_path / "k"), "--commit", "nope"]) == 2

    @pytest.mark.parametrize("module", [scr, softk])
    def test_export_writes_a_runner_valid_job(self, tmp_path, monkeypatch, module):
        _preflight_ok(monkeypatch, module)
        if module is scr:
            monkeypatch.setattr(scr, "check_sweep_binding", lambda: {"ok": True})
        out = tmp_path / "jobs"
        assert module.main(["export-jobs", "--out-dir", str(out), "--commit", "HEAD"]) == 0
        doc = json.loads((out / "episodes.json").read_text())
        job = json.loads((out / "runpod_job.json").read_text())
        fanout_jobs.validate_with_runner(job)
        assert len(job["episodes"]) == len(doc["episodes"]) == (372 if module is scr else 99)
        assert job["tier"] == "tier1" and job["job_id"] == module.JOB_ID
        assert all(ep["engine"] == "live" and ep["horizon"] == 5000 for ep in job["episodes"])
        assert all(ep["wrapper"] == module.WRAPPER for ep in job["episodes"])
        assert module.merge_refusal(doc) is None
        assert module.main(["export-jobs", "--out-dir", str(out), "--commit", "HEAD"]) == 2


# ---------------------------------------------------------------- intake


def _stamped(doc, spec, wrapper, **record):
    entry = {
        "arm": spec["arm"],
        "mix": spec["mix"],
        "world_seed": spec["world_seed"],
        "roster_member_sha256s": spec["roster_member_sha256s"],
        "screen": wrapper,
        "wall_seconds": 40.0,
        "record": {
            "mass_integral": 100.0,
            "survival_fraction": 1.0,
            "probes": {"death_cause": None},
            "world_identity": {"w": spec["world_seed"], "mix": spec["mix"]},
            **record,
        },
        "veto_diagnostics": {"decisions": 1000, "rescue_switches": 1, "no_spacious": 2},
        "platform": dict(PLATFORM),
        "fanout": {
            "repo_commit": doc["repo_commit"],
            "wrapper": wrapper,
            "engine": "live",
            "spec_sha256": fanout_jobs.runner_spec_sha256(wrapper, spec),
        },
    }
    return entry


class TestIntake:
    def _doc(self):
        seeds = scr.screen_seeds()
        specs = [
            {
                "arm": arm,
                "mix": row["mix"],
                "world_seed": int(row["world_seed"]),
                "world_index": 0,
                "horizon": 5000,
                "engine": "live",
                "roster_member_sha256s": [s["member_sha256"] for s in row["slots"]],
            }
            for arm, row in scr.plan(seeds)[:4]
        ]
        return {"repo_commit": COMMIT, "engine": "live", "episodes": specs}

    def test_clean_records_pass(self):
        doc = self._doc()
        records = [_stamped(doc, s, scr.WRAPPER) for s in doc["episodes"]]
        entries, problems, report = fanout_jobs.intake(records, doc, scr.WRAPPER)
        assert problems == [] and report["platform_ids"] == {PLATFORM["platform_id"]: 4}
        assert all("fanout" not in e and "platform" not in e for e in entries)

    @pytest.mark.parametrize(
        "mutate, expected",
        [
            (lambda e: e.pop("fanout"), "no fanout stamp"),
            (lambda e: e["fanout"].update(repo_commit="e" * 40), "ran at"),
            (lambda e: e["fanout"].update(wrapper="apex-veto-v8-screen-v1"), "wrapper"),
            (lambda e: e["fanout"].update(spec_sha256="0" * 64), "spec_sha256"),
            (lambda e: e["fanout"].update(engine="simd"), "engine"),
            # Amendment 1: one platform per WORLD (records[0..1] are A/B of one world).
            (lambda e: e["platform"].update(platform_id="darwin-arm64"), "spans 2 platforms"),
            (lambda e: e["platform"].update(mkl_cbwr="COMPATIBLE"), "spans 2 platforms"),
            (lambda e: e.pop("platform"), "no platform stamp"),
            (lambda e: e["fanout"].update(episode_key="x__h5000__live/A-frozen-1.json"), "key"),
            (lambda e: e.update(world_seed=1), "not in the plan"),
        ],
    )
    def test_any_provenance_defect_is_a_problem(self, mutate, expected):
        doc = self._doc()
        records = [_stamped(doc, s, scr.WRAPPER) for s in doc["episodes"]]
        mutate(records[0])
        _, problems, _ = fanout_jobs.intake(records, doc, scr.WRAPPER)
        assert any(expected in p for p in problems), problems

    def test_worlds_may_differ_in_platform(self):
        """Amendment 1: two worlds on two platforms pass; a world split across them fails."""
        doc = self._doc()
        records = [_stamped(doc, s, scr.WRAPPER) for s in doc["episodes"]]
        assert len({(r["mix"], r["world_seed"]) for r in records}) == 2
        for r, spec in zip(records, doc["episodes"]):
            r["fanout"]["episode_key"] = fanout_jobs.runner_key(scr.WRAPPER, spec)
        for r in records[2:]:  # the second world (A and B) on another CPU model
            r["platform"]["platform_id"] += "|cpu-other"
        _, problems, report = fanout_jobs.intake(records, doc, scr.WRAPPER)
        assert problems == [], problems
        assert len(report["platform_ids"]) == 2
        assert report["worlds"] == 2 and report["platform_signatures"] == 2
        records[1]["platform"]["platform_id"] += "|cpu-other"  # B of world 1 moves
        _, problems, _ = fanout_jobs.intake(records, doc, scr.WRAPPER)
        assert len(problems) == 1 and "spans 2 platforms" in problems[0], problems

    def test_malformed_record_is_a_problem_not_a_crash(self):
        doc = self._doc()
        records = [_stamped(doc, s, scr.WRAPPER) for s in doc["episodes"]]
        records[0]["world_seed"] = "x"
        entries, problems, _ = fanout_jobs.intake(records, doc, scr.WRAPPER)
        assert any("malformed" in p for p in problems) and len(entries) == 3

    def test_duplicates_are_problems(self):
        doc = self._doc()
        records = [_stamped(doc, s, scr.WRAPPER) for s in doc["episodes"]]
        _, problems, _ = fanout_jobs.intake(records + [records[0]], doc, scr.WRAPPER)
        assert any("duplicate" in p for p in problems)


# ---------------------------------------------------------------- the screen decision


def _screen_entries(deltas_by_mix, seeds_per_mix=6, control_drift=False):
    """A/B entries with given per-world deltas plus the C/D controls (first 2 worlds)."""
    entries = []
    seeds = list(range(1, seeds_per_mix + 1))
    for mix in dev_screen.MIXES:
        for i, seed in enumerate(seeds):
            delta = deltas_by_mix[mix][i % len(deltas_by_mix[mix])]
            for arm, mass in (("A", 100.0), ("B", 100.0 + delta)):
                entries.append(
                    {
                        "arm": arm,
                        "mix": mix,
                        "world_seed": seed,
                        "roster_member_sha256s": ["x"],
                        "record": {
                            "mass_integral": mass,
                            "survival_fraction": 1.0,
                            "probes": {"death_cause": "self" if mass < 100 else None},
                            "world_identity": {"seed": seed, "mix": mix},
                        },
                        "veto_diagnostics": {"decisions": 1000, "rescue_switches": 2},
                    }
                )
    for control, arm in (("C", "A"), ("D", "B")):
        for mix in dev_screen.MIXES:
            for seed in seeds[:2]:
                twin = next(
                    e for e in entries if (e["arm"], e["mix"], e["world_seed"]) == (arm, mix, seed)
                )
                copy_ = copy.deepcopy(dict(twin, arm=control))
                if control_drift and control == "D":
                    copy_["record"]["mass_integral"] += 1
                entries.append(copy_)
    keys = [[e["arm"], e["mix"], e["world_seed"]] for e in entries]
    return entries, seeds, keys


class TestScreenDecision:
    @pytest.fixture(autouse=True)
    def lenient_entries(self, monkeypatch):
        monkeypatch.setattr(scr, "check_entry", lambda entry: {"failures": [], "warnings": []})

    def _summary(self, entries, seeds, keys, **kw):
        return scr.summarize(entries, seeds, planned_keys=keys, source={"commit": COMMIT}, **kw)

    def test_advance(self):
        deltas = {m: [10, 12, 8, 11, 9, 10] for m in dev_screen.MIXES}
        summary = self._summary(*_screen_entries(deltas))
        assert summary["decision"] == "ADVANCE" and summary["complete"]
        assert summary["control"]["passes"] and summary["pooled"]["lower_90"] > 0
        assert summary["totals"]["rescue_switch_rate_B"] == pytest.approx(0.002)

    def test_a_mix_loss_blocks(self):
        deltas = {"frozen": [30, 32, 28], "mixed": [30, 31, 29], "scripted": [-5, -6, -4]}
        summary = self._summary(*_screen_entries(deltas))
        assert summary["decision"] == "NOT_ADVANCED"
        assert summary["rule_outcome"]["loss_mixes"] == ["scripted"]
        assert summary["totals"]["enclosure_type_deaths"] == {"A": 0, "B": 6}

    def test_noise_does_not_advance(self):
        deltas = {m: [40, -38, 2, -1, 30, -30] for m in dev_screen.MIXES}
        assert self._summary(*_screen_entries(deltas))["decision"] == "NOT_ADVANCED"

    def test_order_of_invalid_statuses(self):
        deltas = {m: [10, 12, 8] for m in dev_screen.MIXES}
        entries, seeds, keys = _screen_entries(deltas)
        bad = self._summary(entries, seeds, keys, intake_problems=["x: ran at e"])
        assert bad["decision"] == "INVALID_SELF_CHECK_FAILED"
        short = self._summary(entries[1:], seeds, keys)
        assert short["decision"] in ("INCOMPLETE", "INVALID_SELF_CHECK_FAILED")
        assert short["missing_episodes"]
        drift = self._summary(*_screen_entries(deltas, control_drift=True))
        assert drift["decision"] == "INVALID_NONDETERMINISTIC"
        unpaired, s2, k2 = _screen_entries(deltas)
        unpaired[1]["roster_member_sha256s"] = ["y"]
        assert self._summary(unpaired, s2, k2)["decision"] == "INVALID_SELF_CHECK_FAILED"

    def test_uses_the_v8_screen_rule(self):
        from research.apex_veto_v8_screen_20261002 import screen as v8screen

        deltas = {m: [10, 12, 8, -3, 9, 10] for m in dev_screen.MIXES}
        summary = self._summary(*_screen_entries(deltas))
        by_mix = {m: summary["per_mix"][m]["mass_integral"]["deltas_B_minus_A"] for m in deltas}
        assert summary["pooled"]["lower_90"] == pytest.approx(
            v8screen.pooled_bound(by_mix)["lower_90"]
        )


class TestScreenCheckEntry:
    def test_real_probes(self, setup_config):
        from research.apex_veto_v9_dev_sweep_20261003 import sweep as v9sweep
        from tests.test_safety_veto_v5 import random_states

        a, b = v9sweep.make_veto("A"), v9sweep.make_veto("K8S")
        for me, roster, q, mask, base in random_states(7, 15):
            a.apply(me, roster, q, mask, base)
            b.apply(me, roster, q, mask, base)

        def entry(arm, veto):
            return {
                "schema_version": scr.SCHEMA,
                "authority": scr.AUTHORITY,
                "screen": scr.SCREEN_ID,
                "arm": arm,
                "mix": "scripted",
                "world_seed": 5,
                "hero_sha256": dev_screen.CHAMPION[1],
                "safety_veto": True,
                "safety_veto_method": veto.record()["method"],
                "veto_diagnostics": veto.diagnostics_record(),
                "roster_member_sha256s": [],
                "record": {
                    "seed": 5,
                    "mass_integral": 1.0,
                    "probes": {"safety_veto": veto.record()},
                },
            }

        def gating(arm, veto):
            # Only the H5000/profile/world checks fail on these synthetic records.
            return [
                f
                for f in scr.check_entry(entry(arm, veto))["failures"]
                if "H5000" not in f
                and "profile" not in f
                and "world_identity" not in f
                and "decision_frames" not in f
            ]

        assert gating("A", a) == [] and gating("C", a) == []
        assert gating("B", b) == [] and gating("D", b) == []
        assert gating("B", a) and gating("A", b)
        hard = v9sweep.make_veto("K8H")
        hard.apply(*random_states(8, 1)[0])
        assert gating("B", hard)


# ---------------------------------------------------------------- merge-records end to end


class TestMergeRecords:
    @pytest.mark.parametrize("module", [scr, softk])
    def test_end_to_end_and_refusals(self, tmp_path, monkeypatch, module):
        _preflight_ok(monkeypatch, module)
        if module is scr:
            monkeypatch.setattr(scr, "check_sweep_binding", lambda: {"ok": True})
        monkeypatch.setattr(module, "check_entry", lambda entry: {"failures": [], "warnings": []})
        jobs = tmp_path / "jobs"
        assert module.main(["export-jobs", "--out-dir", str(jobs), "--commit", "HEAD"]) == 0
        doc = json.loads((jobs / "episodes.json").read_text())
        root = tmp_path / "run" / "records" / f"{module.WRAPPER}__h5000__live"
        root.mkdir(parents=True)
        for spec in doc["episodes"]:
            entry = _stamped(doc, spec, module.WRAPPER)
            name = f"{spec['arm']}-{spec['mix']}-{spec['world_seed']}.json"
            (root / name).write_text(json.dumps(entry))
        (root / ".tmp.json").write_text("{partial")
        argv = ["merge-records", "--records-root", str(tmp_path / "run")]
        argv += ["--episodes", str(jobs / "episodes.json"), "--out", str(tmp_path / "m1")]
        assert module.main(argv) == 0
        summary = json.loads((tmp_path / "m1" / "summary.json").read_text())
        assert summary["complete"]
        assert set(summary["source"]["merge_source"]) == {"head", "porcelain", "clean"}
        if module is scr:
            assert summary["decision"] == "NOT_ADVANCED"  # all deltas 0
            assert summary["control"]["passes"]
        else:
            assert summary["status"] == "EXPLORATORY_NO_SELECTION"
            assert summary["can_change_screen_arm"] is False
        # One record from another commit: decided INVALID (written, exit 3).
        first = sorted(root.glob("A-*.json"))[0]
        good = first.read_text()
        bad = json.loads(good)
        bad["fanout"]["repo_commit"] = "e" * 40
        first.write_text(json.dumps(bad))
        assert module.main([*argv[:-1], str(tmp_path / "m2")]) == 3
        summary = json.loads((tmp_path / "m2" / "summary.json").read_text())
        key = "decision" if module is scr else "status"
        assert summary[key] == "INVALID_SELF_CHECK_FAILED"
        # An unstamped record: refused outright, nothing written.
        unstamped = json.loads(good)
        del unstamped["fanout"]
        first.write_text(json.dumps(unstamped))
        assert module.main([*argv[:-1], str(tmp_path / "m3")]) == 2
        assert not (tmp_path / "m3").exists()
        # A changed merging package is refused.
        first.write_text(good)
        monkeypatch.setattr(
            fanout_jobs, "source_sha256s", lambda paths, commit: {p: "0" * 64 for p in paths}
        )
        assert module.main([*argv[:-1], str(tmp_path / "m4")]) == 2


class TestSoftkReport:
    def test_replay_mismatch_and_table(self, monkeypatch):
        monkeypatch.setattr(softk, "check_entry", lambda entry: {"failures": []})
        seeds = [1, 2]
        entries = []
        for mix in dev_screen.MIXES:
            for seed in seeds:
                for arm, mass in (("A", 100.0), ("K4S", 90.0), ("K12S", 110.0), ("K16S", 100.0)):
                    entries.append(
                        {
                            "arm": arm,
                            "mix": mix,
                            "world_seed": seed,
                            "record": {"mass_integral": mass, "probes": {"death_cause": None}},
                            "veto_diagnostics": {"decisions": 10, "rescue_switches": 1},
                        }
                    )
            entries.append(
                {
                    "arm": "R",
                    "mix": mix,
                    "world_seed": 1,
                    "record": {"mass_integral": 110.0, "probes": {"death_cause": None}},
                }
            )
        keys = [[e["arm"], e["mix"], e["world_seed"]] for e in entries]
        summary = softk.summarize(entries, seeds, planned_keys=keys, source={})
        assert summary["status"] == "EXPLORATORY_NO_SELECTION"
        assert summary["arms"]["K12S"]["pooled_mean_delta"] == 10.0
        assert summary["arms"]["K4S"]["pooled_mean_delta"] == -10.0
        entries[-1]["record"]["mass_integral"] = 1.0
        summary = softk.summarize(entries, seeds, planned_keys=keys, source={})
        assert summary["status"] == "INVALID_NONDETERMINISTIC"


# ---------------------------------------------------------------- Amendment 1 (per-world rule)

ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
REAL_EPISODES = {
    "screen": ARTIFACTS / "apex-veto-v9-screen-20261003/jobs-v1/episodes.json",
    "softk": ARTIFACTS / "apex-veto-v9-softk-sweep-20261003/jobs-v1/episodes.json",
}
V9_JOB_COMMIT = "9902568f4f62e4cc561e1f3ab5853dc9a33f82b2"


class TestAmendment:
    def test_the_amendment_pins_this_tree(self):
        """Any later edit to an amended file must re-pin it (or merges are refused)."""
        doc = fanout_jobs.load_amendment()
        assert doc["job_commits"] == [V9_JOB_COMMIT]
        pins = doc["files_sha256"]
        for path in (
            "research/apex_veto_v9_screen_20261003/fanout_jobs.py",
            "research/apex_veto_v9_screen_20261003/screen.py",
            "research/apex_veto_v9_screen_20261003/protocol.md",
            "research/apex_veto_v9_softk_sweep_20261003/sweep.py",
            "research/runpod_fanout/platform_rule.py",
            "research/runpod_fanout/jobspec.py",
        ):
            assert pins[path] == dev_screen.sha256_file(REPO / path), path
        # jobspec.py (episode_key -> the per-world grouping) is pinned at the job commit's bytes.
        try:
            at_job = fanout_jobs.source_sha256s(
                ["research/runpod_fanout/jobspec.py"], V9_JOB_COMMIT
            )
        except ValueError:
            at_job = None  # job commit not in this clone
        if at_job is not None:
            assert (
                pins["research/runpod_fanout/jobspec.py"]
                == at_job["research/runpod_fanout/jobspec.py"]
            )
        # The decision's statistics and validators are NOT amended: still pinned to the commit.
        for module in (scr, softk):
            for path in module.PACKAGE_FILES:
                if path.startswith(("src/", "research/apex_veto_v8", "research/apex_veto_v7")):
                    assert path not in pins
        assert (
            "Amendment 1"
            in (REPO / "research/apex_veto_v9_screen_20261003/protocol.md").read_text()
        )

    def _setup(self, tmp_path, monkeypatch, amended, pins=None, commits=("a" * 40,)):
        """A job commit whose package equals this tree except ``amended`` files."""
        files = scr.PACKAGE_FILES
        at_commit = {
            p: ("0" * 64 if p in amended else dev_screen.sha256_file(REPO / p)) for p in files
        }
        monkeypatch.setattr(fanout_jobs, "source_sha256s", lambda paths, c: dict(at_commit))
        path = tmp_path / "amendment.json"
        pins = pins if pins is not None else {p: dev_screen.sha256_file(REPO / p) for p in amended}
        path.write_text(
            json.dumps(
                {
                    "schema": fanout_jobs.AMENDMENT_SCHEMA,
                    "id": "test-amendment",
                    "job_commits": list(commits),
                    "files_sha256": pins,
                }
            )
        )
        doc = {"repo_commit": "a" * 40, "package_sha256s": dict(at_commit)}
        return files, doc, path

    def test_declared_changes_are_accepted_and_recorded(self, tmp_path, monkeypatch):
        amended = ["research/apex_veto_v9_screen_20261003/screen.py"]
        files, doc, path = self._setup(tmp_path, monkeypatch, amended)
        assert fanout_jobs.package_refusal(files, doc, path) is None
        applied = fanout_jobs.applied_amendment(files, doc, path)
        assert applied["id"] == "test-amendment"
        assert applied["package_files_amended"] == amended

    def test_anything_else_is_refused(self, tmp_path, monkeypatch):
        screen_py = "research/apex_veto_v9_screen_20261003/screen.py"
        stats = "research/apex_veto_v8_screen_20261002/screen.py"
        # Another job commit.
        files, doc, path = self._setup(tmp_path, monkeypatch, [screen_py], commits=("b" * 40,))
        assert "merge from that commit" in fanout_jobs.package_refusal(files, doc, path)
        # A changed file the amendment does not cover (the decision statistics).
        files, doc, path = self._setup(
            tmp_path, monkeypatch, [screen_py, stats], pins={screen_py: "x"}
        )
        assert "not covered" in fanout_jobs.package_refusal(files, doc, path)
        # Covered, but the merging tree's bytes are not the pinned ones.
        files, doc, path = self._setup(
            tmp_path, monkeypatch, [screen_py], pins={screen_py: "f" * 64}
        )
        assert "pins" in fanout_jobs.package_refusal(files, doc, path)
        # No amendment file at all.
        files, doc, _ = self._setup(tmp_path, monkeypatch, [screen_py])
        refusal = fanout_jobs.package_refusal(files, doc, tmp_path / "absent.json")
        assert "merge from that commit" in refusal
        # The exported package_sha256s no longer match the job commit.
        files, doc, path = self._setup(tmp_path, monkeypatch, [screen_py])
        doc["package_sha256s"] = {}
        assert "exported" in fanout_jobs.package_refusal(files, doc, path)

    @pytest.mark.parametrize("which", ["screen", "softk"])
    def test_the_real_exported_jobs_merge_under_the_amendment(self, which):
        path = REAL_EPISODES[which]
        if not path.is_file():
            pytest.skip("exported v9 jobs not available")
        module = scr if which == "screen" else softk
        doc = json.loads(path.read_text())
        assert doc["repo_commit"] == V9_JOB_COMMIT
        assert module.merge_refusal(doc) is None
        applied = fanout_jobs.applied_amendment(module.PACKAGE_FILES, doc)
        assert applied["id"] == fanout_jobs.load_amendment()["id"]


# ---------------------------------------------------------------- completion (resume) helper


class TestCompletion:
    @pytest.fixture
    def job(self, tmp_path, monkeypatch):
        _preflight_ok(monkeypatch, scr)
        monkeypatch.setattr(scr, "check_sweep_binding", lambda: {"ok": True})
        out = tmp_path / "jobs"
        assert scr.main(["export-jobs", "--out-dir", str(out), "--commit", "HEAD"]) == 0
        return json.loads((out / "runpod_job.json").read_text())

    def _old_run(self, tmp_path, job, platform="cpu-EPYC-9654"):
        """An old-runner run dir: world 0 complete (A, B, C, D on one platform), world 1 of
        another mix half done (A only); old platform stamps (no isa flags / numerics env)."""
        from research.runpod_fanout import jobspec

        run = tmp_path / "old-run"
        (run / "records").mkdir(parents=True)
        (run / "job.json").write_text(json.dumps(job, indent=2))
        eps = job["episodes"]
        world0 = (eps[0]["mix"], eps[0]["world_seed"])
        world1 = (eps[2]["mix"], eps[2]["world_seed"])
        assert world0 != world1
        keep = [e for e in eps if (e["mix"], e["world_seed"]) == world0]
        keep += [e for e in eps if (e["mix"], e["world_seed"]) == world1 and e["arm"] == "A"]
        for ep in keep:
            key = jobspec.episode_key(ep)
            entry = {
                "arm": ep["arm"],
                "mix": ep["mix"],
                "world_seed": ep["world_seed"],
                "record": {"mass_integral": 1.0},
                "platform": {"platform_id": f"linux-x86_64|{platform}", "torch_threads": 2},
                "fanout": {"episode_key": key},
            }
            dest = run / "records" / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(entry))
        return run, keep, world0, world1

    def test_status_complete_units_and_plan_job(self, tmp_path, job):
        from research.apex_veto_v9_screen_20261003 import completion

        run, keep, world0, world1 = self._old_run(tmp_path, job)
        n0 = sum(1 for e in keep if (e["mix"], e["world_seed"]) == world0)
        assert n0 == 4  # world 0 of each mix is a control world (A, B, C, D)
        st = completion.status(job, [run])
        census = st["runs"][0]
        assert len(census["complete_units"]) == 1 and len(census["partial_units"]) == 1
        # The runner's own resume (old run dir as is): the partial world is re-run in full,
        # with its old record kept as a duplicate reference (the abort risk noted).
        resume = st["resume_from_these_runs"]
        assert resume["keys_to_run"] == len(job["episodes"]) - n0
        assert len(resume["partial_units_rerun_in_full"]) == 1
        # complete-units copy: only world 0; the partial world's record is dropped.
        out = tmp_path / "old-complete"
        manifest = completion.complete_units(job, run, out)
        assert manifest["records_kept"] == n0 and manifest["records_dropped"] == 1
        assert sorted(p.name for p in out.iterdir()) == ["job.json", "manifest.json", "records"]
        probe = completion.resume_probe(job, [out])
        assert probe.resume_info["keys_to_run"] == len(job["episodes"]) - n0
        assert not any(k in probe.seen for k in probe.order)  # no stale duplicate references
        with pytest.raises(FileExistsError):
            completion.complete_units(job, run, out)
        # plan-job: exactly the episodes the resume dispatches, runner-valid, PLAN ONLY.
        remainder = completion.plan_job(job, [out])
        assert len(remainder["episodes"]) == len(job["episodes"]) - n0
        assert remainder["purpose"].startswith("PLAN ONLY")
        assert {k: v for k, v in remainder.items() if k not in ("purpose", "episodes")} == {
            k: v for k, v in job.items() if k not in ("purpose", "episodes")
        }

    def test_refuses_another_job(self, tmp_path, job):
        from research.apex_veto_v9_screen_20261003 import completion

        run, *_ = self._old_run(tmp_path, job)
        other = dict(job, max_wall_minutes=60.0)
        with pytest.raises(ValueError, match="different job"):
            completion.complete_units(other, run, tmp_path / "x")
        assert not (tmp_path / "x").exists()
        args = ["complete-units", "--job", str(tmp_path / "jobs" / "runpod_job.json")]
        assert completion.main([*args, "--run", str(run), "--out", str(tmp_path / "y")]) == 0
        assert completion.main([*args, "--run", str(run), "--out", str(tmp_path / "y")]) == 2


SLS_PLATFORM = {
    "platform_id": "linux-x86_64|cpu-EPYC-7352",
    "torch_threads": 2,
    "isa_flags": ["avx2", "fma"],
    "mkl_cbwr": "COMPATIBLE",
    "numerics_env": {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "COMPATIBLE"},
}


class TestCompletionGate:
    """``completion.gate``: no decision on a partial or mixed tree (Amendment 1)."""

    job = TestCompletion.job

    @staticmethod
    def _entry(ep, key, platform):
        return {
            "arm": ep["arm"],
            "mix": ep["mix"],
            "world_seed": ep["world_seed"],
            "record": {"mass_integral": 1.0},
            "platform": dict(platform),
            "fanout": {"episode_key": key},
        }

    def _run(self, tmp_path, name, job, units, platform=SLS_PLATFORM, **receipt):
        """A NEW-runner run dir holding exactly ``units`` (complete) and a receipt."""
        from research.runpod_fanout import jobspec, platform_rule

        run = tmp_path / name
        (run / "records").mkdir(parents=True)
        (run / "job.json").write_text(json.dumps(job, indent=1, sort_keys=True))
        n = 0
        for ep in job["episodes"]:
            key = jobspec.episode_key(ep)
            if platform_rule.unit_of_key(key) not in units:
                continue
            dest = run / "records" / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(self._entry(ep, key, platform), sort_keys=True, indent=2))
            n += 1
        doc = {
            "schema": "runpod-fanout-receipt/v1",
            "backend": "serverless",
            "job_id": job["job_id"],
            "exit_code": 0,
            "episodes": n,
            "completed": n,
            "failed": {},
            "units_failed": 0,
            "per_world_problems": [],
            "stop_reason": None,
            "final_endpoints_runner_owned": [],
        }
        doc.update(receipt)
        (run / "receipt.json").write_text(json.dumps(doc))
        return run

    def _setup(self, tmp_path, job):
        """Old run (world 0 complete, world 1 partial) -> complete-units copy, and the
        units a completion run must play (everything but world 0)."""
        from research.apex_veto_v9_screen_20261003 import completion
        from research.runpod_fanout import platform_rule

        old, *_ = TestCompletion()._old_run(tmp_path, job)
        base = tmp_path / "old-complete"
        completion.complete_units(job, old, base)
        units = platform_rule.group_units(completion.job_keys(job))
        done = {platform_rule.unit_of_key(k) for k in completion._record_bytes(base)}
        rest = sorted(set(units) - done)
        return completion, old, base, rest

    def test_complete_sources_and_merged_tree_pass(self, tmp_path, job):
        from research.runpod_fanout import runner as rmod

        completion, old, base, rest = self._setup(tmp_path, job)
        run = self._run(tmp_path, "sls-1", job, set(rest))
        res = completion.gate(job, [base, run])
        assert res["ok"], res["problems"]
        assert res["resume_keys_to_run"] == 0
        assert res["worlds_covered"] == res["worlds_expected"]
        merged = tmp_path / "merged"
        out = rmod.merge_runs([base, run], merged)
        assert out["records"] == len(job["episodes"])
        res = completion.gate(job, [base, run], merged)
        assert res["ok"], res["problems"]
        assert res["merged"]["records"] == res["records_expected"] == len(job["episodes"])
        assert res["merged"]["platform_signatures"] == 2
        assert "mass_integral" not in json.dumps(res)  # never reports an outcome
        args = ["gate", "--job", str(tmp_path / "jobs" / "runpod_job.json")]
        args += ["--from", str(base), "--from", str(run)]
        assert completion.main([*args, "--merged", str(merged)]) == 0
        assert completion.main([*args, "--merged", str(tmp_path / "absent")]) == 1
        assert completion.main([*args[:3], "--from", str(tmp_path / "nothing")]) == 1

    def test_partial_completion_run_fails_then_a_second_run_passes(self, tmp_path, job):
        completion, old, base, rest = self._setup(tmp_path, job)
        half = set(rest[: len(rest) // 2])
        run1 = self._run(
            tmp_path, "sls-1", job, half, exit_code=4, stop_reason="max wall time reached"
        )
        # The receipt's own counts say the run was partial (episodes = the remainder).
        receipt = json.loads((run1 / "receipt.json").read_text())
        receipt["episodes"] = receipt["completed"] + 7
        (run1 / "receipt.json").write_text(json.dumps(receipt))
        res = completion.gate(job, [base, run1])
        assert not res["ok"]
        assert any("exit_code 4" in p for p in res["problems"])
        assert any("complete in no source" in p for p in res["problems"])
        assert res["resume_keys_to_run"] > 0
        # Resume again (base + run1) into run2 with the rest: gate passes on all three.
        run2 = self._run(tmp_path, "sls-2", job, set(rest) - half)
        res = completion.gate(job, [base, run1, run2])
        assert res["ok"], res["problems"]
        # A failed unit in the last run fails the gate even if records cover every world.
        run3 = self._run(tmp_path, "sls-3", job, set(rest) - half, failed={"k": {"why": "x"}})
        assert not completion.gate(job, [base, run1, run3])["ok"]

    def test_partial_or_split_worlds_and_foreign_bytes_fail(self, tmp_path, job):
        from research.runpod_fanout import runner as rmod

        completion, old, base, rest = self._setup(tmp_path, job)
        run = self._run(tmp_path, "sls-1", job, set(rest))
        # The raw old run (partial world 1) as a source: refused, not silently used.
        res = completion.gate(job, [old, run])
        assert not res["ok"] and any("is partial" in p for p in res["problems"])
        # A world missing one arm in the completion run.
        victim = sorted((run / "records").rglob("*.json"))[0]
        data = victim.read_bytes()
        victim.unlink()
        res = completion.gate(job, [base, run])
        assert not res["ok"] and any("is partial" in p for p in res["problems"])
        victim.write_bytes(data)
        # A world split across platforms inside one source.
        entry = json.loads(data)
        entry["platform"]["platform_id"] = "linux-x86_64|cpu-EPYC-9654"
        victim.write_text(json.dumps(entry))
        res = completion.gate(job, [base, run])
        assert not res["ok"] and any("spans platforms" in p for p in res["problems"])
        victim.write_bytes(data)
        # The complete-units copy edited after it was made.
        first = sorted((base / "records").rglob("*.json"))[0]
        saved = first.read_bytes()
        first.write_bytes(saved + b" ")
        res = completion.gate(job, [base, run])
        assert not res["ok"] and any("manifest" in p for p in res["problems"])
        first.write_bytes(saved)
        # Merged tree: one record not byte-equal to its source, one record missing.
        merged = tmp_path / "merged"
        rmod.merge_runs([base, run], merged)
        assert completion.gate(job, [base, run], merged)["ok"]
        target = merged / "records" / victim.relative_to(run / "records")
        target.write_bytes(data + b"\n")
        res = completion.gate(job, [base, run], merged)
        assert not res["ok"] and any("byte-for-byte" in p for p in res["problems"])
        target.unlink()
        res = completion.gate(job, [base, run], merged)
        assert not res["ok"] and any("lacks 1 of" in p for p in res["problems"])

    def test_refuses_another_job(self, tmp_path, job):
        completion, old, base, rest = self._setup(tmp_path, job)
        other = dict(job, max_wall_minutes=60.0)
        run = self._run(tmp_path, "sls-1", other, set(rest))
        res = completion.gate(job, [base, run])
        assert not res["ok"]
        assert any("different job file" in p for p in res["problems"])
        assert any("resume refuses" in p for p in res["problems"])
        with pytest.raises(ValueError):
            completion.gate(job, [])
