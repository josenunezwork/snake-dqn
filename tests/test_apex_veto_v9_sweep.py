"""Tests for the v9 DEV sweep harness (never plays a game: every runner is fatal)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from research.apex_safety_20260926 import dev_screen
from research.apex_veto_v9_dev_sweep_20261003 import sweep

COMMIT = "d" * 40
FLAGS = ("--use-slot-locks", "--slot-pool", "3", "--thermal-guard", "--require-ac-power")


@pytest.fixture(autouse=True)
def no_episodes(monkeypatch):
    """Every episode runner is fatal in every test of this file."""
    from src.scripts import tournament_eval
    from src.simd_env import eval_engine

    def fatal(*args, **kwargs):
        raise AssertionError("a sweep test must never play an episode")

    monkeypatch.setattr(tournament_eval, "rollout", fatal)
    monkeypatch.setattr(dev_screen, "run_episode", fatal)
    monkeypatch.setattr(eval_engine, "run_simd_eval", fatal)


def _soon(hours=1.0):
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def _entry(arm, mix, seed, mass, changes=0, decisions=1000, rescues=0):
    entry = {
        "arm": arm,
        "mix": mix,
        "world_seed": seed,
        "wall_seconds": 40.0,
        "record": {"mass_integral": mass, "probes": {"death_cause": "self"}},
    }
    if arm != "A":
        entry["veto_diagnostics"] = {
            "action_differs_from_reference": changes,
            "decisions": decisions,
            "rescue_switches": rescues,
            "rescue_decisions": rescues,
            "no_spacious": rescues,
        }
    return entry


# ---------------------------------------------------------------- arms, worlds, plan


class TestArmsAndWorlds:
    def test_runners_are_fatal(self):
        from src.scripts import tournament_eval

        with pytest.raises(AssertionError):
            tournament_eval.rollout()
        with pytest.raises(AssertionError):
            dev_screen.run_episode()

    def test_arm_identities(self):
        from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
        from src.evaluation.safety_veto_v9 import OpponentForecastVeto

        assert sweep.SWEEP_ARMS == ("A", "K4H", "K8H", "K16H", "K8S")
        assert sweep.V9_ARMS == ("K4H", "K8H", "K16H", "K8S") and len(sweep.V9_ARMS) <= 4
        assert sweep.INSTALLERS["R"] is sweep.INSTALLERS["K8H"]
        assert sweep.SPEC.arm_vetoes["R"] is sweep.SPEC.arm_vetoes["K8H"]
        assert sweep.arm_method("A") == "free-space-veto/v8-space-and-head(lambda=8.0)"
        assert sweep.expected_descriptor("A") == SpaceAndHeadVeto(8.0).descriptor()
        assert sweep.expected_descriptor("K16H") == OpponentForecastVeto(8.0, 16).descriptor()
        assert sweep.expected_descriptor("K8S") == OpponentForecastVeto(8.0, 8, "soft").descriptor()
        assert sweep.arm_method("R") == sweep.arm_method("K8H")
        for arm in sweep.V9_ARMS:
            veto = sweep.make_veto(arm)
            assert veto.lam == 8.0 and veto.reference_lambda == 8.0
            assert (veto.k, veto.hazard) == sweep.ARMS[arm]
            assert sweep.make_veto(arm, with_reference=False).reference_lambda is None
        identity = sweep.arm_identity("K4H")
        assert identity["forecast_frames"] == 4 and identity["hazard"] == "hard"
        assert set(identity["source_sha256s"]) == set(sweep.VETO_SOURCES + sweep.SIMD_SOURCES)
        assert identity["source_sha256s"]["src/evaluation/safety_veto_v8.py"].startswith("faf3695f")
        assert sweep.simd_kwargs("K8S")["hero_safety_veto_hazard"] == "soft"
        assert sweep.simd_kwargs("A") == {"hero_safety_veto": "v8", "hero_safety_veto_lambda": 8.0}

    def test_installer_attaches_to_an_ai_snake(self, setup_config):
        from src.game.ai_snake import AISnake

        snake = AISnake(0, (255, 0, 0), (400, 300), 10, 800, 600, policy=SimpleNamespace())
        veto = sweep.INSTALLERS["K16H"](snake)
        assert snake.safety_veto is veto and veto.k == 16 and veto.reference_lambda == 8.0
        with pytest.raises(TypeError):
            sweep.INSTALLERS["A"](object())

    def test_namespaces_are_fresh_against_the_extra_banks(self):
        assert sweep.DOMAIN == "apex-veto-v9-dev-v1"
        for name in ("apex-veto-v8-dev-v1", "apex-growth-ceiling-v1", *sweep.SCREEN_DOMAINS):
            assert name in sweep.EXTRA_DOMAINS
        for spec, own in ((sweep.SPEC, sweep.DOMAIN), (sweep.SMOKE_SPEC, sweep.SMOKE_DOMAIN)):
            assert not any(key.startswith(f"{own}/") for key in spec.extra_namespaces)
            seeds = set(dev_screen.screen_seeds(8, own, sweep.NAMESPACE))
            for name, banned in spec.extra_namespaces.items():
                assert not seeds & set(banned), name
            assert spec.require_slot_locks and spec.require_ac_power
            assert spec.max_wall_seconds == 3 * 3600

    def test_full_disjointness_when_the_artifacts_exist(self):
        """Runs the census's fail-closed check (reads saved intents; skipped without them)."""
        from research.death_census_v8_20261003 import census

        if not census.V8_SERVING_INTENT.is_file():
            pytest.skip("v8 serving artifacts not available")
        report = sweep.disjointness(sweep.sweep_seeds(), sweep.DOMAIN, None)
        assert report["v8_census_check"]["disjoint"], report["v8_census_check"]
        assert any(
            "apex-veto-v8-census-v1" in k for k in report["v8_census_check"]["extra_checked"]
        )

    def test_plan_covers_every_episode_once_and_replays_cross_shard(self):
        seeds = list(range(100, 108))
        plan = sweep.full_plan(seeds)
        keys = [(arm, row["mix"], row["world_seed"]) for _s, arm, row in plan]
        assert len(keys) == len(set(keys)) == 123
        owner = {key: shard for (shard, *_), key in zip(plan, keys)}
        assert sorted(sum(1 for s, *_ in plan if s == k) for k in range(3)) == [41, 41, 41]
        for mix in dev_screen.MIXES:
            replay = [key for key in owner if key[0] == "R" and key[1] == mix]
            assert len(replay) == 1 and replay[0][2] == seeds[0]
            assert owner[replay[0]] != owner[("K8H", mix, seeds[0])]
        rows = dev_screen._design_rows(seeds)
        for k in range(3):
            shard = sweep.shard_plan(rows, seeds, dev_screen.MIXES, k, 3, False)
            assert [arm for arm, _ in shard][-1] == "R"
            assert [arm for arm, _ in shard[:5]] == list(sweep.SWEEP_ARMS)
        smoke = sweep.shard_plan(rows[:1], seeds[:1], ("frozen",), 0, 1, True)
        assert [arm for arm, _ in smoke] == ["A", "K8H"]


# ---------------------------------------------------------------- export (job files)


class TestExport:
    def test_episode_specs_and_runpod_job(self):
        seeds = sweep.sweep_seeds()
        specs = sweep.episode_specs(seeds, "live")
        assert len(specs) == 123
        assert [s["arm"] for s in specs[:5]] == list(sweep.SWEEP_ARMS)
        for spec in specs:
            assert spec["arm_identity"]["arm"] == spec["arm"]
            assert spec["horizon"] == 5000 and spec["engine"] == "live"
            assert len(spec["roster_member_sha256s"]) == 5
            assert seeds[spec["world_index"]] == spec["world_seed"]
        job = sweep.runpod_job(specs, "v9dev-v1", COMMIT, 180)
        assert job["schema"] == "runpod-fanout-job/v1" and job["tier"] == "tier1"
        assert dev_screen.CHAMPION[1] in job["checkpoints"]
        keys = {
            "wrapper",
            "arm",
            "mix",
            "world_seed",
            "world_index",
            "horizon",
            "engine",
            "roster_member_sha256s",
        }
        assert all(set(ep) == keys and ep["wrapper"] == sweep.SWEEP_ID for ep in job["episodes"])
        assert [(e["arm"], e["world_seed"]) for e in job["episodes"]] == [
            (s["arm"], s["world_seed"]) for s in specs
        ]
        with pytest.raises(ValueError):
            sweep.episode_specs(seeds, "gpu")

    def test_export_refuses_an_existing_dir_and_a_failed_preflight(self, tmp_path, monkeypatch):
        (tmp_path / "x").mkdir()
        assert sweep.main(["export-jobs", "--out-dir", str(tmp_path / "x")]) == 2
        monkeypatch.setattr(sweep, "disjointness", lambda *a: {"disjoint": False})
        monkeypatch.setattr(dev_screen, "roster_parity_report", lambda *a: {"checked": False})
        assert sweep.main(["export-jobs", "--out-dir", str(tmp_path / "y")]) == 2
        assert not (tmp_path / "y").exists()

    # 0ac0879: the commit the DEV sweep ran from; it predates the merged runner.
    PRE_RUNNER = "0ac087928aab4f187c9623a0a9becd481e786d06"

    def test_runner_readiness_is_checked_at_the_job_commit(self, tmp_path, monkeypatch):
        """A commit without the runner is refused unless --draft; one with it is ready."""
        problems = sweep.runner_problems(self.PRE_RUNNER)
        assert any("research/runpod_fanout" in p for p in problems)
        assert sweep.runner_problems("HEAD") == []  # registered in wrappers.py
        _preflight_ok(monkeypatch)
        argv = ["export-jobs", "--out-dir", str(tmp_path / "j"), "--commit", self.PRE_RUNNER]
        assert sweep.main(argv) == 2
        assert not (tmp_path / "j").exists()
        assert sweep.main([*argv, "--draft"]) == 0
        doc = json.loads((tmp_path / "j" / "episodes.json").read_text())
        assert doc["runner_ready"] is False and doc["runner_problems"]
        assert (tmp_path / "j" / "runpod_job.DRAFT.json").is_file()
        assert not (tmp_path / "j" / "runpod_job.json").exists()
        # Source hashes are the job commit's, not the working tree's.
        assert doc["episodes"][0]["arm_identity"]["source_sha256s"] == sweep.source_sha256s(
            commit=self.PRE_RUNNER
        )

    def test_export_writes_both_files(self, tmp_path, monkeypatch):
        _preflight_ok(monkeypatch)
        monkeypatch.setattr(sweep, "runner_problems", lambda commit: [])
        assert sweep.main(["export-jobs", "--out-dir", str(tmp_path / "jobs")]) == 0
        doc = json.loads((tmp_path / "jobs" / "episodes.json").read_text())
        job = json.loads((tmp_path / "jobs" / "runpod_job.json").read_text())
        assert doc["runner_ready"] is True
        assert doc["schema"] == sweep.EPISODES_SCHEMA and len(doc["episodes"]) == 123
        assert len(job["episodes"]) == 123 and len(job["repo_commit"]) == 40
        assert sweep.merge_records_refusal(doc) is None
        assert sweep.merge_records_refusal({**doc, "episodes": doc["episodes"][1:]})


def _preflight_ok(monkeypatch):
    ok = {"disjoint": True, "strict_pilot_observed": {}, "recipe_reproduces_pilot": True}
    monkeypatch.setattr(sweep, "disjointness", lambda *a: ok)
    monkeypatch.setattr(dev_screen, "preflight_failures", lambda *a: [])
    monkeypatch.setattr(dev_screen, "roster_parity_report", lambda *a: {})


# ---------------------------------------------------------------- selection rule


def _flat(frozen, scripted, mixed):
    return {"frozen": frozen, "scripted": scripted, "mixed": mixed}


def _per_seed(value, seeds):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * len(seeds)


def _sweep_entries(deltas, seeds=(1, 2), changes=None, decisions=1000):
    changes = changes or {}
    entries = []
    for mix in dev_screen.MIXES:
        for index, seed in enumerate(seeds):
            entries.append(_entry("A", mix, seed, 100.0))
            for arm in sweep.V9_ARMS:
                delta = _per_seed(deltas[arm][mix], seeds)[index]
                count = _per_seed(changes.get(arm, 3), seeds)[index]
                entries.append(_entry(arm, mix, seed, 100.0 + delta, count, decisions))
    for mix in dev_screen.MIXES:
        twin = next(e for e in entries if e["arm"] == "K8H" and e["mix"] == mix)
        entries.append(dict(twin, arm="R"))
    return entries


def _keys(entries):
    return [[e["arm"], e["mix"], e["world_seed"]] for e in entries]


class TestSelection:
    def _summary(self, entries, monkeypatch, smoke=False, checks_pass=True, planned=None):
        monkeypatch.setattr(
            sweep, "self_check", lambda *a, **k: {"passes": checks_pass, "failures": []}
        )
        return sweep.summarize(
            entries,
            [1, 2],
            dev_screen.MIXES,
            smoke=smoke,
            planned_keys=_keys(entries) if planned is None else planned,
            source={"commit": COMMIT, "dirty_paths": ""},
        )

    def test_highest_pooled_qualifying_arm_is_selected(self, monkeypatch):
        deltas = {
            "K4H": _flat(5, 5, 5),
            "K8H": _flat(40, -11, 40),  # best pooled but a clear loser in scripted (sd 0)
            "K16H": _flat(20, (-30, 10), 12),  # scripted mean -10, noisy: not a loser
            "K8S": _flat(1, 1, 1),
        }
        summary = self._summary(_sweep_entries(deltas), monkeypatch)
        selection = summary["selection"]
        assert selection["status"] == "SELECTED" and selection["passes"] is True
        assert selection["selected_arm"] == "K16H"
        assert selection["selected_config"] == {"forecast_frames": 16, "hazard": "hard"}
        assert selection["qualifying_arms"] == ["K4H", "K16H", "K8S"]
        row = summary["arms"]["K8H"]
        assert row["active"] and row["clear_loser_in_some_mix"] and not row["qualifies"]

    def test_ties_go_to_the_arm_order(self, monkeypatch):
        deltas = {arm: _flat(5, 5, 5) for arm in sweep.V9_ARMS}
        selection = self._summary(_sweep_entries(deltas), monkeypatch)["selection"]
        assert selection["status"] == "SELECTED" and selection["selected_arm"] == "K4H"

    def test_a_non_positive_best_stops(self, monkeypatch):
        deltas = {arm: _flat((-3, 2), (-3, 2), (-3, 2)) for arm in sweep.V9_ARMS}
        selection = self._summary(_sweep_entries(deltas), monkeypatch)["selection"]
        assert selection["status"] == "NONE_POSITIVE" and selection["passes"] is False
        assert selection["selected_arm"] is None and selection["qualifying_arms"]

    def test_inactive_and_losers_stop(self, monkeypatch):
        quiet = {arm: 0 for arm in sweep.V9_ARMS}
        deltas = {arm: _flat(5, 5, 5) for arm in sweep.V9_ARMS}
        entries = _sweep_entries(deltas, changes=quiet)
        assert self._summary(entries, monkeypatch)["selection"]["status"] == "NONE_ACTIVE"
        rare = _sweep_entries(deltas, changes={a: 1 for a in sweep.V9_ARMS}, decisions=10**5)
        assert self._summary(rare, monkeypatch)["selection"]["status"] == "NONE_ACTIVE"
        losers = {arm: _flat(50, -20, 50) for arm in sweep.V9_ARMS}
        selection = self._summary(_sweep_entries(losers), monkeypatch)["selection"]
        assert selection["status"] == "NONE_QUALIFIES"

    def test_earlier_statuses_take_precedence(self, monkeypatch):
        entries = _sweep_entries({arm: _flat(5, 5, 5) for arm in sweep.V9_ARMS})
        assert self._summary(entries, monkeypatch, smoke=True)["selection"]["status"] == (
            "SMOKE_NO_SELECTION"
        )
        bad = self._summary(entries, monkeypatch, checks_pass=False)
        assert bad["selection"]["status"] == "INVALID_SELF_CHECK_FAILED"
        short = self._summary(entries[1:], monkeypatch, planned=_keys(entries))
        assert short["selection"]["status"] == "INCOMPLETE" and short["missing_episodes"]
        drift = [dict(e) for e in entries]
        drift[-1] = dict(drift[-1], record={"mass_integral": 1.0, "probes": {}})
        assert self._summary(drift, monkeypatch)["selection"]["status"] == (
            "INVALID_NONDETERMINISTIC"
        )


# ---------------------------------------------------------------- self-check on real probes


def _probe_entry(arm, veto, seed=5, engine=None):
    entry = {
        "schema_version": sweep.SCHEMA,
        "authority": sweep.AUTHORITY,
        "screen": sweep.SWEEP_ID,
        "arm": arm,
        "mix": "scripted",
        "world_seed": seed,
        "hero_sha256": dev_screen.CHAMPION[1],
        "safety_veto": True,
        "safety_veto_method": veto.record()["method"],
        "veto_diagnostics": veto.diagnostics_record(),
        "record": {"seed": seed, "mass_integral": 12.5, "probes": {"safety_veto": veto.record()}},
    }
    if engine is not None:
        entry["engine"] = engine
    return entry


class TestCheckEntry:
    def test_real_probes_pass_and_mismatches_fail(self, setup_config):
        from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
        from tests.test_safety_veto_v5 import random_states

        states = random_states(3, 20)
        arm_a = SpaceAndHeadVeto(8.0)
        k8h = sweep.make_veto("K8H")
        for me, roster, q, mask, base in states:
            arm_a.apply(me, roster, q, mask, base)
            k8h.apply(me, roster, q, mask, base)
        ok = {"failures": [], "warnings": []}
        assert sweep.check_entry(_probe_entry("A", arm_a), smoke=True) == ok
        assert sweep.check_entry(_probe_entry("K8H", k8h), smoke=True) == ok
        assert sweep.check_entry(_probe_entry("R", k8h), smoke=True) == ok
        assert sweep.check_entry(_probe_entry("K8S", k8h), smoke=True)["failures"]
        assert sweep.check_entry(_probe_entry("A", k8h), smoke=True)["failures"]
        no_reference = sweep.make_veto("K8H", with_reference=False)
        no_reference.apply(*states[0][:2], states[0][2], states[0][3], states[0][4])
        failures = sweep.check_entry(_probe_entry("K8H", no_reference), smoke=True)["failures"]
        assert any("diagnostics" in message for message in failures)
        full = sweep.check_entry(_probe_entry("K8H", k8h), smoke=False)["failures"]
        assert any("H5000" in message for message in full)
        assert sweep.v9_identities_hold(k8h.diagnostics_record(), k8h.counters.to_dict())

    def test_unknown_arm_duplicates_and_mixed_engines_fail(self, setup_config):
        result = sweep.self_check([_entry("Z", "frozen", 1, 1.0)], [1], smoke=True)
        assert not result["passes"] and "unknown arm" in result["failures"][0]
        twice = sweep.self_check([_entry("Z", "frozen", 1, 1.0)] * 2, [1], smoke=True)
        assert any("duplicate" in message for message in twice["failures"])
        veto = sweep.make_veto("A")
        mixed = [_probe_entry("A", veto, 5, "live"), _probe_entry("A", veto, 6, "simd")]
        check = sweep.self_check(mixed, [5, 6], smoke=True)
        assert any("mix engines" in message for message in check["failures"])


# ---------------------------------------------------------------- power safety


class TestPowerSafety:
    def test_clamshell_parse(self):
        assert sweep.parse_clamshell('  "AppleClamshellState" = No\n') is True
        assert sweep.parse_clamshell('"AppleClamshellState" = Yes') is False
        assert sweep.parse_clamshell('"AppleClamshellState" = Maybe') is None
        assert sweep.parse_clamshell("nothing") is None

    def test_power_safe_needs_ac_and_lid(self, monkeypatch):
        monkeypatch.setattr(dev_screen, "on_ac_power", lambda: True)
        monkeypatch.setattr(sweep, "lid_open", lambda: False)
        assert sweep.power_safe() is False
        monkeypatch.setattr(sweep, "lid_open", lambda: True)
        assert sweep.power_safe() is True
        monkeypatch.setattr(dev_screen, "on_ac_power", lambda: False)
        assert sweep.power_safe() is False


# ---------------------------------------------------------------- run guards


class TestRunGuards:
    def _argv(self, tmp_path, *extra, hours=1.0, flags=FLAGS, shard="0"):
        return [
            "run",
            "--shard",
            shard,
            "--out",
            str(tmp_path / "o"),
            "--deadline-utc",
            _soon(hours),
            "--slot-lock-root",
            str(tmp_path / "locks"),
            *flags,
            *extra,
        ]

    @pytest.fixture(autouse=True)
    def no_locks(self, monkeypatch):
        def fatal(*args, **kwargs):
            raise AssertionError("a refused run must not reach the slot lock")

        monkeypatch.setattr(dev_screen, "acquire_cpu_slots", fatal)
        monkeypatch.setattr(dev_screen, "_git_state", lambda: {"commit": COMMIT, "dirty_paths": ""})

    @pytest.mark.parametrize(
        "flags",
        [
            (),
            ("--use-slot-locks", "--thermal-guard"),
            ("--use-slot-locks", "--slot-pool", "3"),
            ("--slot-pool", "3", "--thermal-guard"),
        ],
    )
    def test_slot_pool_3_and_the_guard_are_required(self, tmp_path, flags):
        assert sweep.main(self._argv(tmp_path, flags=flags)) == 2
        assert not (tmp_path / "o").exists()

    @pytest.mark.parametrize(
        "extra, shard",
        [
            (("--worlds-per-mix", "4"), "0"),
            (("--shards", "2"), "0"),
            ((), "3"),
            (("--smoke-frames", "500", "--worlds-per-mix", "1"), "0"),
        ],
    )
    def test_size_and_shard_guards(self, tmp_path, extra, shard):
        assert sweep.main(self._argv(tmp_path, *extra, shard=shard)) == 2
        assert not (tmp_path / "o").exists()

    def test_wall_cap_deadline_existing_out_and_dirty_tree(self, tmp_path, monkeypatch):
        assert sweep.main(self._argv(tmp_path, hours=3.1)) == 2
        assert sweep.main(self._argv(tmp_path, hours=-0.1)) == 2
        (tmp_path / "o").mkdir()
        assert sweep.main(self._argv(tmp_path)) == 2
        (tmp_path / "o").rmdir()
        dirty = {"commit": COMMIT, "dirty_paths": " M research/x.py\n?? notes.txt"}
        monkeypatch.setattr(dev_screen, "_git_state", lambda: dirty)
        assert sweep.main(self._argv(tmp_path)) == 2
        assert not (tmp_path / "o").exists()

    def test_smoke_size_guard(self, tmp_path):
        for extra in (
            ("--smoke-frames", "501", "--worlds-per-mix", "1"),
            ("--smoke-frames", "500", "--worlds-per-mix", "2"),
        ):
            with pytest.raises(SystemExit):
                sweep.main(self._argv(tmp_path, "--shards", "1", *extra))
        assert not (tmp_path / "o").exists()

    def test_a_smoke_never_writes_into_the_artifacts_root(self, tmp_path):
        out = tmp_path / "snake-dqn-artifacts" / "smoke"
        argv = self._argv(
            tmp_path, "--shards", "1", "--smoke-frames", "500", "--worlds-per-mix", "1"
        )
        argv[argv.index("--out") + 1] = str(out)
        assert sweep.main(argv) == 2 and not out.exists()

    def test_power_unsafe_refuses_before_the_lock(self, setup_config, tmp_path, monkeypatch):
        monkeypatch.setattr(dev_screen, "_configure_torch", lambda: None)
        monkeypatch.setattr(sweep, "power_safe", lambda: False)
        ok = {"disjoint": True}
        monkeypatch.setattr(sweep, "disjointness", lambda *a: ok)
        monkeypatch.setattr(dev_screen, "roster_parity_report", lambda *a: {})
        monkeypatch.setattr(dev_screen, "preflight_failures", lambda *a: [])
        argv = self._argv(
            tmp_path, "--shards", "1", "--smoke-frames", "500", "--worlds-per-mix", "1"
        )
        assert sweep.main(argv) == 2
        assert not (tmp_path / "o").exists()


# ---------------------------------------------------------------- episode loop and shard body


def _fake_runner(calls):
    def run(arm, row, world_index, lookup, profile, records_dir, smoke_frames=None, spec=None):
        calls.append((arm, row["mix"], row["world_seed"]))
        return {"arm": arm, "wall_seconds": 2.0, "record": {"mass_integral": 100.0 + len(calls)}}

    return run


class TestEpisodeLoop:
    def _args(self, hours=1.0):
        return SimpleNamespace(
            deadline_utc=datetime.now(timezone.utc) + timedelta(hours=hours),
            min_episode_budget_seconds=1.0,
            thermal_backoff_seconds=1.0,
            thermal_max_backoffs=1,
            smoke_frames=None,
            shard=1,
        )

    def _plan(self):
        return [(arm, {"mix": "frozen", "world_seed": 7}) for arm in sweep.SWEEP_ARMS]

    def test_guard_admits_and_keys_the_whole_shard(self, tmp_path, monkeypatch):
        from research.compute.thermal_guard import ThermalGuard, admit_next_episode

        monkeypatch.setattr(dev_screen, "_thermal_sleep", lambda s: None)
        guard = ThermalGuard(pmset_reader=lambda: {"gated": False}, ac_reader=lambda: True)
        calls = []
        entries, stopped = sweep._play(
            self._args(),
            sweep.SPEC,
            self._plan(),
            [7],
            {},
            None,
            tmp_path,
            guard,
            tmp_path,
            _fake_runner(calls),
            admit_next_episode,
        )
        assert stopped is None and [c[0] for c in calls] == list(sweep.SWEEP_ARMS)
        assert guard.times == {"shard": [2.0] * 5}
        lines = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [x["arm"] for x in lines if "arm" in x] == list(sweep.SWEEP_ARMS)

    def test_lid_closed_stops_before_any_episode(self, tmp_path, monkeypatch):
        from research.compute.thermal_guard import ThermalGuard, admit_next_episode

        monkeypatch.setattr(dev_screen, "_thermal_sleep", lambda s: None)
        guard = ThermalGuard(pmset_reader=lambda: {"gated": False}, ac_reader=lambda: False)
        calls = []
        entries, stopped = sweep._play(
            self._args(),
            sweep.SPEC,
            self._plan(),
            [7],
            {},
            None,
            tmp_path,
            guard,
            tmp_path,
            _fake_runner(calls),
            admit_next_episode,
        )
        assert entries == [] and calls == [] and stopped

    def test_deadline_budget_stops_before_the_guard(self, tmp_path):
        def never(*args, **kwargs):
            raise AssertionError("the deadline check comes first")

        entries, stopped = sweep._play(
            self._args(hours=0.0001),
            sweep.SPEC,
            self._plan(),
            [7],
            {},
            None,
            tmp_path,
            None,
            tmp_path,
            _fake_runner([]),
            never,
        )
        assert entries == [] and stopped.startswith("deadline: ")


# ---------------------------------------------------------------- merge (fake shard dirs)

MASS = {"A": 100.0, "K4H": 104.0, "K8H": 110.0, "K16H": 90.0, "K8S": 101.0}


def _write_shards(root, commit=COMMIT, tamper=None):
    seeds = sweep.sweep_seeds()
    rows = dev_screen._design_rows(seeds)
    k8h, dirs = {}, []
    for shard in range(3):
        plan = sweep.shard_plan(rows, seeds, dev_screen.MIXES, shard, 3, False)
        directory = root / f"shard-{shard}"
        (directory / "records").mkdir(parents=True)
        intent = {
            "schema_version": sweep.SCHEMA,
            "sweep_id": sweep.SWEEP_ID,
            "smoke_frames": None,
            "shard": shard,
            "shards": 3,
            "protocol_sha256": "p" * 64,
            "worlds": {"domain": sweep.DOMAIN, "namespace": "worlds", "seeds": seeds},
            "mixes": list(dev_screen.MIXES),
            "arms": {"A": {}},
            "git": {"commit": commit if shard else COMMIT, "dirty_paths": ""},
            "plan": sweep.plan_keys(plan),
        }
        if tamper is not None and shard == 2:
            intent["plan"] = intent["plan"][:-1]
        (directory / "intent.json").write_text(json.dumps(intent))
        (directory / "shard_summary.json").write_text(
            json.dumps({"shard": shard, "episodes_run": len(plan), "stopped_reason": None})
        )
        for arm, row in plan:
            if arm == "R":
                continue
            entry = _entry(arm, row["mix"], row["world_seed"], MASS[arm], changes=2)
            if arm == "K8H":
                k8h[(row["mix"], row["world_seed"])] = entry
            name = f"{arm}-{row['mix']}-{row['world_seed']}.json"
            (directory / "records" / name).write_text(json.dumps(entry))
        dirs.append(directory)
    for directory in dirs:
        for key in json.loads((directory / "intent.json").read_text())["plan"]:
            if key[0] == "R":
                twin = dict(k8h[(key[1], key[2])], arm="R")
                (directory / "records" / f"R-{key[1]}-{key[2]}.json").write_text(json.dumps(twin))
    return dirs


class TestMerge:
    @pytest.fixture(autouse=True)
    def lenient_checks(self, monkeypatch):
        monkeypatch.setattr(
            sweep, "check_entry", lambda entry, smoke: {"failures": [], "warnings": []}
        )

    def _merge(self, tmp_path, dirs):
        return sweep.main(["merge", "--shard-dirs", *map(str, dirs), "--out", str(tmp_path / "m")])

    def test_merge_selects(self, tmp_path):
        dirs = _write_shards(tmp_path)
        assert self._merge(tmp_path, dirs) == 0
        summary = json.loads((tmp_path / "m" / "summary.json").read_text())
        assert summary["complete"] and summary["episodes_run"] == 123
        assert summary["replay_control"]["passes"] and summary["replay_control"]["compared"] == 3
        assert summary["selection"]["status"] == "SELECTED"
        assert summary["selection"]["selected_arm"] == "K8H"
        assert summary["arms"]["K16H"]["clear_loser_in_some_mix"]

    def test_merge_refusals(self, tmp_path):
        dirs = _write_shards(tmp_path / "a")
        assert self._merge(tmp_path, dirs[:2]) == 2
        assert self._merge(tmp_path, [dirs[0], dirs[0], dirs[1]]) == 2
        assert self._merge(tmp_path, _write_shards(tmp_path / "b", commit="e" * 40)) == 2
        assert self._merge(tmp_path, _write_shards(tmp_path / "c", tamper=True)) == 2
        assert self._merge(tmp_path, [tmp_path / "nope"] * 3) == 2
        assert not (tmp_path / "m").exists()

    def test_merge_records_from_a_fanout_tree(self, tmp_path, monkeypatch):
        _preflight_ok(monkeypatch)
        monkeypatch.setattr(sweep, "runner_problems", lambda commit: [])
        assert sweep.main(["export-jobs", "--out-dir", str(tmp_path / "jobs")]) == 0
        episodes = tmp_path / "jobs" / "episodes.json"
        doc = json.loads(episodes.read_text())
        group = tmp_path / "out" / f"{sweep.SWEEP_ID}__h5000__live"
        group.mkdir(parents=True)
        stamp = {"repo_commit": doc["repo_commit"], "wrapper": sweep.SWEEP_ID}
        for spec in doc["episodes"]:
            arm = spec["arm"]
            mass = MASS["K8H" if arm == "R" else arm]
            entry = _entry(arm, spec["mix"], spec["world_seed"], mass, changes=2)
            fanout = dict(stamp, spec_sha256=sweep.runner_spec_sha256(spec))
            entry.update(screen=sweep.SWEEP_ID, platform={"x": 1}, fanout=fanout)
            name = f"{arm}-{spec['mix']}-{spec['world_seed']}.json"
            (group / name).write_text(json.dumps(entry))
        argv = ["merge-records", "--records-root", str(tmp_path / "out")]
        argv += ["--episodes", str(episodes), "--out", str(tmp_path / "merged")]
        assert sweep.main(argv) == 0
        summary = json.loads((tmp_path / "merged" / "summary.json").read_text())
        assert summary["complete"] and summary["selection"]["selected_arm"] == "K8H"
        first = group / f"A-{doc['episodes'][0]['mix']}-{doc['episodes'][0]['world_seed']}.json"
        original = first.read_text()
        for bad in (
            {"repo_commit": "e" * 40},
            {"wrapper": "apex-veto-v8-dev-v1"},
            {"spec_sha256": "0" * 64},
        ):
            entry = json.loads(original)
            entry["fanout"].update(bad)
            first.write_text(json.dumps(entry))
            argv[-1] = str(tmp_path / f"m-{len(bad)}-{sorted(bad)[0]}")
            assert sweep.main(argv) == 2
        entry = json.loads(original)
        del entry["fanout"]
        first.write_text(json.dumps(entry))
        assert sweep.main([*argv[:-1], str(tmp_path / "m-nostamp")]) == 2
        first.write_text(original)
        # A record outside the plan is refused.
        stray = dict(_entry("A", "frozen", 1, 1.0), screen=sweep.SWEEP_ID, fanout=stamp)
        (group / "A-frozen-1.json").write_text(json.dumps(stray))
        assert sweep.main([*argv[:-1], str(tmp_path / "merged2")]) == 2
