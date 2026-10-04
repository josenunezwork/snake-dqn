"""Kill-opportunity census + opponent-robustness wrappers (pure; no rollouts, no network)."""

from __future__ import annotations

import argparse
import json

import pytest

from research.kill_robust_20261003 import kill_census as kc
from research.kill_robust_20261003 import opp_robust
from research.runpod_fanout import episode, jobgen, jobspec
from research.runpod_fanout.wrappers import WRAPPERS

NEW = ("kill-census-v8-v1", "opp-robust-base-v1", "opp-robust-oppv8-v1")
OLD = (
    "apex-veto-v8-screen-v1",
    "apex-veto-v7-screen-v1",
    "apex-veto-v8-dev-v1",
    "apex-veto-v7-dev-v1",
)


@pytest.fixture(autouse=True)
def no_rollouts(monkeypatch):
    from src.scripts import tournament_eval

    def fatal(*_a, **_k):
        raise AssertionError("tests must not play rollouts")

    monkeypatch.setattr(tournament_eval, "rollout", fatal)
    monkeypatch.setattr("socket.socket.connect", fatal)


RULES = kc.Rules(lambda c: 0 <= c[0] < 20 and 0 <= c[1] < 20, 10, 10, 1.15)


def corner_world():
    """Opponent heading left on the top wall; a long third snake walls (0, 0)-(0, 3)."""
    opp = kc.View(2, [(1, 0), (2, 0), (3, 0), (4, 0)], (-1, 0), 4)
    third = kc.View(
        3, [(0, 0), (0, 1), (0, 2), (0, 3)] + [(1, y) for y in range(3, 9)], (0, -1), 10
    )
    hero = kc.View(1, [(x, 1) for x in range(2, 9)], (-1, 0), 7)  # 7 >= 1.15 * (4 + 1)
    return hero, opp, third


def test_absolute_matches_game_logic():
    from src.game.game_logic import GameLogic

    for d in kc.CARDINAL:
        for r in range(3):
            assert kc.absolute(d, r) == GameLogic.relative_to_absolute_direction(d, r)


def test_step_moves_and_boosts():
    v = kc.View(1, [(5, 5), (6, 5), (7, 5)], (-1, 0), 3)
    trav, nxt = kc.step(v, 1, RULES)
    assert trav == ((4, 5),) and nxt.cells == ((4, 5), (5, 5), (6, 5))
    long = kc.View(1, [(5 + i, 5) for i in range(12)], (-1, 0), 12)
    trav, nxt = kc.step(long, 4, RULES)
    assert trav == ((4, 5), (3, 5)) and nxt.cells[0] == (3, 5)
    trav, nxt = kc.step(v, 4, RULES)  # too short to boost: one cell
    assert trav == ((4, 5),)


def test_forced_cutoff_is_choice_dependent():
    hero, opp, third = corner_world()
    occ = kc.occupancy([third])
    surv = {}
    for a in range(3):
        line = kc.hero_line(hero, a, RULES)
        surv[a] = kc.opponent_survival(opp, line, kc.static_death(line, occ, RULES), occ, RULES)
    assert surv[1] == 1  # straight: hero head takes (1, 1), wins the head-on; (0, 0) walled
    assert surv[2] == kc.ESCAPED  # turning up into the wall: hero dies, opponent free
    assert kc.static_death(kc.hero_line(hero, 1, RULES), occ, RULES) == 2


def test_open_field_escapes():
    hero = kc.View(1, [(10, 10), (11, 10), (12, 10)], (-1, 0), 3)
    opp = kc.View(2, [(10, 5), (11, 5), (12, 5)], (-1, 0), 3)
    occ = kc.occupancy([])
    for a in range(3):
        line = kc.hero_line(hero, a, RULES)
        assert kc.opponent_survival(opp, line, kc.ESCAPED, occ, RULES) == kc.ESCAPED


def test_hero_death_in_branch_is_escape():
    # Opponent's only move puts its body where the hero's straight line goes next.
    hero = kc.View(1, [(5, 3), (5, 4), (5, 5)], (0, -1), 3)
    opp = kc.View(2, [(6, 2), (7, 2), (8, 2)], (-1, 0), 3)
    line = kc.hero_line(hero, 1, RULES)  # (5,2),(5,1),...
    occ = kc.occupancy([])
    # opponent straight -> (5, 2) == hero head frame 1: lengths equal -> mutual -> escape
    assert kc.opponent_survival(opp, line, kc.ESCAPED, occ, RULES) == kc.ESCAPED


def test_census_counts_and_replay_resolution():
    hero, opp, third = corner_world()
    census = kc.KillCensus()
    legal = [True] * 3 + [False] * 3
    safe = [True] * 3 + [False] * 3
    census.observe(hero, [opp, third], RULES, legal, safe, [1.0, 1.0, 1.0], 0, 0)
    assert census.counts["forced_opportunity_m1"] >= 1
    first = next(p["event"] for p in census.pending if p["sid"] == 2)
    assert first["kill1"] == [1] and first["chosen"] == 0  # v8 chose 0, the killer is 1
    for _ in range(kc.DEPTH):
        census.observe(hero, [opp, third], RULES, legal, safe, [1.0, 1.0, 1.0], 1, 1)
    out = census.finalize()
    json.dumps(out, allow_nan=False)
    ev2 = [e for e in out["events"] if e["sid"] == 2]
    assert ev2 and all(e["kill1"] == [1] for e in ev2)
    assert out["counts"]["forced_taken_m1"] >= 1


def test_replay_hit_and_hero_death():
    hero = kc.View(1, [(5, 5), (6, 5), (7, 5), (8, 5)], (-1, 0), 4)
    line = kc.hero_line(hero, 1, RULES)  # heads (4,5),(3,5),(2,5),(1,5)
    # Opponent actually moves up through (5, 5)? hero body at frame 1 is (5,5),(6,5),(7,5).
    path = [(((5, 6),), ((5, 6), (5, 7)), False), (((5, 5),), ((5, 5), (5, 6)), True)]
    world = [set(), set(), set(), set()]
    kill, dead = kc.replay_outcome(line, path + [None, None], world, RULES, 2)
    assert kill == 2 and dead == kc.ESCAPED
    world_block = [set(), {(3, 5)}, set(), set()]
    kill, dead = kc.replay_outcome(line, path + [None, None], world_block, RULES, 2)
    assert kill is None and dead == 2


def test_replay_head_on_uses_size_rule_and_opponent_body_kills_hero():
    hero = kc.View(1, [(5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (10, 5)], (-1, 0), 6)
    line = kc.hero_line(hero, 1, RULES)  # head (4, 5) at frame 1
    world = [set()] * 4
    head_on = [(((4, 5),), ((4, 5), (4, 6)), True), None, None, None]
    assert kc.replay_outcome(line, head_on, world, RULES, 2) == (1, kc.ESCAPED)  # 6 >= 1.15*2
    assert kc.replay_outcome(line, head_on, world, RULES, 6) == (None, 1)  # mutual: hero dies
    # Hero head enters the opponent's actual body (segments[1:]): the hero dies.
    body = [(((3, 4),), ((3, 4), (4, 4), (4, 5)), False), None, None, None]
    assert kc.replay_outcome(line, body, world, RULES, 3) == (None, 1)


def test_replay_world_excludes_tracked_opponent_and_sees_fatal_move():
    census = kc.KillCensus()
    census.rules = RULES
    hero = kc.View(1, [(5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (10, 5)], (-1, 0), 6)
    census.pending.append(
        {
            "t": 1, "sid": 2, "len": 2, "corpse": 2, "lines": {1: kc.hero_line(hero, 1, RULES)},
            "safe": [1], "chosen": 1, "last_head": (4, 7), "path": [], "world": [],
            "event": {"t": 1, "sid": 2, "forced_flag": False},
        }
    )  # fmt: skip
    # Its real fatal move enters the hero line's body cell (5, 5) at frame 1.
    dead = {2: kc.View(2, [(5, 5), (5, 6)], (0, -1), 2)}
    other = kc.View(3, [(15, 15), (15, 16)], (0, -1), 2)
    census.pending[0]["last_head"] = (5, 6)
    census._advance_pending({3: other}, RULES, dead)
    item = census.pending[0]
    assert item["path"][0][2] is True and item["last_head"] is None
    assert (5, 5) not in item["world"][0] and (15, 15) in item["world"][0]
    for _ in range(3):
        census._advance_pending({3: other}, RULES, {})
    (ev,) = census.events
    assert ev["gone"] == 1 and ev["replay"]["1"] == [1, kc.ESCAPED]
    assert ev["rkill1"] == [1] and ev["rtaken1"] is True
    assert census.counts["replay_taken_m1"] == 1


def test_finalize_is_idempotent():
    census = kc.KillCensus()
    assert census.finalize() is census.finalize()


def test_actual_traversed():
    assert kc.actual_traversed((0, 0), [(1, 0), (0, 0)]) == ((1, 0),)
    assert kc.actual_traversed((0, 0), [(2, 0), (1, 0), (0, 0)]) == ((1, 0), (2, 0))
    assert kc.actual_traversed((0, 0), [(9, 9)]) is None


class _Inner:
    def __init__(self, action):
        self.action = action

    def apply(self, *a):
        return self.action

    def reset(self):
        pass

    def descriptor(self):
        return {"method": "inner"}

    def record(self):
        return {"method": "inner", "counters": {"decisions": 1}}

    def diagnostics_record(self):
        return {"inner": True}


def test_census_veto_returns_v8_action_unchanged(monkeypatch):
    veto = kc.KillCensusVeto()
    veto.inner = _Inner(4)
    seen = []
    monkeypatch.setattr(kc, "_grid_rules", lambda s: (None, RULES))
    monkeypatch.setattr(kc, "view_of", lambda s, g: kc.View(s.id, s.cells, (1, 0), 3))
    monkeypatch.setattr(veto.census, "observe", lambda *a: seen.append(a))

    class S:
        is_alive = True
        segments = [(0, 0)]

        def __init__(self, sid, cells):
            self.id, self.cells = sid, cells

    hero = S(1, [(0, 0), (1, 0), (2, 0)])
    far = S(2, [(19, 19), (19, 18)])
    assert veto.apply(hero, [hero, far], [0.0] * 6, [True] * 6, 2) == 4
    assert seen and seen[0][6] == 4 and seen[0][7] == 2
    assert veto.record()["method"] == "inner"
    assert "kill_census" in veto.diagnostics_record()


def test_passthrough_and_opponent_hook():
    from src.game.ai_snake import AISnake

    pt = opp_robust.PassThroughVeto()
    assert pt.apply(None, [], [0.0] * 6, [True] * 6, 3) == 3
    assert pt.record()["method"] == opp_robust.PASSTHROUGH_METHOD

    hero = AISnake.__new__(AISnake)
    hero.safety_veto = None
    opp = AISnake.__new__(AISnake)
    opp.safety_veto = None

    class Scripted:
        pass

    class GS:
        snakes = [hero, opp, Scripted()]

    gs = GS()  # noqa: F841 - found by find_roster in this frame
    hook = opp_robust.with_opponent_v8(None)(hero)
    assert hero.safety_veto is hook
    assert opp.safety_veto is not None and opp.safety_veto.lam == 8.0
    assert hook.apply(hero, [], [0.0] * 6, [True] * 6, 5) == 5
    diag = hook.diagnostics_record()["opponent_v8"]
    assert diag["installed"] == 1 and diag["skipped_types"] == ["Scripted"]
    with pytest.raises(RuntimeError):
        opp_robust.find_roster(object())


def test_specs_and_registry():
    for wid in NEW:
        w = WRAPPERS[wid]
        assert w["tier"] == "tier1" and w["simd"] is None
        spec = episode.build_spec(wid)
        assert set(spec.arm_vetoes) == set(w["arms"])
        assert jobspec.forbidden_fragment(wid, jobspec.load_policy()) is None
    assert episode.build_spec("opp-robust-base-v1").arm_vetoes["CH"] is None
    assert callable(episode.build_spec("opp-robust-oppv8-v1").arm_vetoes["CH"])
    for wid in OLD:  # the earlier registrations are unchanged
        assert wid in WRAPPERS
    assert WRAPPERS["apex-veto-v8-screen-v1"]["simd"]["B"] == ("v8", 8.0, 4.0)


def test_domains_are_fresh_and_disjoint():
    from research.apex_safety_20260926 import dev_screen as ds
    from research.death_census_v8_20261003 import census

    c = set(ds.screen_seeds(40, kc.DOMAIN, "worlds"))
    d = set(ds.screen_seeds(20, opp_robust.DOMAIN, "worlds"))
    prior = set(ds.screen_seeds(1000, census.DOMAIN, "worlds"))
    assert len(c) == 40 and len(d) == 20 and not (c & d) and not (c & prior) and not (d & prior)


@pytest.mark.parametrize(
    "wid,arms,worlds", [("kill-census-v8-v1", "K,V8", 2), ("opp-robust-oppv8-v1", "CH,V7,V8", 2)]
)
def test_jobgen_builds_valid_jobs(wid, arms, worlds):
    a = argparse.Namespace(
        job_id="kr-test",
        wrapper=wid,
        arms=arms,
        mixes="scripted,frozen,mixed",
        worlds=worlds,
        world_start=0,
        domain=None,
        namespace="worlds",
        horizon=5000,
        engine="live",
        commit="HEAD",
        max_wall_minutes=60,
        purpose="Tier-1 probe",
    )
    job = jobgen.build_job(a)
    jobspec.validate_job(job, jobspec.load_policy(), jobspec.load_allowlist())
    assert len(job["episodes"]) == 3 * worlds * len(arms.split(","))


def test_actual_kill_attribution():
    hero, opp, third = corner_world()
    census = kc.KillCensus()
    legal = [True] * 3 + [False] * 3
    census.observe(hero, [opp, third], RULES, legal, legal, [1.0] * 3, 1, 1)  # takes the cut
    census.observe_kills([2])  # frame 1's credit, read at frame 2
    census.observe(hero, [third], RULES, legal, legal, [1.0] * 3, 1, 1)
    out = census.finalize()
    (kill,) = out["kills"]
    assert kill["sid"] == 2 and kill["t"] == 1 and kill["near"] and kill["corpse"] == 4
    assert "forced_m1" in kill["taken_flags"]
    assert out["counts"]["actual_kills"] == 1 and out["counts"]["actual_kills_flagged"] == 1


def test_find_game_state_walks_frames():
    class GS:
        pass

    gs = GS()
    hero = object()
    gs.snakes = [hero]

    def inner():
        return kc.find_game_state(hero)

    assert inner() is gs


# --------------------------------------------------------------------------- analyze: runs


D_WRAP = "opp-robust-base-v1"
OLD_POD = {  # old pod runner stamp: no ISA flags / numerics env / worker id
    "platform_id": "linux-x86_64|py3.12.15|torch-2.9.1+cpu|cpu-AMD EPYC 9355 32-Core Processor",
    "cpu_model": "AMD EPYC 9355 32-Core Processor",
    "mkl_cbwr": None,
    "provider": "runpod:cpu3c",
    "torch_threads": 2,
}
NEW_SLS = {
    "platform_id": "linux-x86_64|py3.12.15|torch-2.9.1+cpu|cpu-Intel Xeon Gold 6338",
    "isa_flags": ["avx2"],
    "mkl_cbwr": "COMPATIBLE",
    "torch_threads": 2,
    "numerics_env": {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "avx2"},
    "worker_id": "w1",
    "backend": "serverless",
}


def d_ep(arm, mix, seed, wrapper=D_WRAP):
    return {
        "wrapper": wrapper,
        "arm": arm,
        "mix": mix,
        "world_seed": seed,
        "world_index": 0,
        "horizon": 5000,
        "engine": "live",
        "roster_member_sha256s": ["0" * 64] * 5,
    }


def d_rec(arm, mix, seed, mass, platform, wrapper=D_WRAP):
    from research.runpod_fanout.runner import spec_sha256

    ep = d_ep(arm, mix, seed, wrapper)
    return {
        "arm": arm,
        "mix": mix,
        "world_seed": seed,
        "world_index": 0,
        "record": {
            "mass_integral": mass,
            "survival_fraction": 1.0,
            "kills": 0,
            "deaths": 0,
            "max_mass": mass,
        },
        "platform": dict(platform),
        "wall_seconds": 12.5,
        "fanout": {
            "wrapper": wrapper,
            "job_id": "kr-robust-d",
            "repo_commit": "a" * 40,
            "horizon": 5000,
            "episode_key": jobspec.episode_key(ep),
            "spec_sha256": spec_sha256(ep),
        },
    }


def write_run(root, entries):
    for e in entries:
        key = f"{e['fanout']['wrapper']}__h5000__live/{e['arm']}-{e['mix']}-{e['world_seed']}.json"
        dest = root / "records" / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(e))
    return root


def world_recs(seed, platform, mass=10.0, arms=("CH", "V7", "V8"), mix="frozen"):
    return [d_rec(a, mix, seed, mass + i, platform) for i, a in enumerate(arms)]


def old_and_new(tmp_path):
    """Old pod run: world 1 complete, world 2 partial (CH). Resume: worlds 2 and 3 whole."""
    old = write_run(tmp_path / "old", world_recs(1, OLD_POD) + world_recs(2, OLD_POD)[:1])
    new = write_run(tmp_path / "new", world_recs(2, NEW_SLS) + world_recs(3, NEW_SLS))
    return old, new


def test_analyze_takes_each_world_whole_from_one_run(tmp_path):
    from research.kill_robust_20261003 import analyze

    old, new = old_and_new(tmp_path)
    for order in ([old, new], [new, old]):
        entries, prov = analyze.load_runs(order, [D_WRAP], all_arms=True)
        assert len(entries) == 9 and prov["units_used"] == 3
        assert prov["excluded_incomplete_units"] == {}
        by = {(e["world_seed"], e["arm"]): e for e in entries}
        assert by[(1, "CH")]["platform"] == OLD_POD
        assert {by[(2, a)]["platform"]["platform_id"] for a in ("CH", "V7", "V8")} == {
            NEW_SLS["platform_id"]
        }  # the old partial CH never joins world 2
        used = {r["run"]: (r["records_used"], r["units_used"]) for r in prov["runs"]}
        assert used == {str(old): (3, 1), str(new): (6, 2)}
        assert sorted(prov["platform_ids"].values()) == [3, 6]


def test_analyze_refuses_divergent_duplicates(tmp_path):
    from research.kill_robust_20261003 import analyze

    new = write_run(tmp_path / "new", world_recs(2, NEW_SLS, mass=6.0))
    # same platform: nondeterminism, refused
    same = write_run(tmp_path / "same", world_recs(2, NEW_SLS, mass=5.0)[:1])
    with pytest.raises(SystemExit, match="differs between run dirs"):
        analyze.load_runs([same, new], [D_WRAP], all_arms=True)
    # two COMPLETE copies of one world on different platforms: ambiguous, refused
    full = write_run(tmp_path / "full", world_recs(2, OLD_POD, mass=5.0))
    with pytest.raises(SystemExit, match="differs between run dirs"):
        analyze.load_runs([full, new], [D_WRAP], all_arms=True)


def test_analyze_supersedes_a_divergent_partial_world_from_another_platform(tmp_path):
    """An old run's PARTIAL world whose record differs from the whole-world re-run on
    another platform is never used and is reported, in either run order."""
    from research.kill_robust_20261003 import analyze

    old = write_run(tmp_path / "old", world_recs(1, OLD_POD) + world_recs(2, OLD_POD, mass=5.0)[:1])
    new = write_run(tmp_path / "new", world_recs(2, NEW_SLS, mass=6.0))
    key = f"{D_WRAP}__h5000__live/CH-frozen-2.json"
    for order in ([old, new], [new, old]):
        entries, prov = analyze.load_runs(order, [D_WRAP], all_arms=True, require_complete=True)
        by = {(e["world_seed"], e["arm"]): e for e in entries}
        assert len(entries) == 6 and by[(2, "CH")]["record"]["mass_integral"] == 6.0
        assert by[(2, "CH")]["platform"] == NEW_SLS
        assert prov["superseded_divergent"] == [{"key": key, "runs": [[str(r) for r in order]]}]


def test_analyze_refuses_local_records_and_other_commits(tmp_path):
    from research.kill_robust_20261003 import analyze

    local = dict(NEW_SLS, backend="local", provider="local:mac")
    run = write_run(tmp_path / "mac", world_recs(1, local))
    with pytest.raises(SystemExit, match="local-backend"):
        analyze.load_runs([run], [D_WRAP], all_arms=True)
    entries, prov = analyze.load_runs([run], [D_WRAP], all_arms=True, allow_local=True)
    assert len(entries) == 3 and prov["local_records_allowed"] is True
    job = {
        "job_id": "kr-robust-d",
        "repo_commit": "b" * 40,
        "episodes": [d_ep(a, "frozen", 1) for a in ("CH", "V7", "V8")],
    }
    sls = write_run(tmp_path / "sls", world_recs(1, NEW_SLS))
    with pytest.raises(SystemExit, match="pins"):
        analyze.load_runs([sls], [D_WRAP], job)
    assert len(analyze.load_runs([sls], [D_WRAP], dict(job, repo_commit="a" * 40))[0]) == 3


def test_robust_summary_counts_cross_platform_config_pairs(tmp_path):
    """base and oppv8 of one world are different runner units: the summary says how many
    DiD worlds and scripted-control pairs compare across platforms."""
    from research.kill_robust_20261003 import analyze

    o8 = "opp-robust-oppv8-v1"

    def recs(wrapper, mix, seed, platform, mass=10.0):
        return [
            d_rec(a, mix, seed, mass + i, platform, wrapper=wrapper)
            for i, a in enumerate(("CH", "V7", "V8"))
        ]

    entries = (
        recs(D_WRAP, "frozen", 1, OLD_POD)
        + recs(o8, "frozen", 1, NEW_SLS, mass=11.0)
        + recs(D_WRAP, "frozen", 2, NEW_SLS)
        + recs(o8, "frozen", 2, NEW_SLS)
        + recs(D_WRAP, "scripted", 3, OLD_POD)
        + recs(o8, "scripted", 3, NEW_SLS)
        + recs(D_WRAP, "scripted", 4, NEW_SLS)
        + recs(o8, "scripted", 4, NEW_SLS, mass=12.0)
    )
    out = analyze.summarize_robust(entries)
    pairs = out["cross_config_platform_pairs"]["per_mix"]
    assert pairs["frozen"]["worlds"] == 2 and pairs["frozen"]["same_platform"] == 1
    assert pairs["frozen"]["cross_platform"] == 1 and pairs["frozen"]["cross_platform_seeds"] == [1]
    old_lbl = "AMD EPYC 9355 32-Core Processor [no-numerics-env]"
    new_lbl = "Intel Xeon Gold 6338 [ATEN_CPU_CAPABILITY=avx2,MKL_CBWR=COMPATIBLE]"
    assert pairs["frozen"]["base_to_oppv8_platforms"] == {
        f"{old_lbl} -> {new_lbl}": 1,
        f"{new_lbl} -> {new_lbl}": 1,
    }
    assert "cross-platform" in out["cross_config_platform_pairs"]["note"]
    ctl = out["scripted_control_identical"]
    assert (ctl["compared"], ctl["identical"]) == (6, 3)
    assert ctl["cross_platform"] == {"compared": 3, "identical": 3}
    assert ctl["same_platform"] == {"compared": 3, "identical": 0}
    assert {(m["world_seed"], m["cross_platform"]) for m in ctl["mismatches"]} == {(4, False)}


def test_analyze_never_mixes_platforms_within_a_world(tmp_path):
    from research.kill_robust_20261003 import analyze

    recs = world_recs(4, OLD_POD)
    old = write_run(tmp_path / "old", recs[:2] + world_recs(1, OLD_POD))
    new = write_run(tmp_path / "new", [dict(recs[2], platform=dict(NEW_SLS))])
    entries, prov = analyze.load_runs([old, new], [D_WRAP], all_arms=True)
    assert {e["world_seed"] for e in entries} == {1}
    assert prov["excluded_incomplete_units"] == {f"{D_WRAP}|frozen|4": ["V8-frozen-4.json"]}
    with pytest.raises(SystemExit, match="incomplete"):
        analyze.load_runs([old, new], [D_WRAP], require_complete=True, all_arms=True)
    # a unit split across platforms INSIDE one run is refused outright
    bad = write_run(tmp_path / "bad", recs[:2] + [dict(recs[2], platform=dict(NEW_SLS))])
    with pytest.raises(SystemExit, match="per-world rule"):
        analyze.load_runs([bad], [D_WRAP], all_arms=True)


def test_analyze_job_reports_missing_worlds_and_checks_specs(tmp_path):
    from research.kill_robust_20261003 import analyze

    old, new = old_and_new(tmp_path)
    job = {
        "job_id": "kr-robust-d",
        "repo_commit": "a" * 40,
        "episodes": [d_ep(a, "frozen", s) for s in (1, 2, 3, 5) for a in ("CH", "V7", "V8")],
    }
    entries, prov = analyze.load_runs([old, new], [D_WRAP], job)
    assert len(entries) == 9 and prov["missing_units"] == [f"{D_WRAP}|frozen|5"]
    assert prov["units_expected"] == 4
    with pytest.raises(SystemExit, match="missing"):
        analyze.load_runs([old, new], [D_WRAP], job, require_complete=True)
    tampered = world_recs(3, NEW_SLS)
    tampered[0]["fanout"]["spec_sha256"] = "f" * 64
    other = write_run(tmp_path / "other", tampered)
    with pytest.raises(SystemExit, match="spec"):
        analyze.load_runs([old, other], [D_WRAP], job)


def test_analyze_census_keeps_k_only_worlds(tmp_path):
    from research.kill_robust_20261003 import analyze

    w = "kill-census-v8-v1"
    run = write_run(
        tmp_path / "c",
        [d_rec("K", "frozen", s, 3.0, NEW_SLS, wrapper=w) for s in (1, 2)]
        + [d_rec("V8", "frozen", 1, 3.0, NEW_SLS, wrapper=w)],
    )
    entries, prov = analyze.load_runs([run], [w])  # V8 only on a parity subset
    assert len(entries) == 3 and prov["excluded_incomplete_units"] == {}


def test_analyze_robust_cli_over_several_runs(tmp_path):
    from research.kill_robust_20261003 import analyze

    old, new = old_and_new(tmp_path)
    jpath = tmp_path / "job.json"
    jpath.write_text(
        json.dumps(
            {
                "job_id": "kr-robust-d",
                "repo_commit": "a" * 40,
                "episodes": [d_ep(a, "frozen", s) for s in (1, 2, 3) for a in ("CH", "V7", "V8")],
            }
        )
    )
    out = tmp_path / "D.json"
    args = ["robust", str(old), str(new), "--out", str(out), "--job", str(jpath)]
    assert analyze.main(args + ["--require-complete"]) == 0
    summary = json.loads(out.read_text())
    assert summary["episodes"] == 9 and summary["provenance"]["units_used"] == 3
    gap = summary["configs"]["base"]["gaps"]["V8-V7:mass_integral"]["per_mix"]["frozen"]
    assert gap["n"] == 3 and gap["mean"] == pytest.approx(1.0)
    with pytest.raises(FileExistsError):  # create-only
        analyze.main(args)
