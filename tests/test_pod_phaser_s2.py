"""FRP-v5-S2's profile of the generic Phase R pod path (S2 addendum P1).

No network and no pod: RunPod calls go to fakes. A few tests read the real S2 package (plan,
banks, namespace report) and skip when its artifacts are missing on this machine."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.frp_v5s2_20261009 import podenv as s2_podenv
from research.pod_phaser import identity, pin, podrun, profile, rule4x, stages, task_agent
from research.runpod_fanout import jobspec
from research.runpod_fanout.rp_client import RpClient

S2 = profile.FRP_V5S2
P5 = profile.FRP_V5H
SID = S2.study_id
COMMIT = "cd" * 20
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fatal_call(self, *args):
        raise AssertionError(f"real rp.py call attempted: {args[:3]}")

    monkeypatch.setattr(RpClient, "_call", fatal_call)
    real_connect = socket.socket.connect

    def guarded(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network call to {address} attempted")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


def s2_timing(base_slow=0.0060, base_mean=0.0050, s_slow=0.0090, s_mean=0.0075):
    return {
        "seconds_per_frame_world": 0.006,
        "slowest_unit_seconds_per_frame_world": max(base_slow, s_slow),
        "classes": {
            "base": {
                "units": 3,
                "slowest_seconds_per_frame_world": base_slow,
                "mean_seconds_per_frame_world": base_mean,
            },
            "slow": {
                "units": 3,
                "slowest_seconds_per_frame_world": s_slow,
                "mean_seconds_per_frame_world": s_mean,
            },
        },
        "cpu_models": ["AMD EPYC 9655P"],
    }


# ---------------------------------------------------------------- profile contract


def test_s2_is_this_branchs_default_and_the_agent_row_matches():
    assert profile.DEFAULT == SID and profile.get() is S2 and profile.get(P5.study_id) is P5
    row = task_agent.STUDIES[SID]
    assert row["env_prefix"] == S2.env_prefix == "FRP_V5S2_" and row["lanes"] == (S2.lane,)
    assert set(row["entries"]) == {f"{S2.module}.evaluate", "research.pod_phaser.identity"}
    assert s2_podenv.PLATFORM_ENV == f"{S2.env_prefix}PLATFORM"
    assert s2_podenv.STOP_FILE_ENV == f"{S2.env_prefix}STOP_FILE"
    assert all(n.startswith(S2.env_prefix) for n in s2_podenv.RECORD_ENVS)
    assert str(s2_podenv.MAC_ARTIFACTS) == task_agent.MAC_ARTIFACTS
    assert str(s2_podenv.MAC_CHECKPOINT_DIR) == task_agent.MAC_CKPT_DIR
    assert s2_podenv.NUMERICS_ENV == task_agent.NUMERICS_ENV
    ok = stages.evaluate_argv(S2, 96, 7, Path("/x/shard-7"), "2026-10-09T00:00:00+00:00")
    assert ok[:3] == ["-m", "research.frp_v5s2_20261009.evaluate", "run"]
    assert task_agent.validate_argv(ok, SID) == ok
    ident = stages.identity_argv(S2, COMMIT, 3)
    assert task_agent.validate_argv(ident, SID) == ident
    for bad in (
        ["-m", "research.frp_v5h_20261008.evaluate", "run", "--out", "/x"],
        ["-m", "research.frp_v5s2_20261009.evaluate", "merge", "--out", "/x"],
        ["-m", "research.frp_v5s2_20261009.train_driver", "run"],
    ):
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_argv(bad, SID)
    # pod names / job ids never collide with FRP-v5-H's (cleanup and the overlap guard)
    assert not S2.name_prefix.startswith(P5.name_prefix)
    assert not P5.name_prefix.startswith(S2.name_prefix)
    assert not any(S2.name_prefix.startswith(p) for p in S2.exclusive_pod_prefixes)
    assert P5.name_prefix in S2.exclusive_pod_prefixes
    assert set(S2.other_study_job_prefixes) == {"frp4-", P5.job_prefix}


def test_s2_profile_pins_match_the_study_package():
    spec = S2.spec
    assert spec.STUDY_ID == SID and S2.train_commit.startswith("d143212")
    assert (REPO / S2.addendum).is_file()
    assert (S2.lane, S2.lane_cap_usd, S2.balance_stop_usd) == ("V5S2", 40.0, 30.0)
    assert S2.phaser_speed_floor == P5.phaser_speed_floor == 0.052
    assert S2.one_wave is False and P5.one_wave is True
    assert S2.phaser_runtime_cap_seconds == 14 * 3600 and P5.phaser_runtime_cap_seconds is None
    assert S2.slow_heroes == (spec.CELL_PRIMARY,) and spec.HERO_INPUT_SIZES["S@60000"] == 67
    cells = S2.run_cells()
    assert len(cells) == 16 and {s for _a, s, _m in cells} == set(range(40, 48))
    assert {(a, m) for a, _s, m in cells} == {("S", 60000), ("C", 60000)}
    # the incumbent the pods need: frp3-s12 in place (FRP-v5-H's STEP0 names are the same file)
    assert S2.incumbent_checkpoint() == (spec.FRP3_NAME, spec.INCUMBENT_SHA256)
    assert P5.incumbent_checkpoint() == (P5.spec.FRP3_NAME, P5.spec.FRP3_SHA256)
    allow = jobspec.load_allowlist()
    names = {r["name"] for r in stages.plan_checkpoints(S2, allow)}
    assert spec.FRP3_NAME in names and spec.CHAMPION[0] in names
    # the horizon switch record is the one extra governance file, at its study path
    assert S2.extra_governance == ()
    ((src, dest),) = S2.extra_governance_files()
    assert Path(src) == spec.SWITCH_DIR / spec.SWITCH_NAME
    assert S2.rel_of(Path(src)) == dest == "switch/horizon_switch.json"
    files = stages.governance_files(S2, COMMIT)
    assert (Path(src), dest) in files
    assert (spec.RATIFICATION_DIR / f"{COMMIT}.json", f"ratifications/{COMMIT}.json") in files


def test_s2_plan_digest_and_identity_sample():
    ev = S2.mod("evaluate")
    assert ev.plan_digest(ev.build_units()) == S2.plan_digest
    worlds = identity.identity_worlds(S2)
    assert tuple(worlds) == S2.identity_worlds_pinned
    units = identity.plan_units(S2)
    assert len(units) == 6
    s_mixes = {n.mix for n, _c in units if n.hero == "S@60000"}
    assert s_mixes == {"frozen", "scripted", "mixed"}  # S on every mix
    assert {n.hero for n, _c in units} == {"incumbent", "S@60000", "C@60000", "champion"}
    assert all(n.seed == S2.spec.REFERENCE_SEED for n, _c in units)
    assert sum(len(identity.expected_episodes(S2, i)) for i in range(6)) == 54
    eval_worlds = {w for s in S2.spec.SEEDS for w in S2.mod("namespaces").eval_bank(s)}
    assert not set(worlds) & eval_worlds
    report = S2.spec.NAMESPACE_DIR / S2.spec.NAMESPACE_REPORT_NAME
    if not report.is_file():
        pytest.skip("no S2 namespace report on this machine")
    assert identity.world_problems(S2, worlds) == []
    assert identity.plan_digest(S2) != identity.plan_digest(P5)


def test_s2_allowed_diff_is_narrow():
    for ok in (
        "research/pod_phaser/rule4x.py",
        "tests/test_pod_phaser_s2.py",
        "research/frp_v5s2_20261009/governance/P1_phase_r_pods_addendum.md",
        "research/runpod_fanout/checkpoint_allowlist.json",
        "research/runpod_fanout/fanout_policy.json",
    ):
        assert S2.allowed(ok), ok
    for bad in (
        "research/frp_v5s2_20261009/evaluate.py",
        "research/frp_v5s2_20261009/README.md",
        "research/frp_v5s2_20261009/configs/arm_S.yaml",
        "research/frp_v5s2_20261009/pods/x.py",
        "research/frp_v5s2_20261009/governance/x.json",
        "research/frp_v5s2_20261009/governance/sub/x.md",
        "research/pod_phaser/sub/x.py",
        "research/runpod_fanout/serverless.py",
        "src/game/sight_features.py",
        "research/frp_v5h_20261008/governance/P1_phase_r_pods_addendum.md",
    ):
        assert not S2.allowed(bad), bad


def test_s2_fanout_policy_is_byte_identical_to_v5h_pod_branch():
    """The $100 project cap the user approved (2026-10-07) is the same file FRP-v5-H runs with."""
    done = podrun.stages.subprocess.run(
        ["git", "-C", str(REPO), "show", "0db78ba:research/runpod_fanout/fanout_policy.json"],
        capture_output=True,
    )
    if done.returncode != 0:
        pytest.skip("0db78ba not in this clone")
    assert (REPO / "research/runpod_fanout/fanout_policy.json").read_bytes() == done.stdout
    assert jobspec.load_policy()["project_cap_usd"] == 100.0


# ---------------------------------------------------------------- speed classes and sizing


def test_s2_identity_timing_records_speed_classes():
    docs = [
        {
            "unit_wall_seconds": {
                "identity|incumbent|s40|frozen": 400.0,
                "identity|S@60000|s40|mixed": 720.0,
                "identity-control|S@60000|s40|mixed": 90.0,
            },
            "unit_cost_frame_worlds": {
                "identity|incumbent|s40|frozen": 80000,
                "identity|S@60000|s40|mixed": 80000,
                "identity-control|S@60000|s40|mixed": 5000,
            },
        },
        {
            "unit_wall_seconds": {"identity|C@60000|s40|scripted": 480.0},
            "unit_cost_frame_worlds": {"identity|C@60000|s40|scripted": 80000},
        },
    ]
    t = identity.timing(docs, S2.slow_heroes)
    base, slow = t["classes"]["base"], t["classes"]["slow"]
    assert base["units"] == 2 and slow["units"] == 1  # controls excluded
    assert base["slowest_seconds_per_frame_world"] == pytest.approx(480 / 80000)
    assert base["mean_seconds_per_frame_world"] == pytest.approx(440 / 80000)
    assert slow["slowest_seconds_per_frame_world"] == pytest.approx(720 / 80000)
    assert t["slowest_unit_seconds_per_frame_world"] == pytest.approx(720 / 80000)
    assert identity.timing(docs)["classes"]["slow"]["units"] == 0  # H: no slow heroes


def test_s2_sizing_speeds_floor_ratio_and_fail_closed():
    t = s2_timing()  # fast host: measured below the floor
    sz = rule4x.sizing_speeds(S2, t, "sizing")
    ratio = 0.0075 / 0.0050
    assert sz == {"base": 0.052, "slow": pytest.approx(0.052 * ratio)}
    pr = rule4x.sizing_speeds(S2, t, "projection")
    assert pr == {"base": 0.052, "slow": pytest.approx(0.052 * ratio)}
    slow_host = s2_timing(0.07, 0.065, 0.10, 0.09)
    assert rule4x.sizing_speeds(S2, slow_host) == {"base": 0.07, "slow": 0.10}
    # a slow class FASTER than the base: r_S floors at 1
    assert rule4x.sizing_speeds(S2, s2_timing(0.006, 0.006, 0.005, 0.004))["slow"] == 0.052
    # an unmeasured class fails closed
    broken = s2_timing()
    broken["classes"]["slow"]["mean_seconds_per_frame_world"] = None
    assert rule4x.sizing_speeds(S2, broken) is None
    assert rule4x.sizing_speeds(S2, {}) is None
    # FRP-v5-H keeps its scalar
    assert rule4x.sizing_speeds(P5, t, "sizing") == 0.052
    assert rule4x.sizing_speeds(P5, slow_host, "projection") == 0.052
    with pytest.raises(ValueError):
        rule4x.sizing_speeds(S2, t, "worst")


def test_s2_block_runtimes_size_s_units_slower_and_cap_14h(monkeypatch):
    floor = {"base": 0.052, "slow": 0.052 * 1.45}
    rts = [stages.phaser_runtime_seconds(S2, b, floor) for b in stages.phaser_blocks(96, 4)]
    assert max(rts) <= 14 * 3600 and all(rt % 300 == 0 for rt in rts)
    base_only = [stages.phaser_runtime_seconds(S2, b, 0.052) for b in stages.phaser_blocks(96, 4)]
    assert all(a > b for a, b in zip(rts, base_only))  # S units sized slower
    # at r_S 1.45 the largest block passes FRP-v5-H's 12 h cap, so S2 needs its own 14 h cap
    assert max(rts) > stages.PHASER_RUNTIME_CAP_SECONDS
    with pytest.raises(stages.StageError, match="cap"):
        stages.phaser_runtime_seconds(S2, [0, 1, 2, 3], {"base": 0.052, "slow": 0.052 * 2.2})
    with pytest.raises(stages.StageError):
        stages.phaser_runtime_seconds(S2, [0], {"base": 0.052, "slow": None})
    # every shard fits its own sized window under the study's stop rule at those speeds
    for block, rt in zip(stages.phaser_blocks(96, 4), rts):
        fit = rule4x.shard_fit(
            S2,
            stages.scale_speed(floor, rule4x.CONTENTION_FACTOR),
            stages.PHASER_SETUP_ALLOWANCE_SECONDS,
            rt - stages.SOFT_MARGIN_SECONDS,
            only=block,
        )
        assert fit["fits"], (block, fit)
    # the stage takes the resolver's runtime up to the S2 cap
    monkeypatch.setattr(stages, "RUNTIME_RESOLVER", lambda prof, rng: 13 * 3600)
    st = stages.stage(S2, "phaser-0-3", created=1_800_000_000.0)
    assert st.max_runtime_seconds == 13 * 3600 and st.lane == "V5S2"
    monkeypatch.setattr(stages, "RUNTIME_RESOLVER", lambda prof, rng: 13 * 3600)
    with pytest.raises(stages.StageError, match="outside"):
        stages.stage(P5, "phaser-0-3", created=1_800_000_000.0)  # H keeps 12 h


def test_s2_projected_block_counts_s_units_at_their_class():
    base = rule4x.projected_block_seconds(S2, [0, 1, 2, 3], 0.01)
    classes = rule4x.projected_block_seconds(S2, [0, 1, 2, 3], {"base": 0.01, "slow": 0.02})
    assert classes > base
    assert rule4x.projected_block_seconds(S2, [0], {"base": 0.01, "slow": 0.01}) == (
        pytest.approx(rule4x.projected_block_seconds(S2, [0], 0.01))
    )


# ---------------------------------------------------------------- the launch rule (money)


def rule_check(tmp_path, timing_pod, **kw):
    dest = tmp_path / "dest"
    dest.mkdir(exist_ok=True)
    verdict = {"status": "PASS", "timing": {"mac": {"seconds_per_frame_world": 0.015}}}
    verdict["timing"]["pod"] = timing_pod
    args = dict(
        fp={"artifacts_root": str(tmp_path / "art")},
        dest_root=dest,
        block_vcpu=8,
        rate=0.24,
        free_blocks=24,
        stage_name="phaser-0-3",
        verdict=verdict,
        write=False,
        stage_shards=[0, 1, 2, 3],
        free_shards=list(range(96)),
        lane_headroom=39.0,
        account_headroom=60.0,
        balance_headroom=60.0,
        attributed_drop=0.5,
        stop_usd=30.0,
    )
    args.update(kw)
    return rule4x.check(S2, COMMIT, **args)


def test_s2_rule_allows_waves_and_records_the_waived_4x(tmp_path):
    assert "S2 addendum P1 E2" in rule4x.SPEEDUP_WAIVERS[SID]  # user decision 2026-10-07
    fast = rule_check(tmp_path, s2_timing())
    assert fast["pass"], fast.get("reasons")
    inp = fast["inputs"]
    assert inp["one_wave"] is False and inp["waves"] >= 2  # several waves are fine for S2
    assert inp["remaining_blocks_reservation_usd"] > 39.0  # all 24 at the floor: > the lane
    assert inp["block_reservation_usd"] < 39.0
    assert inp["projected_scope"] == "this block" and inp["remaining_blocks_projected_usd"] < 3.0
    assert fast["speedup_waiver"] and fast["speedup"] >= rule4x.MIN_SPEEDUP
    assert isinstance(inp["s_pod_sizing"], dict) and inp["s_pod_sizing"]["base"] == 0.052
    # a slow identity host: the speed-up is below 4x but waived (still recorded)
    slow = rule_check(tmp_path, dict(s2_timing(), seconds_per_frame_world=0.045))
    assert slow["pass"], slow.get("reasons")
    assert slow["speedup"] < rule4x.MIN_SPEEDUP and slow["speedup_waiver"]


def test_s2_rule_money_refusals(tmp_path):
    # this block's worst case does not fit the binding headroom now (e.g. FRP-v5-H's reservations)
    tight = rule_check(tmp_path, s2_timing(), account_headroom=1.5)
    assert not tight["pass"] and any("wait for live pods" in r for r in tight["reasons"])
    assert tight["inputs"]["one_wave_headroom_usd"] == 1.5
    # the $30 stop minus $2: attributed drop + live projections + this block
    near = rule_check(tmp_path, s2_timing(), attributed_drop=26.5)
    assert not near["pass"] and any("hard stop 30.00" in r for r in near["reasons"])
    ok = rule_check(tmp_path, s2_timing(), attributed_drop=20.0)
    assert ok["pass"], ok.get("reasons")
    now = time.time()
    live = [
        {"stage": f"phaser-{4 * j}-{4 * j + 3}", "created": now - 600, "until": now + 4e4}
        for j in range(1, 18)
    ]
    for row in live:
        row["usd_per_hr"] = 0.24
    crowded = rule_check(tmp_path, s2_timing(), attributed_drop=5.0, live_pods=live)
    assert not crowded["pass"] and crowded["inputs"]["live_projected_usd"] > 20.0
    # no class timing in the verdict: refused (fail closed), not a crash
    bare = rule_check(tmp_path, {"seconds_per_frame_world": 0.006})
    assert not bare["pass"] and any("slowest pod unit" in r for r in bare["reasons"])


# ---------------------------------------------------------------- overlap guard


class ListingRp:
    def __init__(self, names=(), fail=False):
        self.names, self.fail = list(names), fail

    def list_pods(self):
        if self.fail:
            raise OSError("proxy down")
        return [{"id": f"id{i}", "name": n} for i, n in enumerate(self.names)]


def test_s2_overlap_guard_refuses_while_v5h_pods_live():
    phaser = stages.Stage("phaser-0-3", "V5S2", "phaser", (8,), 3600)
    ident = stages.Stage("identity", "V5S2", "identity", (16,), 9000)
    fetch = stages.Stage("fetch", "V5S2", "fetch", (8,), 3600)

    def ctx(rp, prof=S2):
        return SimpleNamespace(profile=prof, rp=rp)

    live = ListingRp(["rpf-frp5h-phaser-0-3-abc", "rpf-frp5s2-phaser-4-7-x", "other"])
    for st in (phaser, ident):
        problems = podrun.exclusive_pod_problems(ctx(live), st)
        assert problems and "rpf-frp5h-phaser-0-3-abc" in problems[0]
        assert "rpf-frp5s2" not in problems[0]
    assert podrun.exclusive_pod_problems(ctx(live), fetch) == []
    assert (
        podrun.exclusive_pod_problems(ctx(ListingRp(["rpf-frp5s2-x", "rpf-frp4-y"])), phaser) == []
    )
    down = podrun.exclusive_pod_problems(ctx(ListingRp(fail=True)), phaser)
    assert down and "unreadable" in down[0]
    assert podrun.exclusive_pod_problems(ctx(live, P5), phaser) == []  # H: no guard


# ---------------------------------------------------------------- preconditions


def test_s2_preconditions_check_the_plan_digest(tmp_path):
    gov = tmp_path / "g.json"
    gov.write_text("{}")
    checks = stages.Checks(
        repo=tmp_path,
        git_fn=lambda r: {"head": COMMIT, "dirty": []},
        code_fn=lambda p, c, r: [],
        ratification_fn=lambda p, c, r: [],
        train_status_fn=lambda p, a, s: "ok",
        identity_fn=lambda p, c: "PASS",
        governance=[(gov, "x.json")],
    )
    st = stages.stage(S2, "identity", commit=COMMIT)
    assert stages.preconditions(S2, st, COMMIT, checks) == []
    other = dataclasses.replace(S2, plan_digest="0" * 64)
    problems = stages.preconditions(other, st, COMMIT, checks)
    assert any("plan digest" in p for p in problems)
    assert not any("plan digest" in p for p in stages.preconditions(P5, st, COMMIT, checks))


# ---------------------------------------------------------------- pin (switch-bound)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def pin_world(tmp_path, monkeypatch):
    art = tmp_path / "art"
    root = art / SID
    ratif = root / "ratifications" / f"{S2.train_commit}.json"
    ratif.parent.mkdir(parents=True)
    ratif.write_text("{}")
    switch = {"value": "OFF", "sha256": "5" * 64}
    calls = []

    def train_dir(seed, root_=None, arm="S"):
        return root / "train" / f"arm-{arm}" / f"seed-{int(seed)}"

    for arm in ("S", "C"):
        run = train_dir(40, arm=arm)
        (run / "checkpoints").mkdir(parents=True)
        mark = run / "checkpoints" / "apex_mark_u60000.pth"
        mark.write_bytes(f"{arm}-weights".encode())
        (run / "result.json").write_text(
            json.dumps(
                {"status": "ok", "marks": {"60000": {"path": str(mark), "sha256": sha(mark)}}}
            )
        )
        (run / "intent.json").write_text(
            json.dumps(
                {
                    "git": {"commit": S2.train_commit},
                    "ratification": {
                        "commit": S2.train_commit,
                        "path": str(ratif),
                        "sha256": sha(ratif),
                    },
                    "horizon_switch": {"sha256": switch["sha256"], "value": "OFF"},
                }
            )
        )
    real = S2.spec
    spec = SimpleNamespace(
        train_dir=train_dir,
        step0_path=lambda arm, value: Path(f"/step0/{arm}-{value}.pth"),
        SAVED_MARKS=real.SAVED_MARKS,
        SEEDS=(40,),
        parse_cell=real.parse_cell,
        cell_label=real.cell_label,
    )
    common = SimpleNamespace(
        attempt_summary=lambda base, fn: {"latest": "ok"},
        run_attempt_status=None,
        read_json=lambda p: json.loads(Path(p).read_text()),
        sha256_file=sha,
    )

    def verify_run(run, step0, marks, *, arm, switch=None):
        calls.append({"run": run, "step0": step0, "arm": arm, "switch": switch})
        return {"ok": True, "reasons": []}

    td = SimpleNamespace(completed_run_dir=lambda seed, arm="S": train_dir(seed, arm=arm))
    td.verify_run = verify_run
    state = {"switch": switch}

    def load_switch():
        if isinstance(state["switch"], Exception):
            raise state["switch"]
        return state["switch"]

    mods = {
        "spec": spec,
        "common": common,
        "train_driver": td,
        "switch": SimpleNamespace(load_switch=load_switch),
    }
    real_mod = profile.StudyProfile.mod

    def mod(self, name):
        if self.study_id == SID:
            return mods[name]
        return real_mod(self, name)

    monkeypatch.setattr(profile.StudyProfile, "mod", mod)
    return {"art": art, "calls": calls, "state": state, "root": root}


def test_s2_pin_verifies_under_the_recorded_switch(pin_world):
    rows = pin.training_entries(S2, artifacts_root=pin_world["art"])
    assert len(rows) == 2 and {r["path"].split("/")[2] for r in rows} == {"arm-S", "arm-C"}
    assert all(r["root"] == "artifacts_root" and r["approved"] == S2.approval for r in rows)
    assert all(r["path"].startswith(f"{SID}/train/") for r in rows)
    assert {c["switch"] for c in pin_world["calls"]} == {"OFF"}
    assert {str(c["step0"]) for c in pin_world["calls"]} == {
        "/step0/S-OFF.pth",
        "/step0/C-OFF.pth",
    }
    # a run trained under another switch record is refused
    pin_world["state"]["switch"] = {"value": "OFF", "sha256": "6" * 64}
    with pytest.raises(pin.PinRefused, match="another horizon switch"):
        pin.training_entries(S2, artifacts_root=pin_world["art"])
    # a switch record that does not verify refuses everything
    pin_world["state"]["switch"] = ValueError("changed")
    with pytest.raises(pin.PinRefused, match="horizon switch does not verify"):
        pin.training_entries(S2, artifacts_root=pin_world["art"])


def test_s2_pin_refuses_without_verify_run(pin_world):
    with pytest.raises(pin.PinRefused, match="verify_run"):
        pin.training_entries(S2, artifacts_root=pin_world["art"], verify=False)
    assert pin_world["calls"] == []


def test_s2_pin_refuses_a_mark_that_does_not_hash(pin_world):
    mark = (
        pin_world["root"] / "train" / "arm-S" / "seed-40" / "checkpoints" / "apex_mark_u60000.pth"
    )
    mark.write_bytes(b"tampered")
    with pytest.raises(pin.PinRefused, match="does not hash"):
        pin.training_entries(S2, artifacts_root=pin_world["art"])


def test_s2_volume_need_and_agent_free_bytes(tmp_path):
    assert P5.volume_need_bytes(4) is None  # FRP-v5-H: no gate
    assert S2.volume_need_bytes(4) == 4 * (128 << 20) + (1 << 30)
    assert task_agent.volume_free_bytes(tmp_path) > 0
    assert task_agent.volume_free_bytes(tmp_path / "missing") is None


def test_s2_volume_free_is_quota_minus_used(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"x" * 1000)
    (tmp_path / "y.bin").write_bytes(b"y" * 24)
    (tmp_path / "link").symlink_to(tmp_path / "a" / "x.bin")
    assert task_agent.volume_used_bytes(tmp_path) == 1024  # symlinks not counted
    assert task_agent.volume_used_bytes(tmp_path, budget_s=-1) is None  # over budget
    q = S2.volume_quota_bytes
    assert q == 30 * 10**9

    def h(statfs, used):
        steps = {} if used is None else {"volume_usage": {"used_bytes": used}}
        return {"volume_free_bytes": statfs, "setup": {"steps": steps}}

    # the statfs of a network volume shows the backing store (~662 TB), not the quota
    assert podrun.volume_free_for(S2, h(662 * 10**12, 10**9)) == q - 10**9
    assert podrun.volume_free_for(S2, h(5 * 10**9, 10**9)) == 5 * 10**9  # the smaller one
    assert podrun.volume_free_for(S2, h(None, 2 * 10**9)) == q - 2 * 10**9
    assert podrun.volume_free_for(S2, h(662 * 10**12, None)) is None  # no count: refuse
    assert podrun.volume_free_for(S2, h(662 * 10**12, q)) == 0
    assert podrun.volume_free_for(P5, h(7, None)) == 7  # no quota: statfs only


def test_s2_volume_walk_fails_closed_on_an_unlistable_directory(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"z")
    real = task_agent.os.walk

    def walk(top, onerror=None, followlinks=False):
        assert onerror is not None  # errors must surface
        onerror(PermissionError("denied"))
        yield from real(top, followlinks=followlinks)

    monkeypatch.setattr(task_agent.os, "walk", walk)
    assert task_agent.volume_used_bytes(tmp_path) is None
    monkeypatch.setattr(task_agent.os, "walk", real)
    ticks = iter([0.0, 0.0, 10.0, 10.0, 10.0])  # the budget runs out inside a directory
    assert task_agent.volume_used_bytes(tmp_path, 5.0, clock=lambda: next(ticks)) is None


def test_s2_plans_ask_the_agent_to_count_the_volume():
    st = stages.stage(S2, "identity", commit=COMMIT)
    kw = dict(
        commit=COMMIT,
        archive_sha256="a" * 64,
        runtime_id="0123456789abcdef",
        checkpoints=[],
        artifact_checkpoints=[],
        governance=[],
        vcpu=16,
        pod_name="rpf-frp5s2-identity-x",
        created=1_800_000_000.0,
    )
    assert stages.build_plan(S2, st, **kw)["count_volume"] is True
    st5 = stages.stage(P5, "identity", commit=COMMIT)
    plan = stages.build_plan(P5, st5, **dict(kw, pod_name="rpf-frp5h-identity-x"))
    assert plan["count_volume"] is False
