"""FRP-v3 Phase R on the RunPod fan-out runner (research/frp_v3_phaser_rp + runner extensions).

No network, no RunPod (RunPod calls and non-loopback sockets are fatal here), no rollouts:
episodes are synthetic bundles, the worker's ``evaluate.run_unit`` is stubbed. The one real
check (``FRP_V3_RP_REAL=1``, marked slow) plays tiny smoke units through the serverless
handler in ONE shared CPU slot and compares them with frp-v3's own per-unit path.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import pytest

from research.frp_v3_20261005 import analysis, common, evaluate, ratify, spec
from research.frp_v3_phaser_rp import cli, intake, jobs, pin, proof, unit_episode
from research.runpod_fanout import (
    jobspec,
    platform_rule,
    runner,
    serverless,
    sls_handler,
)
from research.runpod_fanout.wrappers import FRP_V3_PHASE_R, HERO_SHA256, WRAPPERS
from tests import test_runpod_serverless as tsl
from tests import test_runpod_sls_batch as tsb

no_network = tsl.no_network  # autouse: real RunPod calls / non-loopback sockets are fatal
world = tsl.world  # fake volume + registry + handler wiring (fixture)

REPO = jobs.REPO
BASE = jobs.RATIFIED_TRAIN_COMMIT
# frp-v3's Phase R plan digest at the ratified commit (201 units / 1461 episodes); computed
# with the read-only frp-v3 worktree at 41a1608 when this adapter was built.
PLAN_DIGEST_41A1608 = "4f6ce5fb0c10c17850f323ff3405a7750d076b7cd0dca644f3cdaae53aa277d6"
RUNTIME_ID = "64083e3428a874e7"  # seeded on the volume rpf-sls-eu-ro-1
HANDLER_SHA256 = "ecd376bd54b2dc88b5b19057da6fe7f4baaa3853c1811519bc9b80a472fc7d2e"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def have_base() -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(REPO), "cat-file", "-e", f"{BASE}^{{commit}}"], capture_output=True
        ).returncode
        == 0
    )


needs_base = pytest.mark.skipif(not have_base(), reason=f"{BASE[:7]} not in this clone")


# ----------------------------------------------------------------- decision code byte-identity
@needs_base
@pytest.mark.parametrize("rel", jobs.DECISION_FILES)
def test_pinned_decision_files_are_byte_identical_to_the_ratified_commit(rel):
    """README (decision-rule block), analysis.py, evaluate.py and spec.py: the same git blob
    at 41a1608, at HEAD and in the working tree (hash-object of the file on disk)."""
    at_base = git("rev-parse", f"{BASE}:{rel}")
    assert git("rev-parse", f"HEAD:{rel}") == at_base
    assert git("hash-object", str(REPO / rel)) == at_base


@needs_base
def test_decision_rule_block_plan_digest_and_package_are_the_ratified_ones():
    assert spec.decision_rule_sha256() == spec.DECISION_RULE_SHA256
    readme = jobs.blob_bytes(REPO, BASE, f"{jobs.PACKAGE_DIR}/README.md")
    assert spec.decision_rule_sha256(readme.decode("utf-8")) == spec.DECISION_RULE_SHA256
    units = evaluate.build_units(None)
    assert evaluate.plan_digest(units) == PLAN_DIGEST_41A1608 == jobs.plan_digest(None)
    summary = evaluate.plan_summary(units, spec.EVAL_SHARDS)
    assert summary["units"] == 201 and summary["episodes"] == 1461
    assert (
        summary["tiers"]["1"]["episodes"] == 960 and summary["tiers"]["1"]["control_episodes"] == 18
    )
    # the whole frp-v3 package (spec constants, evaluate plan/digest logic, ...) is unchanged
    assert git("rev-parse", f"HEAD:{jobs.PACKAGE_DIR}") == git(
        "rev-parse", f"{BASE}:{jobs.PACKAGE_DIR}"
    )
    assert jobs.package_hashes_at("HEAD") == jobs.package_hashes_at(BASE) == common.package_hashes()


@needs_base
def test_code_identity_head_runs_the_ratified_episode_code():
    out = jobs.code_identity(git("rev-parse", "HEAD"))
    assert out["ok"], out["problems"]
    assert all(row["identical"] for row in out["decision_files"].values())
    assert all(row["identical"] for row in out["trees"].values())
    assert all(p.startswith(jobs.ALLOWED_CHANGE_PREFIXES) for p in out["changed_paths"])


@needs_base
def test_code_identity_flags_a_change_outside_the_adapter(tmp_path):
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--shared", str(REPO), str(clone)], check=True)
    subprocess.run(["git", "-C", str(clone), "checkout", "-q", BASE], check=True)
    (clone / jobs.PACKAGE_DIR / "spec.py").write_text("# changed\n")
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    subprocess.run(["git", "-C", str(clone), "commit", "-qam", "x"], check=True, env=env)
    head = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = jobs.code_identity(head, clone)
    assert not out["ok"]
    assert any("spec.py differs" in p for p in out["problems"])
    assert any("tree research/frp_v3_20261005 differs" in p for p in out["problems"])


def test_runtime_and_handler_unchanged_so_the_seeded_runtime_stays_valid():
    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    assert serverless.runtime_id(fp, sp) == RUNTIME_ID
    assert serverless.handler_sha256() == HANDLER_SHA256


def test_worker_thread_env_is_a_frp_v3_shards():
    assert unit_episode.THREAD_ENV == dict(evaluate.THREAD_ENV)


# ----------------------------------------------------------------- wrapper and job
def test_wrapper_registration_matches_frp_v3():
    w = WRAPPERS[FRP_V3_PHASE_R]
    assert w["kind"] == "unit" and w["engines"] == ("simd",) and w["tier"] == "tier1"
    assert w["heroes"] == {
        "INC": analysis.INCUMBENT,
        "M60": spec.CELL_PRIMARY,
        "M30": spec.CELL_DESCRIPTIVE,
    }
    assert w["max_horizon"] == spec.H10000 and w["max_unit_worlds"] == evaluate.BATCH_WORLDS
    assert w["module"] == "research.frp_v3_phaser_rp.unit_episode"
    policy = jobspec.load_policy()
    assert jobspec.forbidden_fragment(FRP_V3_PHASE_R, policy) is None
    assert jobspec.forbidden_fragment(jobs.PURPOSE, policy) is None


def placeholder(tiers=(1,)):
    job = cli.placeholder_job(tiers, 60)
    job["repo_commit"] = "1" * 40
    return jobspec.validate_job(job, jobspec.load_policy(), jobspec.load_allowlist())


def test_tier1_job_is_frp_v3_tier1_as_world_units():
    job = placeholder((1,))
    eps = job["episodes"]
    assert len(eps) == 138 and jobspec.summarize_job(job)["world_episodes"] == 978
    assert sorted(jobs.job_unit_ids(job)) == sorted(
        u.unit_id for u in evaluate.build_units(None) if u.tier == 1
    )
    groups = platform_rule.group_units(jobspec.episode_key(e) for e in eps)
    assert len(groups) == 60
    by_key = {jobspec.episode_key(e): e for e in eps}
    for unit, keys in groups.items():
        members = [by_key[k] for k in keys]
        nested = [e for e in members if not e["unit"]["control"]]
        controls = [e for e in members if e["unit"]["control"]]
        # every arm of the batch: the same seed, mix and 8 worlds, incumbent + M3@60000
        assert sorted(e["arm"] for e in nested) == ["INC", "M60"]
        assert len({json.dumps(e["unit"]["worlds"]) for e in nested}) == 1
        assert len({(e["unit"]["seed"], e["mix"]) for e in members}) == 1
        # controls (direct H5000 of the bank's first world) ride with batch 0, first
        for c in controls:
            assert c["unit"]["worlds"] == [nested[0]["unit"]["worlds"][0]]
            assert nested[0]["unit"]["world_indices"][0] == 0
        assert [m["unit"]["control"] for m in members] == sorted(
            (m["unit"]["control"] for m in members), reverse=True
        )
    # pairing affinity: each (seed, mix, world) of the decision lands in exactly one world unit
    where: Dict[Any, set] = {}
    for unit, keys in groups.items():
        for k in keys:
            e = by_key[k]
            for w in e["unit"]["worlds"]:
                where.setdefault((e["unit"]["seed"], e["mix"], w), set()).add(unit)
    assert len(where) == 5 * 3 * 32 and all(len(v) == 1 for v in where.values())


def test_tier12_job_adds_the_descriptive_cell_in_the_same_world_units():
    job = placeholder((1, 2))
    assert len(job["episodes"]) == 201 and jobspec.summarize_job(job)["world_episodes"] == 1461
    groups = platform_rule.group_units(jobspec.episode_key(e) for e in job["episodes"])
    assert len(groups) == 60
    sizes = sorted(len(v) for v in groups.values())
    assert sizes.count(6) == 3 and sizes.count(4) == 12 and sizes.count(3) == 45


def test_every_episode_resolves_to_exactly_its_frp_v3_unit_and_mutations_are_refused():
    job = placeholder((1, 2))
    for ep in job["episodes"][::7]:
        unit, rows = jobs.resolve_episode_unit(ep)
        assert (
            jobs.episode_for_unit(unit, rows, ep["unit"]["hero_sha256"], PLAN_DIGEST_41A1608, None)
            == ep
        )
    ep = job["episodes"][3]
    mutations = [
        lambda e: e["unit"]["rosters"][0].reverse(),
        lambda e: e["unit"]["worlds"].reverse(),
        lambda e: e["unit"].update(prefix=4000),
        lambda e: e["unit"].update(tier=2),
        lambda e: e["unit"].update(plan_digest="0" * 64),
        lambda e: e["unit"].update(unit_id="incumbent|s10|frozen|99"),
        lambda e: e.update(horizon=5000),
        lambda e: e["unit"].update(smoke_frames=20),
    ]
    for mutate in mutations:
        bad = copy.deepcopy(ep)
        mutate(bad)
        with pytest.raises(jobs.EpisodeMismatch):
            jobs.resolve_episode_unit(bad)


def _job_with(ep):
    j = {
        "schema": jobspec.JOB_SCHEMA,
        "job_id": "unit-job",
        "tier": "tier1",
        "purpose": "unit test",
        "repo_commit": "0" * 40,
        "max_wall_minutes": 30,
        "checkpoints": sorted({HERO_SHA256} | jobspec.episode_checkpoints(ep)),
        "episodes": [ep],
    }
    return j


def test_jobspec_validates_unit_episodes():
    ep = placeholder((1,))["episodes"][4]
    allow, policy = jobspec.load_allowlist(), jobspec.load_policy()
    jobspec.validate_job(_job_with(ep), policy, allow)
    cases = [
        (lambda e: e["unit"].pop("tier"), "unit keys"),
        (lambda e: e.update(world_seed=e["unit"]["worlds"][1]), "first world"),
        (lambda e: e.update(roster_member_sha256s=e["unit"]["rosters"][1]), "first world's roster"),
        (lambda e: e.update(horizon=10001), "horizon"),
        (lambda e: e.update(arm="M60"), "does not name hero"),
        (lambda e: e["unit"].update(tier=3), "tier"),
        (lambda e: e["unit"].update(worlds=e["unit"]["worlds"] + [1, 2]), "1..8"),
        (lambda e: e["unit"].update(control=True), "control unit"),
        (lambda e: e.update(engine="live"), "does not run engine"),
    ]
    for mutate, msg in cases:
        bad = copy.deepcopy(ep)
        mutate(bad)
        with pytest.raises(jobspec.JobError, match=msg):
            jobspec.validate_job(_job_with(bad), policy, allow)
    other = copy.deepcopy(ep)
    other["unit"]["hero_sha256"] = "ab" * 32
    j = _job_with(ep)  # the job's checkpoints lack the unit's hero
    j["episodes"] = [other]
    with pytest.raises(jobspec.JobError, match="unit hero"):
        jobspec.validate_job(j, policy, allow)


def test_other_wrappers_keep_their_5000_horizon_and_reject_a_unit_key():
    from tests.test_runpod_fanout import ep as old_ep

    e = old_ep(horizon=5001)
    with pytest.raises(jobspec.JobError, match="horizon"):
        jobspec.validate_job(_job_with(e), jobspec.load_policy(), jobspec.load_allowlist())
    e = old_ep()
    e["unit"] = {}
    with pytest.raises(jobspec.JobError, match="keys must be exactly"):
        jobspec.validate_job(_job_with(e), jobspec.load_policy(), jobspec.load_allowlist())


def test_unit_seconds_model_and_mac_baseline():
    job = placeholder((1,))
    fp = jobspec.load_policy()
    nested = next(e for e in job["episodes"] if not e["unit"]["control"])
    control = next(e for e in job["episodes"] if e["unit"]["control"])
    assert runner.episode_seconds(fp, nested) == pytest.approx(15 + 0.0095 * 10000 * 8)
    assert runner.episode_seconds(fp, control) == pytest.approx(15 + 0.0095 * 5000)
    from tests.test_runpod_fanout import ep as old_ep

    assert runner.episode_seconds(fp, old_ep(horizon=1000, engine="simd")) == pytest.approx(
        15 + 18.6
    )
    # Mac: frp-v3's 3-shard split, tier 1 first; FRP-v2 Phase 2 took 2.85 h for this unit mix
    mac = jobs.mac_wall_seconds(jobs.job_unit_ids(job)) / 3600
    assert 2.75 < mac < 2.95
    assert jobs.mac_unit_seconds(
        next(u for u in evaluate.build_units(None) if not u.control)
    ) == pytest.approx(255.5, abs=0.5)


def test_speed_rule_is_end_to_end_and_gated_on_the_tail():
    """Seeding, both cold starts (probe, then the fill), settle/teardown and intake count; the
    gate is the tail-aware figure (a one-wave run lasts as long as its slowest job)."""
    ids = jobs.job_unit_ids(placeholder((1,)))
    mac = jobs.mac_wall_seconds(ids) / 60
    s = jobs.speed_check(ids, 21.9, 204.0, None, 150.0, "seed receipt x")
    fixed = 204 / 60 + 2.5 + 2.0 + 1.0  # seeding + second cold start + settle/teardown + intake
    assert s["cloud_end_to_end_minutes_median"] == pytest.approx(21.9 + fixed, abs=0.06)
    assert s["cloud_end_to_end_minutes_p90"] == pytest.approx(
        2.5 + 19.4 * jobs.TAIL_FACTOR + fixed, abs=0.06
    )
    assert s["speed_up_median"] == pytest.approx(mac / (21.9 + fixed), abs=0.01)
    # 10 x 32 vCPU cpu3c tier 1: median-unit 5.6x, tail-aware 4.7x -> refused by the gate
    assert 5.4 < s["speed_up_median"] < 5.8 and 4.5 < s["speed_up_p90"] < 4.9
    assert s["speed_up"] == s["speed_up_p90"] and not s["ok"] and s["threshold"] == 5.0
    assert s["cloud_seeding_source"] == "seed receipt x"
    fast = jobs.speed_check(ids, 15.0, 204.0, None, 150.0)
    assert fast["ok"] and fast["speed_up_p90"] >= 5.0
    unseeded = jobs.speed_check(ids, 21.9, jobs.SEED_SECONDS_EST, None, 150.0)
    assert unseeded["speed_up_median"] < 5.0  # the 8-min seeding estimate alone sinks it
    assert jobs.speed_check(ids, None, 0.0)["ok"] is False


def test_seeding_seconds_reads_the_commits_seed_receipt(tmp_path):
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path))
    assert jobs.seeding_seconds("a" * 40, fp)["seconds"] == jobs.SEED_SECONDS_EST
    for name, commit, start, end, code in (
        ("seed-20261005T100000Z", "a" * 40, "10:00:00", "10:03:30", 0),
        ("seed-20261005T110000Z", "a" * 40, "11:00:00", "11:02:00", 0),
        ("seed-20261005T120000Z", "a" * 40, "12:00:00", "12:01:00", 3),  # failed: ignored
        ("seed-20261005T130000Z", "b" * 40, "13:00:00", "13:00:30", 0),  # another commit
    ):
        d = tmp_path / "runpod-fanout" / "seed-x" / name
        d.mkdir(parents=True)
        (d / "job.json").write_text(json.dumps({"repo_commit": commit}))
        (d / "events.jsonl").write_text(json.dumps({"utc": f"2026-10-05T{start}+00:00"}) + "\n")
        (d / "receipt.json").write_text(
            json.dumps({"exit_code": code, "finished_utc": f"2026-10-05T{end}+00:00"})
        )
    got = jobs.seeding_seconds("a" * 40, fp)
    assert got["seconds"] == 120.0 and "seed-20261005T110000Z" in got["source"]


def test_projection_tier1_ten_32_vcpu_cpu3c_is_below_5x_on_the_tail():
    out = cli.projection([1], 15.0, 45.0, None, seed_seconds=204.0)
    rows = {(r["workers"], r["vcpu_per_worker"], tuple(r["flavors"])): r for r in out["configs"]}
    both = rows[(10, 32, ("cpu5c", "cpu3c"))]
    assert "hourly cap" in both["refused"]  # 10 x 32 x $0.042 x 1.25 > $15/hr policy cap
    c3 = rows[(10, 32, ("cpu3c",))]
    assert c3["refused"] == [] and c3["jobs"] <= 10 and c3["parallel_episodes"] == 160
    assert c3["worst_case_reserved_usd"] <= 15.0
    assert c3["speed"]["speed_up_median"] > 5.0 and not c3["speed"]["ok"]  # p90 ~4.7x
    assert "max wall" in rows[(10, 16, ("cpu3c",))]["refused"]  # two waves
    assert out["recommended"] is None and out["units"] == 138


# ----------------------------------------------------------------- spend cap (fake RunPod)
class DropSls(tsl.FakeSls):
    """The balance falls ``step`` USD per read once an endpoint exists (or raises)."""

    def __init__(self, step=3.0, fail=False, **kw):
        super().__init__(**kw)
        self.step, self.fail = step, fail

    def balance(self):
        if self.endpoints:
            if self.fail:
                from research.runpod_fanout.rp_client import RunPodError

                raise RunPodError("balance unavailable", {"http_status": 502})
            self.balance_value -= self.step
        return self.balance_value


def test_spend_cap_aborts_and_deletes_the_endpoint(world):
    sp = dict(world["sp"], balance_guard_seconds=0)  # isolate the absolute cap
    fake = DropSls(step=3.0, running_polls=10**6)
    r = tsb.make(world, tsb.eps12(), fake, sp=sp, spend_cap_usd=10.0, budget=3.0)
    assert r.run() == 3
    assert "real-spend hard stop" in r.stop_reason and "cap $10.00" in r.stop_reason
    assert fake.deleted == ["ep1"] and fake.endpoints == {}
    assert ("ep1", {"workersMin": 0, "workersMax": 0}) in fake.scaled and fake.purged
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["spend_cap"]["tripped"] is True and receipt["spend_cap"]["cap_usd"] == 10.0
    assert receipt["spend_cap"]["last_check"]["drop"] >= 10.0
    assert receipt["final_endpoints_runner_owned"] == []
    plan = json.loads((r.run_dir / "plan.json").read_text())
    assert plan["spend_cap_usd"] == 10.0
    checks = [e for e in tsb.events(r) if e["event"] == "spend_check"]
    assert len(checks) >= 4 and checks[-1]["drop"] >= 10.0


def test_spend_cap_aborts_when_the_balance_is_unreadable(world):
    sp = dict(world["sp"], balance_guard_seconds=0)
    fake = DropSls(fail=True, running_polls=10**6)
    r = tsb.make(world, tsb.eps12(), fake, sp=sp, spend_cap_usd=10.0)
    assert r.run() == 3 and "unreadable" in r.stop_reason
    assert fake.deleted == ["ep1"]


def test_spend_cap_under_the_cap_completes(world):
    fake = DropSls(step=0.0)
    r = tsb.make(world, tsb.eps12(), fake, spend_cap_usd=10.0)
    assert r.run() == 0
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["spend_cap"]["tripped"] is False and receipt["spend_cap"]["last_check"]


def test_spend_cap_flag_is_serverless_only_and_positive(tmp_path):
    from tests.test_runpod_fanout import job as old_job

    path = tmp_path / "job.json"
    path.write_text(json.dumps(old_job()))
    assert runner.main(["run", str(path), "--backend", "local", "--spend-cap-usd", "5"]) == 2
    with pytest.raises(jobspec.JobError, match="spend-cap"):
        serverless.ServerlessRunner(
            old_job(),
            dict(jobspec.load_policy(), artifacts_root=str(tmp_path / "a")),
            jobspec.load_allowlist(),
            tmp_path / "r",
            sls_policy=serverless.load_sls_policy(),
            sizing={"workers": 1, "vcpu_per_worker": 2},
            flavors=["cpu3c"],
            rp=tsl.FakeSls(),
            spend_cap_usd=0.0,
        )


# ----------------------------------------------------------------- allow-list pin
def _train_root(tmp_path, statuses=None, ckpt_bytes=b"w"):
    """A fake frp-v3 train root: seeds 10..14 with result/intent and mark files."""
    root = tmp_path / "artifacts" / "frp-v3-20261005" / "train"
    tmp_path.mkdir(parents=True, exist_ok=True)
    ratif = tmp_path / "ratif.json"
    ratif.write_text("{}")
    rsha = common.sha256_file(ratif)
    for seed in spec.SEEDS:
        run = spec.train_dir(seed, root)
        (run / "checkpoints").mkdir(parents=True)
        marks = {}
        for mark in (0, 30000, 60000):
            p = run / "checkpoints" / f"apex_mark_u{mark}.pth"
            p.write_bytes(ckpt_bytes + f"{seed}-{mark}".encode())
            marks[str(mark)] = {"path": str(p), "sha256": common.sha256_file(p)}
        status = (statuses or {}).get(seed, "ok")
        if status != "running":
            (run / "result.json").write_text(json.dumps({"status": status, "marks": marks}))
        (run / "intent.json").write_text(
            json.dumps(
                {
                    "driver_pid": 999999999,
                    "git": {"commit": BASE},
                    "ratification": {"commit": BASE, "path": str(ratif), "sha256": rsha},
                }
            )
        )
    return root


def test_pin_refuses_unless_every_run_is_complete_and_verified(tmp_path, monkeypatch):
    from research.frp_v3_20261005 import train_driver

    monkeypatch.setattr(train_driver, "verify_run", lambda *a, **k: {"ok": True, "reasons": []})
    art = tmp_path / "artifacts"
    root = _train_root(tmp_path, {12: "failed"})
    with pytest.raises(pin.PinRefused, match="seed 12"):
        pin.training_entries([1], root, art)
    root2 = _train_root(tmp_path / "b")
    monkeypatch.setattr(
        train_driver, "verify_run", lambda *a, **k: {"ok": False, "reasons": ["u0 differs"]}
    )
    with pytest.raises(pin.PinRefused, match="verify_run"):
        pin.training_entries([1], root2, tmp_path / "b" / "artifacts")


def test_pin_entries_resolve_through_the_artifacts_root(tmp_path, monkeypatch):
    from research.frp_v3_20261005 import train_driver

    monkeypatch.setattr(train_driver, "verify_run", lambda *a, **k: {"ok": True, "reasons": []})
    art = tmp_path / "artifacts"
    root = _train_root(tmp_path)
    entries = pin.training_entries([1], root, art)
    assert len(entries) == 5 and all(e["root"] == "artifacts_root" for e in entries)
    assert all("M3@60000" in e["role"] and e["approved"] == pin.APPROVAL for e in entries)
    # tier 2 uploads need the user's approval as evidence (seed uploads every allow-listed sha)
    for missing in (None, "", "yes", "tier 2 (M3@30000) pinned: confirm the user's approval"):
        with pytest.raises(pin.PinRefused, match="tier2-approval"):
            pin.training_entries([1, 2], root, art, tier2_approval=missing)
    both = pin.training_entries([1, 2], root, art, tier2_approval="user chat 2026-10-06 'yes'")
    assert len(both) == 10
    m30 = [e for e in both if "M3@30000" in e["role"]]
    assert len(m30) == 5 and all(
        e["approved"] == pin.APPROVAL_TIER2_PREFIX + "user chat 2026-10-06 'yes'" for e in m30
    )
    raw = json.loads(jobspec.ALLOWLIST_PATH.read_text())
    new = pin.merged_allowlist(raw, entries)
    assert pin.merged_allowlist(new, entries) == new  # idempotent
    assert "artifacts_root" in new["note"]  # the note names the root key
    path = tmp_path / "allow.json"
    pin.write_allowlist(path, new)
    allow = jobspec.load_allowlist(path)
    assert set(allow) == set(jobspec.load_allowlist()) | {e["sha256"] for e in entries}
    policy = dict(jobspec.load_policy(), artifacts_root=str(art))
    got = jobspec.resolve_checkpoints([e["sha256"] for e in entries], policy, allow)
    assert all(str(p).startswith(str(art)) for p in got.values())
    moved = [dict(entries[0], path="elsewhere.pth")]
    with pytest.raises(pin.PinRefused, match="already allow-listed"):
        pin.merged_allowlist(new, moved)


def test_pin_commit_after_an_earlier_write_commits_the_pending_allowlist(
    tmp_path, monkeypatch, capsys
):
    """pin --write then pin --commit: nothing new to add, but the written pins are committed
    (export refuses a dirty checkout)."""
    from types import SimpleNamespace

    from research.frp_v3_20261005 import train_driver

    monkeypatch.setattr(train_driver, "verify_run", lambda *a, **k: {"ok": True, "reasons": []})
    root = _train_root(tmp_path)
    repo = tmp_path / "repo"
    rel = jobspec.ALLOWLIST_PATH.relative_to(REPO)
    (repo / rel).parent.mkdir(parents=True)
    (repo / rel).write_bytes(jobspec.ALLOWLIST_PATH.read_bytes())
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "base"]):
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
            check=True,
        )
    monkeypatch.setattr(pin, "REPO", repo)
    monkeypatch.setattr(jobspec, "ALLOWLIST_PATH", repo / rel)
    real_entries = pin.training_entries
    monkeypatch.setattr(
        pin,
        "training_entries",
        lambda tiers, train_root, **kw: real_entries(
            tiers, train_root, tmp_path / "artifacts", **kw
        ),
    )
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@t")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    ns = dict(tiers="1", train_root=root, tier2_approval=None)
    assert pin.run(SimpleNamespace(write=True, commit=False, **ns)) == 0
    assert pin.allowlist_uncommitted(repo, repo / rel)
    capsys.readouterr()
    assert pin.run(SimpleNamespace(write=False, commit=True, **ns)) == 0
    assert '"committed": "' in capsys.readouterr().out
    assert not pin.allowlist_uncommitted(repo, repo / rel)
    # once committed, a further --commit is a clear no-op
    assert pin.run(SimpleNamespace(write=False, commit=True, **ns)) == 0
    assert "already committed" in capsys.readouterr().out


def test_allowlist_root_is_restricted(tmp_path):
    raw = json.loads(jobspec.ALLOWLIST_PATH.read_text())
    raw["checkpoints"].append({"path": "x.pth", "sha256": "cd" * 32, "root": "slot_lock_root"})
    path = tmp_path / "allow.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(jobspec.JobError, match="root"):
        jobspec.load_allowlist(path)


# ----------------------------------------------------------------- worker (stubbed engine)
def _fake_entries(unit, hero_sha, gain=0.0, noise=None, seed_index=0):
    entries = []
    for i, w in enumerate(unit.worlds):
        base = 100.0 + (noise[i] if noise is not None else 0.0)
        mi = base + gain
        block = {k: 1 for k in evaluate.PREFIX_KEYS}
        block.update({"mass_integral": mi, "survival_fraction": 1.0})
        record = dict(block, mass_integral=(mi if unit.control else 2 * mi))
        entries.append(
            {
                "schema": evaluate.RECORD_SCHEMA,
                "unit_id": unit.unit_id,
                "hero": unit.hero,
                "seed": unit.seed,
                "mix": unit.mix,
                "world_seed": int(w),
                "world_index": 0,
                "roster_member_sha256s": [],
                "horizon": unit.horizon,
                "control": unit.control,
                "tier": unit.tier,
                "record": record,
                "frame_stats": {"hazard": evaluate.empty_hazard_table()},
                "prefix_h5000": None if unit.control else block,
                "unit_worlds": len(unit.worlds),
                "hero_sha256": hero_sha,
                "unit_wall_seconds": 12.5,
            }
        )
    return entries


def test_worker_plays_exactly_the_unit_with_frp_v3s_run_unit(tmp_path, monkeypatch):
    """The worker resolves the unit, verifies checkpoints, and returns run_unit's entries plus
    the shard body's update; run_unit is stubbed (no rollout)."""
    import src.core.config_loader as config_loader
    import src.scripts.tournament_eval as te
    from research.apex_safety_20260926 import dev_screen as ds

    job = placeholder((1,))
    ep = next(
        e
        for e in job["episodes"]
        if e["arm"] == "M60" and e["mix"] == "mixed" and not e["unit"]["control"]
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name, sha in ds.POOL:
        os.symlink(spec.CHECKPOINT_DIR / name, ckpt / f"{sha}.pth")
    hero = ckpt / f"{ep['unit']['hero_sha256']}.pth"
    assert hero.exists()  # placeholder heroes are the champion
    seen: Dict[str, Any] = {}

    def fake_run_unit(unit, hero_spec, rows, lookup, profile, simd=None):
        seen.update(unit=unit, hero=hero_spec, rows=rows, lookup=lookup, profile=profile)
        return _fake_entries(unit, None), 3.25

    class Profile:
        digest = spec.PROFILE_DIGEST
        scored_horizon = spec.H5000

    monkeypatch.setattr(evaluate, "run_unit", fake_run_unit)
    monkeypatch.setattr(common, "configure_torch", lambda threads=2: None)
    monkeypatch.setattr(config_loader, "load_and_initialize_config", lambda path: None)
    monkeypatch.setattr(te, "evaluation_profile_for_name", lambda name, h: Profile())
    for k in unit_episode.THREAD_ENV:
        monkeypatch.setenv(k, os.environ.get(k, ""))  # restored after the test
    out = unit_episode.run_unit_episode(ep, ckpt)
    unit = seen["unit"]
    assert unit.unit_id == ep["unit"]["unit_id"] and seen["hero"] == ("checkpoint", str(hero))
    assert out["schema"] == jobs.BUNDLE_SCHEMA and out[
        "record_names"
    ] == evaluate.unit_record_names(unit)
    assert all(
        e["unit_wall_seconds"] == 3.25 and e["hero_sha256"] == ep["unit"]["hero_sha256"]
        for e in out["entries"]
    )
    for name in ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s", "unit"):
        assert out[name] == ep[name]
    assert out["frp_v3"]["package"] == common.package_hashes()
    # a wrong checkpoint byte is refused before anything plays
    bad = tmp_path / "bad"
    bad.mkdir()
    for p in ckpt.iterdir():
        os.symlink(os.readlink(p), bad / p.name)
    (bad / hero.name).unlink()
    (bad / hero.name).write_bytes(b"x")
    with pytest.raises(unit_episode.UnitRefused, match="checkpoint"):
        unit_episode.run_unit_episode(ep, bad)
    tampered = copy.deepcopy(ep)
    tampered["unit"]["worlds"] = tampered["unit"]["worlds"][::-1]
    with pytest.raises(unit_episode.UnitRefused):
        unit_episode.run_unit_episode(tampered, ckpt)


# ----------------------------------------------------------------- intake (synthetic runs)
def _stamp(entry, ep, job, platform="plat-A", worker="w1"):
    key = jobspec.episode_key(ep)
    entry["platform"] = {
        "platform_id": platform,
        "cpu_model": platform,
        "isa_flags": ["avx2"],
        "worker_id": worker,
        "backend": "serverless",
        "numerics_env": {"MKL_CBWR": "COMPATIBLE"},
    }
    entry["fanout"] = {
        "schema": "runpod-fanout-record/v1",
        "job_id": job["job_id"],
        "episode_key": key,
        "repo_commit": job["repo_commit"],
        "wrapper": ep["wrapper"],
        "horizon": ep["horizon"],
        "engine": ep["engine"],
        "spec_sha256": runner.spec_sha256(ep),
    }
    return entry


def _bundle(ep, unit, entries, wall=10.0):
    return {
        "schema": jobs.BUNDLE_SCHEMA,
        **{
            k: ep[k]
            for k in ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s", "unit")
        },
        "record_names": evaluate.unit_record_names(unit),
        "entries": entries,
        "wall_seconds": wall,
    }


def _write_run(run_dir, job, records):
    (run_dir / "records").mkdir(parents=True)
    (run_dir / "job.json").write_text(json.dumps(job, indent=1, sort_keys=True))
    for key, entry in records.items():
        dest = run_dir / "records" / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(entry, sort_keys=True, indent=2) + "\n")
    (run_dir / "receipt.json").write_text(
        json.dumps(
            {
                "backend": "serverless",
                "exit_code": 0,
                "final_endpoints_runner_owned": [],
                "actual_cost_usd_balance_delta": 4.2,
            }
        )
    )


def _synthetic(job, gains, rng_seed=0, platform_of=lambda key: "plat-A"):
    import numpy as np

    rng = np.random.default_rng(rng_seed)
    units = intake.job_units(job)
    nested = {}
    out = {}
    for key, (ep, unit) in units.items():
        if unit.control:
            continue
        noise = rng.normal(0, 3, size=len(unit.worlds))
        entries = _fake_entries(unit, ep["unit"]["hero_sha256"], gains.get(unit.hero, 0.0), noise)
        for e in entries:
            nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])] = e
        out[key] = _stamp(_bundle(ep, unit, entries), ep, job, platform_of(key))
    for key, (ep, unit) in units.items():
        if not unit.control:
            continue
        entries = _fake_entries(unit, ep["unit"]["hero_sha256"])
        for e in entries:  # a passing prefix control: the direct record == the nested prefix
            e["record"] = dict(
                nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]["prefix_h5000"]
            )
        out[key] = _stamp(_bundle(ep, unit, entries), ep, job, platform_of(key))
    return out


def _smoke_job(tmp_path, monkeypatch):
    cand = tmp_path / "cand.pth"
    cand.write_bytes(b"smoke candidate")
    sha = common.sha256_file(cand)
    allow = dict(jobspec.load_allowlist())
    allow[sha] = {"path": "cand.pth", "sha256": sha}
    job_path = tmp_path / "job.json"
    job, side = cli.export_job(
        [1, 2],
        "frp3-smoke-t",
        job_path,
        30,
        smoke_frames=10,
        smoke_candidate=cand,
        allow=allow,
        require_clean=False,
    )
    return job_path, job, side


def test_intake_smoke_end_to_end_writes_frp_v3_records_and_merges(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    assert side["smoke_frames"] == 10 and side["plan_digest"] == evaluate.plan_digest(
        evaluate.build_units(10)
    )
    recs = _synthetic(job, {spec.CELL_PRIMARY: 30.0})
    _write_run(tmp_path / "run1", job, recs)
    note = "user chat 2026-10-05: run tier 1 below 5x, $10 cap"
    (tmp_path / "run1.frp-run.json").write_text(
        json.dumps({"forced_below_5x": True, "force_below_5x_note": note, "speed": {}})
    )
    report = intake.intake(job_path, [tmp_path / "run1"], tmp_path / "out")
    over = report["run_overrides"]  # the below-5x exception travels into intake.json
    assert over["forced_below_5x"] and over["force_below_5x_notes"] == [note]
    on_disk = json.loads((tmp_path / "out" / "intake.json").read_text())
    assert on_disk["run_overrides"]["forced_below_5x"]
    summary = common.read_json(tmp_path / "out" / "merged" / "summary.json")
    assert summary["decision"] == {"status": "SMOKE_NO_DECISION"}
    assert (
        summary["tier1_complete"]
        and summary["tier2_complete"]
        and summary["prefix_identity"]["pass"]
    )
    assert report["records_written"] == 48 and report["bundles"] == 30
    # each frp-v3 record is the bundle entry written by frp-v3's own writer (byte for byte)
    for key, entry in recs.items():
        for name, e in zip(entry["record_names"], entry["entries"]):
            data = (tmp_path / "out" / "shard-rp" / "records" / name).read_bytes()
            assert (
                data
                == (
                    json.dumps(common.json_safe(e), sort_keys=True, indent=2, allow_nan=False)
                    + "\n"
                ).encode()
            )
    intent = common.read_json(tmp_path / "out" / "shard-rp" / "intent.json")
    assert (
        intent["plan_digest"] == side["plan_digest"]
        and intent["git"]["commit"] == job["repo_commit"]
    )
    # 2 seeds x 3 mixes x one 2-world batch = 6 world units (30 unit episodes)
    assert intent["runpod"]["platform"]["world_units_by_cpu_model"] == {"plat-A": 6}
    assert len(intent["runpod"]["platform"]["by_world"]) == 2 * 3 * 2


def test_intake_refusals(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    recs = _synthetic(job, {})
    # a record from another commit
    bad = copy.deepcopy(recs)
    k0 = sorted(bad)[0]
    bad[k0]["fanout"]["repo_commit"] = "f" * 40
    _write_run(tmp_path / "r-commit", job, bad)
    with pytest.raises(intake.IntakeError, match="ran commit"):
        intake.intake(job_path, [tmp_path / "r-commit"], tmp_path / "o1")
    # a world unit spanning two platforms
    keys = sorted(platform_rule.group_units(recs).items())[0][1]
    split = _synthetic(job, {}, platform_of=lambda key: "plat-B" if key == keys[-1] else "plat-A")
    _write_run(tmp_path / "r-split", job, split)
    out = intake.intake(job_path, [tmp_path / "r-split"], tmp_path / "o2", merge=False)
    assert platform_rule.unit_of_key(keys[-1]) in out["selection"]["world_units_missing"]
    # two runs disagreeing on one key, same platform: refused
    diverge = copy.deepcopy(recs)
    diverge[k0]["entries"][0]["record"]["mass_integral"] += 1
    _write_run(tmp_path / "r-a", job, recs)
    _write_run(tmp_path / "r-b", job, diverge)
    with pytest.raises(intake.IntakeError, match="disagree"):
        intake.intake(job_path, [tmp_path / "r-a", tmp_path / "r-b"], tmp_path / "o3")
    # a run of another job
    other = dict(job, max_wall_minutes=31)
    _write_run(tmp_path / "r-job", other, recs)
    with pytest.raises(intake.IntakeError, match="different job"):
        intake.intake(job_path, [tmp_path / "r-job"], tmp_path / "o4")
    # the job edited after export
    job_path.write_text(job_path.read_text() + " ")
    with pytest.raises(intake.IntakeError, match="changed after export"):
        intake.intake(job_path, [tmp_path / "r-a"], tmp_path / "o5")


def test_intake_bundle_fields_are_checked_against_the_unit(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    recs = _synthetic(job, {})
    units = intake.job_units(job)
    key = next(k for k, (ep, u) in units.items() if not u.control)
    ep, unit = units[key]
    assert len(intake.bundle_entries(recs[key], ep, unit)) == len(unit.worlds)
    for field, value in (("world_seed", 1), ("hero", "x"), ("tier", 9), ("hero_sha256", "0" * 64)):
        bad = copy.deepcopy(recs[key])
        bad["entries"][0][field] = value
        with pytest.raises(intake.IntakeError):
            intake.bundle_entries(bad, ep, unit)
    bad = copy.deepcopy(recs[key])
    bad["entries"][0]["prefix_h5000"] = None
    with pytest.raises(intake.IntakeError, match="prefix"):
        intake.bundle_entries(bad, ep, unit)


def _clean_checkout(monkeypatch, head):
    """The intake checkout as a clean one at ``head`` (the tests run in a dev tree)."""
    monkeypatch.setattr(
        jobs, "checkout_state", lambda repo=None: {"commit": head, "clean": True, "dirty_paths": []}
    )


def _ratification_doc(commit):
    readme = jobs.blob_bytes(REPO, commit, f"{jobs.PACKAGE_DIR}/README.md")
    return {
        "schema": ratify.SCHEMA,
        "study": spec.STUDY_ID,
        "by": "research loop owner",
        "exploration_filter": "route",
        "acknowledgements": dict(ratify.ACK_TEXT),
        "commit": commit,
        "protocol_sha256": hashlib.sha256(readme).hexdigest(),
        "decision_rule_sha256": spec.decision_rule_sha256(readme.decode("utf-8")),
        "package": jobs.package_hashes_at(commit),
        "time_box_end_utc": spec.TIME_BOX_END_UTC,
    }


@needs_base
def test_ratification_of_the_job_commit_is_verified_against_its_bytes(tmp_path):
    head = git("rev-parse", "HEAD")
    root = tmp_path / "ratif"
    root.mkdir()
    with pytest.raises(intake.IntakeError, match="no ratification"):
        intake.ratification_at(head, REPO, root)
    (root / f"{head}.json").write_text(json.dumps(_ratification_doc(head)))
    rec = intake.ratification_at(head, REPO, root)
    assert rec["commit"] == head and rec["exploration_filter"] == "route"
    doc = _ratification_doc(head)
    doc["package"] = dict(doc["package"], **{f"{jobs.PACKAGE_DIR}/spec.py": "0" * 64})
    (root / f"{head}.json").write_text(json.dumps(doc))
    with pytest.raises(intake.IntakeError, match="package"):
        intake.ratification_at(head, REPO, root)


@needs_base
def test_intake_real_plan_end_to_end_the_unchanged_merge_decides(tmp_path, monkeypatch):
    """Tier 1 of the REAL plan (138 bundles, 978 frp-v3 records) from a synthetic run: the
    provenance (ratification of the job commit, code identity, heroes re-resolved from a
    training root) passes and frp-v3's unchanged merge computes the decision."""
    head = git("rev-parse", "HEAD")
    ratif_root = tmp_path / "ratif"
    ratif_root.mkdir()
    (ratif_root / f"{head}.json").write_text(json.dumps(_ratification_doc(head)))
    train = _train_root(tmp_path)
    heroes = evaluate.resolve_heroes(spec.SEEDS, None, train)
    units = jobs.select_units([1])
    job = jobs.build_job(units, heroes, "frp3-phaser-t1", head, 60)
    job_path = tmp_path / "job.json"
    jobs.write_create_only(job_path, jobs.json_bytes(job))
    record = intake.ratification_at(head, REPO, ratif_root)
    side = {
        "schema": jobs.SIDECAR_SCHEMA,
        "job_id": job["job_id"],
        "job_sha256": jobs.file_sha256(job_path),
        "repo_commit": head,
        "tiers": [1],
        "smoke_frames": None,
        "plan_digest": PLAN_DIGEST_41A1608,
        "job_units": jobs.job_unit_ids(job),
        "heroes": {f"{h}|s{s}": {"path": p, "sha256": sha} for (h, s), (p, sha) in heroes.items()},
        "ratification": record,
    }
    jobs.write_create_only(jobs.sidecar_path(job_path), jobs.json_bytes(side))
    _clean_checkout(monkeypatch, head)
    runs_root = tmp_path / "runpod"
    recs = _synthetic(job, {spec.CELL_PRIMARY: 40.0})
    run = runs_root / job["job_id"] / "sls-1"
    _write_run(run, job, recs)
    report = intake.intake(
        job_path,
        [run],
        tmp_path / "out",
        train_root=train,
        ratification_root=ratif_root,
        runs_root=runs_root,
    )
    summary = common.read_json(tmp_path / "out" / "merged" / "summary.json")
    assert summary["provenance"]["ok"] and summary["provenance"]["commit"] == head
    assert summary["tier1_complete"] and not summary["tier2_complete"]
    assert summary["records"] == 978 and summary["prefix_identity"]["pass"]
    assert (
        summary["decision"]["status"] == "GO_R" and summary["decision"]["cell"] == spec.CELL_PRIMARY
    )
    assert summary["decision_rule_sha256"] == spec.DECISION_RULE_SHA256
    assert report["decision"]["status"] == "GO_R" and report["code_identity"]["ok"]
    assert summary["analysis"]["candidate_selection"]["checkpoint"]["sha256"] in {
        row["sha256"] for row in side["heroes"].values()
    }
    assert report["prefix_identity"]["pass"] and report["prefix_identity"]["differing"] == []
    assert report["intake_decision_code"]["ok"] and report["early_looks"]
    # a KILL is decided just as literally (the rule is frp-v3's, unchanged)
    recs = _synthetic(job, {spec.CELL_PRIMARY: 2.0}, rng_seed=1)
    runs_k = tmp_path / "runpod-k"
    _write_run(runs_k / job["job_id"] / "sls-1", job, recs)
    intake.intake(
        job_path,
        [runs_k / job["job_id"] / "sls-1"],
        tmp_path / "out-k",
        train_root=train,
        ratification_root=ratif_root,
        runs_root=runs_k,
    )
    assert (
        common.read_json(tmp_path / "out-k" / "merged" / "summary.json")["decision"]["status"]
        == "KILL_V3"
    )


# ----------------------------------------------------------------- proof comparison
def test_proof_comparison_accepts_only_timing_differences():
    a = {"x": 1, "unit_wall_seconds": 3.5, "record": {"veto": {"apply_seconds_total": 1.0, "n": 2}}}
    b = copy.deepcopy(a)
    b["unit_wall_seconds"] = 9.0
    b["record"]["veto"]["apply_seconds_total"] = 2.0

    def dump(d):
        return (json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

    ok = proof.compare_record_bytes(dump(a), dump(b))
    assert ok["ok"] and ok["timing_only"] and not ok["identical_bytes"]
    assert ok["differing_paths"] == ["/record/veto/apply_seconds_total", "/unit_wall_seconds"]
    b["record"]["veto"]["n"] = 3
    bad = proof.compare_record_bytes(dump(a), dump(b))
    assert not bad["ok"] and "/record/veto/n" in bad["differing_paths"]
    assert proof.compare_record_bytes(dump(a), dump(a))["identical_bytes"]


# ----------------------------------------------------------------- real tiny check (opt-in)
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("FRP_V3_RP_REAL") != "1", reason="set FRP_V3_RP_REAL=1")
def test_real_tiny_units_through_the_handler_equal_frp_v3s_per_unit_path(tmp_path, monkeypatch):
    """Two tiny smoke units (a nested unit and its prefix control) through the serverless
    handler in-process (fake volume = HEAD's git archive + the checkpoints; the episode is the
    commit's own research.runpod_fanout.episode in a subprocess) vs frp-v3's own per-unit path
    (evaluate.run_unit + the shard body's update + write_new_json) in this process. Holds ONE
    shared CPU slot (pool 3) and waits for it."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    frames = int(os.environ.get("FRP_V3_RP_REAL_FRAMES", "10"))
    head = git("rev-parse", "HEAD")
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path / "artifacts"))
    sp = serverless.load_sls_policy()
    cand = spec.CHECKPOINT_DIR / "best_apex_fs.pth"  # any vector61 checkpoint as the candidate
    heroes = evaluate.resolve_heroes(spec.SEEDS[:2], cand, None)
    ids = [f"{spec.CELL_PRIMARY}|s10|scripted|0", f"control|{spec.CELL_PRIMARY}|s10|scripted"]
    units = jobs.select_units((1, 2), frames, ids)
    job = jobs.build_job(units, heroes, "frp3-tiny", head, 30, frames)
    root = tmp_path / "vol" / "rpf"
    cdir = root / "commits" / head
    cdir.mkdir(parents=True)
    repo_sha = jobspec.git_archive(REPO, head, cdir / "repo.tar.gz")
    (cdir / "manifest.json").write_text(json.dumps({"commit": head, "repo_sha256": repo_sha}))
    (root / "ckpt").mkdir()
    for name, sha in ds.POOL:
        os.symlink(spec.CHECKPOINT_DIR / name, root / "ckpt" / f"{sha}.pth")
    rid = serverless.runtime_id(fp, sp)
    rdir = root / "runtime" / rid
    rdir.mkdir(parents=True)
    (rdir / "READY.json").write_text(
        json.dumps({"runtime_id": rid, "handler_sha256": serverless.handler_sha256()})
    )
    monkeypatch.setattr(sls_handler, "ROOT", root)
    monkeypatch.setattr(sls_handler, "RUNTIME_DIR", rdir)
    monkeypatch.setattr(sls_handler, "LOCAL", tmp_path / "worker-local")
    sls_handler._VERIFIED.clear()
    monkeypatch.setenv(
        "RPF_TEST_EPISODE_EXEC_JSON",
        json.dumps([sys.executable, "-m", "research.runpod_fanout.episode"]),
    )
    inp = {
        "op": "episodes",
        "runtime_id": rid,
        "commit": head,
        "repo_sha256": repo_sha,
        "checkpoints": sorted(job["checkpoints"]),
        "job_id": "frp3-tiny",
        "provider": "local-test",
        "slots": 1,
        "timeout_seconds": 1800,
        "deadline_epoch": time.time() + 3600,
        "require_cpu_model": None,
        "numerics_env": runner.numerics_env(fp),
        "episodes": [{"key": jobspec.episode_key(e), "spec": e} for e in job["episodes"]],
    }
    slots = ds.acquire_cpu_slots(
        spec.SLOT_LOCK_ROOT, 1, float(os.environ.get("FRP_V3_RP_SLOT_TIMEOUT", "3600")), pool=3
    )
    try:
        out = sls_handler.handle(inp)
        assert out.get("ok") is True, out
        common.configure_torch(2)
        load_and_initialize_config(str(ds.DEFAULT_CONFIG))
        profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
        lookup = ds.agent_lookup({**{sha: str(spec.CHECKPOINT_DIR / n) for n, sha in ds.POOL}})
        ref_dir = tmp_path / "ref"
        ref_dir.mkdir()
        for unit in units:
            rows = jobs.unit_rows(unit.seed, frames)
            sha = heroes[(unit.hero, unit.seed)][1]
            entries, wall = evaluate.run_unit(
                unit, ("checkpoint", str(cand)), rows, lookup, profile
            )
            for e in entries:
                e.update({"hero_sha256": sha, "unit_wall_seconds": wall})
                common.write_new_json(ref_dir / evaluate.record_name(e), e)
    finally:
        ds.release_cpu_slots(slots)
    by_key = {jobspec.episode_key(e): e for e in job["episodes"]}
    compared = 0
    for r in out["results"]:
        assert r["ok"], {k: r.get(k) for k in ("key", "rc", "stderr_tail")}
        entry = json.loads(r["record"])
        ep = by_key[r["key"]]
        unit, _ = jobs.resolve_episode_unit(ep)
        for name, e in intake.bundle_entries(entry, ep, unit):
            got = tmp_path / "got" / name
            got.parent.mkdir(exist_ok=True)
            common.write_new_json(got, e)
            cmp = proof.compare_record_bytes((ref_dir / name).read_bytes(), got.read_bytes())
            assert cmp["ok"], cmp
            compared += 1
    assert compared == sum(len(u.worlds) for u in units) == 3  # a 2-world unit + its control


# ----------------------------------------------------------------- plan / run gates (fake RunPod)
def _ns(**over):
    from types import SimpleNamespace

    base = dict(
        budget=15.0,
        workers=10,
        vcpu_per_worker=32,
        flavor="cpu3c",
        units_per_job="auto",
        max_wall_minutes=None,
        resume_from=[],
        force_below_5x=False,
        force_note="user chat 2026-10-05 (test): accept below 5x for tier 1",
        spend_cap_usd=10.0,
        confirm=True,
        run_dir=None,
        include_tier2=False,
        spend_stop_reviewed=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_plan_applies_the_5x_rule_to_the_runner_plan(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path))  # registry + ledger in tmp
    cand = side["heroes"][f"{spec.CELL_PRIMARY}|s10"]["sha256"]
    allow = dict(jobspec.load_allowlist())
    allow[cand] = {"path": "cand.pth", "root": "artifacts_root", "sha256": cand}
    monkeypatch.setattr(jobs, "runpod_root", lambda: tmp_path / "runpod")
    res = cli.plan_and_speed(_ns(), job, allow, rp=tsl.FakeSls(), fp=fp)
    assert res["choice_ok"] and res["runner_plan"]["commit_problems"] == []
    assert res["runner_plan"]["seeding"]["ready"] is False  # nothing seeded in this registry
    speed = res["speed"]
    # a tiny smoke plan: the cold start dominates, so RunPod is not 5x faster than the Mac
    assert speed["cloud_seeding_minutes"] == 8.0 and not speed["ok"]
    assert speed["cloud_seeding_source"].startswith("estimate")
    assert "runpod-5x-rule" in cli.verdict(res, force=False)
    assert cli.verdict(res, force=True) is None
    money = res["money"]
    assert money["prior_phase_r_spend_usd"] == 0 and money["remaining_cap_usd"] == 10.0
    assert money["fits"] and money["cap_buys_endpoint_minutes"] > 0
    assert res["min_workers"] >= 1 and res["time_box"] is None


def _slow_plan(prior, cap=10.0, ok=False, life=8.0, reserved=14.4):
    money = {
        "remaining_cap_usd": round(cap - prior["spent_usd"], 3),
        "spend_cap_usd_phase_r_total": cap,
        "reserved_usd_per_hr": reserved,
        "cap_buys_endpoint_minutes": round((cap - prior["spent_usd"]) / reserved * 60 - 4, 1),
        "endpoint_life_minutes_p90": life,
        "prior_problems": prior["problems"],
    }
    money["fits"] = money["remaining_cap_usd"] > 0 and life <= money["cap_buys_endpoint_minutes"]
    return {
        "choice_ok": True,
        "choice": {"workers": 10},
        "runner_plan": {"commit_problems": []},
        "speed": {"ok": ok, "speed_up": 3.1, "speed_up_median": 3.5},
        "money": money,
        "min_workers": 9,
        "time_box": None,
    }


def _receipt_run(root, job_id, name, receipt):
    d = root / job_id / name
    d.mkdir(parents=True)
    (d / "job.json").write_text("{}")
    if receipt is not None:
        (d / "receipt.json").write_text(json.dumps(receipt))
    return d


def test_run_refuses_without_confirm_spend_cap_or_5x(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    root = tmp_path / "runpod"
    monkeypatch.setattr(jobs, "runpod_root", lambda: root)
    assert cli.cmd_run(_ns(job=job_path, confirm=False)) == 2
    assert cli.cmd_run(_ns(job=job_path, spend_cap_usd=0)) == 2
    monkeypatch.setattr(cli, "load_checked_job", lambda path: (job, side, jobspec.load_allowlist()))
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": job["repo_commit"], "clean": True, "dirty_paths": []},
    )
    seen = {}

    def fake_plan(a, j, allow, prior=None, **kw):
        seen["prior"] = prior
        return _slow_plan(prior)

    monkeypatch.setattr(cli, "plan_and_speed", fake_plan)
    called = []
    from research.runpod_fanout import serverless as sls

    monkeypatch.setattr(
        sls, "run_serverless", lambda ns, j, fp, allow, run_dir: called.append((ns, run_dir)) or 0
    )
    # the smoke job carries tier 2 in its world units: refused without --include-tier2
    assert cli.cmd_run(_ns(job=job_path, force_below_5x=True)) == 2 and not called
    assert cli.cmd_run(_ns(job=job_path, include_tier2=True)) == 2 and not called  # < 5x
    rd = root / job["job_id"] / "sls-a"
    outside = tmp_path / "rd"
    assert (
        cli.cmd_run(_ns(job=job_path, include_tier2=True, force_below_5x=True, run_dir=outside))
        == 2
    )
    assert not called  # a run dir must be directly under <runpod root>/<job id>
    no_note = _ns(job=job_path, include_tier2=True, force_below_5x=True, run_dir=rd, force_note="")
    assert cli.cmd_run(no_note) == 2 and not called  # the exception must carry its decision
    assert cli.cmd_run(_ns(job=job_path, include_tier2=True, force_below_5x=True, run_dir=rd)) == 0
    ns, run_dir = called[0]
    assert ns.spend_cap_usd == 10.0 and ns.workers == 10 and ns.vcpu_per_worker == 32
    assert ns.flavor == "cpu3c" and run_dir == rd and ns.min_workers == 9
    side_run = json.loads((rd.parent / "sls-a.frp-run.json").read_text())
    assert side_run["forced_below_5x"] and side_run["spend_cap_usd_for_this_run"] == 10.0
    assert side_run["force_below_5x_note"].startswith("user chat 2026-10-05")
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": "e" * 40, "clean": True, "dirty_paths": []},
    )
    flags = dict(include_tier2=True, force_below_5x=True)
    assert cli.cmd_run(_ns(job=job_path, **flags)) == 2  # HEAD is not the job commit
    assert len(called) == 1


def test_run_spend_cap_is_phase_r_wide_and_a_trip_blocks(tmp_path, monkeypatch):
    """Earlier runs (any job id) subtract from the one cap; a fresh run of a job with runs, a
    run without a receipt, and (without a review note) a tripped spend stop are refused."""
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    root = tmp_path / "runpod"
    monkeypatch.setattr(jobs, "runpod_root", lambda: root)
    monkeypatch.setattr(cli, "load_checked_job", lambda path: (job, side, jobspec.load_allowlist()))
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": job["repo_commit"], "clean": True, "dirty_paths": []},
    )
    monkeypatch.setattr(
        cli,
        "plan_and_speed",
        lambda a, j, allow, prior=None, **kw: _slow_plan(prior, cap=a.spend_cap_usd),
    )
    called = []
    from research.runpod_fanout import serverless as sls

    monkeypatch.setattr(
        sls, "run_serverless", lambda ns, j, fp, allow, run_dir: called.append(ns) or 0
    )
    flags = dict(include_tier2=True, force_below_5x=True)
    # an earlier job (re-export) spent: balance delta 1.0 but upper bound 3.5 -> 3.5 counted
    _receipt_run(
        root,
        "frp3-old",
        "sls-1",
        {
            "actual_cost_usd_balance_delta": 1.0,
            "ledger_cost_usd_upper_bound": 3.5,
            "spend_cap": {"tripped": False},
            "balance_guard": {"exceeded": False},
        },
    )
    prior = jobs.prior_spend(root)
    assert prior["spent_usd"] == 3.5 and prior["problems"] == [] and prior["tripped"] == []
    assert cli.cmd_run(_ns(job=job_path, **flags)) == 0
    assert called[-1].spend_cap_usd == pytest.approx(6.5)  # 10 - 3.5
    # this job now has a run (its runner wrote job.json): a fresh run is refused, resume is not
    first = _receipt_run(
        root,
        job["job_id"],
        "sls-1",
        {
            "actual_cost_usd_balance_delta": 0.5,
            "ledger_cost_usd_upper_bound": 2.0,
            "spend_cap": {"tripped": False},
        },
    )
    n = len(called)
    assert cli.cmd_run(_ns(job=job_path, **flags)) == 2 and len(called) == n
    assert cli.cmd_run(_ns(job=job_path, resume_from=[first], **flags)) == 0
    assert called[-1].spend_cap_usd == pytest.approx(4.5)  # 10 - 3.5 - 2.0
    # a run without a receipt (running or died): refused
    _receipt_run(root, job["job_id"], "sls-2", None)
    n = len(called)
    assert (
        cli.cmd_run(_ns(job=job_path, resume_from=[first, root / job["job_id"] / "sls-2"], **flags))
        == 2
    )
    assert len(called) == n
    (root / job["job_id"] / "sls-2" / "receipt.json").write_text(
        json.dumps(
            {
                "actual_cost_usd_balance_delta": 0.2,
                "ledger_cost_usd_upper_bound": 1.0,
                "spend_cap": {"tripped": True},
                "balance_guard": {"exceeded": False},
            }
        )
    )
    resume = [first, root / job["job_id"] / "sls-2"]
    assert cli.cmd_run(_ns(job=job_path, resume_from=resume, **flags)) == 2  # tripped: blocked
    assert len(called) == n
    assert (
        cli.cmd_run(_ns(job=job_path, resume_from=resume, spend_stop_reviewed="re-priced", **flags))
        == 0
    )
    assert called[-1].spend_cap_usd == pytest.approx(3.5)  # 10 - 3.5 - 2.0 - 1.0
    # the cap used up: refused (raising it is an owner/user decision)
    n = len(called)
    assert (
        cli.cmd_run(
            _ns(
                job=job_path,
                resume_from=resume,
                spend_stop_reviewed="x",
                spend_cap_usd=6.0,
                **flags,
            )
        )
        == 2
    )
    assert len(called) == n


class CleanupRp:
    def __init__(self, endpoints=(), pods=()):
        self.endpoints, self.pods = list(endpoints), list(pods)

    def list_endpoints(self):
        return self.endpoints

    def list_pods(self):
        return self.pods

    def balance(self):
        return 20.0


def test_verify_cleanup(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "receipt.json").write_text(
        json.dumps({"final_endpoints_runner_owned": [], "exit_code": 0})
    )
    (run / "watchdog.done").write_text("")
    real = jobspec.load_policy()
    monkeypatch.setattr(jobspec, "load_policy", lambda: dict(real, artifacts_root=str(tmp_path)))
    other = {"id": "x", "name": "rpf-sls-someone-else--sls-1", "workersMax": 2}
    out = cli.verify_cleanup("frp3-phaser-t1", [run], rp=CleanupRp([other]))
    assert out["clean"], out["problems"]
    mine = {"id": "y", "name": "rpf-sls-frp3-phaser-t1--sls-20261005T000000Z-1", "workersMax": 10}
    out = cli.verify_cleanup(
        "frp3-phaser-t1", [run], rp=CleanupRp([mine], [{"id": "p", "name": "rpf-seed-x--1"}])
    )
    assert not out["clean"] and len(out["problems"]) == 2
    (run / "watchdog.done").unlink()
    assert not cli.verify_cleanup("frp3-phaser-t1", [run], rp=CleanupRp())["clean"]


@needs_base
def test_real_export_needs_ratification_allowlisted_heroes_and_writes_the_sidecar(
    tmp_path, monkeypatch
):
    from research.frp_v3_20261005 import namespaces
    from research.frp_v3_20261005 import ratify as ratify_mod

    head = git("rev-parse", "HEAD")
    train = _train_root(tmp_path)
    monkeypatch.setattr(
        jobs, "checkout_state", lambda repo=None: {"commit": head, "clean": True, "dirty_paths": []}
    )

    def no_ratification():
        raise ratify_mod.RatificationError("no ratification for commit")

    monkeypatch.setattr(ratify_mod, "load_ratification", no_ratification)
    with pytest.raises(jobspec.JobError, match="no valid ratification"):
        cli.export_job([1], "frp3-phaser-t1", tmp_path / "a.json", 60, train_root=train)
    doc = {**_ratification_doc(head), "path": str(tmp_path / "r.json"), "sha256": "ab" * 32}
    monkeypatch.setattr(ratify_mod, "load_ratification", lambda: doc)
    banks = {f"eval/seed{s}": evaluate.seed_bank(s, False) for s in spec.SEEDS}
    monkeypatch.setattr(namespaces, "load_namespace_report", lambda: {"banks": banks})
    # the trained heroes are not on the allow-list yet: export says to pin first
    with pytest.raises(jobspec.JobError, match="cli pin --commit"):
        cli.export_job([1], "frp3-phaser-t1", tmp_path / "b.json", 60, train_root=train)
    assert not (tmp_path / "b.json").exists()
    heroes = evaluate.resolve_heroes(spec.SEEDS, None, train)
    allow = dict(jobspec.load_allowlist())
    for (label, _seed), (path, sha) in heroes.items():
        if label != analysis.INCUMBENT:
            allow[sha] = {"path": path.lstrip("/"), "root": "artifacts_root", "sha256": sha}
    job, side = cli.export_job(
        [1], "frp3-phaser-t1", tmp_path / "c.json", 60, train_root=train, allow=allow
    )
    assert len(job["episodes"]) == 138 and job["repo_commit"] == head
    assert side["ratification"]["commit"] == head and side["code_identity"]["ok"]
    assert side["plan_digest"] == PLAN_DIGEST_41A1608 and side["tiers"] == [1]
    assert side["job_sha256"] == jobs.file_sha256(tmp_path / "c.json")
    assert len(side["heroes"]) == 15  # incumbent + both cells x 5 seeds, as a shard intent
    m60 = {row["sha256"] for k, row in side["heroes"].items() if k.startswith(spec.CELL_PRIMARY)}
    assert m60 <= set(job["checkpoints"])
    m30 = {
        row["sha256"] for k, row in side["heroes"].items() if k.startswith(spec.CELL_DESCRIPTIVE)
    }
    assert not m30 & set(job["checkpoints"])  # tier 1 uploads no M3@30000 checkpoint
    loaded, loaded_side = intake.load_job(tmp_path / "c.json")
    assert loaded == job and loaded_side["heroes"] == side["heroes"]


# ----------------------------------------------------------------- review round 2
def test_cli_pin_forwards_every_option(tmp_path, monkeypatch):
    """``cli pin --tiers 1`` / ``--commit`` / ``--tiers 1,2 --tier2-approval`` reach pin.run
    (argparse REMAINDER dropped leading options before: the owner's commands exited 2)."""
    allow_path = tmp_path / "allow.json"
    allow_path.write_text(jobspec.ALLOWLIST_PATH.read_text())
    monkeypatch.setattr(jobspec, "ALLOWLIST_PATH", allow_path)
    seen = []

    def entries(tiers, train_root=None, artifacts_root=None, verify=True, tier2_approval=None):
        seen.append((list(tiers), train_root, tier2_approval))
        if 2 in tiers:
            pin.tier2_approval_text(tier2_approval)
        return [
            {
                "path": f"frp-v3-20261005/train/s{s}/m.pth",
                "root": "artifacts_root",
                "sha256": f"{s:02d}" * 32,
                "role": f"FRP-v3 M3@60000 seed {s} (Phase R candidate hero)",
                "approved": pin.APPROVAL,
                "pinned_from": {"train_commit": BASE},
            }
            for s in spec.SEEDS
        ]

    monkeypatch.setattr(pin, "training_entries", entries)
    commits = []
    monkeypatch.setattr(pin, "commit_allowlist", lambda repo, path, n: commits.append(n) or "c0")
    assert cli.main(["pin", "--tiers", "1"]) == 0  # dry run
    assert seen[-1] == ([1], None, None) and allow_path.read_text() == (
        jobspec.ALLOWLIST_PATH.read_text()
    )
    assert json.loads(allow_path.read_text()) == json.loads(
        (REPO / "research/runpod_fanout/checkpoint_allowlist.json").read_text()
    )
    assert cli.main(["pin", "--tiers", "1", "--train-root", str(tmp_path)]) == 0
    assert seen[-1][1] == tmp_path
    assert cli.main(["pin", "--tiers", "1,2"]) == 2  # no approval evidence
    assert cli.main(["pin", "--tiers", "1", "--commit"]) == 0
    assert commits == [5] and len(jobspec.load_allowlist(allow_path)) == 4 + 5
    assert cli.main(["pin", "--tiers", "1,2", "--tier2-approval", "user chat 2026-10-06 yes"]) == 0
    assert seen[-1] == ([1, 2], None, "user chat 2026-10-06 yes")
    assert cli.main(["pin", "--tiers", "3"]) == 2


def test_pin_refuses_a_run_trained_at_another_commit(tmp_path, monkeypatch):
    from research.frp_v3_20261005 import train_driver

    monkeypatch.setattr(train_driver, "verify_run", lambda *a, **k: {"ok": True, "reasons": []})
    root = _train_root(tmp_path)
    run = spec.train_dir(12, root)
    intent = json.loads((run / "intent.json").read_text())
    intent["git"]["commit"] = intent["ratification"]["commit"] = "c" * 40
    (run / "intent.json").write_text(json.dumps(intent))
    with pytest.raises(pin.PinRefused, match="not the ratified training commit"):
        pin.training_entries([1], root, tmp_path / "artifacts")


def test_intake_refuses_decision_code_that_is_not_41a1608s(tmp_path, monkeypatch):
    """The merge imports analysis/evaluate/spec from the intake checkout: a modified file, an
    import from another checkout, or (real intake) a dirty checkout is refused."""
    state = jobs.decision_code_state(REPO)
    assert state["ok"], state["problems"]
    files = jobs.running_decision_files()
    bad = tmp_path / "research" / "frp_v3_20261005"
    bad.mkdir(parents=True)
    for rel, path in files.items():
        (bad / path.name).write_bytes(path.read_bytes())
    (bad / "analysis.py").write_bytes(
        files[f"{jobs.PACKAGE_DIR}/analysis.py"].read_bytes() + b"#\n"
    )
    moved = {rel: bad / Path(rel).name for rel in jobs.DECISION_FILES}
    out = jobs.decision_code_state(REPO, moved)
    assert not out["ok"]
    assert any("analysis.py as imported" in p for p in out["problems"])
    assert any("imported from" in p for p in out["problems"])
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, "running_decision_files", lambda: moved)
    _write_run(tmp_path / "run1", job, _synthetic(job, {}))
    with pytest.raises(intake.IntakeError, match="analysis.py as imported"):
        intake.intake(job_path, [tmp_path / "run1"], tmp_path / "out")
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(jobs, "running_decision_files", lambda: files)
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": BASE, "clean": False, "dirty_paths": [" M x.py"]},
    )
    with pytest.raises(intake.IntakeError, match="not clean"):
        intake.check_decision_code(REPO, smoke=False)
    intake.check_decision_code(REPO, smoke=True)  # a smoke intake records it only


def test_job_units_must_match_the_sidecar(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    assert len(intake.job_units(job, side)) == len(job["episodes"])
    other = jobs.build_job(
        jobs.select_units([1], 20)[:1], _smoke_heroes(side), "x", "1" * 40, 30, 20
    )
    extra = dict(job, episodes=job["episodes"] + other["episodes"])
    with pytest.raises(intake.IntakeError, match="smoke setting"):
        intake.job_units(extra, side)
    with pytest.raises(intake.IntakeError, match="sidecar's units"):
        intake.job_units(dict(job, episodes=job["episodes"][:-1]), side)


def _smoke_heroes(side):
    out = {}
    for key, row in side["heroes"].items():
        label, s = key.rsplit("|s", 1)
        out[(label, int(s))] = (row["path"], row["sha256"])
    return out


def test_missing_tier2_records_never_block_tier1(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    recs = _synthetic(job, {spec.CELL_PRIMARY: 30.0})
    units = intake.job_units(job, side)
    drop = next(k for k, (_e, u) in units.items() if u.tier == 2)
    del recs[drop]
    _write_run(tmp_path / "run1", job, recs)
    report = intake.intake(job_path, [tmp_path / "run1"], tmp_path / "out")
    sel = report["selection"]
    assert sel["world_units_missing"] == [] and len(sel["world_units_tier1_only"]) == 1
    summary = common.read_json(tmp_path / "out" / "merged" / "summary.json")
    assert summary["tier1_complete"] and not summary["tier2_complete"]


def test_intake_takes_every_run_dir_of_the_job(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    recs = _synthetic(job, {})
    root = tmp_path / "runpod"
    a, b = root / job["job_id"] / "sls-1", root / job["job_id"] / "sls-2"
    _write_run(a, job, recs)
    _write_run(b, job, recs)
    with pytest.raises(intake.IntakeError, match="leaves out"):
        intake.intake(job_path, [a], tmp_path / "o1", runs_root=root)
    other = root / "frp3-other" / "sls-1"
    _write_run(other, job, recs)
    report = intake.intake(job_path, [a, b], tmp_path / "o2", runs_root=root, merge=False)
    check = report["run_dirs_check"]
    assert check["other_phase_r_runpod_jobs"][0]["job_id"] == "frp3-other"
    # a real intake takes no run dir from outside <runs root>/<job id>
    with pytest.raises(intake.IntakeError, match="not under"):
        intake.check_run_dirs(job["job_id"], [a, b, tmp_path / "elsewhere"], root, smoke=False)
    # --all-runs enumerates them (the run sidecars beside the run dirs are not run dirs)
    (root / job["job_id"] / "sls-1.frp-run.json").write_text("{}")
    monkeypatch.setattr(jobs, "runpod_root", lambda: root)
    out3 = tmp_path / "o3"
    assert cli.main(["intake", "--job", str(job_path), "--all-runs", "--out", str(out3)]) == 0
    assert json.loads((out3 / "intake.json").read_text())["run_dirs"] == [str(a), str(b)]


def test_shard_plan_refuses_two_bundles_writing_one_record(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    recs = _synthetic(job, {})
    units = intake.job_units(job, side)
    k1 = next(k for k, (_e, u) in units.items() if not u.control)
    twin = dict(units, **{"dup/" + k1: units[k1]})
    with pytest.raises(intake.IntakeError, match="both write"):
        intake.shard_plan({k1: recs[k1], "dup/" + k1: recs[k1]}, twin)


def test_spend_cap_trips_on_the_reserved_rate_accrual_while_the_balance_lags(world):
    """Serverless billing reaches the balance ~1 h late: the cap must trip on the reserved-rate
    accrual of the endpoint even though the balance never moves."""
    sp = dict(world["sp"], balance_guard_seconds=0)
    fake = DropSls(step=0.0, running_polls=10**6)
    r = tsb.make(world, tsb.eps12(), fake, sp=sp, spend_cap_usd=0.2, budget=3.0)
    assert r.run() == 3
    assert "reserved-rate accrual" in r.stop_reason and "cap $0.20" in r.stop_reason
    assert fake.deleted == ["ep1"] and fake.purged
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    cap = receipt["spend_cap"]
    assert cap["tripped"] and "accrual" in cap["trip_reason"]
    assert cap["last_check"]["accrued_reserved_usd"] >= 0.2
    assert receipt["ledger_cost_usd_upper_bound"] <= 0.2 + 0.01  # deleted before the cap


def _reserved_rate(world, workers=2, vcpu=8):
    sp = world["sp"]
    per = serverless.worker_rate(sp, ["cpu5c", "cpu3c"], vcpu)
    return workers * per * float(sp["price_margin"])


def test_capped_endpoint_horizon_lets_the_watchdog_hold_the_cap_without_the_runner(world):
    """A hung (alive) runner never calls spend_guard: the endpoint's rpf_until_epoch is capped
    so the watchdog's own per-endpoint horizon sweep deletes it before the accrual hits the
    cap, long before the run's hard end."""
    from research.runpod_fanout import watchdog

    rate = _reserved_rate(world)
    cap = rate * 0.3  # 18 min of the endpoint's reserved rate; the run wall is longer
    fake = tsl.FakeSls()
    r = tsb.make(world, tsb.eps12(), fake, spend_cap_usd=cap, budget=50.0)
    r.start = r.clock()
    r.deadline = r.start + 60.0 * r.wall_minutes
    r.hard_end = r.deadline + float(r.policy["watchdog_grace_seconds"]) + 300.0
    r.ledger.register_run(r.run_id, r.job["job_id"], r.run_id, r.budget, os.getpid())
    r.run_dir.mkdir(parents=True)
    r.events = (r.run_dir / "events.jsonl").open("x")
    r.prepare_uploads(r.run_dir)  # volume + template from the (fake) registry
    ep = r._open_endpoint(2)
    assert ep.rate == pytest.approx(rate)
    (resp,) = (r.run_dir / "endpoints").glob("*.response.json")
    until = json.loads(resp.read_text())["rpf_until_epoch"]
    assert until == ep.until < r.hard_end - 600
    cap_time = ep.created + cap * 3600 / rate - 60  # upper_bound(t) == cap here
    assert until == pytest.approx(cap_time - serverless.SPEND_CAP_HORIZON_MARGIN_SECONDS + 60)
    assert any(e["event"] == "endpoint_horizon_capped" for e in tsb.events(r))

    state = r.run_dir.parent / "wd_fake.json"
    state.write_text(
        json.dumps({"pods": [], "endpoints": [{"id": ep.id, "name": ep.name, "workersMax": 2}]})
    )
    t = [ep.created]
    gone = []

    class Done(Exception):
        pass

    class Rp(watchdog.FileFakeRp):
        def delete_endpoint(self, endpoint_id, confirm):
            gone.append(t[0])
            return super().delete_endpoint(endpoint_id, confirm)

    def sleep(s):
        if gone:
            raise Done
        t[0] += s

    with pytest.raises(Done):
        watchdog.watch(
            r.job["job_id"],
            r.hard_end + 99999,  # the hard deadline never fires here
            r.run_dir,
            os.getpid(),
            rp=Rp(str(state)),
            sleep=sleep,
            clock=lambda: t[0],
            alive=lambda pid: True,  # alive but hung: never calls spend_guard
            endpoint_prefix=r.endpoint_prefix(),
            resweep_seconds=0,
        )
    assert len(gone) == 1 and until + 120 < gone[0] <= until + 120 + 30 + 1
    assert ep.rate * (gone[0] - ep.created + 60) / 3600 <= cap  # deleted inside the cap
    assert gone[0] < r.hard_end - 600


def test_capped_horizon_counts_the_runs_other_endpoints_and_refuses_when_nothing_is_left(world):
    rate = _reserved_rate(world)
    fake = tsl.FakeSls()
    r = tsb.make(world, tsb.eps12(), fake, spend_cap_usd=rate * 0.3, budget=50.0)
    r.hard_end = r.clock() + 7200
    now = r.clock()
    alone = r.cap_until(now, rate)
    old = serverless.Endpoint("x", "k", ["cpu3c"], 2, 8, rate, rate, now - 600, now, deleted=now)
    r.endpoints["x"] = old
    assert r.cap_until(now, rate) == pytest.approx(alone - (600 + 60))
    r.spend_cap_usd = None
    assert r.cap_until(now, rate) == r.hard_end


class SlowSubmitSls(tsl.FakeSls):
    """Every /run blocks ``block`` seconds of the run clock (an rp.py call near its timeout)."""

    def __init__(self, clock, block=240.0, **kw):
        super().__init__(**kw)
        self.clock, self.block, self.at = clock, block, []
        self.runner = None

    def sls(self, eid, op, job_id=None, body=None, confirm=False):
        if op == "run" and body["input"]["op"] == "episodes":
            self.at.append(self.runner.accrued_upper(self.clock()))
            self.clock.t += self.block
        probe = op == "status" and self.jobs.get(job_id, {}).get("input", {}).get("op") == "probe"
        held, self.running_polls = self.running_polls, (0 if probe else self.running_polls)
        try:
            return super().sls(eid, op, job_id, body, confirm)
        finally:
            self.running_polls = held


def test_accrual_check_runs_before_every_submission(world):
    """Blocking API calls inside one loop iteration must not carry the run past the cap:
    no episode job is submitted once the reserved-rate accrual reached it."""
    from tests.test_runpod_fanout import Clock

    sp = dict(world["sp"], balance_guard_seconds=0)
    clock = Clock()
    fake = SlowSubmitSls(clock, running_polls=10**6)
    rate = _reserved_rate(world, workers=6, vcpu=8)
    cap = rate * 0.25  # 15 min; each submit blocks 4 min
    r = tsb.make(
        world, tsb.eps12(), fake, sp=sp, spend_cap_usd=cap, budget=50.0, workers=6, clock=clock
    )
    fake.runner = r
    assert r.run() == 3
    assert "reserved-rate accrual" in r.stop_reason
    assert fake.at and all(a < cap for a in fake.at)
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["spend_cap"]["tripped"]


class CappedSls(tsl.FakeSls):
    """Only ``capacity`` episode jobs ever run at once; the rest stay IN_QUEUE."""

    def __init__(self, capacity=1, **kw):
        super().__init__(**kw)
        self.capacity = capacity
        self.order = []

    def sls(self, eid, op, job_id=None, body=None, confirm=False):
        probe = op == "status" and self.jobs.get(job_id, {}).get("input", {}).get("op") == "probe"
        held, self.running_polls = self.running_polls, (0 if probe else self.running_polls)
        try:
            out = super().sls(eid, op, job_id, body, confirm)
        finally:
            self.running_polls = held
        if op == "run" and body["input"]["op"] == "episodes":
            self.order.append(out["id"])
        if op == "status" and job_id in self.order:
            open_ = [j for j in self.order if self.jobs[j]["done"] is None]
            if job_id in open_[self.capacity :] and out.get("status") == "IN_PROGRESS":
                self.jobs[job_id]["polls"] -= 1
                return {"id": job_id, "status": "IN_QUEUE"}
        return out


def test_partial_capacity_aborts_instead_of_queueing_to_the_deadline(world):
    sp = dict(world["sp"], balance_guard_seconds=0)
    fake = CappedSls(capacity=1, running_polls=10**6)
    r = tsb.make(world, tsb.eps12(), fake, sp=sp, workers=3, vcpu=4, min_workers=3, budget=3.0)
    assert r.run() == 3
    assert "partial capacity" in r.stop_reason and "fewer than the 3" in r.stop_reason
    assert fake.deleted == ["ep1"]
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["capacity_check"]["verdict"] == "abort"
    assert receipt["capacity_check"]["running"] == 1
    plan = json.loads((r.run_dir / "plan.json").read_text())
    assert plan["min_workers"] == 3
    # full capacity: the check passes and the run completes
    ok = tsb.make(
        world,
        tsb.eps12(),
        tsl.FakeSls(running_polls=40),
        sp=sp,
        workers=3,
        vcpu=4,
        min_workers=3,
        name="b2",
    )
    assert ok.run() == 0
    assert (
        json.loads((ok.run_dir / "receipt.json").read_text())["capacity_check"]["verdict"] == "ok"
    )


def test_an_endpoint_with_fewer_workers_than_the_plan_needs_aborts_at_once(world):
    fake = tsl.FakeSls()
    fake.other = {"id": "otherep", "name": "someone-else", "workersMax": 8}  # 2 of 10 free
    r = tsb.make(world, tsb.eps12(), fake, workers=3, vcpu=4, min_workers=3)
    assert r.run() == 3 and "fewer than the 3" in r.stop_reason
    assert not [j for j in fake.jobs.values() if j["input"]["op"] == "episodes"]


def test_min_workers_for_tier1_on_ten_32_vcpu_workers():
    from research.runpod_fanout import serverless as sls

    job = placeholder((1,))
    fp, sp = jobspec.load_policy(), sls.load_sls_policy()
    plan = sls.sizing_plan(fp, sp, job["episodes"], 15.0, 45.0, ["cpu3c"], None, None, 10, 32)
    ids = jobs.job_unit_ids(job)
    # one wave of 9 jobs: fewer than 9 running workers means two rounds (wall no longer fits)
    n = cli.min_workers_for(
        fp, sp, job["episodes"], plan["choice"], "auto", 45.0, ids, 204, None, True
    )
    assert n == plan["choice"]["jobs"] == 9
    # unforced, the 5x gate is never met on this size, so every worker is needed
    assert (
        cli.min_workers_for(
            fp, sp, job["episodes"], plan["choice"], "auto", 45.0, ids, 204, None, False
        )
        == 10
    )
    # the spend cap: the accrual counts all 10 workers, so a worker count whose tail-aware
    # endpoint life outlasts what the cap buys is not enough either
    money = cli.spend_plan(
        10.0,
        {"spent_usd": 0.0, "runs": [], "problems": [], "tripped": []},
        plan["choice"],
        {"endpoint_life_minutes_p90": 0.0},
        fp,
        sp,
    )
    cap_min = money["cap_buys_endpoint_minutes"]
    life = {
        k: jobs.speed_check(
            ids,
            sls.wall_estimate(sp, sls.plan_batches(fp, sp, job["episodes"], 16, k, None), 16, k)
            / 60.0,
            204,
            None,
            float(sp["cold_start_seconds_est"]),
        )["endpoint_life_minutes_p90"]
        for k in (9, 10)
    }
    assert life[9] <= cap_min  # tier 1 at 9 workers fits the $10 cap
    args = (fp, sp, job["episodes"], plan["choice"], "auto", 45.0, ids, 204, None, True)
    assert cli.min_workers_for(*args, cap_minutes=cap_min) == 9
    # a cap that 9 running workers would outlast: no partial capacity is accepted (all 10)
    assert cli.min_workers_for(*args, cap_minutes=life[9] - 0.1) == 10


def test_time_box_fit():
    from datetime import datetime, timedelta, timezone

    fp = jobspec.load_policy()
    end = spec.time_box_end()
    assert cli.time_box_fit(45, fp, end - timedelta(hours=2)) is None
    assert "time box" in cli.time_box_fit(45, fp, end - timedelta(minutes=40))
    assert cli.time_box_fit(45, fp, datetime(2026, 10, 5, tzinfo=timezone.utc)) is None


def test_reference_driver_is_the_one_that_wrote_real_ref_v1():
    """research/frp_v3_phaser_rp/ref_units.py is byte-identical to the driver that wrote the
    real-unit reference (real-ref-v1/reference.json: 'evaluate._run_shard_body per-unit path')."""
    data = (REPO / "research" / "frp_v3_phaser_rp" / "ref_units.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == (
        "aa90e9c624ae9dee3f60af954a9c0ff5126c8655ca286d1b04ccc0499c62ecca"
    )


def test_export_of_tier2_needs_the_explicit_flag(tmp_path):
    out = tmp_path / "j.json"
    assert cli.main(["export", "--tiers", "1,2", "--job-id", "x", "--out", str(out)]) == 2
    assert not out.exists()
