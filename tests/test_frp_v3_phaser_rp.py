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
from typing import Any, Dict

import pytest

from research.frp_v3_20261005 import analysis, common, evaluate, ratify, spec
from research.frp_v3_phaser_rp import cli, intake, jobs, pin, proof, unit_episode
from research.runpod_fanout import jobspec, platform_rule, runner, serverless, sls_handler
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


def test_speed_rule_needs_5x_end_to_end():
    ids = jobs.job_unit_ids(placeholder((1,)))
    ok = jobs.speed_check(ids, 21.9, seeded=True)
    assert ok["ok"] and 7.0 < ok["speed_up"] < 8.0 and ok["threshold"] == 5.0
    slow = jobs.speed_check(ids, 41.2, seeded=False)  # two waves (10 x 16 vCPU) + seeding
    assert not slow["ok"] and slow["speed_up"] < 5.0
    assert jobs.speed_check(ids, None, True)["ok"] is False


def test_projection_recommends_ten_32_vcpu_cpu3c_workers_for_tier1():
    out = cli.projection([1], 15.0, 45.0, None)
    rows = {(r["workers"], r["vcpu_per_worker"], tuple(r["flavors"])): r for r in out["configs"]}
    both = rows[(10, 32, ("cpu5c", "cpu3c"))]
    assert "hourly cap" in both["refused"]  # 10 x 32 x $0.042 x 1.25 > $15/hr policy cap
    c3 = rows[(10, 32, ("cpu3c",))]
    assert c3["refused"] == [] and c3["jobs"] <= 10 and c3["parallel_episodes"] == 160
    assert c3["speed"]["ok"] and c3["worst_case_reserved_usd"] <= 15.0
    assert "max wall" in rows[(10, 16, ("cpu3c",))]["refused"]  # two waves
    assert out["recommended"]["flavors"] == ["cpu3c"] and out["units"] == 138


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
    assert len(pin.training_entries([1, 2], root, art)) == 10
    raw = json.loads(jobspec.ALLOWLIST_PATH.read_text())
    new = pin.merged_allowlist(raw, entries)
    assert pin.merged_allowlist(new, entries) == new  # idempotent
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
    report = intake.intake(job_path, [tmp_path / "run1"], tmp_path / "out")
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
        "heroes": {f"{h}|s{s}": {"path": p, "sha256": sha} for (h, s), (p, sha) in heroes.items()},
        "ratification": record,
    }
    jobs.write_create_only(jobs.sidecar_path(job_path), jobs.json_bytes(side))
    recs = _synthetic(job, {spec.CELL_PRIMARY: 40.0})
    _write_run(tmp_path / "run", job, recs)
    report = intake.intake(
        job_path,
        [tmp_path / "run"],
        tmp_path / "out",
        train_root=train,
        ratification_root=ratif_root,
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
    # a KILL is decided just as literally (the rule is frp-v3's, unchanged)
    recs = _synthetic(job, {spec.CELL_PRIMARY: 2.0}, rng_seed=1)
    _write_run(tmp_path / "run-k", job, recs)
    intake.intake(
        job_path,
        [tmp_path / "run-k"],
        tmp_path / "out-k",
        train_root=train,
        ratification_root=ratif_root,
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
        spend_cap_usd=10.0,
        confirm=True,
        run_dir=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_plan_applies_the_5x_rule_to_the_runner_plan(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path))  # registry + ledger in tmp
    cand = side["heroes"][f"{spec.CELL_PRIMARY}|s10"]["sha256"]
    allow = dict(jobspec.load_allowlist())
    allow[cand] = {"path": "cand.pth", "root": "artifacts_root", "sha256": cand}
    res = cli.plan_and_speed(_ns(), job, allow, rp=tsl.FakeSls(), fp=fp)
    assert res["choice_ok"] and res["runner_plan"]["commit_problems"] == []
    assert res["runner_plan"]["seeding"]["ready"] is False  # nothing seeded in this registry
    speed = res["speed"]
    # a tiny smoke plan: the cold start dominates, so RunPod is not 5x faster than the Mac
    assert speed["cloud_seeding_minutes"] == 8.0 and not speed["ok"]
    assert "runpod-5x-rule" in cli.verdict(res, force=False)
    assert cli.verdict(res, force=True) is None


def test_run_refuses_without_confirm_spend_cap_or_5x(tmp_path, monkeypatch):
    job_path, job, side = _smoke_job(tmp_path, monkeypatch)
    assert cli.cmd_run(_ns(job=job_path, confirm=False)) == 2
    assert cli.cmd_run(_ns(job=job_path, spend_cap_usd=0)) == 2
    monkeypatch.setattr(cli, "load_checked_job", lambda path: (job, side, jobspec.load_allowlist()))
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": job["repo_commit"], "clean": True, "dirty_paths": []},
    )
    slow = {
        "choice_ok": True,
        "choice": {"workers": 10},
        "runner_plan": {"commit_problems": []},
        "speed": {"ok": False, "speed_up": 3.1},
    }
    monkeypatch.setattr(cli, "plan_and_speed", lambda a, j, allow: slow)
    called = []
    from research.runpod_fanout import serverless as sls

    monkeypatch.setattr(
        sls, "run_serverless", lambda ns, j, fp, allow, run_dir: called.append((ns, run_dir)) or 0
    )
    assert cli.cmd_run(_ns(job=job_path)) == 2 and not called
    assert cli.cmd_run(_ns(job=job_path, force_below_5x=True, run_dir=tmp_path / "rd")) == 0
    ns, run_dir = called[0]
    assert ns.spend_cap_usd == 10.0 and ns.workers == 10 and ns.vcpu_per_worker == 32
    assert ns.flavor == "cpu3c" and run_dir == tmp_path / "rd"
    monkeypatch.setattr(
        jobs,
        "checkout_state",
        lambda repo=None: {"commit": "e" * 40, "clean": True, "dirty_paths": []},
    )
    assert cli.cmd_run(_ns(job=job_path, force_below_5x=True)) == 2  # HEAD is not the job commit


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
