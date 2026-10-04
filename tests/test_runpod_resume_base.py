"""Resuming / merging an OLD-runner run dir under the per-world rule (no network, no RunPod).

The old pod runner (one CPU model per run, per-episode records, no MKL_CBWR) leaves partial
world units when it stops. These tests run the real ServerlessRunner against the fake
endpoint of tests/test_runpod_serverless.py and show: ``--resume-from`` consumes the old dir
(complete units skipped), but a partial unit's old record is a duplicate reference, so a
cross-platform re-run that differs aborts the whole run; the resume base / remainder job of
``research.runpod_fanout.resume_base`` avoid that and merge per world.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

import pytest

from research.runpod_fanout import (
    intake,
    jobspec,
    platform_rule,
    resume_base,
    runner,
    serverless,
)
from research.runpod_fanout.rp_client import RpClient
from tests import test_runpod_fanout as tfo
from tests import test_runpod_serverless as tsl

OLD_PID = (
    "linux-x86_64|py3.12.15|torch-2.9.1+cpu|numpy-1.26.4|isa_cap-none|"
    "cpu-AMD EPYC 9655P 96-Core Processor"
)
K = tsl.K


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


world = tsl.world  # the fake volume / endpoint fixture


def sls_job(w, episodes, job_id="unit-job"):
    """The job make_sls_runner builds (same fields), with a chosen id."""
    j = tfo.job(episodes, repo_commit=w["commit"], checkpoints=[w["hero"]], job_id=job_id)
    for e in j["episodes"]:
        e["roster_member_sha256s"] = [w["hero"], tfo.RANDOM, tfo.GREEDY, tfo.RANDOM, tfo.GREEDY]
    return j


def sls_runner(w, j, fake, name, **kw):
    clock = tfo.Clock()
    return serverless.ServerlessRunner(
        j,
        w["fp"],
        w["allow"],
        w["tmp"] / "runs" / name,
        sls_policy=w["sp"],
        sizing={"workers": 2, "vcpu_per_worker": 4},
        flavors=["cpu5c", "cpu3c"],
        registry=w["reg"],
        rp=fake,
        budget=3.0,
        confirm=True,
        repo=w["repo"],
        clock=clock,
        sleep=clock.sleep,
        spawn_watchdog=lambda r: None,
        preflight_fn=lambda: [],
        probe_workers=2,
        **kw,
    )


def old_record(j, e, mass):
    """A record in the OLD runner's format (platform stamp without isa flags/numerics)."""
    key = jobspec.episode_key(e)
    entry = {k: e[k] for k in ("arm", "mix", "world_seed", "world_index", "roster_member_sha256s")}
    entry.update(
        {
            "wall_seconds": 81.5,
            "record": {"mass_integral": mass, "probes": {"x": {"apply_seconds_total": 3.0}}},
            "platform": {
                "platform_id": OLD_PID,
                "cpu_model": "AMD EPYC 9655P 96-Core Processor",
                "mkl_cbwr": None,
                "provider": "runpod:cpu3c",
                "torch_threads": 2,
            },
            "fanout": {
                "schema": "runpod-fanout-record/v1",
                "job_id": j["job_id"],
                "episode_key": key,
                "repo_commit": j["repo_commit"],
                "wrapper": e["wrapper"],
                "horizon": e["horizon"],
                "engine": e["engine"],
                "spec_sha256": runner.spec_sha256(e),
            },
        }
    )
    return key, (json.dumps(entry, sort_keys=True, indent=2) + "\n").encode()


def make_old_run(w, j, keys_and_mass, name="runpod-old", receipt=True):
    d = w["tmp"] / "artifacts" / "runpod-fanout" / j["job_id"] / name
    (d / "records").mkdir(parents=True)
    (d / "job.json").write_text(json.dumps(j, indent=1, sort_keys=True))
    eps = {jobspec.episode_key(e): e for e in j["episodes"]}
    for key, mass in keys_and_mass.items():
        k, data = old_record(j, eps[key], mass)
        p = d / "records" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    if receipt:
        (d / "receipt.json").write_text(json.dumps({"exit_code": 4, "job_id": j["job_id"]}))
    return d


def stub_mass(seed):
    return 1.0 + seed % 7  # what the test episode stub writes


def old_world_split(w):
    """Old run: worlds 11 and 12 complete, world 13 PARTIAL (arm A only) and its A record
    differs from a re-run (a near-tie flipped on the old CPU model)."""
    j = sls_job(w, tsl.eps6())
    have = {K + f"{arm}-scripted-{seed}.json": stub_mass(seed) for arm in "AB" for seed in (11, 12)}
    have[K + "A-scripted-13.json"] = stub_mass(13) + 1.0
    return j, make_old_run(w, j, have)


def test_resume_from_old_runner_dir_skips_complete_worlds_but_partial_divergence_aborts(world):
    j, old = old_world_split(world)
    fake = tsl.FakeSls(models=[tsl.OTHER])
    r = sls_runner(world, j, fake, "sls-direct", resume_from=[old])
    # the old dir IS consumable: same job.json, old platform stamp, complete units skipped
    assert r.resume_info["units_already_complete"] == 2
    assert r.order == [K + "A-scripted-13.json", K + "B-scripted-13.json"]
    # ... but the partial world's old A record is a duplicate reference for the re-run
    assert r.run() == 3
    assert "DIVERGENT duplicate" in r.stop_reason and "A-scripted-13" in r.stop_reason
    assert fake.endpoints == {}  # torn down
    assert runner.load_records(r.run_dir) == {}  # nothing of world 13 was published
    # merging the raw old dir with a fresh copy of world 13 is refused the same way
    r2 = sls_runner(world, sls_job(world, tsl.eps6()[2::3]), tsl.FakeSls(), "sls-w13")
    assert r2.run() == 0
    with pytest.raises(runner.Abort, match="differs"):
        runner.merge_runs([old, r2.run_dir], world["tmp"] / "m-raw")


def test_resume_base_drops_partial_worlds_then_resume_and_merge_per_world(world):
    j, old = old_world_split(world)
    before = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
    base = world["tmp"] / "base"
    scanned = resume_base.scan(old)
    manifest = resume_base.write_base(scanned, base)
    assert {p: p.read_bytes() for p in old.rglob("*") if p.is_file()} == before  # read-only
    assert (base / "job.json").read_bytes() == (old / "job.json").read_bytes()
    assert manifest["units_complete"] == 2 and manifest["keys_kept"] == 4
    dropped = manifest["dropped_units"]
    assert list(dropped) == ["apex-veto-v8-screen-v1|scripted|13"]
    d13 = dropped["apex-veto-v8-screen-v1|scripted|13"]
    assert d13["reason"] == "partial" and d13["missing"] == [K + "B-scripted-13.json"]
    stale = (old / "records" / K / "A-scripted-13.json").read_bytes()
    assert d13["kept_none_of"] == {K + "A-scripted-13.json": hashlib.sha256(stale).hexdigest()}
    assert not (base / "records" / K / "A-scripted-13.json").exists()
    assert manifest["keys_remaining"] == 2 and manifest["units_remaining"] == 1
    for key in runner.load_records(base):  # byte copies
        assert (base / "records" / key).read_bytes() == (old / "records" / key).read_bytes()
    fake = tsl.FakeSls(models=[tsl.OTHER])
    r = sls_runner(world, j, fake, "sls-resume", resume_from=[base])
    assert r.resume_info["units_already_complete"] == 2
    assert r.run() == 0
    new = runner.load_records(r.run_dir)
    assert sorted(new) == [K + "A-scripted-13.json", K + "B-scripted-13.json"]
    # world 13 ran whole on one worker of the new platform; its stale A is nowhere
    assert len({platform_rule.platform_signature(e) for e in new.values()}) == 1
    out = runner.merge_runs([base, r.run_dir], world["tmp"] / "merged")
    assert out["records"] == 6 and out["units"] == 3
    merged = runner.load_records(world["tmp"] / "merged")
    assert platform_rule.check_per_world(merged) == []
    sigs = platform_rule.unit_signatures(merged)
    assert len({next(iter(s)) for s in sigs.values()}) == 2  # mixed platforms across worlds
    assert merged[K + "A-scripted-13.json"]["record"]["mass_integral"] == stub_mass(13)


def test_remainder_job_is_an_identical_spec_subset_and_merges_per_world(world):
    j, old = old_world_split(world)
    scanned = resume_base.scan(old)
    base = world["tmp"] / "base"
    resume_base.write_base(scanned, base)
    rem = resume_base.remainder_job(j, scanned["remaining_keys"], "unit-job-r1", 20, old.name)
    assert rem["job_id"] == "unit-job-r1" and rem["max_wall_minutes"] == 20
    assert rem["repo_commit"] == j["repo_commit"] and rem["checkpoints"] == j["checkpoints"]
    by_key = {jobspec.episode_key(e): e for e in j["episodes"]}
    assert [jobspec.episode_key(e) for e in rem["episodes"]] == scanned["remaining_keys"]
    for e in rem["episodes"]:  # verbatim: spec hashes unchanged
        assert e == by_key[jobspec.episode_key(e)]
        assert runner.spec_sha256(e) == runner.spec_sha256(by_key[jobspec.episode_key(e)])
    r = sls_runner(world, rem, tsl.FakeSls(models=[tsl.OTHER]), "sls-rem")
    assert r.run() == 0
    recs = runner.load_records(r.run_dir)
    assert {e["fanout"]["job_id"] for e in recs.values()} == {"unit-job-r1"}
    out = runner.merge_runs([base, r.run_dir], world["tmp"] / "merged")
    assert out["records"] == 6 and out["units"] == 3
    assert platform_rule.check_per_world(runner.load_records(world["tmp"] / "merged")) == []
    with pytest.raises(jobspec.JobError, match="nothing remains"):
        resume_base.remainder_job(j, [], "unit-job-r2", 20, old.name)


def test_partial_unit_whose_records_span_platforms_is_dropped(world):
    j = sls_job(world, tsl.eps6()[:2] + tsl.eps6()[3:5])  # worlds 11, 12 x arms A, B
    have = {jobspec.episode_key(e): stub_mass(e["world_seed"]) for e in j["episodes"]}
    old = make_old_run(world, j, have)
    p = old / "records" / (K + "B-scripted-12.json")
    entry = json.loads(p.read_text())
    entry["platform"]["platform_id"] = OLD_PID.replace("9655P", "7713")
    p.write_text(json.dumps(entry))
    scanned = resume_base.scan(old)
    assert list(scanned["complete"]) == ["apex-veto-v8-screen-v1|scripted|11"]
    assert scanned["dropped"]["apex-veto-v8-screen-v1|scripted|12"]["reason"] == ("spans platforms")


def test_scan_refuses_records_that_are_not_this_jobs(world):
    j, old = old_world_split(world)
    p = old / "records" / (K + "A-scripted-11.json")
    entry = json.loads(p.read_text())
    entry["fanout"]["spec_sha256"] = "0" * 64
    p.write_text(json.dumps(entry))
    with pytest.raises(jobspec.JobError, match="spec hash"):
        resume_base.scan(old)
    stray = old / "records" / (K + "A-scripted-99.json")
    stray.write_text("{}")
    with pytest.raises(jobspec.JobError, match="not an episode"):
        resume_base.scan(old)


def _valid_old_run(tmp_path, receipt=True):
    """An old run of a job valid against the REAL policy/allow-list (real hero)."""
    eps = [tfo.ep(a, seed=s, index=i) for a in "AB" for i, s in enumerate((11, 12))]
    j = tfo.job(eps, repo_commit="a" * 40)
    w = {"tmp": tmp_path}
    have = {jobspec.episode_key(e): 2.0 for e in eps}
    del have[K + "B-scripted-12.json"]
    return j, make_old_run(w, j, have, receipt=receipt)


def test_cli_refuses_a_live_source_dry_run_writes_nothing_and_outputs_are_create_only(
    tmp_path, capsys
):
    j, old = _valid_old_run(tmp_path, receipt=False)
    base, rem = tmp_path / "base", tmp_path / "jobs" / "rem.json"
    args = [str(old), "--out", str(base)]
    remargs = ["--remainder-job", str(rem), "--job-id", "unit-job-r1", "--max-wall-minutes", "60"]
    assert resume_base.main(args + remargs + ["--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] and dry["units_complete"] == 1 and dry["keys_remaining"] == 2
    assert dry["remainder_job"]["episodes"] == 2 and dry["remainder_job"]["units"] == 1
    assert not base.exists() and not rem.exists()
    assert resume_base.main(args + remargs) == 2  # no receipt: the runner may be live
    assert not base.exists() and not rem.exists()
    assert resume_base.main(args + remargs + ["--allow-no-receipt"]) == 0
    capsys.readouterr()
    got = json.loads(rem.read_text())
    jobspec.validate_job(got, jobspec.load_policy(), jobspec.load_allowlist())
    assert [e["world_seed"] for e in got["episodes"]] == [12, 12]
    assert json.loads((base / "resume_base.json").read_text())["source_receipt"] is False
    with pytest.raises(FileExistsError):
        resume_base.main(args + ["--allow-no-receipt"])
    with pytest.raises(SystemExit):
        resume_base.main(args + ["--job-id", "x-y-z"])  # incomplete remainder options
    assert os.listdir(old / "records")  # source untouched
    assert Path(old / "job.json").read_text() == json.dumps(j, indent=1, sort_keys=True)


def test_new_runner_dir_with_a_partial_unit_resumes_through_a_base_and_intake_is_exact(world):
    """The hand-back's exit-3/4 path: a remainder run that stopped between the keys of one
    unit (publish_unit links them one at a time) leaves a PARTIAL unit in a NEW-format dir;
    a base built from that dir drops it, the resume re-runs it whole, and the study intake
    over (old base, run-1 base, run-2) is exactly the original job on per-world platforms."""
    j, old = old_world_split(world)
    scanned = resume_base.scan(old)
    base_old = world["tmp"] / "base-old"
    resume_base.write_base(scanned, base_old)
    j_ext = sls_job(world, tsl.eps6() + [tfo.ep(a, seed=14, index=3) for a in "AB"])
    rem = resume_base.remainder_job(
        j, scanned["remaining_keys"], "unit-job-r1", 20, old.name
    )  # world 13 only
    # run 1 of the remainder stops early (exit 4: no worker started in time) ...
    r1 = sls_runner(world, rem, tsl.FakeSls(never_start=True), "sls-run1")
    assert r1.run() == 4 and (r1.run_dir / "receipt.json").is_file()
    # ... after publishing ONE key of world 13 (killed between two links); the record is a
    # real new-format record (from a twin job), restamped, whose near-tie went the other way
    twin = sls_runner(
        world, dict(rem, job_id="unit-job-r0"), tsl.FakeSls(models=[tsl.OTHER]), "sls-twin"
    )
    assert twin.run() == 0
    a13 = K + "A-scripted-13.json"
    stale = json.loads((twin.run_dir / "records" / a13).read_text())
    stale["fanout"]["job_id"] = "unit-job-r1"
    stale["record"]["mass_integral"] += 1.0
    crashed = r1.run_dir
    (crashed / "records" / K).mkdir(parents=True)
    (crashed / "records" / a13).write_text(json.dumps(stale, sort_keys=True, indent=2))
    # a RAW resume from that dir makes the stale key a duplicate reference: abort (rc 3)
    raw = sls_runner(
        world, rem, tsl.FakeSls(models=[tsl.MODEL]), "sls-run2-raw", resume_from=[crashed]
    )
    assert raw.run() == 3 and "DIVERGENT duplicate" in raw.stop_reason
    s1 = resume_base.scan(crashed)
    assert s1["summary"]["units_dropped"] == 1 and s1["summary"]["keys_remaining"] == 2
    base1 = world["tmp"] / "base-run1"
    resume_base.write_base(s1, base1)
    assert runner.load_records(base1) == {}
    r2 = sls_runner(world, rem, tsl.FakeSls(models=[tsl.MODEL]), "sls-run2", resume_from=[base1])
    assert r2.resume_info["units_already_complete"] == 0
    assert r2.run() == 0
    dirs = [base_old, base1, r2.run_dir]
    jpath = world["tmp"] / "orig-job.json"
    jpath.write_bytes((old / "job.json").read_bytes())
    entries = intake.load(dirs)
    cov = intake.job_coverage(json.loads(jpath.read_text()), entries)
    assert cov["exact"] and cov["record_job_ids"] == ["unit-job", "unit-job-r1"]
    assert intake.main([str(jpath), *map(str, dirs)]) == 0
    assert intake.main([str(jpath), str(base_old)]) == 1  # the base alone: incomplete
    # the raw crashed dir next to the re-run: its stale A copy is refused, never mixed in
    with pytest.raises(intake.IntakeError, match="differs"):
        intake.load([base_old, crashed, r2.run_dir])
    # the alternative continuation: a CHAINED remainder of run 1 (another job id, any wall
    # cap / size; no --resume-from, so no duplicate references and no ledger "already
    # completed" refusal) is a verbatim subset of the original job too
    rem2 = resume_base.remainder_job(rem, s1["remaining_keys"], "unit-job-r2", 45, crashed.name)
    assert rem2["episodes"] == rem["episodes"] and rem2["max_wall_minutes"] == 45
    r3 = sls_runner(world, rem2, tsl.FakeSls(models=[tsl.MODEL]), "sls-r2-run1")
    assert r3.run() == 0
    chain = [base_old, base1, r3.run_dir]
    cov = intake.job_coverage(json.loads(jpath.read_text()), intake.load(chain))
    assert cov["exact"] and cov["record_job_ids"] == ["unit-job", "unit-job-r2"]
    # a job with one more world: coverage reports the missing unit
    cov = intake.job_coverage(j_ext, entries)
    assert not cov["exact"] and cov["missing_units"] == 1 and cov["missing"] == 2
