"""Study-level intake (research.runpod_fanout.intake): per-world selection, exact job coverage
and the current-runner canary. Pure local files; no network, no RunPod."""

from __future__ import annotations

import json
import socket

import pytest

from research.runpod_fanout import intake, jobspec, runner
from research.runpod_fanout.rp_client import RpClient
from tests import test_runpod_fanout as tfo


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


def the_job(job_id="study-a"):
    eps = [
        tfo.ep(a, mix=m, seed=s, index=i)
        for m in ("frozen", "mixed")
        for a in "AB"
        for i, s in enumerate((21, 22))
    ]
    return tfo.job(eps, job_id=job_id, repo_commit="c" * 40)


def new_stamp(cpu="AMD EPYC 7352 24-Core Processor", **over):
    p = {
        "platform_id": f"linux-x86_64|py3.12.15|torch-2.9.1+cpu|cpu-{cpu}",
        "cpu_model": cpu,
        "backend": "serverless",
        "worker_id": "w1",
        "isa_flags": ["avx", "avx2", "fma"],
        "mkl_cbwr": "COMPATIBLE",
        "torch_threads": 2,
        "numerics_env": runner.numerics_env(jobspec.load_policy()),
    }
    p.update(over)
    return p


def put(run, job, ep, mass=1.0, platform=None, job_id=None):
    key = jobspec.episode_key(ep)
    entry = {k: ep[k] for k in intake.PAIRING_FIELDS}
    entry.update(
        {
            "wall_seconds": 3.0,
            "record": {"mass_integral": mass},
            "platform": platform or new_stamp(),
            "fanout": {
                "job_id": job_id or job["job_id"],
                "episode_key": key,
                "repo_commit": job["repo_commit"],
                "spec_sha256": runner.spec_sha256(ep),
            },
        }
    )
    dest = run / "records" / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(entry, sort_keys=True))
    return key


def test_exact_coverage_across_dirs_and_remainder_job_ids(tmp_path, capsys):
    job = the_job()
    old = new_stamp("AMD EPYC 9655P", backend=None, numerics_env=None, mkl_cbwr=None)
    for ep in job["episodes"][:4]:  # frozen worlds 21, 22 on the old platform
        put(tmp_path / "base", job, ep, platform=old)
    for ep in job["episodes"][4:]:  # mixed worlds from a remainder job
        put(tmp_path / "rem", job, ep, job_id="study-a-r1")
    (tmp_path / "base" / "records" / ".tmp.json").write_text("{")  # dot files skipped
    entries = intake.load([tmp_path / "base", tmp_path / "rem"])
    cov = intake.job_coverage(job, entries)
    assert cov["exact"] and cov["units_complete"] == 4
    assert cov["record_job_ids"] == ["study-a", "study-a-r1"]
    jpath = tmp_path / "job.json"
    jpath.write_text(json.dumps(job))
    assert intake.main([str(jpath), str(tmp_path / "base"), str(tmp_path / "rem")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["units"] == 4 and len(out["units_by_platform_id"]) == 2
    # one dir alone: not exact (exit 1), the missing units are named
    assert intake.main([str(jpath), str(tmp_path / "base")]) == 1
    cov = json.loads(capsys.readouterr().out)["coverage"]
    assert (cov["missing"], cov["missing_units"], cov["partial_units"]) == (4, 2, [])
    # a wrapper filter that the job does not have is refused
    with pytest.raises(intake.IntakeError, match="no episodes"):
        intake.job_coverage(job, entries, ["apex-veto-v8-refbank-v1"])


def test_refusals_exit_2(tmp_path, capsys):
    job = the_job()
    jpath = tmp_path / "job.json"
    jpath.write_text(json.dumps(job))
    a21, b21 = job["episodes"][0], job["episodes"][2]
    assert (a21["arm"], b21["arm"], a21["world_seed"], b21["world_seed"]) == ("A", "B", 21, 21)
    # one world split across two platforms
    put(tmp_path / "x", job, a21, platform=new_stamp("cpu-x"))
    put(tmp_path / "y", job, b21, platform=new_stamp("cpu-y"))
    assert intake.main([str(jpath), str(tmp_path / "x"), str(tmp_path / "y")]) == 2
    assert "per-world platform rule" in capsys.readouterr().err
    # a duplicate that differs
    put(tmp_path / "z", job, a21, mass=2.0, platform=new_stamp("cpu-x"))
    assert intake.main([str(jpath), str(tmp_path / "x"), str(tmp_path / "z")]) == 2
    assert "differs" in capsys.readouterr().err
    # a record of another spec (the job's episode with another roster) and an extra key
    other = dict(a21, roster_member_sha256s=list(reversed(a21["roster_member_sha256s"])))
    put(tmp_path / "w", job, other)
    assert intake.main([str(jpath), str(tmp_path / "w")]) == 2
    foreign = json.loads(capsys.readouterr().out)["coverage"]["foreign"]
    assert "spec_sha256" in foreign[0] and "roster_member_sha256s" in foreign[0]
    put(tmp_path / "v", job, tfo.ep("A", mix="frozen", seed=99, index=9))
    assert intake.main([str(jpath), str(tmp_path / "v")]) == 2
    assert json.loads(capsys.readouterr().out)["coverage"]["extra_count"] == 1
    with pytest.raises(intake.IntakeError, match="no records/"):
        intake.load([tmp_path / "nothing"])


def test_canary_stamps_and_min_units(tmp_path, capsys):
    job = the_job()
    jpath = tmp_path / "job.json"
    jpath.write_text(json.dumps(job))
    run = tmp_path / "sls-run1"
    for ep in job["episodes"][:4]:
        put(run, job, ep)
    put(run, job, job["episodes"][4])  # mixed|21: arm A published, B not yet (live run)
    rep, _ = intake.canary(job, [run], jobspec.load_policy(), min_units=2)
    assert rep["ok"] and rep["units_complete"] == 2 and rep["partial_units_now"] == 1
    assert rep["workers_seen"] == 1
    assert intake.main([str(jpath), str(run), "--canary", "--min-units", "3"]) == 1
    assert "complete units < --min-units 3" in json.loads(capsys.readouterr().out)["problems"][0]
    bad = put(
        tmp_path / "bad",
        job,
        job["episodes"][0],
        platform=new_stamp(torch_threads=4, isa_flags=[], mkl_cbwr=None, backend="pods"),
    )
    probs = intake.stamp_problems(
        intake.read_dir(tmp_path / "bad"), jobspec.load_policy(), "serverless"
    )
    assert len(probs) == 1 and probs[0].startswith(bad)
    for why in ("isa_flags", "backend 'pods'", "MKL_CBWR=None", "torch_threads 4"):
        assert why in probs[0]
