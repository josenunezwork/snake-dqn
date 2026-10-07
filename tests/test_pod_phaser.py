"""Tests for the generic Phase R pod path (research/pod_phaser), FRP-v5-H profile (addendum P1);
FRP-v5-S2's profile has its own file (``test_pod_phaser_s2.py``).

No network: every RunPod call goes to a fake; the task agent runs in-process on 127.0.0.1 against
a fake volume directory, its tasks are tiny stub modules from a fake repo archive. Two tests read
the real repository (decision-code byte identity) and skip when git objects are missing."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from research.frp_v5h_20261008 import podenv
from research.pod_phaser import codeid, identity
from research.pod_phaser import lanes as lanes_mod
from research.pod_phaser import podrun, profile, rule4x, stages, task_agent
from research.runpod_fanout import jobspec, serverless
from research.runpod_fanout.rp_client import RpClient, RunPodError

P5 = profile.FRP_V5H
SID = P5.study_id
COMMIT = "ab" * 20
RID = "0123456789abcdef"
REPO = Path(__file__).resolve().parents[1]
CHEAP_PROBE = (
    "import json,sys,numpy,torch;print(json.dumps({'torch':torch.__version__,"
    "'numpy':numpy.__version__,'python':'3.12','prefix':sys.prefix,"
    "'files':{'numpy':numpy.__file__,'torch':torch.__file__}}))"
)
FAKE_RUNTIME = {
    "numpy/__init__.py": "__version__ = '1.26.4'\n",
    "torch/__init__.py": "__version__ = '2.9.1+cpu'\n",
}
# A stand-in for ``evaluate run`` (the real argv): writes the env and a record under --out.
EVAL_STUB = """import json, os, sys
args = sys.argv[1:]
assert args[0] == "run", args
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1, 2)}
here = os.path.dirname(__file__)
cfg = json.load(open(os.path.join(here, "_test_paths.json")))
out = opt["--out"]
os.makedirs(os.path.join(out, "records"))
with open(os.path.join(out, "records", "r.json"), "w") as fh:
    json.dump({"shard": opt["--shard"], "env": {k: v for k, v in os.environ.items()}}, fh)
sys.exit(1 if opt["--shard"] in cfg.get("fail", []) else int(cfg.get("rc", 0)))
"""
IDENTITY_STUB = """import json, os, sys
args = sys.argv[1:]
assert args[0] == "unit", args
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1, 2)}
here = os.path.dirname(__file__)
"""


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


class Clock:
    def __init__(self, t=None):
        self.t = time.time() if t is None else t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s
        time.sleep(0.05)


# ---------------------------------------------------------------- fake volume / agent


def tar_bytes(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in sorted(files.items()):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_volume(tmp, fail=(), rc=0):
    tmp = Path(tmp)
    files = {
        "research/__init__.py": "",
        "research/frp_v5h_20261008/__init__.py": "",
        "research/frp_v5h_20261008/evaluate.py": EVAL_STUB,
        "research/frp_v5h_20261008/_test_paths.json": json.dumps(
            {"fail": [str(f) for f in fail], "rc": rc}
        ),
        "research/pod_phaser/__init__.py": "",
        "research/pod_phaser/identity.py": IDENTITY_STUB,
        "src/__init__.py": "",
        "src/x.py": "X = 1\n",
    }
    blob = tar_bytes(files)
    vol = tmp / "vol" / "rpf"
    (vol / "commits" / COMMIT).mkdir(parents=True)
    (vol / "commits" / COMMIT / "repo.tar.gz").write_bytes(blob)
    rdir = vol / "runtime" / RID
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(rdir / "evenv")], check=True)
    rsp = task_agent.runtime_site_packages(rdir / "evenv")
    for rel, text in FAKE_RUNTIME.items():
        (rsp / rel).parent.mkdir(parents=True, exist_ok=True)
        (rsp / rel).write_text(text)
    (rdir / "READY.json").write_text(json.dumps({"torch": "2.9.1+cpu", "numpy": "1.26.4"}))
    (vol / "ckpt").mkdir()
    ck, mark = b"pool-weights", b"trained-mark"
    ck_sha, mark_sha = hashlib.sha256(ck).hexdigest(), hashlib.sha256(mark).hexdigest()
    (vol / "ckpt" / f"{ck_sha}.pth").write_bytes(ck)
    (vol / "ckpt" / f"{mark_sha}.pth").write_bytes(mark)
    gov = b'{"ratified": true}\n'
    return {
        "tmp": tmp,
        "vol": vol,
        "mac": tmp / "mac",
        "files": files,
        "archive_sha": hashlib.sha256(blob).hexdigest(),
        "ckpt": {"name": "pool.pth", "sha256": ck_sha},
        "mark": {"sha256": mark_sha, "dest": "train/arm-H5/seed-30/checkpoints/u60000.pth"},
        "mark_bytes": mark,
        "gov": gov,
        "gov_sha": hashlib.sha256(gov).hexdigest(),
    }


def make_plan(v, tasks, vcpu=4, name="rpf-frp5h-test--run-1", soft=None, hard=None, **over):
    now = time.time()
    plan = {
        "schema": task_agent.PLAN_SCHEMA,
        "study_id": SID,
        "commit": COMMIT,
        "archive_sha256": v["archive_sha"],
        "runtime_id": RID,
        "checkpoints": [v["ckpt"]],
        "artifact_checkpoints": [v["mark"]],
        "governance": [{"sha256": v["gov_sha"], "dest": f"ratifications/{COMMIT}.json"}],
        "tasks": tasks,
        "vcpu": vcpu,
        "lane": "V5H",
        "platform": "runpod-pod",
        "pod_name": name,
        "created_epoch": int(now),
        "hard_deadline_epoch": hard or now + 3600,
        "soft_deadline_epoch": soft or now + 3000,
        "self_delete_epoch": now + 4000,
        "done_grace_seconds": 900,
    }
    plan.update(over)
    return plan


def make_agent(v, plan, work="work", **kw):
    kw.setdefault(
        "env",
        {
            "RUNPOD_POD_ID": "pod-xyz",
            "RUNPOD_API_KEY": "sk-secret-value",
            "FANOUT_TOKEN": "tok-secret",
            "HOME": "/root",
        },
    )
    kw.setdefault("probe_code", CHEAP_PROBE)
    kw.setdefault("speed_probe_code", None)  # the real probe needs torch (E4 tests pass one)
    return task_agent.Agent(
        plan,
        volume_root=v["vol"],
        work=v["tmp"] / work,
        mac_venv=v["mac"] / "venv",
        mac_artifacts=v["mac"] / "artifacts",
        mac_ckpt_dir=v["mac"] / "saved_snakes",
        **kw,
    )


def eval_task(tid, shard, out, slots=1, timeout=60):
    argv = stages.evaluate_argv(P5, 96, shard, Path(out), "2026-10-08T00:00:00+00:00")
    return {"id": tid, "argv": argv, "slots": slots, "after": [], "timeout_seconds": timeout}


def drive(agent, until=lambda a: a.all_finished_at is not None, timeout=30.0):
    t0 = time.time()
    while not until(agent):
        agent.schedule_once()
        if time.time() - t0 > timeout:
            raise AssertionError(f"agent did not finish: {agent.health()['tasks']}")
        time.sleep(0.05)


def serve(agent):
    server = ThreadingHTTPServer(("127.0.0.1", 0), task_agent.make_handler(agent))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def study_dir(v):
    return v["vol"] / task_agent.VOLUME_STUDIES / SID / "artifacts" / SID


# ---------------------------------------------------------------- allow-list / contract


def test_agent_allow_list_and_profile_contract():
    row = task_agent.STUDIES[SID]
    assert row["env_prefix"] == P5.env_prefix and row["lanes"] == (P5.lane,)
    # the study's own podenv reads exactly the env names the agent sets
    assert podenv.PLATFORM_ENV == f"{P5.env_prefix}PLATFORM"
    assert podenv.STOP_FILE_ENV == f"{P5.env_prefix}STOP_FILE"
    for name in podenv.RECORD_ENVS:
        assert name.startswith(P5.env_prefix)
    assert str(podenv.MAC_ARTIFACTS) == task_agent.MAC_ARTIFACTS
    assert str(podenv.MAC_CHECKPOINT_DIR) == task_agent.MAC_CKPT_DIR
    assert str(podenv.MAC_VENV) == task_agent.MAC_VENV
    assert podenv.NUMERICS_ENV == task_agent.NUMERICS_ENV
    assert str(P5.spec.ARTIFACTS) == task_agent.MAC_ARTIFACTS
    ok = stages.evaluate_argv(P5, 96, 3, Path("/x/shard-3"), "2026-10-08T00:00:00+00:00")
    assert task_agent.validate_argv(ok, SID) == ok
    ident = stages.identity_argv(P5, COMMIT, 2)
    assert task_agent.validate_argv(ident, SID) == ident
    bad = [
        ["-m", "research.frp_v5h_20261008.evaluate", "merge", "--out", "/x"],
        ["-m", "research.frp_v5h_20261008.train_driver", "run"],
        ["-m", "research.pod_phaser.podrun", "launch", "phaser"],
        ["-m", "research.pod_phaser.identity", "compare"],
        ["-c", "import os"],
        ["-m", "research.frp_v5h_20261008.evaluate", "run", "--out", "/x;rm"],
        ["-m", "research.frp_v5h_20261008.evaluate"],
    ]
    for argv in bad:
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_argv(argv, SID)
    with pytest.raises(task_agent.PlanError):
        task_agent.validate_argv(ok, "frp-v4-20261007")


def test_plan_validation_artifact_checkpoints_and_lane(tmp_path):
    v = make_volume(tmp_path)
    task_agent.validate_plan(make_plan(v, []))
    for over in (
        {"lane": "R4"},
        {"study_id": "frp-v4-20261007"},
        {"artifact_checkpoints": [{"sha256": "1" * 64, "dest": "../x.pth"}]},
        {"artifact_checkpoints": [{"sha256": "1" * 64, "dest": "train/x.json"}]},
        {"artifact_checkpoints": [{"sha256": "zz", "dest": "train/x.pth"}]},
        {"artifact_checkpoints": [v["mark"], v["mark"]]},
        {"governance": [{"sha256": v["gov_sha"], "dest": "x.txt"}]},
    ):
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_plan(make_plan(v, [], **over))


# ---------------------------------------------------------------- task agent


def test_agent_setup_marks_governance_tasks_env_and_status(tmp_path):
    v = make_volume(tmp_path, fail=("5",))
    outs = {k: tmp_path / "phaseR" / f"shard-{k}" for k in (4, 5)}
    tasks = [eval_task("shard-4", 4, outs[4]), eval_task("shard-5", 5, outs[5])]
    agent = make_agent(v, make_plan(v, tasks, vcpu=4))
    agent.run_setup()
    assert agent.setup["state"] == "waiting_gov", agent.setup
    man = json.loads((tmp_path / "work" / "tree_manifest.json").read_text())
    assert man["files"] == {
        n: hashlib.sha256(t.encode()).hexdigest() for n, t in v["files"].items()
    }
    assert not os.stat(tmp_path / "work/repo/src/x.py").st_mode & stat.S_IWUSR
    # the runtime: a local copy behind a venv wrapper; numpy / torch import from the copy
    local = tmp_path / "work/runtime-local/site-packages"
    assert agent.setup["steps"]["runtime"]["local_copy"]["dir"] == str(local)
    assert agent.setup["steps"]["runtime"]["versions"]["torch"] == "2.9.1+cpu"
    assert "overlay" not in agent.setup["steps"] and "supervise_probe" not in agent.setup["steps"]
    # saved_snakes copy + the trained mark placed create-only in the study tree on the volume
    assert (v["mac"] / "saved_snakes" / "pool.pth").read_bytes() == b"pool-weights"
    art = v["vol"] / "pod-phaser" / SID / "artifacts"
    assert os.readlink(v["mac"] / "artifacts") == str(art)
    assert (study_dir(v) / v["mark"]["dest"]).read_bytes() == v["mark_bytes"]
    assert agent.setup["steps"]["artifact_checkpoints"] == [
        {"dest": v["mark"]["dest"], "status": "copied"}
    ]
    agent.schedule_once()
    assert all(t["state"] == "pending" for t in agent.tasks.values())  # waiting governance
    assert agent.place_gov("1" * 64, b"x")[0] == 403
    assert agent.place_gov(v["gov_sha"], b"tampered")[0] == 400
    code, body = agent.place_gov(v["gov_sha"], v["gov"])
    assert code == 200 and body["status"] == "written" and agent.setup["state"] == "ready"
    drive(agent)
    states = {i: t["state"] for i, t in agent.tasks.items()}
    assert states == {"shard-4": "ok", "shard-5": "failed"}
    rec = json.loads((outs[4] / "records" / "r.json").read_text())
    env = rec["env"]
    assert not [k for k in env if k.startswith(("FANOUT_TOKEN", "RUNPOD"))]
    assert "sk-secret-value" not in json.dumps(env) and "tok-secret" not in json.dumps(env)
    assert env["FRP_V5H_PLATFORM"] == "runpod-pod" and env["FRP_V5H_POD_ID"] == "pod-xyz"
    assert env["FRP_V5H_TASK_ID"] == "shard-4" and env["FRP_V5H_LANE"] == "V5H"
    assert env["FRP_V5H_COMMIT"] == COMMIT and env["FRP_V5H_SLOT_POOL"] == "2"
    assert env["PYTHONPATH"] == str(tmp_path / "work/repo")
    assert all(env[k] == val for k, val in podenv.NUMERICS_ENV.items())
    assert not [k for k in env if k.startswith("FRP_V4_")]
    # the study's own podenv accepts the agent's tree and env
    assert podenv.tree_problems(tmp_path / "work/repo", env) == []
    assert podenv.cloud_guard_state(env)["ok"] is True
    assert podenv.on_cloud(env)
    status = json.loads((study_dir(v) / "pods" / agent.pod_name / "status.json").read_text())
    assert status["study_id"] == SID
    assert status["plan_created_epoch"] == agent.plan["created_epoch"]
    assert {t["id"]: t["state"] for t in status["tasks"]} == states
    # a second pod: the trained mark is identical (fine), a different one fails closed
    again = make_agent(v, make_plan(v, [], name="rpf-frp5h-test--run-2"), work="w2")
    again.run_setup()
    assert again.setup["steps"]["artifact_checkpoints"][0]["status"] == "identical"
    assert again.setup["state"] == "ready"
    (study_dir(v) / v["mark"]["dest"]).chmod(0o644)
    (study_dir(v) / v["mark"]["dest"]).write_bytes(b"other")
    bad = make_agent(v, make_plan(v, [], name="rpf-frp5h-test--run-3"), work="w3")
    bad.run_setup()
    assert bad.setup["state"] == "failed" and "other content" in bad.setup["error"]


def test_agent_setup_fails_closed_and_symlinked_destinations(tmp_path):
    v = make_volume(tmp_path)
    a1 = make_agent(v, make_plan(v, [], archive_sha256="2" * 64))
    a1.run_setup()
    assert a1.setup["state"] == "failed" and "archive sha256" in a1.setup["error"]
    v2 = make_volume(tmp_path / "v2")
    (v2["vol"] / "ckpt" / f"{v2['mark']['sha256']}.pth").write_bytes(b"corrupt")
    a2 = make_agent(v2, make_plan(v2, []))
    a2.run_setup()
    assert a2.setup["state"] == "failed" and "mismatch" in a2.setup["error"]
    v3 = make_volume(tmp_path / "v3")
    (v3["vol"] / "runtime" / RID / "READY.json").write_text(
        json.dumps({"torch": "2.9.1+cpu", "numpy": "2.0.0"})
    )
    a3 = make_agent(v3, make_plan(v3, []))
    a3.run_setup()
    assert a3.setup["state"] == "failed" and "numpy" in a3.setup["error"]
    # a probe that imports torch from anywhere but the local runtime copy fails closed
    v4 = make_volume(tmp_path / "v4")
    evil = CHEAP_PROBE.replace("'torch':torch.__file__", "'torch':'/elsewhere/torch.py'")
    a4 = make_agent(v4, make_plan(v4, []), probe_code=evil)
    a4.run_setup()
    assert a4.setup["state"] == "failed" and "local runtime" in a4.setup["error"]
    # governance into a symlinked study directory is refused
    v5 = make_volume(tmp_path / "v5")
    plan = make_plan(v5, [], governance=[{"sha256": v5["gov_sha"], "dest": "lnk/x.json"}])
    a5 = make_agent(v5, plan)
    a5.run_setup()
    (study_dir(v5) / "lnk").symlink_to(tmp_path)
    code, body = a5.place_gov(v5["gov_sha"], v5["gov"])
    assert code == 409 and "symlink" in body["error"] and not (tmp_path / "x.json").exists()


def test_agent_stop_flag_deadline_kill_and_self_delete(tmp_path):
    v = make_volume(tmp_path)
    clock = Clock()
    deletes = []
    sleeper = {
        "id": "shard-0",
        "argv": stages.evaluate_argv(P5, 96, 0, tmp_path / "s0", "2026-10-08T00:00:00+00:00"),
        "slots": 1,
        "after": [],
        "timeout_seconds": 60,
    }
    plan = make_plan(v, [sleeper], vcpu=2, hard=clock() + 600, soft=clock() + 500)
    agent = make_agent(v, plan, clock=clock, self_delete_fn=lambda: deletes.append(clock()))
    agent.run_setup()
    agent.raise_stop("balance stop")
    marker = json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())
    assert marker["reason"] == "stop flag: balance stop"
    agent.place_gov(v["gov_sha"], v["gov"])
    agent.schedule_once()
    assert agent.tasks["shard-0"]["state"] == "not-started-stop" and agent.all_finished_at
    assert podenv.cloud_guard_state(agent.task_env())["ok"] is False
    agent.hold(1000)
    clock.t += 950
    assert agent.reaper_once() is None and deletes == []
    clock.t += 100
    assert agent.reaper_once() == "done grace" and len(deletes) == 1
    a2 = make_agent(
        v,
        make_plan(v, [], self_delete_epoch=clock() + 10),
        work="w2",
        clock=clock,
        self_delete_fn=lambda: deletes.append("epoch"),
    )
    clock.t += 11
    assert a2.reaper_once() == "self-delete epoch" and deletes[-1] == "epoch"


def test_agent_http_auth_index_tar_and_pull(tmp_path):
    v = make_volume(tmp_path)
    token = "tok-123"
    agent = make_agent(v, make_plan(v, []), token_sha=hashlib.sha256(token.encode()).hexdigest())
    agent.run_setup()
    server, url = serve(agent)
    try:
        with pytest.raises(Exception) as exc:
            podrun.StudyAgentClient(url, "wrong").get_json("/health")
        assert getattr(exc.value, "code", None) == 403
        c = podrun.StudyAgentClient(url, token)
        assert c.put_bytes(f"/in/gov/{v['gov_sha']}", v["gov"])["status"] == "written"
        study = study_dir(v)
        (study / "phaseR/run-v1/shard-3/records").mkdir(parents=True)
        (study / "phaseR/run-v1/shard-3/records/a.json").write_text("{}")
        (tmp_path / "outside.txt").write_text("secret")
        (study / "phaseR/run-v1/shard-3/leak.txt").symlink_to(tmp_path / "outside.txt")
        out = podrun.pull_subtree(c, "phaseR/run-v1/shard-3", tmp_path / "dest")
        assert out["ok"] and out["files"] == 1
        assert not (tmp_path / "dest/phaseR/run-v1/shard-3/leak.txt").exists()
        for bad in ("..", "phaseR/../..", "/etc"):
            with pytest.raises(Exception) as exc:
                c.get_json("/index?rel=" + bad.replace("/", "%2F"))
            assert getattr(exc.value, "code", None) == 400
        with pytest.raises(Exception) as exc:
            c.put_bytes("/in/repo.tar.gz", b"x")
        assert getattr(exc.value, "code", None) == 403
    finally:
        server.shutdown()


# ---------------------------------------------------------------- stages


def test_stage_catalogue_blocks_deadlines_and_claims():
    names = stages.all_stage_names(P5)
    assert names[0] == "identity" and names[-1] == "fetch" and len(names) == 2 + 96 // 4
    st = stages.stage(P5, "phaser-32-47", created=1_800_000_000)
    assert st.shards == tuple(range(32, 48)) and st.vcpu_prefs == (32,)
    assert st.max_runtime_seconds == 5400
    t = st.tasks[0]
    assert t["argv"][:3] == ["-m", "research.frp_v5h_20261008.evaluate", "run"]
    assert t["argv"][t["argv"].index("--shards") + 1] == "96"
    assert t["argv"][t["argv"].index("--tiers") + 1] == "1"
    deadline = t["argv"][t["argv"].index("--deadline-utc") + 1]
    assert deadline == stages.iso_utc(1_800_000_000 + 5400 - 600)  # create + 80 min (P1 E1)
    out = t["argv"][t["argv"].index("--out") + 1]
    assert out == str(P5.spec.PHASE_R_ROOT / "run-v1" / "shard-32")
    assert t["output"] == "phaseR/run-v1/shard-32"
    assert st.claims()["once"][0] == "phaser/shard-32/attempt-1"
    small = stages.stage(P5, "phaser-4-7")
    assert small.vcpu_prefs == (8, 16)
    rec = stages.stage(P5, "phaser-4-7", attempt=2, only=[5])
    assert rec.shards == (5,) and rec.tasks[0]["output"] == "phaseR/run-v1/shard-5.recovery-1"
    with pytest.raises(stages.StageError):
        stages.stage(P5, "phaser-4-7", attempt=3)  # at most 2 pod attempts per shard
    for bad in ("phaser-3-6", "phaser-96-99", "train-h5-s30", "fidelity", "phaser-0-15-strict"):
        with pytest.raises(stages.StageError):
            stages.stage(P5, bad)
    ident = stages.stage(P5, "identity", commit=COMMIT)
    assert len(ident.tasks) == 6 and ident.vcpu_prefs == (16, 32)
    assert ident.tasks[2]["argv"][-4:] == ["--index", "2", "--side", "pod"]
    assert ident.tasks[2]["output"] == f"pods/identity/{COMMIT[:12]}/pod/unit-2"
    assert stages.stage(P5, "identity", commit=COMMIT, only=[1, 4]).vcpu_prefs == (8, 16)
    with pytest.raises(stages.StageError):
        stages.stage(P5, "identity")
    plan = stages.build_plan(
        P5,
        st,
        commit=COMMIT,
        archive_sha256="1" * 64,
        runtime_id=RID,
        checkpoints=[{"name": "a.pth", "sha256": "2" * 64}],
        artifact_checkpoints=[{"sha256": "3" * 64, "dest": "train/x.pth"}],
        governance=[{"sha256": "4" * 64, "dest": f"ratifications/{COMMIT}.json"}],
        vcpu=32,
        pod_name="rpf-frp5h-phaser-32-47-abababab--run-1",
        created=1_800_000_000,
    )
    assert plan["self_delete_epoch"] == 1_800_000_000 + 5400 + 300
    assert st.worst_case_usd(0.96) == pytest.approx(1.02 * 0.96 * (5400 + 360) / 3600, abs=1e-4)


def test_phase_r_shards_are_world_groups_on_one_pod():
    """96 shards = the 96 tier-1 world groups; every paired episode of a world is in one shard."""
    ev = P5.mod("evaluate")
    units = ev.select_tiers(ev.build_units(), [1])
    split = ev.shard_units(units, 96)
    groups = [{u.group for u in rows} for rows in split]
    assert all(len(g) == 1 for g in groups) and len(set().union(*groups)) == 96
    costs = sorted(sum(u.cost() for u in rows) for rows in split)
    assert costs[0] == 240_000 and costs[-1] == 340_000
    assert ev.plan_digest(ev.build_units()) == (
        "6704b0b8a8fc44266c2fc43cdabf73bb9f676be70a7f4b850dfc98ab75adafc4"
    )


# ---------------------------------------------------------------- lanes


def test_lane_reservation_attribution_and_balance_stop(tmp_path):
    clock = Clock(1_800_000_000.0)
    others = {"usd": 0.0}
    lanes = lanes_mod.Lanes(  # the original P1 $10 lane (stop = cap); E3 has its own test
        P5, tmp_path / "ledger.json", cap=10.0, clock=clock, others_fn=lambda s, n: others["usd"]
    )
    assert lanes.set_baseline(50.0, "before seeding")
    until = clock() + 5400 + 300
    res = lanes_mod.reservation(0.96, clock(), until)
    for i in range(6):
        assert lanes.reserve("phaser", f"p{i}", 0.96, until, 50.0, claims=None) is None
    assert lanes.totals(lanes.read())["committed_usd"] == pytest.approx(6 * res, abs=1e-4)
    why = lanes.reserve("phaser", "p6", 0.96, until, 50.0)
    assert why and "cap" in why  # the 7th worst case does not fit $10
    for i in range(6):
        lanes.release(f"p{i}", deleted=clock() + 600)
    # a balance drop explained by another study (frp4-) is not ours; an unexplained one is
    others["usd"] = 5.0
    assert lanes.balance_stops(38.0) == []  # 12 drop - 5 others = 7 <= 10
    others["usd"] = 1.0
    tripped = lanes.balance_stops(38.0)  # 12 - 1 = 11 > 10
    assert tripped and "attributed drop 11.000" in tripped[0]["reason"]
    lanes.mark_stopped(tripped[0]["reason"])
    assert "stopped" in lanes.reserve("phaser", "q", 0.24, until, 38.0)
    assert lanes.review("owner looked") is True and lanes.stopped() is None
    # a top-up locks launches until a rebaseline
    assert "top-up" in lanes.reserve("phaser", "q2", 0.24, until, 60.0)
    lanes.rebaseline(60.0, "user top-up note")
    assert lanes.reserve("phaser", "q3", 0.24, until, 60.0) is None


def test_lane_claims_once_and_reconcile(tmp_path):
    clock = Clock(1_800_000_000.0)
    lanes = lanes_mod.Lanes(P5, tmp_path / "ledger.json", clock=clock)
    st = stages.stage(P5, "phaser-0-3")
    until = clock() + 6000
    assert "no lane baseline" in lanes.reserve(st.name, "z", 0.24, until, 40.0)
    lanes.set_baseline(40.0, "before seeding")
    assert lanes.reserve(st.name, "a", 0.24, until, 40.0, claims=st.claims()) is None
    assert "claim conflict" in lanes.reserve(st.name, "b", 0.24, until, 40.0, claims=st.claims())
    lanes.bind("a", "pod-a", 0.24)
    lanes.release("a")
    again = lanes.reserve(st.name, "c", 0.24, until, 40.0, claims=st.claims())
    assert "never repeated" in again  # attempt 1 of a shard is once
    rec = stages.stage(P5, "phaser-0-3", attempt=2, only=[0, 1, 2, 3])
    assert lanes.reserve(rec.name, "d", 0.24, until, 40.0, claims=rec.claims()) is None

    class Rp:
        def list_pods(self):
            return [{"id": "x1", "name": "rpf-frp5h-identity-zzz--run-1"}]

    out = lanes.reconcile(Rp())
    assert out["missing"] == ["d"] and out["untracked"] == ["x1:rpf-frp5h-identity-zzz--run-1"]
    clock.t += 61
    assert lanes.reconcile(Rp())["released"] == ["d"]
    with pytest.raises(ValueError):
        lanes_mod.Lanes(P5, tmp_path / "ledger.json", cap=12.0).read()


def test_shared_ledger_others_subtracts_only_other_study_pods(tmp_path):
    fp = {"artifacts_root": str(tmp_path)}
    root = tmp_path / "runpod-fanout"
    root.mkdir()
    t0 = 1_800_000_000.0
    state = {
        "schema": "runpod-fanout-ledger/v2",
        "runs": {
            "r1": {
                "job_id": "frp4-phaser-0-15-afc68eb5",
                "pods": {
                    "p": {
                        "pod_id": "v4a",
                        "rate": 0.96,
                        "created": t0,
                        "until": t0 + 7200,
                        "deleted": None,
                    },
                    "gone": {  # deleted early: its recorded cost, pro rata
                        "pod_id": "v4b",
                        "rate": 0.96,
                        "created": t0,
                        "until": t0 + 7200,
                        "deleted": t0 + 3600,
                        "cost": 0.5,
                    },
                    "never": {  # a create that never surfaced: never subtracted
                        "pod_id": None,
                        "rate": 0.96,
                        "created": t0,
                        "until": t0 + 7200,
                        "deleted": None,
                    },
                },
            },
            "r2": {
                "job_id": "seed-1234",
                "pods": {"p": {"rate": 0.06, "created": t0, "until": t0 + 3600, "deleted": None}},
            },
            "r3": {
                "job_id": "frp5h-phaser-0-15-x",
                "pods": {"p": {"rate": 0.96, "created": t0, "until": t0 + 7200, "deleted": None}},
            },
        },
    }
    (root / "ledger-v2.json").write_text(json.dumps(state))
    listed = {"ids": {"v4a"}}
    others = lanes_mod.shared_ledger_others(fp, ("frp4-",), listing_fn=lambda: listed["ids"])
    # baseline 30 min after the pods started, now 1 h later: the live listed pod 1 h at 0.96;
    # the deleted one half of its recorded $0.5 (its overlap is the 2nd half hour of its hour)
    assert others(t0 + 1800, t0 + 5400) == pytest.approx(0.96 + 0.25)
    listed["ids"] = set()  # the pod vanished (row not released): counted up to its last listing
    assert others(t0 + 1800, t0 + 9000) == pytest.approx(0.96 + 0.25)
    assert lanes_mod.shared_ledger_others(fp, ("frp4-",))(t0 + 1800, t0 + 5400) == 0.25

    def broken():
        raise RunPodError("list failed", {})

    with pytest.raises(RunPodError):  # a failed listing is never read as "no other pods"
        lanes_mod.shared_ledger_others(fp, ("frp4-",), listing_fn=broken)(t0, t0 + 60)
    lanes = lanes_mod.Lanes(
        P5,
        tmp_path / "l.json",
        clock=Clock(t0 + 60),
        others_fn=lanes_mod.shared_ledger_others(fp, ("frp4-",), listing_fn=broken),
    )
    lanes.set_baseline(40.0, "t")
    assert "unreadable" in lanes.reserve("phaser-0-3", "x", 0.24, t0 + 6000, 40.0)
    assert lanes_mod.shared_ledger_others(fp, ())(t0, t0 + 3600) == 0.0


# ---------------------------------------------------------------- code identity


def git(repo, *args):
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env
    ).stdout.strip()


def test_code_identity_allowed_diff_package_hashes_and_addendum(tmp_path):
    repo = tmp_path / "r"
    pkg = repo / "research/frp_v5h_20261008"
    (pkg / "configs").mkdir(parents=True)
    (pkg / "analysis.py").write_text("RULE = 1\n")
    (pkg / "README.md").write_text("rule\n")
    (pkg / "configs/arm.yaml").write_text("a: 1\n")
    (repo / "src").mkdir()
    (repo / "src/sim.py").write_text("X = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "train")
    base = git(repo, "rev-parse", "HEAD")
    want = codeid.package_hashes_at(repo, base, "research/frp_v5h_20261008")
    assert sorted(want) == [
        "research/frp_v5h_20261008/README.md",
        "research/frp_v5h_20261008/analysis.py",
        "research/frp_v5h_20261008/configs/arm.yaml",
    ]
    prof = profile.StudyProfile(**{**P5.__dict__, "train_commit": base})
    (repo / "research/pod_phaser").mkdir(parents=True)
    (repo / "research/pod_phaser/x.py").write_text("Y = 2\n")
    (pkg / "governance").mkdir()
    (pkg / "governance/P1_phase_r_pods_addendum.md").write_text("addendum\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "pods")
    good = git(repo, "rev-parse", "HEAD")
    assert codeid.code_problems(prof, good, repo, train_package=want) == []
    sha = hashlib.sha256(b"addendum\n").hexdigest()
    rat = {"commit": good, "note": f"P1 sha256 {sha}"}
    assert codeid.ratification_problems(prof, good, rat, repo) == []
    assert codeid.ratification_problems(prof, good, {"commit": good, "note": "x"}, repo)
    (repo / "src/sim.py").write_text("X = 2\n")
    (pkg / "analysis.py").write_text("RULE = 2\n")
    git(repo, "commit", "-qam", "touch decision code")
    bad = git(repo, "rev-parse", "HEAD")
    problems = codeid.code_problems(prof, bad, repo, train_package=want)
    assert any("outside the allow-list" in p for p in problems)
    assert any("package hashes" in p for p in problems)
    (pkg / "pods").mkdir()
    (pkg / "pods/x.py").write_text("")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "pods dir")
    assert any(
        "pods/" in p for p in codeid.code_problems(prof, git(repo, "rev-parse", "HEAD"), repo, want)
    )


def test_this_branch_is_byte_identical_to_the_training_commit():
    """Addendum P1 section 1 on the real repository, for THIS branch's study (the default
    profile; FRP-v5-S2 on ``frp-v5s2-phaser-rp``): HEAD differs from its training commit only in
    allowed paths and the study package hashes equal the training ratification's."""
    prof = profile.get()
    try:
        head = codeid._git(REPO, "rev-parse", "HEAD").stdout.strip()
        if not codeid.is_ancestor(REPO, prof.train_commit, head):
            pytest.skip("training commit not in this clone")
    except OSError:
        pytest.skip("no git")
    train_ratification = Path(prof.spec.RATIFICATION_DIR) / f"{prof.train_commit}.json"
    if not train_ratification.is_file():
        pytest.skip("no training ratification on this machine")
    assert codeid.code_problems(prof, head, REPO) == []
    assert prof.allowed("research/pod_phaser/podrun.py")
    assert not prof.allowed(f"{prof.module.replace('.', '/')}/analysis.py")
    assert not P5.allowed("research/frp_v5h_20261008/analysis.py")
    assert not prof.allowed("src/simd_env/batch_sim.py")


# ---------------------------------------------------------------- identity check


def test_identity_sample_is_pinned_and_blinding():
    worlds = identity.identity_worlds(P5)
    assert tuple(worlds) == P5.identity_worlds_pinned
    units = identity.plan_units(P5)
    assert len(units) == 6
    for nested, control in units:
        assert nested.horizon == 10000 and nested.prefix == 5000 and len(nested.worlds) == 8
        assert control.control and control.horizon == 5000 and control.worlds == (worlds[0],)
    heroes = {n.hero for n, _ in units}
    assert heroes == {"incumbent", "H5@60000", "C@60000", "champion"}
    assert {n.mix for n, _ in units} == {"frozen", "mixed", "scripted"}
    assert sum(len(identity.expected_episodes(P5, i)) for i in range(6)) == 54
    eval_worlds = {w for s in P5.spec.SEEDS for w in P5.mod("namespaces").eval_bank(s)}
    assert not set(worlds) & eval_worlds  # never a decision world
    entry = {
        "unit_wall_seconds": 12.5,
        "record": {"mass": 3.0, "veto_diagnostics": {"rerank_seconds": 0.2, "n": 4}},
        "hero": "H5@60000",
    }
    other = json.loads(json.dumps(entry))
    other["unit_wall_seconds"] = 99.0
    other["record"]["veto_diagnostics"]["rerank_seconds"] = 7.0
    key = b"k" * 32
    a, b = identity.salted_digests(key, entry), identity.salted_digests(key, other)
    assert a == b  # timing keys only differ
    other["record"]["mass"] = 3.5
    c = identity.salted_digests(key, other)
    assert c["digest"] != a["digest"] and [
        k for k in a["fields"] if a["fields"][k] != c["fields"][k]
    ] == ["record"]
    assert identity.salted_digests(b"j" * 32, entry)["digest"] != a["digest"]
    assert "3.0" not in json.dumps(a)


def write_side(prof, commit, side, index, episodes, key_sha="k", platform=None, wall=10.0):
    d = identity.side_dir(prof, commit, side, index)
    d.mkdir(parents=True)
    names = identity.expected_episodes(prof, index)
    doc = {
        "schema": identity.DIGEST_SCHEMA,
        "study": prof.study_id,
        "commit": commit,
        "side": side,
        "index": index,
        "plan_digest": identity.plan_digest(prof),
        "episodes": {
            n: episodes.get(n, {"digest": f"d-{n}", "fields": {"record": "f"}}) for n in names
        },
        "key_sha256": key_sha,
        "unit_wall_seconds": {"a": wall},
        "unit_cost_frame_worlds": {"a": 85000},
        "platform": {"platform": platform or ("runpod-pod" if side == "pod" else "mac")},
        "cpu_model": "EPYC" if side == "pod" else None,
    }
    (d / "digests.json").write_text(json.dumps(doc))


@pytest.fixture
def tmp_profile(tmp_path, monkeypatch):
    """The FRP-v5-H profile with its pods root under tmp (the study spec is only read)."""

    real_spec = P5.spec

    class Spec:
        def __getattr__(self, name):
            return getattr(real_spec, name)

    spec = Spec()
    spec.PODS_ROOT = tmp_path / "study" / "pods"
    spec.ARTIFACT_ROOT = tmp_path / "study"
    spec.PHASE_R_ROOT = tmp_path / "study" / "phaseR"
    spec.RATIFICATION_DIR = tmp_path / "study" / "ratifications"
    real_mod = P5.mod

    def mod(self, name):
        return spec if name == "spec" else real_mod(name)

    monkeypatch.setattr(profile.StudyProfile, "mod", mod)
    return P5


def test_identity_compare_pass_fail_incomplete_and_key(tmp_profile):
    prof = tmp_profile
    path = identity.prepare(prof, COMMIT)
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    with pytest.raises(identity.IdentityError):
        identity.prepare(prof, COMMIT)  # create-only
    assert len(identity.load_key(prof, COMMIT)) == 32
    for i in range(6):
        write_side(prof, COMMIT, "mac", i, {})
    for i in range(5):
        write_side(prof, COMMIT, "pod", i, {}, wall=15.0)
    with pytest.raises(identity.IdentityError) as exc:
        identity.compare(prof, COMMIT)
    assert "incomplete" in str(exc.value) and identity.verdict_status(prof, COMMIT) == "NOT_RUN"
    write_side(prof, COMMIT, "pod", 5, {}, wall=15.0)
    v = identity.compare(prof, COMMIT)
    assert v["status"] == "PASS" and v["compared"] == 54
    assert v["timing"]["mac"]["seconds_per_frame_world"] == pytest.approx(10.0 / 85000)
    assert v["timing"]["pod"]["seconds_per_frame_world"] == pytest.approx(15.0 / 85000)
    assert identity.verdict_status(prof, COMMIT) == "PASS"
    assert not identity.key_path(prof, COMMIT).exists() and v["key_sha256"]
    with pytest.raises(identity.IdentityError):
        identity.compare(prof, COMMIT)  # never re-run
    with pytest.raises(identity.IdentityError):
        identity.prepare(prof, COMMIT)
    # a mismatch is a FAIL that names only the differing fields
    other = "cd" * 20
    identity.prepare(prof, other)
    name = identity.expected_episodes(prof, 2)[3]
    for i in range(6):
        write_side(prof, other, "mac", i, {})
        bad = {name: {"digest": "zzz", "fields": {"record": "g"}}} if i == 2 else {}
        write_side(prof, other, "pod", i, bad)
    v = identity.compare(prof, other)
    assert v["status"] == "FAIL" and v["mismatched"] == {f"unit-2/{name}": ["record"]}
    assert identity.verdict_status(prof, other) == "FAIL"
    # --final concludes a missing side as FAIL; a Mac doc claiming pod is a problem
    third = "ef" * 20
    for i in range(6):
        write_side(prof, third, "mac", i, {}, platform="runpod-pod" if i == 0 else None)
    v = identity.compare(prof, third, final=True)
    assert v["status"] == "FAIL" and len(v["missing_units"]) == 6 and v["problems"]


# ---------------------------------------------------------------- 4x rule


def test_rule4x_math_and_window():
    ok = rule4x.evaluate_rule(
        s_mac=255.0 / 80000,
        s_pod=1.5 * 255.0 / 80000,
        mac_shard_cost=8_090_000,
        pod_shard_cost=340_000,
        seed_s=300,
        setup_s=700,
        waves=1,
        stocked=True,
        window_s=4800,
    )
    assert ok["pass"] and ok["speedup"] > 4.0
    slow = rule4x.evaluate_rule(
        s_mac=255.0 / 80000,
        s_pod=3.7 * 255.0 / 80000,
        mac_shard_cost=8_090_000,
        pod_shard_cost=340_000,
        seed_s=600,
        setup_s=900,
        waves=1,
        stocked=True,
        window_s=4800,
    )
    assert not slow["pass"] and any("4x" in r for r in slow["reasons"])
    assert any("window" in r for r in slow["reasons"])
    two = rule4x.evaluate_rule(
        s_mac=255.0 / 80000,
        s_pod=1.5 * 255.0 / 80000,
        mac_shard_cost=8_090_000,
        pod_shard_cost=340_000,
        seed_s=300,
        setup_s=700,
        waves=2,
        stocked=False,
        window_s=4800,
    )
    assert not two["pass"] and "no stocked pod for the block now" in two["reasons"]
    assert two["pod_wall_seconds"] > ok["pod_wall_seconds"]
    assert rule4x.blocks_free(range(96), 96, 32) == 6 and rule4x.blocks_free(range(5), 96, 8) == 2


def test_rule4x_check_records_inputs_create_only(tmp_profile, tmp_path):
    import dataclasses

    prof = dataclasses.replace(tmp_profile, phaser_speed_floor=None)  # the E4 floor: own test
    verdict = {
        "status": "PASS",
        "timing": {
            "mac": {"seconds_per_frame_world": 255.0 / 80000},
            "pod": {
                "seconds_per_frame_world": 1.5 * 255.0 / 80000,
                "slowest_unit_seconds_per_frame_world": 1.5 * 255.0 / 80000,
            },
        },
    }
    dest = tmp_path / "dest"
    (dest / "pods/pod-1").mkdir(parents=True)
    (dest / "pods/pod-1/status.json").write_text(
        json.dumps(
            {
                "study_id": SID,
                "commit": COMMIT,
                "plan_created_epoch": 1000.0,
                "tasks": [{"id": "identity-0", "started": 1700.0}],
            }
        )
    )
    fp = {"artifacts_root": str(tmp_path / "art")}
    doc = rule4x.check(
        prof,
        COMMIT,
        fp=fp,
        dest_root=dest,
        block_vcpu=32,
        rate=0.96,
        free_blocks=6,
        lane_headroom=10.0,
        stage_name="phaser-0-15",
        verdict=verdict,
    )
    assert doc["pass"] and Path(doc["path"]).is_file()
    assert doc["inputs"]["setup"]["measured_seconds"] == 700.0
    assert doc["inputs"]["waves"] == 1 and doc["inputs"]["mac_shard_cost"] == 8_090_000
    assert doc["inputs"]["seed"]["source"].startswith("default")
    again = rule4x.check(
        prof,
        COMMIT,
        fp=fp,
        dest_root=dest,
        block_vcpu=32,
        rate=0.96,
        free_blocks=6,
        lane_headroom=3.0,
        stage_name="phaser-0-15",
        verdict=verdict,
    )
    assert again["inputs"]["waves"] == 2 and again["path"] != doc["path"]
    failed = rule4x.check(
        prof,
        COMMIT,
        fp=fp,
        dest_root=dest,
        block_vcpu=32,
        rate=0.96,
        free_blocks=1,
        lane_headroom=10.0,
        stage_name="phaser-0-15",
        verdict={"status": "FAIL"},
        write=False,
    )
    assert not failed["pass"] and "path" not in failed


# ---------------------------------------------------------------- runner (fake RunPod)


class FakeRp:
    def __init__(self, balance=40.0, price=0.96):
        self.bal, self.price = balance, price
        self.pods, self.deleted, self.created = {}, [], []
        self.stock_calls = 0

    def balance(self):
        return self.bal

    def stock(self, flavor, vcpu, ram, dc):
        assert dc == "EU-RO-1" and ram == 2 * vcpu
        self.stock_calls += 1
        if flavor != "cpu3c":
            return {"stockStatus": None, "securePrice": None}
        return {"stockStatus": "High", "securePrice": self.price * vcpu / 32}

    def list_pods(self):
        return [{"id": i, "name": n} for i, n in self.pods.items()]

    def get_pod(self, pod_id):
        return {"id": pod_id} if pod_id in self.pods else None

    def delete_pod(self, pod_id, confirm):
        assert confirm is True
        if pod_id not in self.pods:
            raise RunPodError("not found", {"http_status": 404})
        self.pods.pop(pod_id)
        self.deleted.append(pod_id)
        return {}


class PodRp(FakeRp):
    """create_pod starts the real task agent in-process on 127.0.0.1 over the fake volume."""

    def __init__(self, v, balance_after_create=None, key=True, speed_code=None, **kw):
        super().__init__(**kw)
        self.v, self.balance_after_create, self.key = v, balance_after_create, key
        self.speed_code = speed_code
        self.agents, self.servers, self.stops = {}, {}, {}

    def create_pod(self, body_path, max_hourly, confirm):
        assert confirm is True
        body = json.loads(Path(body_path).read_text())
        assert max_hourly <= 1.28 * 1.01 and body["networkVolumeId"] == "vol1"
        pid = f"pod{len(self.created) + 1}"
        env = body["env"]
        plan = json.loads(env["POD_PHASER_PLAN_JSON"])
        plan["archive_sha256"] = self.v["archive_sha"]  # the fake volume's archive
        plan["runtime_id"] = RID
        plan["checkpoints"] = [self.v["ckpt"]]
        plan["artifact_checkpoints"] = [self.v["mark"]]
        agent = make_agent(
            self.v,
            plan,
            work=f"work-{pid}",
            token_sha=env["FANOUT_TOKEN_SHA256"],
            env={"RUNPOD_POD_ID": pid, **({"RUNPOD_API_KEY": "sk-x"} if self.key else {})},
            hard_deadline=float(env["FANOUT_DEADLINE_EPOCH"]),
            self_delete_epoch=float(env["FANOUT_SELF_DELETE_EPOCH"]) + 10**6,
            self_delete_fn=lambda: None,
            speed_probe_code=self.speed_code,
        )
        stop = threading.Event()
        threading.Thread(target=agent.run_setup, daemon=True).start()
        threading.Thread(target=agent.loop, args=(stop,), daemon=True).start()
        server, url = serve(agent)
        self.agents[pid], self.servers[pid], self.stops[pid] = agent, (server, url), stop
        self.pods[pid] = body["name"]
        self.created.append(body)
        if self.balance_after_create is not None:
            self.bal = self.balance_after_create
        return {"id": pid, "costPerHr": 0.96}

    def delete_pod(self, pod_id, confirm):
        out = super().delete_pod(pod_id, confirm)
        self.stops[pod_id].set()
        self.servers[pod_id][0].shutdown()
        agent = self.agents[pod_id]
        for tid in list(agent.procs):
            agent.kill(tid, "killed-deadline")
        return out

    def close(self):
        for pid in list(self.pods):
            self.delete_pod(pid, True)


def runner_for(tmp_path, v, rp, st, clock, lanes=None, **kw):
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path / "artifacts"))
    sp = serverless.load_sls_policy()
    seed = {
        "archive_sha256": v["archive_sha"],
        "runtime_id": RID,
        "volume": {"id": "vol1", "dataCenterId": "EU-RO-1"},
        "checkpoints": [v["ckpt"]],
        "artifact_checkpoints": [v["mark"]],
        "problems": [],
    }
    gov = [{"sha256": v["gov_sha"], "dest": f"ratifications/{COMMIT}.json"}]
    if lanes is None:
        lanes = lanes_mod.Lanes(P5, tmp_path / "pods" / "ledger.json", clock=clock)
        lanes.set_baseline(40.0, "test")
    return podrun.StageRunner(
        P5,
        fp,
        sp,
        jobspec.load_allowlist(),
        tmp_path / "pods" / "runs" / st.name / "run-1",
        st=st,
        commit=COMMIT,
        seed=seed,
        governance=gov,
        gov_blobs={v["gov_sha"]: v["gov"]},
        lanes=lanes,
        dest_root=tmp_path / "macdest",
        stop_root=tmp_path / "pods",
        rp=rp,
        budget=st.worst_case_usd(1.28) + 0.01,
        confirm=True,
        clock=clock,
        sleep=clock.sleep,
        agent_factory=lambda pod_id, token: podrun.StudyAgentClient(rp.servers[pod_id][1], token),
        spawn_watchdog=lambda r: None,
        preflight_fn=lambda: [],
        **kw,
    )


def block_stage(tmp_path, name, fail=()):
    """A real block stage whose task --out paths point into the fake volume's study tree."""
    st = stages.stage(P5, name, created=time.time())
    tasks = []
    for t in st.tasks:
        k = int(t["id"].split("-")[1])
        out = Path(task_agent.MAC_ARTIFACTS) / SID / t["output"]
        tasks.append(
            dict(t, argv=stages.evaluate_argv(P5, 96, k, out, "2026-10-08T00:00:00+00:00"))
        )
    return stages.dataclasses.replace(st, tasks=tuple(tasks))


def test_stage_runner_end_to_end_pull_quarantine_and_delete(tmp_path, monkeypatch):
    v = make_volume(tmp_path / "vol", fail=("2",))
    # the agent mirrors MAC_ARTIFACTS -> the volume study tree: point it into tmp
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v["mac"] / "artifacts"))
    st = block_stage(tmp_path, "phaser-0-3")
    clock = Clock()
    rp = PodRp(v)
    monkeypatch.setattr(podrun.StageRunner, "stage_for", lambda self, now: st)
    try:
        r = runner_for(tmp_path, v, rp, st, clock)
        code = r.run()
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and len(rp.created) == 1
    body = rp.created[0]
    assert body["vcpuCount"] == 8 and body["name"].startswith("rpf-frp5h-phaser-0-3-")
    assert set(body["env"]) == {
        "FANOUT_TOKEN_SHA256",
        "FANOUT_DEADLINE_EPOCH",
        "FANOUT_SELF_DELETE_EPOCH",
        "FANOUT_JOB",
        "POD_PHASER_VOLUME_ROOT",
        "POD_PHASER_PLAN_JSON",
    }
    dest = tmp_path / "macdest"
    for k in (0, 1, 3):
        rec = json.loads((dest / f"phaseR/run-v1/shard-{k}/records/r.json").read_text())
        assert rec["shard"] == str(k)
    assert not (dest / "phaseR/run-v1/shard-2").exists()  # failed: quarantined only
    q = dest / "pods" / body["name"] / "quarantine" / "phaseR/run-v1/shard-2/records/r.json"
    assert q.is_file()
    assert code == 4  # the stage did not complete ok (a shard failed)
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["exit_code"] == 4 and receipt["quarantined"] == ["phaseR/run-v1/shard-2"]
    led = r.lanes.read()
    row = led["pods"][body["name"]]
    assert row["id"] == "pod1" and row["deleted"] and row["settled_usd"] > 0
    assert row["claims"]["once"] == [f"phaser/shard-{k}/attempt-1" for k in range(4)]


def test_stage_runner_balance_stop_and_self_delete_refusal(tmp_path, monkeypatch):
    v = make_volume(tmp_path / "vol")
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v["mac"] / "artifacts"))
    st = block_stage(tmp_path, "phaser-4-7")
    monkeypatch.setattr(podrun.StageRunner, "stage_for", lambda self, now: st)
    clock = Clock()
    lanes = lanes_mod.Lanes(P5, tmp_path / "pods" / "ledger.json", cap=10.0, clock=clock)
    lanes.set_baseline(40.0, "t")
    rp = PodRp(v, balance_after_create=28.0)  # $12 drop > $10, nothing attributed elsewhere
    try:
        r = runner_for(tmp_path, v, rp, st, clock, lanes=lanes)
        assert r.run() == 3
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and lanes.read()["stopped"]
    assert "balance stop" in r.stop_reason
    # a pod that cannot delete itself is deleted at once
    v2 = make_volume(tmp_path / "vol2")
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v2["mac"] / "artifacts"))
    rp2 = PodRp(v2, key=False)
    try:
        r2 = runner_for(
            tmp_path / "b",
            v2,
            rp2,
            st,
            clock,
        )
        assert r2.run() == 3 and "cannot delete itself" in r2.stop_reason
    finally:
        rp2.close()
    assert rp2.deleted == ["pod1"]


# ---------------------------------------------------------------- CLI (fake world)


def git_repo(tmp):
    repo = Path(tmp) / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("x\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "x")
    return repo, git(repo, "rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path, tmp_profile):
    repo, commit = git_repo(tmp_path)
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path / "artifacts"))
    sp = serverless.load_sls_policy()
    allow = jobspec.load_allowlist()
    archive = jobspec.git_archive(repo, commit, tmp_path / "a.tgz")
    reg = serverless.Registry(fp)
    rid = serverless.runtime_id(fp, sp)
    marks = [{"sha256": "9" * 64, "dest": "train/arm-H5/seed-30/checkpoints/m.pth"}]
    with reg.locked() as state:
        state["volume"] = {"id": "vol1", "name": "rpf-sls-eu-ro-1", "dataCenterId": "EU-RO-1"}
        state["commits"][commit] = {"repo_sha256": archive}
        for r in stages.plan_checkpoints(P5, allow):
            state["ckpts"][r["sha256"]] = "t"
        state["ckpts"]["9" * 64] = "t"
        state["runtimes"][rid] = {"ready": {"runtime_id": rid}, "template_id": "tpl"}
    gov = tmp_path / "gov.json"
    gov.write_text("{}")
    vdir = tmp_profile.identity_root(commit)
    vdir.mkdir(parents=True)
    (vdir / "verdict.json").write_text(
        json.dumps({"status": "PASS", "timing": {"pod": {"cpu_models": ["AMD EPYC 9655P"]}}})
    )
    idp = tmp_path / "dest" / "pods" / "rpf-frp5h-identity-x"  # P1 E4: the speed reference
    idp.mkdir(parents=True)
    (idp / "status.json").write_text(
        json.dumps(
            {
                "study_id": SID,
                "commit": commit,
                "tasks": [{"id": "identity-0"}],
                "setup": {"steps": {"speed_probe": {"status": "ok", "seconds": 8.0}}},
            }
        )
    )
    verdict = {"v": "PASS"}
    checks = stages.Checks(
        repo=repo,
        git_fn=lambda r: {"head": commit, "dirty": []},
        code_fn=lambda p, c, r: [],
        ratification_fn=lambda p, c, r: [],
        train_status_fn=lambda p, a, s: "ok",
        identity_fn=lambda p, c: verdict["v"],
        governance=[(gov, f"ratifications/{commit}.json")],
    )
    clock = Clock(1_800_000_000.0)
    rp = FakeRp()
    rules = []

    def fake_rule(prof, commit_, **kw):
        rules.append(kw)
        return {"pass": kw["lane_headroom"] > 0 and verdict.get("rule", True), "path": "x"}

    def ctx(**over):
        kw = dict(
            profile=tmp_profile,
            fp=fp,
            sp=sp,
            allow=allow,
            registry=reg,
            rp=rp,
            checks=checks,
            repo=repo,
            lanes=lanes_mod.Lanes(tmp_profile, tmp_path / "pods" / "ledger.json", clock=clock),
            root=tmp_path / "pods",
            dest_root=tmp_path / "dest",
            clock=clock,
            sleep=clock.sleep,
            gov_files=[(gov, f"ratifications/{commit}.json")],
            artifact_ckpts=marks,
            rule4x_fn=fake_rule,
        )
        kw.update(over)
        return podrun.Ctx(**kw)

    return {
        "commit": commit,
        "ctx": ctx,
        "rp": rp,
        "verdict": verdict,
        "rules": rules,
        "tmp": tmp_path,
        "clock": clock,
    }


def test_plan_dry_run_reports_without_secrets(world, capsys):
    ctx = world["ctx"]()
    assert (
        podrun.main(["--study", SID, "plan", "phaser-32-47", "--commit", world["commit"]], ctx=ctx)
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["seed_state"]["problems"] == [] and out["preconditions"] == []
    assert out["stage"]["shards"] == list(range(32, 48)) and out["stage"]["vcpu_prefs"] == [32]
    body = out["pod_body"]
    assert body["env"]["FANOUT_TOKEN_SHA256"] == "<sha256 of a fresh token>"
    assert body["env"]["POD_PHASER_PLAN_JSON"]["artifact_checkpoints"][0]["sha256"] == "9" * 64
    assert body["name"].startswith("rpf-frp5h-phaser-32-47-")
    assert out["lane"]["cap_usd"] == 60.0 and world["rp"].stock_calls == 0  # P1 E3
    assert "9" * 64 in out["seed_state"]["seed_command"]
    assert (
        podrun.main(
            ["--study", SID, "plan", "phaser", "--commit", world["commit"], "--probe"], ctx=ctx
        )
        == 0
    )
    meta = json.loads(capsys.readouterr().out)
    assert meta["next_block"] == "phaser-0-15" and len(meta["free_shards"]) == 96


def test_launch_refusals_baseline_identity_and_rule4x(world, capsys):
    ctx = world["ctx"]()
    c = world["commit"]
    assert (
        podrun.main(["--study", SID, "launch", "phaser-0-15", "--commit", c, "--confirm"], ctx=ctx)
        == 2
    )
    assert "no lane baseline" in capsys.readouterr().err
    assert (
        podrun.main(["--study", SID, "baseline", "--confirm", "--note", "before seeding"], ctx=ctx)
        == 0
    )
    world["verdict"]["v"] = "NOT_RUN"
    assert (
        podrun.main(["--study", SID, "launch", "phaser-0-15", "--commit", c, "--confirm"], ctx=ctx)
        == 2
    )
    assert "identity check is NOT_RUN" in capsys.readouterr().err
    world["verdict"]["v"] = "PASS"
    world["verdict"]["rule"] = False
    assert (
        podrun.main(["--study", SID, "launch", "phaser-0-15", "--commit", c, "--confirm"], ctx=ctx)
        == 2
    )
    err = capsys.readouterr().err
    assert "4x rule" in err and world["rules"] and world["rules"][-1]["write"] is True
    assert world["rules"][-1]["free_blocks"] == 6 and world["rules"][-1]["block_vcpu"] == 32
    assert world["rp"].created == []
    # a dry run previews the rule without writing it
    world["verdict"]["rule"] = True
    assert podrun.main(["--study", SID, "launch", "phaser-0-15", "--commit", c], ctx=ctx) == 0
    assert world["rules"][-1]["write"] is False
    # identity: refused once a verdict exists or every unit is pulled
    assert (
        podrun.main(["--study", SID, "launch", "identity", "--commit", c, "--confirm"], ctx=ctx)
        == 2
    )
    assert "verdict" in capsys.readouterr().err


def test_recovery_selection_and_cleanup_only_study_pods(world, capsys):
    ctx = world["ctx"](complete_fn=lambda run_root, k: None)
    clock = world["clock"]
    ctx.lanes.set_baseline(40.0, "t")
    st = stages.stage(ctx.profile, "phaser-0-3")
    ctx.lanes.reserve(st.name, "rpf-frp5h-x", 0.24, clock() + 6000, 40.0, claims=st.claims())
    ctx.lanes.bind("rpf-frp5h-x", "p1", 0.24)
    ctx.lanes.release("rpf-frp5h-x")
    only, problems = podrun.phaser_selection(ctx, "phaser-0-3", 2)
    assert only == [0, 1, 2, 3] and problems == []
    only, problems = podrun.phaser_selection(ctx, "phaser-0-3", 1)
    assert any("attempt 1 is once" in p for p in problems)
    assert 0 not in podrun.phaser_free_shards(ctx) and 4 in podrun.phaser_free_shards(ctx)
    world["rp"].pods = {"a": "rpf-frp5h-identity-1", "b": "rpf-frp4-phaser-1", "c": "other"}
    assert podrun.main(["--study", SID, "cleanup", "--confirm"], ctx=ctx) == 0
    assert world["rp"].deleted == ["a"] and set(world["rp"].pods) == {"b", "c"}
    assert podrun.main(["--study", SID, "status", "--offline"], ctx=ctx) == 0


def test_pod_body_start_cmd_and_size(tmp_path):
    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    st = stages.stage(P5, "phaser-0-15", created=1_800_000_000)
    pod = f"rpf-{podrun.job_id_for(P5, st, COMMIT)}--run-20261008T000000Z-1"
    plan = stages.build_plan(
        P5,
        st,
        commit=COMMIT,
        archive_sha256="1" * 64,
        runtime_id=RID,
        checkpoints=[{"name": "a.pth", "sha256": "2" * 64}] * 1,
        artifact_checkpoints=[
            {"sha256": f"{i:064x}", "dest": f"train/arm-H5/seed-{i}/m.pth"} for i in range(16)
        ],
        governance=[{"sha256": f"{i + 100:064x}", "dest": f"g/{i}.json"} for i in range(20)],
        vcpu=32,
        pod_name=pod,
        created=1_800_000_000,
    )
    body = podrun.volume_pod_body(
        P5,
        fp,
        sp,
        pod,
        {"id": "vol1", "dataCenterId": "EU-RO-1"},
        "cpu3c",
        32,
        "f" * 64,
        plan,
        plan["self_delete_epoch"],
        "job",
    )
    assert body["cloudType"] == "SECURE" and "@sha256:" in body["imageName"]
    assert len(json.dumps(body)) < 48_000
    cmd = body["dockerStartCmd"]
    blob = cmd[2].split("echo ", 1)[1].split(" |", 1)[0]
    assert gzip.decompress(base64.b64decode(blob)) == Path(task_agent.__file__).read_bytes()
    red = podrun.redacted_body(body)
    assert "f" * 64 not in json.dumps(red)
    with pytest.raises(stages.StageError):
        podrun.volume_pod_body(
            P5,
            fp,
            sp,
            "rpf-frp4-x",
            {"id": "v", "dataCenterId": "EU-RO-1"},
            "cpu3c",
            32,
            "f" * 64,
            plan,
            0,
            "job",
        )
    with pytest.raises(stages.StageError):
        podrun.volume_pod_body(
            P5,
            fp,
            sp,
            pod,
            {"id": "v", "dataCenterId": "EU-RO-1"},
            "cpu9x",
            32,
            "f" * 64,
            plan,
            0,
            "job",
        )


# ---------------------------------------------------------------- real study code (opt-in)


@pytest.mark.skipif(os.environ.get("POD_PHASER_REAL") != "1", reason="POD_PHASER_REAL=1 only")
def test_real_identity_unit_plumbing_on_the_mac(tmp_profile, monkeypatch):
    """The identity unit path through the REAL study code (resolve_heroes on the trained
    checkpoints, snapshot, design rows, run_unit, salted digests) at a tiny horizon, twice: the
    digests are deterministic on one machine and nothing but digests is written. Needs the Mac's
    artifacts, AC power and one free shared slot; the ratification and git state are faked."""
    prof = tmp_profile
    ev, common, spec = prof.mod("evaluate"), prof.mod("common"), prof.spec
    worlds = identity.identity_worlds(prof)[:2]

    def tiny_units(p):
        out = []
        for i, (hero, seed, mix) in enumerate(p.identity_units[2:4]):
            nested = ev.Unit(f"t|{hero}|{mix}", hero, seed, mix, tuple(worlds), 40, 20, False, 1)
            control = ev.Unit(f"tc|{hero}|{mix}", hero, seed, mix, (worlds[0],), 20, None, True, 1)
            out.append((nested, control))
        return out

    monkeypatch.setattr(identity, "plan_units", tiny_units)
    monkeypatch.setattr(common, "git_state", lambda: {"commit": COMMIT})
    monkeypatch.setattr(common, "code_dirty_paths", lambda: [])
    monkeypatch.setattr(
        prof.mod("ratify"), "load_ratification", lambda: {"commit": COMMIT, "sha256": "r"}
    )
    monkeypatch.setattr(codeid, "ratification_problems", lambda *a, **k: [])
    identity.prepare(prof, COMMIT)
    first = json.loads(identity.run_side(prof, COMMIT, 0, "mac").read_text())
    assert len(first["episodes"]) == 3 and first["hero_sha256"]
    (identity.side_dir(prof, COMMIT, "mac", 0) / "digests.json").rename(
        identity.side_dir(prof, COMMIT, "mac", 0).parent / "first.json"
    )
    identity.side_dir(prof, COMMIT, "mac", 0).rmdir()
    second = json.loads(identity.run_side(prof, COMMIT, 0, "mac").read_text())
    assert second["episodes"] == first["episodes"]
    assert "mass" not in json.dumps(first["episodes"])
    assert spec.H10000 == 10000  # the real sample is H10000 (only this test is tiny)


def test_shard_fit_replays_the_study_stop_rule():
    m = 255.0 / 80000  # FRP-v2's measured Mac nested-unit wall per frame-world
    window = stages.PHASER_MAX_RUNTIME_SECONDS - stages.SOFT_MARGIN_SECONDS
    assert window == 4800
    assert rule4x.shard_fit(P5, 1.5 * m, 700, window)["fits"]
    assert rule4x.shard_fit(P5, 2.0 * m, 700, window)["fits"]
    slow = rule4x.shard_fit(P5, 3.0 * m, 700, window)
    assert not slow["fits"] and slow["worst"]["stops_before"]
    # the old 70-min window (E1) would stop 4-unit shards at a 2x slower slot
    assert not rule4x.shard_fit(P5, 2.0 * m, 700, 4200)["fits"]


def test_review_fixes_rebaseline_seed_order_pull_exclude_discard_and_cpu_gate(
    tmp_path, world, capsys, monkeypatch
):
    # rebaseline without a detected top-up is refused (it would forgive spend)
    lanes = lanes_mod.Lanes(P5, tmp_path / "l.json", clock=Clock(1_800_000_000.0))
    lanes.set_baseline(40.0, "t")
    with pytest.raises(ValueError):
        lanes.rebaseline(35.0, "not a top-up")
    assert lanes.rebaseline(50.0, "user top-up $10")["topup_detected"]
    # a seed run that started before the lane baseline blocks every launch
    ctx = world["ctx"]()
    c = world["commit"]
    assert podrun.main(["--study", SID, "baseline", "--confirm", "--note", "t"], ctx=ctx) == 0
    monkeypatch.setattr(rule4x, "seed_starts", lambda commit, fp: [0.0])
    assert (
        podrun.main(["--study", SID, "launch", "phaser-0-15", "--commit", c, "--confirm"], ctx=ctx)
        == 2
    )
    assert "seeded before the lane baseline" in capsys.readouterr().err
    # a pull can exclude a subtree (the fetch pod never brings the identity key / snapshots back)
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w:gz") as tar:
        for name, data in (("identity/k/key.json", b"{}"), ("pod-1/status.json", b"[]")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    index = [
        {"path": "identity/k/key.json", "sha256": hashlib.sha256(b"{}").hexdigest(), "bytes": 2},
        {"path": "pod-1/status.json", "sha256": hashlib.sha256(b"[]").hexdigest(), "bytes": 2},
    ]
    out = podrun.apply_pull("pods", index, blob.getvalue(), tmp_path / "d", exclude=("identity",))
    assert out["ok"] and out["excluded"] == 1 and out["written"] == ["pod-1/status.json"]
    assert not (tmp_path / "d/pods/identity").exists()
    # the identity pod deletes its key once every task finished
    v = make_volume(tmp_path / "v")
    key = b'{"key": "x"}'
    ksha = hashlib.sha256(key).hexdigest()
    dest = f"pods/identity/{COMMIT[:12]}/key.json"
    plan = make_plan(
        v,
        [eval_task("shard-1", 1, tmp_path / "o1")],
        governance=[
            {"sha256": v["gov_sha"], "dest": f"ratifications/{COMMIT}.json"},
            {"sha256": ksha, "dest": dest},
        ],
        discard_after_finish=[dest],
    )
    agent = make_agent(v, plan)
    agent.run_setup()
    agent.place_gov(v["gov_sha"], v["gov"])
    agent.place_gov(ksha, key)
    assert (study_dir(v) / dest).is_file()
    drive(agent)
    assert not (study_dir(v) / dest).exists() and agent.discarded == [dest]
    with pytest.raises(task_agent.PlanError):
        task_agent.validate_plan(make_plan(v, [], discard_after_finish=["not/declared.json"]))


def test_runner_deletes_a_pod_on_an_unverified_cpu(tmp_path, monkeypatch):
    v = make_volume(tmp_path / "vol")
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v["mac"] / "artifacts"))
    # P1 E3 review: the governance is already on the volume (an earlier pod placed it), so the
    # agent reaches "ready" without any upload; only the await_go gate keeps tasks unstarted
    gdest = study_dir(v) / "ratifications" / f"{COMMIT}.json"
    gdest.parent.mkdir(parents=True, exist_ok=True)
    gdest.write_bytes(v["gov"])
    st = block_stage(tmp_path, "phaser-8-11")
    monkeypatch.setattr(podrun.StageRunner, "stage_for", lambda self, now: st)
    clock = Clock()
    rp = PodRp(v)
    try:
        r = runner_for(tmp_path, v, rp, st, clock, allowed_cpus=["AMD EPYC 9655P"])
        assert r.run() == 3 and "not one the identity check verified" in r.stop_reason
    finally:
        rp.close()
    assert rp.deleted == ["pod1"]
    agent = rp.agents["pod1"]
    assert all(t["state"] != "ok" for t in agent.tasks.values())
    assert all(t.get("started") is None for t in agent.tasks.values())  # no governance -> no task
    # P1 E3: the refused pod does not spend the shards' attempt 1 (it can be relaunched)
    led = r.lanes.read()
    row = next(iter(led["pods"].values()))
    assert row["cpu_rejected"] and row["deleted"]
    held = lanes_mod.Lanes.held_claims(led)
    assert not any(k.startswith("phaser/shard-8") for k in held["once"])


# ---------------------------------------------------------------- addendum P1 erratum E3


def test_e3_lane_cap_raise_and_separate_balance_stop(tmp_path):
    clock = Clock(1_800_000_000.0)
    path = tmp_path / "ledger.json"
    old = lanes_mod.Lanes(P5, path, cap=10.0, clock=clock)
    assert old.set_baseline(70.0, "before seeding")
    lanes = lanes_mod.Lanes(P5, path, clock=clock)
    assert lanes.cap == 60.0 and lanes.stop_usd == 40.0
    with pytest.raises(ValueError, match="raise-cap"):
        lanes.read()  # the pre-registered $10 ledger refuses a silent cap change
    with pytest.raises(ValueError):
        lanes.raise_cap("")
    row = lanes.raise_cap("user chat 2026-10-07 option A")
    assert row["from"] == 10.0 and row["to"] == 60.0 and row["stop_usd"] == 40.0
    state = lanes.read()
    assert state["cap_usd"] == 60.0 and state["baseline_balance"] == 70.0
    with pytest.raises(ValueError, match="already"):
        lanes.raise_cap("again")
    with pytest.raises(ValueError):  # never lowered back
        lanes_mod.Lanes(P5, path, cap=10.0, clock=clock).raise_cap("down")
    # reservations up to $60, but the balance stop trips past $40
    until = clock() + 9 * 3600
    assert lanes.reserve("phaser", "p0", 5.0, until, 70.0) is None  # ~$46 reserved
    assert lanes.balance_stops(31.0) == []  # $39 drop
    tripped = lanes.balance_stops(29.0)  # $41 drop
    assert tripped and "hard stop 40.00" in tripped[0]["reason"]
    assert "hard stop" in (lanes.reserve("phaser", "p1", 0.01, clock() + 60, 29.0) or "")


def test_e3_phaser_runtime_sizing_and_fail_closed_resolver(monkeypatch):
    s = 3757.91 / 80000  # the measured identity-2 pod unit
    rt_a = stages.phaser_runtime_seconds(P5, [0, 1, 2, 3], s)
    rt_b = stages.phaser_runtime_seconds(P5, [92, 93, 94, 95], s)
    assert rt_a % 300 == 0 and rt_b % 300 == 0
    assert max(rt_a, rt_b) <= stages.PHASER_RUNTIME_CAP_SECONDS
    assert stages.phaser_runtime_seconds(P5, [0, 1, 2, 3], 1.1 * s) > rt_a  # slower = longer
    # every shard of the block fits its own sized window under the study's stop rule
    for shards, rt in (([0, 1, 2, 3], rt_a), ([92, 93, 94, 95], rt_b)):
        fit = rule4x.shard_fit(
            P5,
            s * rule4x.CONTENTION_FACTOR,
            stages.PHASER_SETUP_ALLOWANCE_SECONDS,
            rt - stages.SOFT_MARGIN_SECONDS,
            only=shards,
        )
        assert fit["fits"], fit
    with pytest.raises(stages.StageError, match="12 h|cap"):
        stages.phaser_runtime_seconds(P5, [95], 0.2)
    with pytest.raises(stages.StageError):
        stages.phaser_runtime_seconds(P5, [0], None)
    monkeypatch.setattr(stages, "RUNTIME_RESOLVER", lambda prof, rng: 7200)
    st = stages.stage(P5, "phaser-0-3", created=1_800_000_000.0)
    assert st.max_runtime_seconds == 7200 and st.tasks[0]["timeout_seconds"] == 7200
    assert "2027-01-15T09:50:00+00:00" in " ".join(st.tasks[0]["argv"])  # create + 2 h - 10 min

    def refuse(prof, rng):
        raise stages.StageError("no verdict")

    monkeypatch.setattr(stages, "RUNTIME_RESOLVER", refuse)
    with pytest.raises(stages.StageError, match="no verdict"):
        stages.stage(P5, "phaser-0-3")
    assert stages.stage(P5, "identity", commit=COMMIT).max_runtime_seconds == 9000


def test_e3_identity_timing_reports_slowest_nested_unit():
    docs = [
        {
            "unit_wall_seconds": {"identity|a": 3600.0, "identity-control|a": 400.0},
            "unit_cost_frame_worlds": {"identity|a": 80000, "identity-control|a": 5000},
        },
        {
            "unit_wall_seconds": {"identity|b": 4400.0},
            "unit_cost_frame_worlds": {"identity|b": 80000},
        },
    ]
    t = identity.timing(docs)
    assert t["slowest_unit_seconds_per_frame_world"] == pytest.approx(4400.0 / 80000)
    assert t["slowest_entry_seconds_per_frame_world"] == pytest.approx(400.0 / 5000)
    assert (
        "4x" in rule4x.SPEEDUP_WAIVERS[SID]
        and rule4x.evaluate_rule(
            s_mac=0.015,
            s_pod=0.06,
            mac_shard_cost=8_090_000,
            pod_shard_cost=340_000,
            seed_s=600,
            setup_s=600,
            waves=1,
            stocked=True,
            window_s=40000,
            fits=True,
            waiver=rule4x.SPEEDUP_WAIVERS[SID],
        )["pass"]
    )


def test_e3_agent_waits_for_the_runner_go(tmp_path):
    v = make_volume(tmp_path / "vol")
    out = study_dir(v) / "phaseR/run-v1/shard-0"
    plan = make_plan(v, [eval_task("shard-0", 0, out)], await_go=True)
    agent = make_agent(v, plan)
    agent.run_setup()
    agent.place_gov(v["gov_sha"], v["gov"])
    assert agent.setup["state"] == "ready"
    for _ in range(20):
        agent.schedule_once()
    h = agent.health()
    assert h["await_go"] and h["go_epoch"] is None
    assert all(t["started"] is None for t in h["tasks"])  # ready, but no go: nothing starts
    server, url = serve(agent)
    try:
        c = podrun.StudyAgentClient(url, "tok")
        with pytest.raises(Exception):
            c.post_json("/go", {})  # unauthenticated
    finally:
        server.shutdown()
    assert agent.give_go() == agent.give_go()  # idempotent
    drive(agent)
    assert agent.tasks["shard-0"]["state"] == "ok"
    with pytest.raises(task_agent.PlanError):
        task_agent.validate_plan(make_plan(v, [], await_go="yes"))
    st = stages.Stage("phaser-0-3", "V5H", "phaser", (8,), 3600)
    assert stages.build_plan(
        P5,
        st,
        commit=COMMIT,
        archive_sha256=v["archive_sha"],
        runtime_id=RID,
        checkpoints=[],
        artifact_checkpoints=[],
        governance=[],
        vcpu=8,
        pod_name="rpf-frp5h-x--run-1",
        created=time.time(),
    )["await_go"]


def test_e3_rule4x_money_checks_and_sizing_refusal(tmp_profile, tmp_path):
    s = 0.047
    verdict = {
        "status": "PASS",
        "timing": {
            "mac": {"seconds_per_frame_world": 0.015},
            "pod": {"seconds_per_frame_world": 0.0458, "slowest_unit_seconds_per_frame_world": s},
        },
    }
    dest = tmp_path / "dest"
    dest.mkdir()
    base = dict(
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
    )
    ok = rule4x.check(
        tmp_profile,
        COMMIT,
        lane_headroom=59.0,
        account_headroom=62.0,
        balance_headroom=60.0,
        attributed_drop=0.6,
        stop_usd=40.0,
        **base,
    )
    assert ok["pass"], ok.get("reasons")
    assert ok["speedup_waiver"] and ok["inputs"]["waves"] == 1
    assert 20 < ok["inputs"]["remaining_blocks_projected_usd"] < 38
    assert ok["inputs"]["one_wave_headroom_usd"] == 59.0
    # the account cap (not the lane) binds -> two waves -> refused
    two = rule4x.check(
        tmp_profile,
        COMMIT,
        lane_headroom=59.0,
        account_headroom=30.0,
        attributed_drop=0.6,
        stop_usd=40.0,
        **base,
    )
    assert not two["pass"] and two["inputs"]["waves"] == 2
    # projected spend too close to the $40 hard stop -> refused, with the numbers recorded
    near = rule4x.check(
        tmp_profile, COMMIT, lane_headroom=59.0, attributed_drop=15.0, stop_usd=40.0, **base
    )
    assert not near["pass"] and any("hard stop" in r for r in near["reasons"])
    # a block over 12 h is a recorded refusal, not a crash
    slow = dict(verdict, timing=dict(verdict["timing"]))
    slow["timing"]["pod"] = dict(verdict["timing"]["pod"], slowest_unit_seconds_per_frame_world=0.2)
    big = rule4x.check(tmp_profile, COMMIT, lane_headroom=59.0, **dict(base, verdict=slow))
    assert not big["pass"] and any("12 h" in r or "cap" in r for r in big["reasons"])


def test_e4_speed_floor_sizes_and_projects_at_least_the_slow_host():
    assert P5.phaser_speed_floor == 0.052
    assert rule4x.sizing_speed(P5, 0.0077) == 0.052 and rule4x.sizing_speed(P5, 0.06) == 0.06
    assert rule4x.sizing_speed(P5, None) is None
    rts = [stages.phaser_runtime_seconds(P5, b, 0.052) for b in stages.phaser_blocks(96, 4)]
    assert 7 * 3600 < min(rts) and max(rts) < 11 * 3600
    worst = sum(stages.Stage("x", "V5H", "phaser", (8,), rt).worst_case_usd(0.24) for rt in rts)
    assert worst < 50.0  # fits the $60 lane after the spend so far


def speed_code(seconds):
    return f"import json;print(json.dumps({{'seconds': {seconds}}}))"


@pytest.mark.parametrize("probe,refused", [(5.0, True), (2.0, False), ("bad", True)])
def test_e4_speed_probe_refuses_a_slow_host_before_go(tmp_path, monkeypatch, probe, refused):
    v = make_volume(tmp_path / "vol")
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v["mac"] / "artifacts"))
    st = block_stage(tmp_path, "phaser-8-11")
    monkeypatch.setattr(podrun.StageRunner, "stage_for", lambda self, now: st)
    code = "raise SystemExit(3)" if probe == "bad" else speed_code(probe)
    rp = PodRp(v, speed_code=code)
    try:
        r = runner_for(tmp_path, v, rp, st, Clock(), speed_reference=1.0)
        rc = r.run()
    finally:
        rp.close()
    agent = rp.agents["pod1"]
    if refused:
        assert rc == 3 and "speed probe" in r.stop_reason
        assert agent.go_at is None
        assert all(t["started"] is None for t in agent.tasks.values())
        row = next(iter(r.lanes.read()["pods"].values()))
        assert row["cpu_rejected"]["reason"].startswith("speed probe")
        held = lanes_mod.Lanes.held_claims(r.lanes.read())
        assert not any(k.startswith("phaser/shard-8") for k in held["once"])
    else:
        assert agent.go_at is not None
        assert agent.setup["steps"]["speed_probe"]["seconds"] == 2.0


def test_e4_speed_reference_reads_the_identity_pod_status(tmp_path):
    d = tmp_path / "pods" / "rpf-frp5h-identity-x"
    d.mkdir(parents=True)
    status = {
        "study_id": SID,
        "commit": COMMIT,
        "tasks": [{"id": "identity-0"}],
        "setup": {"steps": {"speed_probe": {"status": "ok", "seconds": 7.5}}},
    }
    (d / "status.json").write_text(json.dumps(status))
    assert podrun.speed_reference(P5, COMMIT, tmp_path) == 7.5
    assert podrun.speed_reference(P5, "cd" * 20, tmp_path) is None


@pytest.mark.parametrize(
    "need,refused,free_none", [(1 << 60, True, False), (1, False, False), (1, True, True)]
)
def test_s2_e3_volume_space_gate_before_go(tmp_path, monkeypatch, need, refused, free_none):
    """S2 addendum P1 E3 (the shared runner): a Phase R pod gets its /go only if the network
    volume reports at least the profile's need free; else it is deleted before any task and its
    attempt is not spent."""
    v = make_volume(tmp_path / "vol")
    monkeypatch.setattr(task_agent, "MAC_ARTIFACTS", str(v["mac"] / "artifacts"))
    monkeypatch.setattr(profile.StudyProfile, "volume_need_bytes", lambda self, n: need)
    if free_none:  # an unreadable volume is refused (fail closed)
        monkeypatch.setattr(task_agent, "volume_free_bytes", lambda root: None)
    st = block_stage(tmp_path, "phaser-8-11")
    monkeypatch.setattr(podrun.StageRunner, "stage_for", lambda self, now: st)
    rp = PodRp(v, speed_code=speed_code(1.0))
    try:
        r = runner_for(tmp_path, v, rp, st, Clock(), speed_reference=1.0)
        rc = r.run()
    finally:
        rp.close()
    agent = rp.agents["pod1"]
    assert free_none or agent.health()["volume_free_bytes"] > 0
    assert "volume_usage" not in agent.setup["steps"]  # FRP-v5-H: no quota, no count
    if refused:
        assert rc == 3 and "network volume free" in r.stop_reason
        assert agent.go_at is None
        assert all(t["started"] is None for t in agent.tasks.values())
        row = next(iter(r.lanes.read()["pods"].values()))
        assert row["cpu_rejected"]["reason"].startswith("volume free")
    else:
        assert agent.go_at is not None


def test_s2_e3_agent_counts_the_volume_only_when_the_plan_asks(tmp_path):
    v = make_volume(tmp_path)
    agent = make_agent(v, make_plan(v, [], count_volume=True))
    agent.run_setup()
    used = agent.setup["steps"]["volume_usage"]["used_bytes"]
    assert used and used >= len(v["gov"])
    plain = make_agent(v, make_plan(v, [], name="rpf-frp5h-test--run-2"), work="w2")
    plain.run_setup()
    assert "volume_usage" not in plain.setup["steps"]
