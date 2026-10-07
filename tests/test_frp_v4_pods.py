"""Tests for the FRP-v4 RunPod pod runner (research/frp_v4_20261007/pods). No network: every
RunPod call goes to a fake; the task agent runs in-process on 127.0.0.1 against a fake volume
directory, its tasks are tiny stub modules from a fake repo archive."""

from __future__ import annotations

import base64
import dataclasses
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

from research.frp_v4_20261007 import podenv, spec
from research.frp_v4_20261007.pods import lanes as lanes_mod
from research.frp_v4_20261007.pods import podrun, stages, task_agent
from research.runpod_fanout import jobspec, serverless
from research.runpod_fanout.rp_client import RpClient, RunPodError

COMMIT = "ab" * 20
FR = spec.FIDELITY_RUN  # the fidelity results root (G8: fidelity-r2)
RID = "0123456789abcdef"
CHEAP_PROBE = "import json;print(json.dumps({'torch':'2.9.1+cpu','numpy':'1.26.4'}))"
# The overlay probe against the fake runtime (``FAKE_RUNTIME``): imports numpy / torch /
# tensorboard through the venv wrapper and reports versions, files, prefix and sys.path.
CHEAP_VERIFY = (
    "import json,sys,numpy,torch,tensorboard\n"
    "f={k:sys.modules[k].__file__ for k in ('numpy','torch','tensorboard')}\n"
    "r={'torch':torch.__version__,'numpy':numpy.__version__,'tensorboard':tensorboard.__version__,"
    "'events':1,'prefix':sys.prefix,'path':sys.path,'files':f}\n"
    "print(json.dumps(r))"
)
# Stand-ins installed into the fake runtime venv's site-packages: like the real runtime, torch's
# tensorboard bridge needs a ``tensorboard`` distribution (absent unless runtime_tb=True).
FAKE_RUNTIME = {
    "numpy/__init__.py": "__version__ = '1.26.4'\n",
    "torch/__init__.py": "__version__ = '2.9.1+cpu'\n",
    "torch/utils/__init__.py": "",
    "torch/utils/tensorboard/__init__.py": (
        "import os\nimport tensorboard  # noqa: F401 (as torch.utils.tensorboard does)\n\n\n"
        "class SummaryWriter:\n"
        "    def __init__(self, log_dir):\n        self.d = log_dir\n\n"
        "    def add_scalar(self, *args):\n        pass\n\n"
        "    def close(self):\n        open(os.path.join(self.d, 'events.out.fake'), 'w').close()\n"
    ),
    "fakepresent-1.0.dist-info/METADATA": "Name: fakepresent\nVersion: 1.0\n",
}
FAKE_TENSORBOARD = {"tensorboard/__init__.py": "__version__ = '2.20.0'\n"}
# The fake repo's study modules the real ``pods/setup_probe.py`` imports (``spec`` and
# ``supervise.child_env`` with the real semantics: PYTHONPATH = the repo only).
FAKE_SPEC = """from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PYTHON = Path({python!r})
"""
FAKE_SUPERVISE = """import os
from research.frp_v4_20261007 import spec
CHILD_THREAD_ENV = {"OMP_NUM_THREADS": "1", "SNAKE_DQN_DEVICE": "cpu"}
def child_env(base=None):
    env = dict(os.environ if base is None else base)
    env.update(CHILD_THREAD_ENV)
    env["PYTHONPATH"] = str(spec.REPO)
    return env
"""
# A stand-in for the hazard / training launch: the task re-launches spec.PYTHON with
# supervise.child_env() (as run_supervised does) and the child imports the training stack.
HAZARD_STUB = """import json, subprocess, sys
from research.frp_v4_20261007 import spec
from research.frp_v4_20261007.supervise import child_env
r = subprocess.run([str(spec.PYTHON), "-c", "import src.training.apex_learner, tensorboard;"
                    "print(tensorboard.__file__)"], env=child_env(), cwd=str(spec.REPO),
                   capture_output=True, text=True)
with open(sys.argv[1], "w") as fh:
    json.dump({"rc": r.returncode, "out": r.stdout, "err": r.stderr[-500:]}, fh)
sys.exit(r.returncode)
"""
# A stand-in for ``<venv>/bin/python -m pip``: ``install`` logs its argv and writes one
# dist-info per requirement line (+ the names in fakepip.json "extra"); ``freeze`` lists them.
FAKE_PIP = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(here, "fakepip.json")))
args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]
if args[0] == "install":
    with open(os.path.join(here, "fakepip.calls.json"), "a") as fh:
        fh.write(json.dumps(args) + "\\n")
    if cfg.get("rc"):
        sys.stderr.write("boom")
        sys.exit(cfg["rc"])
    target = opt("--target")
    rows = [line.split()[0].split("==") for line in open(opt("-r")) if line.strip()]
    for name in cfg.get("bare_dirs", []):
        os.makedirs(os.path.join(target, name))
    for rel, text in cfg.get("files", {}).items():
        os.makedirs(os.path.dirname(os.path.join(target, rel)), exist_ok=True)
        open(os.path.join(target, rel), "w").write(text)
    for name, version in rows + [r.split("==") for r in cfg.get("extra", [])]:
        d = os.path.join(target, f"{name.replace('-', '_')}-{version}.dist-info")
        os.makedirs(d)
        open(os.path.join(d, "METADATA"), "w").write(f"Name: {name}\\nVersion: {version}\\n")
        os.makedirs(os.path.join(target, name.replace("-", "_")), exist_ok=True)
elif args[0] == "freeze":
    path = opt("--path")
    if cfg.get("freeze_junk"):
        print(cfg["freeze_junk"])
    for d in sorted(os.listdir(path)):
        if d.endswith(".dist-info"):
            name, version = d[: -len(".dist-info")].rsplit("-", 1)
            print(f"{name}=={version}")
"""
STUB = """import json, os, sys, time
args = dict(a.split("=", 1) for a in sys.argv[1:])
if "out" in args:
    with open(args["out"], "w") as fh:
        json.dump(dict(os.environ), fh)
time.sleep(float(args.get("sleep", "0")))
sys.exit(int(args.get("rc", "0")))
"""
FIDELITY_STUB = """import json, os, sys
here = os.path.dirname(__file__)
paths = json.load(open(os.path.join(here, "_test_paths.json")))
check = sys.argv[1]
d = os.path.join(paths["artifacts"], "frp-v4-20261007", paths["fidelity_run"], check)
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "result.json"), "w") as fh:
    json.dump({"check": check, "argv": sys.argv[1:], "platform": os.environ["FRP_V4_PLATFORM"]}, fh)
sys.exit(1 if check in paths.get("fail", []) else 0)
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


# ---------------------------------------------------------------- fake volume


def tar_bytes(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in sorted(files.items()):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_volume(tmp, extra_files=None, fail=(), runtime_tb=True):
    tmp = Path(tmp)
    mac = tmp / "mac"
    probe = Path(__file__).resolve().parents[1] / "research/frp_v4_20261007/pods/setup_probe.py"
    files = {
        "research/__init__.py": "",
        "research/frp_v4_20261007/__init__.py": "",
        "research/frp_v4_20261007/stubtask.py": STUB,
        "research/frp_v4_20261007/fidelity.py": FIDELITY_STUB,
        "research/frp_v4_20261007/_test_paths.json": json.dumps(
            {
                "artifacts": str(mac / "artifacts"),
                "fail": list(fail),
                "fidelity_run": spec.FIDELITY_RUN,
            }
        ),
        "research/frp_v4_20261007/spec.py": FAKE_SPEC.format(python=str(mac / "venv/bin/python")),
        "research/frp_v4_20261007/supervise.py": FAKE_SUPERVISE,
        "research/frp_v4_20261007/hazardstub.py": HAZARD_STUB,
        "research/frp_v4_20261007/pods/__init__.py": "",
        "research/frp_v4_20261007/pods/setup_probe.py": probe.read_text(),
        "src/__init__.py": "",
        "src/x.py": "X = 1\n",
        "src/training/__init__.py": "",
        "src/training/apex_learner.py": "from torch.utils.tensorboard import SummaryWriter  # noqa\n",
        "src/training/apex_actor.py": "import torch  # noqa: F401\n",
        "src/training/gate_world.py": "import numpy  # noqa: F401\n",
        "src/scripts/apex_train.py": (
            "import argparse\nimport torch  # noqa: F401\n"
            "if __name__ == '__main__':\n    argparse.ArgumentParser().parse_args()\n"
        ),
    }
    files.update(extra_files or {})
    blob = tar_bytes(files)
    vol = tmp / "vol" / "rpf"
    (vol / "commits" / COMMIT).mkdir(parents=True)
    (vol / "commits" / COMMIT / "repo.tar.gz").write_bytes(blob)
    rdir = vol / "runtime" / RID
    # a real (empty) venv as the shared runtime, with stand-in packages (see FAKE_RUNTIME)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(rdir / "evenv")], check=True)
    rsp = task_agent.runtime_site_packages(rdir / "evenv")
    for rel, text in {**FAKE_RUNTIME, **(FAKE_TENSORBOARD if runtime_tb else {})}.items():
        (rsp / rel).parent.mkdir(parents=True, exist_ok=True)
        (rsp / rel).write_text(text)
    (rdir / "READY.json").write_text(json.dumps({"torch": "2.9.1+cpu", "numpy": "1.26.4"}))
    (vol / "ckpt").mkdir()
    ck = b"hero-weights"
    ck_sha = hashlib.sha256(ck).hexdigest()
    (vol / "ckpt" / f"{ck_sha}.pth").write_bytes(ck)
    gov = b'{"ratified": true}\n'
    return {
        "tmp": tmp,
        "vol": vol,
        "mac": mac,
        "files": files,
        "archive_sha": hashlib.sha256(blob).hexdigest(),
        "ckpt": {"name": "hero.pth", "sha256": ck_sha},
        "gov": gov,
        "gov_sha": hashlib.sha256(gov).hexdigest(),
    }


def make_plan(v, tasks, vcpu=4, name="rpf-frp4-test--run-1", soft=None, hard=None, **over):
    now = time.time()
    plan = {
        "schema": task_agent.PLAN_SCHEMA,
        "study_id": spec.STUDY_ID,
        "commit": COMMIT,
        "archive_sha256": v["archive_sha"],
        "runtime_id": RID,
        "checkpoints": [v["ckpt"]],
        "governance": [{"sha256": v["gov_sha"], "dest": f"ratifications/{COMMIT}.json"}],
        "tasks": tasks,
        "vcpu": vcpu,
        "lane": "R4",
        "platform": "runpod-pod",
        "pod_name": name,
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
    kw.setdefault("overlay_pins", ())
    kw.setdefault("overlay_verify_code", CHEAP_VERIFY)
    kw.setdefault("spawn_children", 2)  # the b3 spawn check, small (the real count: own test)
    return task_agent.Agent(
        plan,
        volume_root=v["vol"],
        work=v["tmp"] / work,
        mac_venv=v["mac"] / "venv",
        mac_artifacts=v["mac"] / "artifacts",
        mac_ckpt_dir=v["mac"] / "saved_snakes",
        **kw,
    )


def stub(tid, out=None, rc=0, sleep=0.0, slots=1, after=(), timeout=60):
    argv = ["-m", "research.frp_v4_20261007.stubtask", f"rc={rc}", f"sleep={sleep}"]
    if out:
        argv.append(f"out={out}")
    return {
        "id": tid,
        "argv": argv,
        "slots": slots,
        "after": list(after),
        "timeout_seconds": timeout,
    }


def drive(agent, until=lambda a: a.all_finished_at is not None, timeout=30.0, check=None):
    t0 = time.time()
    while not until(agent):
        agent.schedule_once()
        if check:
            check(agent)
        if time.time() - t0 > timeout:
            raise AssertionError(f"agent did not finish: {agent.health()['tasks']}")
        time.sleep(0.05)


def serve(agent):
    server = ThreadingHTTPServer(("127.0.0.1", 0), task_agent.make_handler(agent))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# ---------------------------------------------------------------- allow-list


def test_argv_allow_list_is_enforced_on_both_sides(tmp_path):
    ok = [
        "-m",
        "research.frp_v4_20261007.evaluate",
        "run",
        "--shard",
        "7",
        "--out",
        "/Users/x/a-b/shard-7",
        "--deadline-utc",
        "2026-10-07T12:00:00+00:00",
    ]
    assert task_agent.validate_argv(ok) == ok
    bad = [
        ["research.frp_v4_20261007.fidelity", "f1"],  # no -m
        ["-c", "import os"],
        ["-m", "research.frp_v3_20261005.fidelity"],  # another package
        ["-m", "research.frp_v4_20261007.pods.task_agent"],  # nested module
        ["-m", "os"],
        ["-m", "research.frp_v4_20261007.fidelity", "f1; rm -rf /"],
        ["-m", "research.frp_v4_20261007.fidelity", "$(id)"],
        ["-m", "research.frp_v4_20261007.fidelity", "a b"],
        ["-m", "research.frp_v4_20261007.fidelity", ""],
        ["-m", "research.frp_v4_20261007.fidelity", "x" * 600],
        ["-m", "research.frp_v4_20261007.fidelity"] + ["a"] * 70,
        "-m research.frp_v4_20261007.fidelity",
    ]
    for argv in bad:
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_argv(argv)
    # Mac side: the catalogue only builds allow-listed argv; a hand-built bad task is refused
    with pytest.raises(task_agent.PlanError):
        stages._task("x", ["-m", "os", "system"], 1, 10)
    # pod side: a plan with a bad argv never constructs an agent
    v = make_volume(tmp_path)
    plan = make_plan(
        v,
        [{"id": "a", "argv": ["-m", "subprocess"], "slots": 1, "after": [], "timeout_seconds": 5}],
    )
    with pytest.raises(task_agent.PlanError):
        make_agent(v, plan)
    for bad_plan in (
        make_plan(v, [stub("a", slots=3)], vcpu=4),  # slots > pool
        make_plan(v, [stub("a", after=["b"]), stub("b")]),  # forward dependency
        make_plan(v, [stub("a"), stub("a")]),  # duplicate id
        make_plan(v, [], study_id="frp-v3-20261005"),
        make_plan(v, [], governance=[{"sha256": v["gov_sha"], "dest": "../escape.json"}]),
        make_plan(v, [], checkpoints=[{"name": "../x.pth", "sha256": v["ckpt"]["sha256"]}]),
        make_plan(v, [], lane="X9"),
    ):
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_plan(bad_plan)


def test_podenv_contract_constants_match_the_agent():
    assert task_agent.MAC_ARTIFACTS == str(podenv.MAC_ARTIFACTS)
    assert task_agent.MAC_CKPT_DIR == str(podenv.MAC_CHECKPOINT_DIR)
    assert task_agent.MAC_VENV == str(podenv.MAC_VENV)
    assert task_agent.NUMERICS_ENV == podenv.NUMERICS_ENV
    assert set(task_agent.PLATFORMS) == {"runpod-pod"} <= set(podenv.CLOUD_PLATFORMS)
    assert task_agent.STUDY_ID == spec.STUDY_ID


# ---------------------------------------------------------------- stage catalogue


def test_stage_catalogue_tasks_shards_and_deadlines():
    fid = stages.stage("fidelity")
    # a full fidelity stage (6 one-slot checks + hazard's 4 slots, at once) needs 32 vCPU
    assert fid.lane == "R4" and fid.vcpu_prefs == (32,) and fid.max_runtime_seconds == 3 * 3600
    by_id = {t["id"]: t for t in fid.tasks}
    for c in ("f1", "f2", "f3", "f4", "f5", "f6"):
        assert by_id[c]["slots"] == 1 and by_id[c]["argv"][1:] == [
            "research.frp_v4_20261007.fidelity",
            c,
        ]
    assert by_id["hazard"]["slots"] == spec.TRAIN_SLOTS_POD
    assert set(by_id["verdict"]["after"]) == {"f1", "f2", "f3", "f4", "f5", "f6", "hazard"}
    assert fid.pull == tuple(f"{FR}/{c}" for c in ("f1", "f2", "f3", "f4", "f5", "f6", "hazard"))
    assert "output" not in by_id["verdict"]
    # hazard --recovery alone (the live state): 4 slots -> 8 vCPU first, 16 / 32 accepted
    only_hazard = {c: "skip" for c in ("f1", "f2", "f3", "f4", "f5", "f6")}
    hz = stages.stage("fidelity", modes=dict(only_hazard, hazard="recovery"))
    assert hz.vcpu_prefs == (8, 16, 32) and hz.max_runtime_seconds == 3 * 3600
    assert [t["id"] for t in hz.tasks] == ["hazard", "verdict"]
    assert hz.claims() == {"live": ["fidelity/fidelity"], "once": []}
    b4f = stages.stage("fidelity-b4")
    assert b4f.lane == "B4" and b4f.vcpu_prefs == (8, 16, 32)
    assert [t["argv"][2:] for t in b4f.tasks] == [["b4cap"], ["verdict", "--arm", "B4"]]
    # training: one seed per pod, 8 vCPU (4 slots) first, 16 / 32 accepted
    for arm in ("R4", "B4"):
        for s in spec.SEEDS:
            ts = stages.stage(f"train-{arm.lower()}-s{s}")
            assert ts.lane == arm and ts.seeds == (s,) and ts.vcpu_prefs == (8, 16, 32)
            assert ts.max_runtime_seconds == int(6.75 * 3600)
            assert [t["argv"][2:] for t in ts.tasks] == [["run", "--arm", arm, "--seed", str(s)]]
            assert ts.tasks[0]["slots"] == spec.TRAIN_SLOTS_POD
            assert ts.pull == (f"train/arm-{arm}/seed-{s}",)
            assert ts.claims() == {"live": [f"train/{arm}/seed-{s}"], "once": []}
    for retired in ("train-r4-a", "train-r4-b", "train-b4-a", "train-b4-b", "phaser-1"):
        with pytest.raises(stages.StageError, match="retired"):
            stages.stage(retired)
    with pytest.raises(stages.StageError, match="seed 25"):
        stages.stage("train-r4-s25")
    created = 1_800_000_000.0
    # Phase R: aligned blocks of 4 / 8 / 16 shards; pod size from the block (one wave)
    b16 = stages.stage("phaser-16-31", created=created)
    assert b16.shards == tuple(range(16, 32)) and b16.vcpu_prefs == (32,)
    b8 = stages.stage("phaser-8-15", created=created)
    assert b8.shards == tuple(range(8, 16)) and b8.vcpu_prefs == (16, 32)
    b4blk = stages.stage("phaser-12-15", created=created)
    assert b4blk.vcpu_prefs == (8, 16)  # at most 2x the smallest fitting size
    assert stages.stage("phaser-48-59", created=created).shards == tuple(range(48, 60))  # clip
    for bad in ("phaser-2-5", "phaser-0-14", "phaser-48-63", "phaser-60-63", "phaser-0-31"):
        with pytest.raises(stages.StageError):
            stages.stage(bad, created=created)
    p1 = stages.stage("phaser-12-15", created=created)
    t = p1.tasks[3]["argv"]
    iso = stages.iso_utc(created + 3 * 3600 - 1200)
    assert iso.endswith("+00:00")
    assert t == [
        "-m",
        "research.frp_v4_20261007.evaluate",
        "run",
        "--tiers",
        "1,2",
        "--shards",
        "60",
        "--shard",
        "15",
        "--out",
        str(spec.PHASE_R_ROOT / "run-v1" / "shard-15"),
        "--deadline-utc",
        iso,
    ]
    assert p1.pull[3] == "phaseR/run-v1/shard-15" and p1.lane == "R4" and p1.attempt == 1
    assert p1.claims()["live"][0] == "phaser/R4/shard-12"
    assert p1.claims()["once"][0] == "phaser/R4/shard-12/attempt-1"
    pb = stages.stage("phaser-b4-48-59", created=created)
    assert pb.lane == "B4" and pb.tasks[-1]["argv"][4] == "3"
    assert pb.tasks[-1]["argv"][10] == str(spec.PHASE_R_ROOT / "run-v1" / "b4-shard-59")
    assert pb.claims()["once"][-1] == "phaser/B4/shard-59/attempt-1"
    assert stages.stage("phaser-32-47", shards=48, created=created).shards[-1] == 47
    with pytest.raises(stages.StageError):
        stages.stage("phaser-48-51", shards=48, created=created)
    fetch = stages.stage("fetch")
    assert fetch.tasks == () and fetch.vcpu_prefs == (2,)
    names = stages.all_stage_names()
    assert len(names) == 2 + 10 + 15 + 15 + 1
    for n in names:
        st = stages.stage(n, created=created)
        jid = podrun.job_id_for(st, "f" * 40)
        assert stages.forbidden_fragment(n) is None and stages.forbidden_fragment(jid) is None
        assert f"rpf-{jid}--run-20261007T000000Z-1".startswith(podrun.NAME_PREFIX)
    with pytest.raises(stages.StageError):
        stages.stage("strict-gate")
    # worst case = rate x (max runtime + delete grace + 1 min) x 1.02
    assert fid.worst_case_usd(0.96) == pytest.approx(
        1.02 * 0.96 * (3 * 3600 + 360) / 3600, abs=1e-4
    )


def test_plan_governance_pins_and_checkpoints(tmp_path):
    allow = jobspec.load_allowlist()
    rows = stages.plan_checkpoints(allow)
    assert [r["name"] for r in rows][-1] == spec.STEP0_NAME and len(rows) == 5
    assert rows[0]["sha256"] == spec.CHAMPION[1]
    with pytest.raises(stages.StageError):
        stages.plan_checkpoints({k: v for k, v in allow.items() if k != spec.STEP0_SHA256})
    files = []
    for name, dest in (
        ("r.json", f"ratifications/{COMMIT}.json"),
        ("n.json", "namespaces/namespace_report.json"),
        ("e.json", "namespaces/training_exclusions.json"),
    ):
        (tmp_path / name).write_text(json.dumps({"f": name}))
        files.append((tmp_path / name, dest))
    gov, blobs = stages.governance_pins(COMMIT, files)
    assert [g["dest"] for g in gov] == [d for _, d in files]
    assert all(hashlib.sha256(blobs[g["sha256"]]).hexdigest() == g["sha256"] for g in gov)
    assert [d for _, d in stages.governance_files(COMMIT)] == [d for _, d in files]
    st = stages.stage("phaser-0-15", created=1_800_000_000)
    plan = stages.build_plan(
        st,
        commit=COMMIT,
        archive_sha256="1" * 64,
        runtime_id=RID,
        checkpoints=rows,
        governance=gov,
        vcpu=32,
        pod_name="rpf-frp4-phaser-0-abababab--run-x-1",
        created=1_800_000_000,
    )
    assert plan["hard_deadline_epoch"] == 1_800_000_000 + 3 * 3600
    assert plan["soft_deadline_epoch"] == plan["hard_deadline_epoch"] - 1200
    assert plan["self_delete_epoch"] == plan["hard_deadline_epoch"] + 300
    assert task_agent.validate_plan(plan)["tasks"][0]["slots"] == 1
    with pytest.raises(stages.StageError):
        stages.build_plan(
            st,
            commit=COMMIT,
            archive_sha256="1" * 64,
            runtime_id=RID,
            checkpoints=rows,
            governance=gov,
            vcpu=32,
            pod_name="rpf-frp4-gate-1",
            created=1_800_000_000,
        )


def test_preconditions_fail_closed(tmp_path):
    gov = tmp_path / "g.json"
    gov.write_text("{}")
    good = dict(
        repo=tmp_path,
        git_fn=lambda r: {"head": COMMIT, "dirty": []},
        fidelity_fn=lambda: "PASS",
        b4_verdict_fn=lambda: "PASS",
        train_status_fn=lambda seed, arm: "ok",
        cap_fn=lambda: [],
        train_fidelity_fn=lambda commit, arm: [],
        governance=[(gov, "ratifications/x.json")],
    )
    c = stages.Checks(**good)
    fresh = stages.Checks(**dict(good, train_status_fn=lambda seed, arm: None))
    for name in ("fidelity", "phaser-0-3", "fetch"):
        assert stages.preconditions(stages.stage(name), COMMIT, c) == []
    assert stages.preconditions(stages.stage("train-r4-s20"), COMMIT, fresh) == []
    # a seed whose run is already ok (pulled) is never trained again; unreadable fails closed
    assert any(
        "seed 20 is already ok" in p
        for p in stages.preconditions(stages.stage("train-r4-s20"), COMMIT, c)
    )

    def unreadable(seed, arm):
        raise OSError("disk")

    broken = stages.Checks(**dict(good, train_status_fn=unreadable))
    assert any(
        "unreadable" in p
        for p in stages.preconditions(stages.stage("train-r4-s21"), COMMIT, broken)
    )
    c = fresh  # the train cases below need a seed that has not run yet
    assert stages.preconditions(stages.stage("train-b4-s20"), COMMIT, c, balance=36.0) == []
    bad = stages.preconditions(stages.stage("train-b4-s20"), COMMIT, c, balance=35.99)
    assert any("36" in p for p in bad)
    assert any(
        "not read" in p for p in stages.preconditions(stages.stage("fidelity-b4"), COMMIT, c)
    )
    c2 = stages.Checks(
        **dict(
            good,
            git_fn=lambda r: {"head": "cd" * 20, "dirty": [" M x.py"]},
            governance=[(tmp_path / "missing.json", "x.json")],
        )
    )
    out = stages.preconditions(stages.stage("fidelity"), COMMIT, c2)
    assert len(out) == 3
    good = dict(good, train_status_fn=lambda seed, arm: None)
    c3 = stages.Checks(**dict(good, fidelity_fn=lambda: "NOT_PASSED"))
    assert stages.preconditions(stages.stage("train-r4-s24"), COMMIT, c3)
    c4 = stages.Checks(**dict(good, b4_verdict_fn=lambda: "KILL"))
    assert stages.preconditions(stages.stage("train-r4-s20"), COMMIT, c4) == []
    assert stages.preconditions(stages.stage("train-b4-s20"), COMMIT, c4, balance=40)
    c5 = stages.Checks(**dict(good, train_status_fn=lambda s, a: "ok" if s != 22 else "failed"))
    assert any(
        "seed 22" in p for p in stages.preconditions(stages.stage("phaser-16-31"), COMMIT, c5)
    )

    def boom():
        raise FileNotFoundError("no verdict")

    c6 = stages.Checks(**dict(good, fidelity_fn=boom))
    assert stages.preconditions(stages.stage("train-r4-s20"), COMMIT, c6)
    # G: Phase R needs the owner's pre-Phase-R cap decision
    c7 = stages.Checks(**dict(good, cap_fn=lambda: ["no cap decision file"]))
    assert any(
        "cap decision" in p for p in stages.preconditions(stages.stage("phaser-0-3"), COMMIT, c7)
    )
    assert stages.preconditions(stages.stage("fidelity"), COMMIT, c7) == []
    # F: once B4's floor is recorded, the balance no longer gates B4
    b4 = stages.stage("train-b4-s20")
    assert stages.preconditions(b4, COMMIT, c, 20.0, b4_floor_recorded=True) == []


# ---------------------------------------------------------------- lanes


def test_lane_reservation_math_and_balance_stops(tmp_path):
    clock = Clock(1_800_000_000.0)
    L = lanes_mod.Lanes(tmp_path / "ledger.json", clock=clock)
    h = 3 * 3600 + 300
    # not confirmed: no baseline, no row
    assert L.reserve("R4", "fidelity", "p0", 0.96, clock() + h, 40.0, confirm=False) is None
    assert L.read()["baseline_balance"] is None and L.read()["pods"] == {}
    assert L.reserve("R4", "fidelity", "p1", 0.96, clock() + h, 40.0) is None
    st = L.read()
    assert st["baseline_balance"] == 40.0
    fid = lanes_mod.reservation(0.96, clock(), clock() + h)
    assert fid == pytest.approx(1.02 * 0.96 * (h + 60) / 3600)
    assert L.totals(st)["R4"]["committed_usd"] == pytest.approx(fid, abs=1e-4)
    # a 6.75 h 32-vCPU training pod at $0.96 fits next to it ($3.04 + $6.75 < $14) ...
    train_until = clock() + int(6.75 * 3600) + 300
    assert L.reserve("R4", "train-r4-a", "p2", 0.96, train_until, 40.0) is None
    # ... a second one does not
    why = L.reserve("R4", "train-r4-a", "p3", 0.96, train_until, 40.0)
    assert why and "lane R4 cap" in why
    assert L.reserve("R4", "x", "p2", 0.1, clock() + 60, 40.0).startswith("pod name")
    # B4: balance floor 36 checked ONCE at B4's first launch (recorded), then only the cap
    L36 = lanes_mod.Lanes(tmp_path / "l36.json", clock=clock)
    assert "36" in L36.reserve("B4", "train-b4-a", "b0", 0.06, clock() + 3600, 35.99)
    assert L36.reserve("B4", "train-b4-a", "b0", 0.06, clock() + 3600, 36.0) is None
    # recorded only once that create succeeded: before bind the floor still applies
    assert L36.read()["lanes"]["B4"]["floor_checked"] is None
    assert "36" in L36.reserve("B4", "train-b4-b", "b0b", 0.06, clock() + 3600, 35.5)
    L36.bind("b0", "pod-b0", 0.06)
    assert L36.read()["lanes"]["B4"]["floor_checked"]["balance"] == 36.0
    assert L36.reserve("B4", "train-b4-b", "b0b", 0.06, clock() + 3600, 35.5) is None
    assert L.reserve("B4", "train-b4-a", "b1", 0.96, train_until, 40.0) is None
    assert "lane B4 cap" in L.reserve("B4", "fidelity-b4", "b2", 0.96, clock() + 2.1 * 3600, 40.0)
    # settle: released pods count at their billed estimate
    clock.t += 3600
    L.release("p1")
    L.release("b1")
    row = L.read()["pods"]["p1"]
    assert row["settled_usd"] == pytest.approx(1.02 * 0.96 * 3660 / 3600, abs=1e-4)
    L.release("p1", absent=True)  # idempotent once deleted
    assert L.read()["pods"]["p1"]["settled_usd"] == row["settled_usd"]
    # balance-delta check (d): attributed drop + REMAINING live reservations + new <= cap
    why = L.reserve("R4", "fetch", "f1", 0.06, clock() + 3900, 40.0 - 13.5)
    assert why and "balance check" in why and "remaining live" in why
    st = L.read()
    rem = L.totals(st)["R4"]["live_remaining_usd"]
    assert rem == pytest.approx(1.02 * 0.96 * (train_until - clock() + 60) / 3600, abs=1e-3)
    assert rem < L.totals(st)["R4"]["live_reserved_usd"]  # accrued spend is not double-counted
    assert L.reserve("R4", "fetch", "f1", 0.06, clock() + 3900, 40.0 - 7.0) is None
    # balance stops: R4 committed ~7.70 (p1 settled + p2 live), B4 ~1.0 (b1 settled): a drop
    # of 15.4 is > 14 + B4's 1.0 (R4 trips) but <= 8 + R4's 7.70 (B4 does not)
    stops = L.balance_stops(40.0 - 15.4)
    assert [s["lane"] for s in stops] == ["R4"]
    assert L.balance_stops(40.0 - 23.0)[0]["reason"].startswith("balance drop")
    L.mark_stopped("R4", "test stop")
    assert "stopped" in L.reserve("R4", "fetch", "f2", 0.06, clock() + 3900, 40.0)
    assert [s["lane"] for s in L.balance_stops(10.0)] == ["B4"]  # R4 already marked
    with pytest.raises(ValueError):
        L.review("R4", "  ")
    assert L.review("R4", "owner reviewed: billing lag") is True
    exp = L.expected_balance(L.read(), clock())  # baseline - accounted spend
    assert L.reserve("R4", "fetch", "f3", 0.06, clock() + 3900, exp) is None
    with pytest.raises(ValueError):  # the caps are pre-registered in the ledger
        with lanes_mod.Lanes(tmp_path / "ledger.json", caps={"R4": 20.0, "B4": 8.0}).locked():
            pass


class StopRp:
    def __init__(self):
        self.deleted = []

    def delete_pod(self, pod_id, confirm):
        assert confirm
        self.deleted.append(pod_id)


def test_enforce_balance_stops_deletes_the_lane_pods(tmp_path):
    clock = Clock(1_800_000_000.0)
    L = lanes_mod.Lanes(tmp_path / "ledger.json", clock=clock)
    assert L.reserve("R4", "train-r4-a", "r1", 0.96, clock() + 24300, 40.0) is None  # 6.62
    assert L.reserve("B4", "train-b4-a", "b1", 0.24, clock() + 7200, 40.0) is None  # 0.49
    L.bind("r1", "podR", 0.96)
    L.bind("b1", "podB", 0.24)
    rp, stopped = StopRp(), []
    assert podrun.enforce_balance_stops(L, rp, 39.0, stop_fn=stopped.append) == []
    out = podrun.enforce_balance_stops(
        L, rp, 40.0 - 14.55, stop_fn=lambda p: stopped.append(p["name"])
    )
    assert [o["lane"] for o in out] == ["R4"] and rp.deleted == ["podR"] and stopped == ["r1"]
    st = L.read()
    assert (
        st["lanes"]["R4"]["stopped"]
        and st["pods"]["r1"]["deleted"]
        and not st["pods"]["b1"]["deleted"]
    )


# ---------------------------------------------------------------- pulls


def pull_blob(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "sym":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def idx(entries):
    return [
        {"path": n, "sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d, _ in entries
    ]


def test_pull_is_create_only_and_sha_verified(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    ents = [("a/result.json", b'{"ok":1}', "f"), ("b.log", b"log", "f")]
    out = podrun.apply_pull("fidelity", idx(ents), pull_blob(ents), dest)
    assert out["ok"] and sorted(out["written"]) == ["a/result.json", "b.log"]
    assert (dest / "fidelity" / "a" / "result.json").read_bytes() == b'{"ok":1}'
    again = podrun.apply_pull("fidelity", idx(ents), pull_blob(ents), dest)
    assert again["ok"] and sorted(again["identical"]) == ["a/result.json", "b.log"]
    (dest / "fidelity" / "b.log").write_bytes(b"local edit")
    out = podrun.apply_pull("fidelity", idx(ents), pull_blob(ents), dest)
    assert not out["ok"] and out["conflicts"] == ["b.log"]
    assert (dest / "fidelity" / "b.log").read_bytes() == b"local edit"  # never overwritten
    # index/tar disagreement: nothing written
    wrong = idx(ents)
    wrong[0]["sha256"] = "0" * 64
    ents2 = [("c/new.json", b"x", "f")]
    with pytest.raises(podrun.PullError):
        podrun.apply_pull("fidelity", wrong + idx(ents2), pull_blob(ents + ents2), dest)
    assert not (dest / "fidelity" / "c").exists()
    with pytest.raises(podrun.PullError):
        podrun.apply_pull("fidelity", idx(ents), pull_blob(ents + ents2), dest)
    for bad in (
        [("../escape.json", b"x", "f")],
        [("/etc/x.json", b"x", "f")],
        [("ok/../../x", b"x", "f")],
        [("link", b"", "sym")],
    ):
        with pytest.raises(podrun.PullError):
            podrun.apply_pull("t", idx(bad) if bad[0][2] == "f" else [], pull_blob(bad), dest)
    assert not (tmp_path / "escape.json").exists() and not (dest / "t").exists()
    with pytest.raises(task_agent.PlanError):
        podrun.apply_pull("../up", [], pull_blob([]), dest)
    # a symlinked destination component is refused
    (dest / "sl").symlink_to(tmp_path)
    with pytest.raises(podrun.PullError):
        podrun.apply_pull("sl", idx(ents2), pull_blob(ents2), dest)


# ---------------------------------------------------------------- task agent


def test_task_agent_setup_tasks_slots_env_and_status(tmp_path):
    v = make_volume(tmp_path)
    outs = {k: tmp_path / f"env-{k}.json" for k in "abde"}
    tasks = [
        stub("a", out=outs["a"], sleep=0.3),
        stub("b", out=outs["b"], rc=3, after=["a"]),
        stub("c", after=["b"]),  # b failed -> skipped
        stub("d", out=outs["d"], slots=2, sleep=0.2),  # needs the whole pool (vcpu 4 -> 2)
        stub("e", out=outs["e"], sleep=0.1),
    ]
    agent = make_agent(v, make_plan(v, tasks, vcpu=4))
    agent.run_setup()
    assert agent.setup["state"] == "waiting_gov", agent.setup
    # (a) manifest = every regular archive member with its sha256; tree read-only
    man = json.loads((tmp_path / "work" / "tree_manifest.json").read_text())
    assert man["archive_sha256"] == v["archive_sha"]
    assert man["files"] == {
        n: hashlib.sha256(t.encode()).hexdigest() for n, t in v["files"].items()
    }
    assert not os.stat(tmp_path / "work/repo/src/x.py").st_mode & stat.S_IWUSR
    # (b) the venv wrapper: the b0 local copy of the runtime site-packages, then the overlay;
    # b3 the supervise probe
    evenv = v["vol"] / "runtime" / RID / "evenv"
    local = tmp_path / "work/runtime-local/site-packages"
    copy = agent.setup["steps"]["runtime"]["local_copy"]
    assert copy["dir"] == str(local) and copy["files"] == len(FAKE_RUNTIME) + len(FAKE_TENSORBOARD)
    assert copy["tree_sha256"] == task_agent.tree_sha256(task_agent.runtime_site_packages(evenv))
    assert task_agent.tree_sha256(local) == copy["tree_sha256"]
    wrapper = v["mac"] / "venv"
    assert (
        not wrapper.is_symlink()
        and (wrapper / "pyvenv.cfg").read_bytes() == (evenv / "pyvenv.cfg").read_bytes()
    )
    pth = (wrapper / "lib" / task_agent.runtime_site_packages(evenv).parent.name).glob("*/*.pth")
    assert [p.read_text() for p in pth] == [
        task_agent.wrapper_pth_text(local, tmp_path / "work/overlay")
    ]
    probe = agent.setup["steps"]["supervise_probe"]["report"]
    assert probe["python"] == str(wrapper / "bin/python")
    assert probe["child_pythonpath"] == str(tmp_path / "work/repo")
    assert probe["import"]["rc"] == 0 and probe["apex_help"]["rc"] == 0
    assert probe["import"]["report"]["files"]["torch"].startswith(str(local))
    spawn = agent.setup["steps"]["supervise_probe"]["spawn"]
    assert spawn["children"] == 2 and len(spawn["latencies"]) == 2
    assert spawn["max_latency_seconds"] <= task_agent.SPAWN_FIRST_ANSWER_LIMIT
    # (c) checkpoints copied + verified, (d) artifacts symlink
    assert (v["mac"] / "saved_snakes" / "hero.pth").read_bytes() == b"hero-weights"
    assert os.readlink(v["mac"] / "artifacts") == str(v["vol"] / "frp-v4" / "artifacts")
    # tasks wait for governance
    agent.schedule_once()
    assert all(t["state"] == "pending" for t in agent.tasks.values())
    # (e) governance: undeclared / wrong bytes refused, the right bytes accepted create-only
    assert agent.place_gov("1" * 64, b"x")[0] == 403
    assert agent.place_gov(v["gov_sha"], b"tampered")[0] == 400
    code, body = agent.place_gov(v["gov_sha"], v["gov"])
    assert code == 200 and body["status"] == "written" and agent.setup["state"] == "ready"
    gov_path = v["vol"] / "frp-v4/artifacts" / spec.STUDY_ID / f"ratifications/{COMMIT}.json"
    assert gov_path.read_bytes() == v["gov"]
    assert agent.place_gov(v["gov_sha"], v["gov"])[1]["status"] == "identical"
    peak = []

    def check(a):
        assert a.used_slots() <= a.pool
        peak.append(a.used_slots())

    drive(agent, check=check)
    states = {i: t["state"] for i, t in agent.tasks.items()}
    assert states == {"a": "ok", "b": "failed", "c": "skipped", "d": "ok", "e": "ok"}
    assert agent.tasks["b"]["rc"] == 3 and max(peak) == 2
    # task env: clean, no secrets, the podenv contract
    env = json.loads(outs["a"].read_text())
    assert not [k for k in env if k.startswith(("FANOUT_TOKEN", "RUNPOD"))]
    assert "sk-secret-value" not in json.dumps(env) and "tok-secret" not in json.dumps(env)
    assert env["FRP_V4_PLATFORM"] == "runpod-pod" and env["FRP_V4_POD_ID"] == "pod-xyz"
    assert env["FRP_V4_TASK_ID"] == "a"
    assert json.loads(outs["d"].read_text())["FRP_V4_TASK_ID"] == "d"
    assert env["FRP_V4_COMMIT"] == COMMIT and env["FRP_V4_SLOT_POOL"] == "2"
    assert env["PYTHONPATH"] == str(tmp_path / "work/repo")  # the overlay comes from the .pth
    assert env["SNAKE_DQN_DEVICE"] == "cpu"
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "2"
    assert all(env[k] == val for k, val in podenv.NUMERICS_ENV.items())
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and "FRP_V4_STOP_FILE" in env
    # the study's own contract accepts the agent's tree and env
    assert podenv.tree_problems(tmp_path / "work/repo", env) == []
    assert podenv.cloud_guard_state(env)["ok"] is True
    assert podenv.platform_record(env)["pod_id"] == "pod-xyz"
    # status.json + per-task logs on the volume
    pod_dir = v["vol"] / "frp-v4/artifacts" / spec.STUDY_ID / "pods" / agent.pod_name
    status = json.loads((pod_dir / "status.json").read_text())
    assert {t["id"]: t["state"] for t in status["tasks"]} == states
    assert (pod_dir / "a.log").exists() and not (pod_dir / "c.log").exists()
    h = agent.health()
    assert h["all_finished"] and not h["all_ok"] and h["counts"]["ok"] == 3
    # a second agent on the same worker reuses the extracted tree
    again = make_agent(v, make_plan(v, [], name="rpf-frp4-test--run-2"))
    again.run_setup()
    assert again.setup["steps"]["archive"]["status"] == "reused"
    assert again.setup["state"] == "ready"  # governance already on the volume (identical)


def test_task_agent_setup_fails_closed(tmp_path):
    v = make_volume(tmp_path)
    bad = make_agent(v, make_plan(v, [stub("a")], archive_sha256="2" * 64))
    bad.run_setup()
    assert bad.setup["state"] == "failed" and "archive sha256" in bad.setup["error"]
    bad.schedule_once()
    assert bad.tasks["a"]["state"] == "not-started-setup-failed" and bad.all_finished_at
    (v["vol"] / "ckpt" / f"{v['ckpt']['sha256']}.pth").write_bytes(b"corrupt")
    a2 = make_agent(v, make_plan(v, [stub("a")]), work="w2")
    a2.mac_ckpt_dir = tmp_path / "other_ckpts"
    a2.run_setup()
    assert a2.setup["state"] == "failed" and "checkpoint" in a2.setup["error"]
    v3 = make_volume(tmp_path / "v3")
    (v3["vol"] / "runtime" / RID / "READY.json").unlink()
    a3 = make_agent(v3, make_plan(v3, [stub("a")]))
    a3.run_setup()
    assert a3.setup["state"] == "failed" and "READY" in a3.setup["error"]
    v4 = make_volume(tmp_path / "v4")
    a4 = make_agent(v4, make_plan(v4, []), probe_code=CHEAP_PROBE.replace("1.26.4", "2.0.0"))
    a4.run_setup()
    assert a4.setup["state"] == "failed" and "numpy" in a4.setup["error"]


def test_overlay_pins_command_and_requirements():
    pins = task_agent.validate_overlay_pins(task_agent.OVERLAY_PINS)
    names = {task_agent.norm_dist(n): v for n, v, _ in pins}
    assert names["tensorboard"] == task_agent.OVERLAY_TENSORBOARD == "2.20.0"
    assert not set(names) & {"numpy", "torch"}
    # tensorboard's whole Requires-Dist closure (minus numpy, which the runtime provides)
    assert {"absl-py", "grpcio", "markdown", "packaging", "pillow", "protobuf"} <= set(names)
    assert {"setuptools", "tensorboard-data-server", "werkzeug", "markupsafe"} <= set(names)
    # versions = the Mac venv (when this interpreter has them installed)
    import importlib.metadata as md

    assert md.version("tensorboard") == "2.20.0"  # the Mac venv the pins were taken from
    for name, version in names.items():
        try:
            assert md.version(name) == version, name
        except md.PackageNotFoundError:
            pass
    for bad in (
        [("numpy", "1.26.4", ("a" * 64,))],
        [("Torch", "2.9.1", ("a" * 64,))],
        [("absl-py", "2.3.1", ())],
        [("absl-py", "2.3.1", ("xyz",))],
        [("absl-py", ">=2", ("a" * 64,))],
        [("absl-py", "2.3.1", ("a" * 64,)), ("absl_py", "2.3.1", ("b" * 64,))],
    ):
        with pytest.raises(task_agent.PlanError):
            task_agent.validate_overlay_pins(bad)
    req = task_agent.overlay_requirements([("absl-py", "2.3.1", ("a" * 64, "b" * 64))])
    assert req == f"absl-py==2.3.1 --hash=sha256:{'a' * 64} --hash=sha256:{'b' * 64}\n"
    cmd = task_agent.overlay_install_cmd(["/v/bin/python", "-m", "pip"], "/r/overlay", "/r/req")
    assert cmd[:4] == ["/v/bin/python", "-m", "pip", "install"]
    for flag in ("--isolated", "--no-deps", "--no-cache-dir", "--require-hashes"):
        assert flag in cmd
    assert "--only-binary=:all:" in cmd and "--no-compile" in cmd
    assert cmd[cmd.index("--index-url") + 1] == "https://pypi.org/simple"
    assert cmd[cmd.index("--target") + 1] == "/r/overlay" and cmd[-2:] == ["-r", "/r/req"]
    assert not [a for a in cmd if "numpy" in a or "torch" in a]
    compile(task_agent.OVERLAY_VERIFY_CODE, "<verify>", "exec")
    compile(task_agent.DISTS_CODE, "<dists>", "exec")
    # the production agent defaults to the real pins and the venv's own pip
    assert task_agent.Agent.__init__.__kwdefaults__["overlay_pins"] is task_agent.OVERLAY_PINS


def fake_pip(tmp_path, **cfg):
    d = tmp_path / "fakepip"
    d.mkdir(exist_ok=True)
    (d / "fakepip.py").write_text(FAKE_PIP)
    (d / "fakepip.json").write_text(json.dumps(cfg))
    return [sys.executable, str(d / "fakepip.py")], d / "fakepip.calls.json"


def test_task_agent_overlay_installs_missing_pins_and_records(tmp_path):
    v = make_volume(tmp_path)
    pip_cmd, calls = fake_pip(tmp_path)
    present = ("fakepresent", "0.9", ("c" * 64,))  # the runtime venv has 1.0: skipped
    pins = [("fake-tb", "2.20.0", ("a" * 64,)), present, ("fake-grpc", "1.0", ("b" * 64,))]
    agent = make_agent(
        v, make_plan(v, [stub("a", out=tmp_path / "env.json")]), overlay_pins=pins, pip_cmd=pip_cmd
    )
    agent.run_setup()
    assert agent.setup["state"] == "waiting_gov", agent.setup
    ov = agent.setup["steps"]["overlay"]
    assert ov["pins"] == ["fake-tb==2.20.0", "fake-grpc==1.0"]
    assert ov["skipped_present"] == {"fakepresent": {"runtime": "1.0", "pin": "0.9"}}
    assert ov["top_level"] == ["fake_grpc", "fake_tb"] and ov["seconds"] >= 0
    assert ov["freeze"].splitlines() == ["fake_grpc==1.0", "fake_tb==2.20.0"]
    assert ov["freeze_sha256"] == hashlib.sha256(ov["freeze"].encode()).hexdigest()
    overlay = tmp_path / "work" / "overlay"
    assert ov["tree_sha256"] == task_agent.tree_sha256(overlay) and ov["dir"] == str(overlay)
    assert not os.stat(overlay).st_mode & stat.S_IWUSR  # read-only after install
    req = (tmp_path / "work" / "overlay.requirements.txt").read_text()
    assert ov["requirements_sha256"] == hashlib.sha256(req.encode()).hexdigest()
    assert "fakepresent" not in req and f"fake-tb==2.20.0 --hash=sha256:{'a' * 64}" in req
    argv = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(argv) == 1 and argv[0][0] == "install" and "--no-deps" in argv[0]
    assert argv[0][argv[0].index("--target") + 1] == str(overlay)
    # recorded in /health, status.json (pulled) and the runner's unit summary source
    assert agent.health()["setup"]["steps"]["overlay"]["tree_sha256"] == ov["tree_sha256"]
    pod_dir = v["vol"] / "frp-v4/artifacts" / spec.STUDY_ID / "pods" / agent.pod_name
    st = json.loads((pod_dir / "status.json").read_text())
    assert st["setup"]["steps"]["overlay"]["freeze_sha256"] == ov["freeze_sha256"]
    # tasks get the repo on PYTHONPATH; the wrapper's .pth adds the runtime, then the overlay
    assert agent.place_gov(v["gov_sha"], v["gov"])[0] == 200
    drive(agent)
    env = json.loads((tmp_path / "env.json").read_text())
    assert env["PYTHONPATH"] == str(tmp_path / "work/repo")
    assert ov["venv_wrapper"]["overlay"] == str(overlay)
    # a second setup on the same worker rebuilds the overlay from scratch (identical tree)
    again = make_agent(
        v,
        make_plan(v, [stub("b")], name="rpf-frp4-test--run-2"),
        overlay_pins=pins,
        pip_cmd=pip_cmd,
    )
    again.run_setup()
    assert again.setup["state"] == "ready", again.setup
    assert again.setup["steps"]["overlay"]["tree_sha256"] == ov["tree_sha256"]


def test_task_agent_overlay_fails_closed(tmp_path):
    pins = [("fake-tb", "2.20.0", ("a" * 64,))]

    def edit(old, new):
        assert old in CHEAP_VERIFY
        return CHEAP_VERIFY.replace(old, new)

    def vol_numpy(v):  # numpy/__init__.py of the runtime evenv on the (fake) network volume
        evenv = v["vol"] / "runtime" / RID / "evenv"
        return str(task_agent.runtime_site_packages(evenv) / "numpy/__init__.py")

    from_overlay = "f['numpy']=[p for p in sys.path if p.endswith('/overlay')][0]+'/numpy/x.py'\n"
    cases = {
        "pip-rc": ({"rc": 2}, CHEAP_VERIFY, "overlay pip install rc=2"),
        "extra-dist": ({"extra": ["numpy==2.0.0"]}, CHEAP_VERIFY, "overlay freeze"),
        "torch-version": ({}, edit("'torch':torch.__version__", "'torch':'2.10.0'"), "torch"),
        "numpy-from-overlay": (
            {},
            edit("r={", from_overlay + "r={"),
            "numpy not imported from the local runtime",
        ),
        "numpy-from-volume": (  # the pre-b0 layout: the shared runtime on the network volume
            {},
            lambda v: edit("r={", f"f['numpy']={vol_numpy(v)!r}\n" + "r={"),
            "numpy not imported from the local runtime",
        ),
        "prefix-not-wrapper": ({}, edit("'prefix':sys.prefix", "'prefix':'/x'"), "not the wrapper"),
        "overlay-first": (
            {},
            edit("'path':sys.path", "'path':sys.path[::-1]"),
            "runtime-then-overlay",
        ),
        "tensorboard-version": (
            {},
            edit("'tensorboard':tensorboard.__version__", "'tensorboard':'2.19.0'"),
            "tensorboard",
        ),
        "no-event": ({}, edit("'events':1", "'events':0"), "tensorboard"),
        "freeze-junk": ({"freeze_junk": "-e git+x"}, CHEAP_VERIFY, "freeze line not pinned"),
        "forbidden-dir": ({"bare_dirs": ["numpy.libs"]}, CHEAP_VERIFY, "numpy / torch"),
        "shadows-runtime": ({"bare_dirs": ["json"]}, CHEAP_VERIFY, "shadow runtime modules"),
        "probe-crash": ({}, "import tensorboard_missing_xyz", "overlay probe rc=1"),
    }
    for name, (cfg, verify, needle) in cases.items():
        v = make_volume(tmp_path / name)
        pip_cmd, _ = fake_pip(tmp_path / name, **cfg)
        agent = make_agent(
            v,
            make_plan(v, [stub("a")]),
            overlay_pins=pins,
            pip_cmd=pip_cmd,
            overlay_verify_code=verify(v) if callable(verify) else verify,
        )
        agent.run_setup()
        assert agent.setup["state"] == "failed", (name, agent.setup)
        assert needle in agent.setup["error"], (name, agent.setup["error"])
        assert "overlay" not in agent.setup["steps"]
        agent.schedule_once()
        assert agent.tasks["a"]["state"] == "not-started-setup-failed"
    # a numpy / torch pin can never reach pip: the agent refuses it at construction
    v = make_volume(tmp_path / "forbidden")
    with pytest.raises(task_agent.PlanError):
        make_agent(v, make_plan(v, []), overlay_pins=[("numpy", "1.26.4", ("a" * 64,))])


def test_supervise_children_see_the_overlay_and_the_probe_fails_closed(tmp_path):
    """Live failure 2026-10-07: hazard's apex_train child (``supervise.child_env``: PYTHONPATH =
    the repo only) could not import TensorBoard, which only the overlay has. With the venv
    wrapper a child launched like run_supervised imports it from the overlay; the setup probe
    proves it before any task, and fails closed when the overlay is not visible."""
    v = make_volume(tmp_path, runtime_tb=False)
    pip_cmd, _ = fake_pip(tmp_path, files=FAKE_TENSORBOARD)
    out = tmp_path / "hazard.json"
    task = {
        "id": "hazard",
        "argv": ["-m", "research.frp_v4_20261007.hazardstub", str(out)],
        "slots": 1,
        "after": [],
        "timeout_seconds": 60,
    }
    agent = make_agent(
        v,
        make_plan(v, [task]),
        overlay_pins=[("tensorboard", "2.20.0", ("a" * 64,))],
        pip_cmd=pip_cmd,
        overlay_verify_code=task_agent.OVERLAY_VERIFY_CODE,  # the real probe code
    )
    agent.run_setup()
    assert agent.setup["state"] == "waiting_gov", agent.setup
    overlay, evenv = tmp_path / "work/overlay", v["vol"] / "runtime" / RID / "evenv"
    local = tmp_path / "work/runtime-local/site-packages"
    report = agent.setup["steps"]["supervise_probe"]["report"]["import"]["report"]
    assert report["files"]["tensorboard"].startswith(str(overlay))
    assert report["files"]["torch"].startswith(str(local))
    assert report["env_pythonpath"] == str(tmp_path / "work/repo") and report["apex_learner"]
    assert agent.place_gov(v["gov_sha"], v["gov"])[0] == 200
    drive(agent)
    assert agent.tasks["hazard"]["state"] == "ok"
    got = json.loads(out.read_text())
    assert got["rc"] == 0 and got["out"].strip().startswith(str(overlay))
    # the pre-fix layout (overlay only on the agent's PYTHONPATH, not in the venv): the
    # supervise child fails exactly as live, and the setup probe refuses it
    task_agent.build_venv_wrapper(v["mac"] / "venv", evenv, site_packages=local)
    env = dict(agent.task_env(), PYTHONPATH=f"{tmp_path / 'work/repo'}{os.pathsep}{overlay}")
    neg = tmp_path / "neg.json"
    r = subprocess.run(
        [str(v["mac"] / "venv/bin/python"), "-m", "research.frp_v4_20261007.hazardstub", str(neg)],
        env=env,
        cwd=str(tmp_path / "work/repo"),
        capture_output=True,
        text=True,
    )
    got = json.loads(neg.read_text())
    assert r.returncode == got["rc"] == 1
    assert "No module named 'tensorboard'" in got["err"]
    with pytest.raises(RuntimeError, match="(?s)supervise probe import rc=1.*tensorboard"):
        agent.setup_supervise_probe()


def test_supervise_probe_refuses_a_child_env_it_does_not_recognise(tmp_path):
    keep = FAKE_SUPERVISE.replace("str(spec.REPO)", "str(spec.REPO) + ':/elsewhere'")
    v = make_volume(tmp_path, extra_files={"research/frp_v4_20261007/supervise.py": keep})
    agent = make_agent(v, make_plan(v, [stub("a")]))
    agent.run_setup()
    assert agent.setup["state"] == "failed" and "child PYTHONPATH" in agent.setup["error"]
    assert "supervise_probe" not in agent.setup["steps"]
    agent.schedule_once()
    assert agent.tasks["a"]["state"] == "not-started-setup-failed"


def test_setup_skips_overlay_on_fetch_pods_and_refuses_sitecustomize(tmp_path):
    v = make_volume(tmp_path)
    fetch = make_agent(v, make_plan(v, []))
    fetch.run_setup()
    assert fetch.setup["state"] == "waiting_gov", fetch.setup
    assert fetch.setup["steps"]["overlay"]["status"] == "skipped"
    assert fetch.setup["steps"]["supervise_probe"]["status"] == "skipped"
    v2 = make_volume(tmp_path / "sc")
    pip_cmd, _ = fake_pip(tmp_path / "sc", bare_dirs=["sitecustomize"])
    a = make_agent(
        v2, make_plan(v2, [stub("a")]), overlay_pins=[("x", "1", ("a" * 64,))], pip_cmd=pip_cmd
    )
    a.run_setup()
    assert a.setup["state"] == "failed" and "sitecustomize" in a.setup["error"]


def test_supervise_probe_timeout_executable_and_setup_budget(tmp_path, monkeypatch):
    hang = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "time.sleep(60)\n"
    )
    exe = 'import json\nprint(json.dumps({"python": "x"}))\n'
    v = make_volume(
        tmp_path,
        extra_files={
            "research/frp_v4_20261007/hang.py": hang,
            "research/frp_v4_20261007/badexe.py": exe,
        },
    )
    agent = make_agent(
        v, make_plan(v, [stub("a")]), supervise_probe_argv=["-m", "research.frp_v4_20261007.hang"]
    )
    monkeypatch.setattr(task_agent, "SUPERVISE_PROBE_TIMEOUT", 2)
    t0 = time.monotonic()
    agent.run_setup()
    assert agent.setup["state"] == "failed" and "timed out" in agent.setup["error"]
    assert time.monotonic() - t0 < 30  # the probe and its child were killed as a group
    b = make_agent(
        v,
        make_plan(v, [stub("a")]),
        work="w2",
        supervise_probe_argv=["-m", "research.frp_v4_20261007.badexe"],
    )
    b.run_setup()
    assert b.setup["state"] == "failed" and "supervise probe python x" in b.setup["error"]
    # one budget for every setup subprocess
    monkeypatch.setattr(task_agent, "SETUP_BUDGET", 3)
    c = make_agent(v, make_plan(v, [stub("a")]), work="w3")
    c.run_setup()
    assert c.setup["state"] == "failed" and "budget" in c.setup["error"]


def test_localize_runtime_copies_verifies_and_fails_closed(tmp_path, monkeypatch):
    """Live failure #4 2026-10-07: imports from the network volume took ~40 s per process. b0
    copies the runtime site-packages to the container disk: byte-identical (re-hashed), mode
    and mtime kept (so the runtime's ``__pycache__`` stays valid), read-only, the source only
    read; escaping symlinks, special files and a too-small disk are refused."""
    src = tmp_path / "src"
    (src / "pkg/__pycache__").mkdir(parents=True)
    (src / "pkg/__init__.py").write_text("X = 1\n")
    (src / "pkg/__pycache__/__init__.cpython-312.pyc").write_bytes(b"\x00pyc")
    (src / "pkg/lib.so").write_bytes(b"\x7fELF" * 1000)
    os.chmod(src / "pkg/lib.so", 0o755)
    os.utime(src / "pkg/__init__.py", ns=(1_600_000_000_123_456_789, 1_600_000_000_123_456_789))
    (src / "pkg/alias.py").symlink_to("__init__.py")  # relative, inside: kept as a symlink
    (src / "pkgdir").symlink_to("pkg")
    before = task_agent.tree_sha256(src)
    dest = tmp_path / "work/runtime-local/site-packages"
    info = task_agent.localize_runtime(src, dest, workers=3)
    assert info["files"] == 3 and info["symlinks"] == 2 and info["status"] == "ok"
    assert task_agent.tree_sha256(dest) == task_agent.tree_sha256(src) == before
    assert (dest / "pkg/lib.so").read_bytes() == (src / "pkg/lib.so").read_bytes()
    assert os.stat(dest / "pkg/__init__.py").st_mtime_ns == 1_600_000_000_123_456_789
    assert stat.S_IMODE(os.stat(dest / "pkg/lib.so").st_mode) == 0o555  # exec kept, no write
    assert not os.stat(dest / "pkg").st_mode & stat.S_IWUSR
    assert os.readlink(dest / "pkg/alias.py") == "__init__.py"
    assert os.readlink(dest / "pkgdir") == "pkg"
    again = task_agent.localize_runtime(src, dest)  # a read-only earlier copy is replaced
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "f").write_text("x")
    elsewhere = tmp_path / "linked-dest"
    elsewhere.symlink_to(keep)  # a symlinked destination is unlinked, its target untouched
    task_agent.localize_runtime(src, elsewhere)
    assert not elsewhere.is_symlink() and (keep / "f").read_text() == "x"
    assert stat.S_IMODE(os.stat(keep / "f").st_mode) & stat.S_IWUSR
    assert again["tree_sha256"] == info["tree_sha256"]
    assert task_agent.tree_sha256(src) == before  # the source is only read
    # fail closed
    (src / "bad").symlink_to("/etc/hosts")
    with pytest.raises(RuntimeError, match="leaves the runtime"):
        task_agent.localize_runtime(src, dest)
    (src / "bad").unlink()
    (src / "up").symlink_to("../elsewhere")
    with pytest.raises(RuntimeError, match="leaves the runtime"):
        task_agent.localize_runtime(src, dest)
    (src / "up").unlink()
    os.mkfifo(src / "fifo")
    with pytest.raises(RuntimeError, match="not a file, directory or symlink"):
        task_agent.localize_runtime(src, dest)
    (src / "fifo").unlink()
    monkeypatch.setattr(task_agent, "RUNTIME_COPY_HEADROOM", 1 << 60)
    with pytest.raises(RuntimeError, match="container disk"):
        task_agent.localize_runtime(src, dest)
    monkeypatch.setattr(task_agent, "RUNTIME_COPY_HEADROOM", 0)
    with pytest.raises(RuntimeError, match="budget"):
        task_agent.localize_runtime(src, dest, deadline=time.monotonic() - 1)
    real_sha = task_agent.sha_file
    monkeypatch.setattr(  # a local copy that does not hash like the bytes read
        task_agent, "sha_file", lambda p: "0" * 64 if str(p).endswith("lib.so") else real_sha(p)
    )
    with pytest.raises(RuntimeError, match="differs from the bytes read"):
        task_agent.localize_runtime(src, dest)


def test_spawn_check_counts_latency_and_volume_imports_fail_closed(tmp_path, monkeypatch):
    """b3 spawn check: actor-like children started together as apex_train starts its actors
    must each import the training stack from the local runtime copy (nothing from the volume)
    within SPAWN_FIRST_ANSWER_LIMIT of launch (apex heartbeat limit 30 s)."""
    v = make_volume(tmp_path / "count")
    for vcpu, want in ((4, 6), (16, 8), (32, 16), (64, 16)):
        a = make_agent(v, make_plan(v, [stub("a")], vcpu=vcpu), spawn_children=None)
        assert a.spawn_children() == want
    assert make_agent(v, make_plan(v, [stub("a")]), spawn_children=3).spawn_children() == 3
    # the real count (6 on a 4-vCPU plan) passes end to end on the fake runtime
    agent = make_agent(v, make_plan(v, [stub("a")]), spawn_children=None)
    agent.run_setup()
    assert agent.setup["state"] == "waiting_gov", agent.setup
    spawn = agent.setup["steps"]["supervise_probe"]["spawn"]
    assert spawn["children"] == 6 and len(spawn["latencies"]) == 6
    report = agent.setup["steps"]["supervise_probe"]["report"]["spawn"]["report"]
    local = str(tmp_path / "count/work/runtime-local/site-packages")
    assert all(r["torch"].startswith(local) and r["forbidden_count"] == 0 for r in report["rows"])
    assert report["exitcodes"] == [0] * 6
    # a child that imports anything from the volume
    vol = tmp_path / "vol/vol/rpf"  # make_volume(tmp_path / "vol") puts the volume here
    gate = f"import sys\nsys.path.insert(0, {str(vol / 'pyvol')!r})\nimport volmod  # noqa\n"
    v2 = make_volume(tmp_path / "vol", extra_files={"src/training/gate_world.py": gate})
    assert v2["vol"] == vol
    (vol / "pyvol").mkdir()
    (vol / "pyvol/volmod.py").write_text("X = 1\n")
    b = make_agent(v2, make_plan(v2, [stub("a")]))
    b.run_setup()
    assert b.setup["state"] == "failed" and "imported from the volume" in b.setup["error"]
    assert "volmod.py" in b.setup["error"]
    b.schedule_once()
    assert b.tasks["a"]["state"] == "not-started-setup-failed"
    # too slow (the live failure: no answer within the limit)
    monkeypatch.setattr(task_agent, "SPAWN_FIRST_ANSWER_LIMIT", 0.0)
    c = make_agent(v, make_plan(v, [stub("a")]), work="slow")
    c.run_setup()
    assert c.setup["state"] == "failed" and "slowest of 2" in c.setup["error"]
    # a child that cannot import the stack
    v3 = make_volume(
        tmp_path / "broken", extra_files={"src/training/apex_actor.py": "import nonexistent_x\n"}
    )
    d = make_agent(v3, make_plan(v3, [stub("a")]))
    d.run_setup()
    assert d.setup["state"] == "failed" and "nonexistent_x" in d.setup["error"]
    # a child that dies before answering fails at once (not after the probe's long wait)
    v4 = make_volume(
        tmp_path / "dies", extra_files={"src/training/apex_actor.py": "import os\nos._exit(3)\n"}
    )
    e = make_agent(v4, make_plan(v4, [stub("a")]))
    t0 = time.monotonic()
    e.run_setup()
    assert e.setup["state"] == "failed" and "0/2 answered" in e.setup["error"]
    assert time.monotonic() - t0 < 60
    rep = e.setup["steps"]  # the failing step is not recorded; the probe's own error is
    assert "supervise_probe" not in rep
    # report shapes the agent refuses
    monkeypatch.setattr(task_agent, "SPAWN_FIRST_ANSWER_LIMIT", 10.0)
    ok = {"ok": True, "forbidden_count": 0, "torch": f"{agent.runtime_sp}/torch/__init__.py"}
    rows6 = [dict(ok, latency_seconds=1.0) for _ in range(6)]
    good = {"rc": 0, "report": {"children": 6, "answered": 6, "rows": rows6}}
    assert agent.check_spawn(good)["max_latency_seconds"] == 1.0
    bad = [
        ({"rc": 1, "stderr_tail": "boom"}, "spawn rc=1"),
        (None, "spawn rc=None"),
        ({"rc": 0, "report": dict(good["report"], answered=5)}, "5/6 answered"),
        ({"rc": 0, "report": dict(good["report"], rows=rows6[:5])}, "6/6 answered"),
        (
            {"rc": 0, "report": dict(good["report"], rows=[dict(ok, torch="/x/torch.py")] * 6)},
            "torch from /x",
        ),
    ]
    for row, needle in bad:
        with pytest.raises(RuntimeError, match=needle):
            agent.check_spawn(row)


def test_venv_wrapper_runtime_first_never_shadowed_and_runtime_untouched(tmp_path):
    v = make_volume(tmp_path)
    evenv = v["vol"] / "runtime" / RID / "evenv"
    before = task_agent.tree_sha256(evenv)
    overlay = tmp_path / "overlay"
    (overlay / "numpy").mkdir(parents=True)
    (overlay / "numpy/__init__.py").write_text("raise ImportError('overlay shadowed numpy')\n")
    (overlay / "onlyoverlay").mkdir()
    (overlay / "onlyoverlay/__init__.py").write_text("X = 1\n")
    wrapper = tmp_path / "mac/venv"
    wrapper.parent.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    target.mkdir()
    wrapper.symlink_to(target)  # the pre-2026-10-07 layout: replaced, the target untouched
    info = task_agent.build_venv_wrapper(wrapper, evenv, overlay)
    assert not wrapper.is_symlink() and target.is_dir() and not list(target.iterdir())
    assert info["runtime_site_packages"] == str(task_agent.runtime_site_packages(evenv))
    code = (
        "import json,sys,numpy,onlyoverlay;print(json.dumps({'numpy':numpy.__file__,"
        "'prefix':sys.prefix,'base':sys.base_prefix}))"
    )
    for pythonpath in ("", str(tmp_path)):  # whatever PYTHONPATH says
        r = subprocess.run(
            [str(wrapper / "bin/python"), "-c", code],
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": pythonpath, "PYTHONDONTWRITEBYTECODE": "1"},
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        got = json.loads(r.stdout)
        assert got["numpy"].startswith(str(evenv)) and got["prefix"] == str(wrapper)
    assert task_agent.tree_sha256(evenv) == before  # the shared runtime is only read
    assert not os.stat(wrapper).st_mode & stat.S_IWUSR
    # rebuilt from scratch (read-only tree handled); a foreign directory is refused
    assert task_agent.build_venv_wrapper(wrapper, evenv)["overlay"] is None
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with pytest.raises(RuntimeError, match="not an FRP-v4 venv wrapper"):
        task_agent.build_venv_wrapper(foreign, evenv)
    with pytest.raises(RuntimeError, match="pyvenv.cfg"):
        task_agent.build_venv_wrapper(tmp_path / "w2", tmp_path)


def test_task_agent_stop_flag_deadline_kill_and_self_delete(tmp_path):
    v = make_volume(tmp_path)
    clock = Clock()
    deletes = []
    plan = make_plan(
        v,
        [stub("long", sleep=30), stub("next", after=["long"]), stub("free")],
        vcpu=2,
        hard=clock() + 600,
        soft=clock() + 500,
    )
    agent = make_agent(v, plan, clock=clock, self_delete_fn=lambda: deletes.append(clock()))
    agent.run_setup()
    agent.place_gov(v["gov_sha"], v["gov"])
    drive(agent, until=lambda a: a.tasks["long"]["state"] == "running", timeout=10)
    assert agent.tasks["free"]["state"] == "pending"  # pool 1 is busy
    agent.raise_stop("balance stop")
    marker = json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())
    assert marker["reason"] == "stop flag: balance stop" and marker["running"] == ["long"]
    assert (tmp_path / "work" / "STOP").read_text() == "balance stop"
    agent.schedule_once()
    assert agent.tasks["free"]["state"] == "not-started-stop"
    env = agent.task_env()
    assert podenv.cloud_guard_state(env)["ok"] is False
    clock.t += 601  # hard deadline: the running task's process group is killed
    agent.schedule_once()
    assert agent.tasks["long"]["state"] == "killed-deadline"
    assert agent.tasks["next"]["state"] == "not-started-stop" and agent.all_finished_at is not None
    assert not agent.procs
    # done grace: held -> no delete; after the hold -> self-delete
    agent.hold(1000)
    clock.t += 950
    assert agent.reaper_once() is None and deletes == []
    clock.t += 100
    assert agent.reaper_once() == "done grace" and len(deletes) == 1
    assert agent.reaper_once() == "done grace" and len(deletes) == 1  # retried only after 600 s
    a2 = make_agent(
        v,
        make_plan(v, [], self_delete_epoch=clock() + 10),
        work="w2",
        clock=clock,
        self_delete_fn=lambda: deletes.append("epoch"),
    )
    clock.t += 11
    assert a2.reaper_once() == "self-delete epoch" and deletes[-1] == "epoch"


def test_task_agent_http_index_tar_auth_and_pull(tmp_path):
    v = make_volume(tmp_path)
    token = "tok-123"
    agent = make_agent(v, make_plan(v, []), token_sha=hashlib.sha256(token.encode()).hexdigest())
    agent.run_setup()
    server, url = serve(agent)
    try:
        anon = podrun.StudyAgentClient(url, "wrong")
        with pytest.raises(Exception) as exc:
            anon.get_json("/health")
        assert getattr(exc.value, "code", None) == 403
        c = podrun.StudyAgentClient(url, token)
        assert c.get_json("/health")["setup"]["state"] == "waiting_gov"
        with pytest.raises(Exception) as exc:
            c.put_bytes(f"/in/gov/{v['gov_sha']}", b"wrong bytes")
        assert getattr(exc.value, "code", None) == 400
        assert c.put_bytes(f"/in/gov/{v['gov_sha']}", v["gov"])["status"] == "written"
        h = c.get_json("/health")
        assert h["setup"]["state"] == "ready" and h["all_finished"] is False
        agent.schedule_once()  # empty task list: a fetch pod is "finished" at once
        assert c.get_json("/health")["all_finished"] is True
        study = v["vol"] / "frp-v4/artifacts" / spec.STUDY_ID
        (study / "fidelity/f1/attempt-1").mkdir(parents=True)
        (study / "fidelity/f1/attempt-1/result.json").write_text('{"status": "ok"}')
        (study / "fidelity/f1/model.pth").write_bytes(b"\x00\x01")
        (tmp_path / "outside.txt").write_text("secret outside the tree")
        (study / "fidelity/f1/leak.txt").symlink_to(tmp_path / "outside.txt")
        (study / "fidelity/linkdir").symlink_to(tmp_path)
        index = c.get_json("/index?rel=fidelity")
        assert sorted(r["path"] for r in index) == ["f1/attempt-1/result.json", "f1/model.pth"]
        for bad in ("..", "fidelity/../..", "/etc", "fidelity/linkdir"):
            with pytest.raises(Exception) as exc:
                c.get_json("/index?rel=" + bad.replace("/", "%2F"))
            assert getattr(exc.value, "code", None) == 400
        dest = tmp_path / "macdest"
        out = podrun.pull_subtree(c, "fidelity", dest)
        assert out["ok"] and out["files"] == 2
        assert (dest / "fidelity/f1/model.pth").read_bytes() == b"\x00\x01"
        assert not (dest / "fidelity/f1/leak.txt").exists()
        whole = c.get_json("/index?rel=")
        assert any(r["path"].startswith("ratifications/") for r in whole)
        assert c.get_json("/index?rel=nothing-here") == []
        assert c.post_json("/stop", {"reason": "operator"})["stop"] is True
        assert (tmp_path / "work" / "STOP").exists()
        assert c.post_json("/hold", {"seconds": 99999})["hold_until"] <= time.time() + 7201
        with pytest.raises(Exception) as exc:
            c.put_bytes("/in/repo.tar.gz", b"x")
        assert getattr(exc.value, "code", None) == 403
    finally:
        server.shutdown()


# ---------------------------------------------------------------- pod body


def test_pod_body_and_docker_start_cmd(tmp_path):
    fp, sp = jobspec.load_policy(), serverless.load_sls_policy()
    assert (
        task_agent.__file__ and Path(task_agent.__file__).stat().st_size < 80_000
    )  # proxy; the binding limits: body / start cmd below
    vol = {"id": "vol1", "dataCenterId": "EU-RO-1"}
    rows = stages.plan_checkpoints(jobspec.load_allowlist())
    gov = [{"sha256": "3" * 64, "dest": f"ratifications/{COMMIT}.json"}]
    for name in stages.all_stage_names():
        st = stages.stage(name, created=1_800_000_000)
        pod = f"rpf-{podrun.job_id_for(st, COMMIT)}--run-20261007T000000Z-1"
        plan = stages.build_plan(
            st,
            commit=COMMIT,
            archive_sha256="1" * 64,
            runtime_id=RID,
            checkpoints=rows,
            governance=gov,
            vcpu=st.vcpu_prefs[0],
            pod_name=pod,
            created=1_800_000_000,
        )
        body = podrun.volume_pod_body(
            fp,
            sp,
            pod,
            vol,
            "cpu3c",
            st.vcpu_prefs[0],
            "f" * 64,
            plan,
            plan["self_delete_epoch"],
            "job",
        )
        assert body["networkVolumeId"] == "vol1" and body["volumeMountPath"] == "/runpod-volume"
        assert body["dataCenterIds"] == ["EU-RO-1"] and body["cloudType"] == "SECURE"
        assert body["imageName"] == sp["image"] and "@sha256:" in body["imageName"]
        assert body["computeType"] == "CPU" and body["cpuFlavorIds"] == ["cpu3c"]
        assert set(body["env"]) == {
            "FANOUT_TOKEN_SHA256",
            "FANOUT_DEADLINE_EPOCH",
            "FANOUT_SELF_DELETE_EPOCH",
            "FANOUT_JOB",
            "FRP4_VOLUME_ROOT",
            "FRP4_POD_PLAN_JSON",
        }
        assert body["env"]["FRP4_VOLUME_ROOT"] == "/runpod-volume/rpf"
        assert len(json.dumps(body)) < 48_000
        assert stages.forbidden_fragment(body["name"]) is None
        red = podrun.redacted_body(body)
        assert "f" * 64 not in json.dumps(red) and red["env"]["FRP4_POD_PLAN_JSON"]["stage"] == name
    cmd = body["dockerStartCmd"]
    assert cmd[:2] == ["bash", "-c"] and len(cmd[2]) < 40_000
    blob = cmd[2].split("echo ", 1)[1].split(" |", 1)[0]
    assert gzip.decompress(base64.b64decode(blob)) == Path(task_agent.__file__).read_bytes()
    assert "exec python /r/task_agent.py" in cmd[2]
    with pytest.raises(stages.StageError):
        podrun.volume_pod_body(fp, sp, pod, vol, "cpu9x", 32, "f" * 64, plan, 0, "job")
    with pytest.raises(stages.StageError):
        podrun.volume_pod_body(fp, sp, "rpf-other-1", vol, "cpu3c", 32, "f" * 64, plan, 0, "job")
    with pytest.raises(stages.StageError):
        podrun.volume_pod_body(
            fp, sp, pod, {"id": "v", "dataCenterId": "US-1"}, "cpu3c", 32, "f" * 64, plan, 0, "job"
        )
    # no serverless fallback for FRP-v4 (owner decision)
    assert "frp4" not in serverless.HANDLERS


# ---------------------------------------------------------------- world (Mac side)


def git_repo(tmp):
    repo = Path(tmp) / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("x\n")
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "x"], check=True, env=env)
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return repo, commit


class FakeRp:
    """Stock / balance / pods / endpoints, all in memory."""

    def __init__(self, stocked_after=0, balance=40.0, price=0.96):
        self.stock_calls, self.stocked_after = 0, stocked_after
        self.bal, self.price = balance, price
        self.pods, self.deleted, self.created = {}, [], []
        self.endpoints, self.ep_deleted, self.ep_updates, self.jobs = {}, [], [], {}
        self.status_script = {}

    def balance(self):
        return self.bal

    def stock(self, flavor, vcpu, ram, dc):
        assert dc == "EU-RO-1" and ram == 2 * vcpu
        self.stock_calls += 1
        if self.stock_calls <= self.stocked_after or flavor != "cpu3c":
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

    # serverless
    def list_endpoints(self):
        return [{"id": i, "name": n, "workersMax": 2} for i, n in self.endpoints.items()]

    def create_endpoint(self, body_path, confirm):
        assert confirm is True
        body = json.loads(Path(body_path).read_text())
        self.endpoints["ep1"] = body["name"]
        self.ep_body = body
        return {"id": "ep1"}

    def update_endpoint(self, eid, body, confirm):
        self.ep_updates.append((eid, body))
        return {}

    def get_endpoint(self, eid, workers=False):
        return {"id": eid, "workers": []} if eid in self.endpoints else None

    def delete_endpoint(self, eid, confirm):
        self.endpoints.pop(eid, None)
        self.ep_deleted.append(eid)
        return {}

    def sls(self, eid, op, job_id=None, body=None, confirm=False):
        if op == "run":
            jid = f"job{len(self.jobs) + 1}"
            self.jobs[jid] = body
            return {"id": jid}
        if op == "status":
            script = self.status_script.get(job_id)
            if isinstance(script, Exception):
                raise script
            return script or {
                "status": "COMPLETED",
                "output": {"all_ok": True, "cpu_model": "EPYC"},
            }
        return {}


@pytest.fixture
def world(tmp_path):
    repo, commit = git_repo(tmp_path)
    fp = dict(jobspec.load_policy(), artifacts_root=str(tmp_path / "artifacts"))
    sp = serverless.load_sls_policy()
    allow = jobspec.load_allowlist()
    archive = jobspec.git_archive(repo, commit, tmp_path / "a.tgz")
    reg = serverless.Registry(fp)
    rids = [serverless.runtime_id(fp, sp)]
    with reg.locked() as state:
        state["volume"] = {"id": "vol1", "name": "rpf-sls-eu-ro-1", "dataCenterId": "EU-RO-1"}
        state["commits"][commit] = {"repo_sha256": archive}
        for r in stages.plan_checkpoints(allow):
            state["ckpts"][r["sha256"]] = "t"
        for rid in rids:
            state["runtimes"][rid] = {"ready": {"runtime_id": rid}, "template_id": f"tpl-{rid[:4]}"}
    govs = []
    for i, dest in enumerate(d for _, d in stages.governance_files(commit)):
        p = tmp_path / f"gov{i}.json"
        p.write_text(json.dumps({"i": i}))
        govs.append((p, dest))
    checks = stages.Checks(
        repo=repo,
        git_fn=lambda r: {"head": commit, "dirty": []},
        fidelity_fn=lambda: "PASS",
        b4_verdict_fn=lambda: "PASS",
        train_status_fn=lambda s, a: "ok",
        cap_fn=lambda: [],
        train_fidelity_fn=lambda commit, arm: [],
        governance=govs,
    )
    clock = Clock(1_800_000_000.0)
    rp = FakeRp()

    def ctx(**over):
        kw = dict(
            fp=fp,
            sp=sp,
            allow=allow,
            registry=reg,
            rp=rp,
            checks=checks,
            repo=repo,
            lanes=lanes_mod.Lanes(tmp_path / "pods" / "ledger.json", clock=clock),
            root=tmp_path / "pods",
            dest_root=tmp_path / "dest",
            clock=clock,
            sleep=clock.sleep,
            gov_files=govs,
        )
        kw.update(over)
        return podrun.Ctx(**kw)

    return {
        "repo": repo,
        "commit": commit,
        "fp": fp,
        "sp": sp,
        "reg": reg,
        "rp": rp,
        "clock": clock,
        "ctx": ctx,
        "tmp": tmp_path,
        "archive": archive,
        "rids": rids,
    }


def test_plan_dry_run_reports_without_secrets(world, capsys):
    ctx = world["ctx"]()
    assert podrun.main(["plan", "phaser-32-47", "--commit", world["commit"]], ctx=ctx) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["seed_state"]["problems"] == [] and out["preconditions"] == []
    assert out["stage"]["shards"] == list(range(32, 48)) and out["stage"]["vcpu_prefs"] == [32]
    assert out["pod_body"]["env"]["FANOUT_TOKEN_SHA256"] == "<sha256 of a fresh token>"
    assert out["pod_body"]["networkVolumeId"] == "vol1"
    assert out["sizes"][0]["worst_case_at_max_usd"] == pytest.approx(
        1.02 * 1.28 * (3 * 3600 + 360) / 3600, abs=1e-3
    )
    assert out["sizes"][0]["stock"] == "not probed (use --probe)" and world["rp"].stock_calls == 0
    assert out["lanes"]["R4"]["cap_usd"] == 14.0 and out["lanes"]["B4"]["cap_usd"] == 8.0
    assert "--confirm" in out["launch_command"]
    assert (
        podrun.main(["plan", "phaser-32-47", "--commit", world["commit"], "--probe"], ctx=ctx) == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["sizes"][0]["stock"][0]["usd_per_hr"] == 0.96 and out["balance_usd"] == 40.0
    assert podrun.main(["plan", "phaser-32-47", "--commit", "abc"], ctx=ctx) == 2
    assert podrun.main(["plan", "phaser-2", "--commit", world["commit"]], ctx=ctx) == 2
    assert "retired" in capsys.readouterr().err


def test_launch_refusals_seed_state_and_stopped_lane(world, capsys, monkeypatch):
    ctx = world["ctx"]()
    with world["reg"].locked() as st:
        st["commits"].pop(world["commit"])
    assert (
        podrun.main(["launch", "fidelity", "--commit", world["commit"], "--confirm"], ctx=ctx) == 2
    )
    out = capsys.readouterr()
    assert "serverless seed --commit " + world["commit"] in out.out and "refusing" in out.err
    with world["reg"].locked() as st:
        st["commits"][world["commit"]] = {"repo_sha256": world["archive"]}
    ran = []
    monkeypatch.setattr(podrun.StageRunner, "run", lambda self: ran.append(self) or 0)
    assert podrun.main(["launch", "fidelity", "--commit", world["commit"]], ctx=ctx) == 0
    assert ran == []  # dry run without --confirm
    assert (
        podrun.main(["launch", "fidelity", "--commit", world["commit"], "--confirm"], ctx=ctx) == 0
    )
    r = ran[0]
    assert r.st.name == "fidelity" and r.job["job_id"] == f"frp4-fidelity-{world['commit'][:8]}"
    assert r.budget == pytest.approx(stages.stage("fidelity").worst_case_usd(1.28) + 0.01)
    assert r.policy["max_hourly_per_pod_usd"] == 1.28
    assert r.policy["pod_max_lifetime_seconds"] == 3 * 3600
    ctx.lanes.mark_stopped("R4", "balance stop")
    capsys.readouterr()
    assert podrun.main(["launch", "fetch", "--commit", world["commit"], "--confirm"], ctx=ctx) == 2
    assert "lane-stop-reviewed" in capsys.readouterr().err
    assert (
        podrun.main(
            [
                "launch",
                "fetch",
                "--commit",
                world["commit"],
                "--confirm",
                "--lane-stop-reviewed",
                "reviewed",
            ],
            ctx=ctx,
        )
        == 0
    )
    # B4 needs balance >= 36
    world["rp"].bal = 35.0
    capsys.readouterr()
    ctx_new_seed = world["ctx"](
        checks=dataclasses.replace(ctx.checks, train_status_fn=lambda s, a: None)
    )
    assert (
        podrun.main(
            ["launch", "train-b4-s24", "--commit", world["commit"], "--confirm"], ctx=ctx_new_seed
        )
        == 2
    )
    assert "36" in capsys.readouterr().err
    # no stock: exit 7, nothing created
    world["rp"].bal, world["rp"].stocked_after = 40.0, 10**6
    assert (
        podrun.main(["launch", "fidelity", "--commit", world["commit"], "--confirm"], ctx=ctx) == 7
    )


def test_poll_launches_only_with_confirm_and_exhaustion_exits_7(world, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(podrun, "launch", lambda ctx, *a, **k: calls.append((a, k)) or 0)
    rp = FakeRp(stocked_after=0)  # stocked at the first poll
    ctx = world["ctx"](rp=rp)
    c = world["commit"]
    assert podrun.main(["poll", "phaser-32-47", "--commit", c, "--every", "1800"], ctx=ctx) == 0
    assert calls == [] and "launch with" in capsys.readouterr().out
    rp2 = FakeRp(stocked_after=2 * 2)  # 2 probes per poll (32 vCPU x cpu3c, cpu5c): 3rd poll
    ctx2 = world["ctx"](rp=rp2)
    assert podrun.main(["poll", "phaser-32-47", "--commit", c, "--confirm"], ctx=ctx2) == 0
    assert len(calls) == 1 and calls[0][1]["confirm"] is True
    rows = [json.loads(line) for line in podrun.poll_log_path(ctx.root).read_text().splitlines()]
    assert [r["stocked"] for r in rows] == [True, False, False, True]
    # exhaustion
    rp3 = FakeRp(stocked_after=10**6)
    ctx3 = world["ctx"](rp=rp3)
    capsys.readouterr()
    t0 = world["clock"]()
    assert (
        podrun.main(
            [
                "poll",
                "phaser-16-31",
                "--commit",
                c,
                "--every",
                "1800",
                "--max-polls",
                "4",
                "--confirm",
            ],
            ctx=ctx3,
        )
        == 7
    )
    out = capsys.readouterr().out
    assert "no stock after 4 polls: pause and report" in out and "serverless" not in out
    assert len(calls) == 1
    assert world["clock"]() - t0 == pytest.approx(3 * 1800, abs=1)
    assert podrun.main(["poll", "train-r4-s20", "--commit", c, "--max-polls", "2"], ctx=ctx3) == 7
    assert "pause and report" in capsys.readouterr().out


def test_cleanup_and_stop_touch_only_frp4_pods(world, capsys):
    rp = world["rp"]
    rp.pods = {"p1": "rpf-frp4-fidelity-x--run-1-1", "p2": "rpf-other--run-1", "p3": "mine"}
    ctx = world["ctx"]()
    assert podrun.main(["cleanup"], ctx=ctx) == 0 and rp.deleted == []
    assert podrun.main(["cleanup", "--confirm"], ctx=ctx) == 0
    assert rp.deleted == ["p1"] and set(rp.pods) == {"p2", "p3"}
    clock = world["clock"]
    assert ctx.lanes.reserve("B4", "train-b4-s20", "rpf-frp4-b", 0.96, clock() + 3600, 40.0) is None
    ctx.lanes.bind("rpf-frp4-b", "p9", 0.96)
    rp.pods["p9"] = "rpf-frp4-b"
    assert podrun.main(["stop", "--lane", "B4", "--reason", "owner"], ctx=ctx) == 0
    assert "p9" in rp.pods
    assert (
        podrun.main(["stop", "--lane", "B4", "--reason", "owner", "--confirm", "--delete"], ctx=ctx)
        == 0
    )
    assert "p9" not in rp.pods and podrun.stop_request("B4", ctx.root)["reason"] == "owner"
    assert podrun.main(["status", "--offline"], ctx=ctx) == 0


# ---------------------------------------------------------------- end to end (fake RunPod)


class PodRp(FakeRp):
    """create_pod starts the real task agent in-process on 127.0.0.1 over the fake volume."""

    def __init__(
        self, v, balance_after_create=None, key=True, setup=True, on_create=None, errors=(), **kw
    ):
        super().__init__(**kw)
        self.v, self.balance_after_create = v, balance_after_create
        self.key, self.setup, self.on_create, self.errors = key, setup, on_create, list(errors)
        self.agents, self.servers, self.stops, self.self_deletes = {}, {}, {}, []

    def create_pod(self, body_path, max_hourly, confirm):
        assert confirm is True
        if self.errors:
            raise self.errors.pop(0)
        body = json.loads(Path(body_path).read_text())
        assert max_hourly <= 1.28 * 1.01 and body["networkVolumeId"] == "vol1"
        pid = f"pod{len(self.created) + 1}"
        env = body["env"]
        agent = make_agent(
            self.v,
            json.loads(env["FRP4_POD_PLAN_JSON"]),
            work=f"work-{pid}",
            token_sha=env["FANOUT_TOKEN_SHA256"],
            env={"RUNPOD_POD_ID": pid, **({"RUNPOD_API_KEY": "sk-x"} if self.key else {})},
            hard_deadline=float(env["FANOUT_DEADLINE_EPOCH"]),
            self_delete_epoch=float(env["FANOUT_SELF_DELETE_EPOCH"]) + 10**6,  # not in this test
            self_delete_fn=lambda: self.self_deletes.append(pid),
        )
        stop = threading.Event()
        if self.setup:
            threading.Thread(target=agent.run_setup, daemon=True).start()
        threading.Thread(target=agent.loop, args=(stop,), daemon=True).start()
        server, url = serve(agent)
        self.agents[pid], self.servers[pid], self.stops[pid] = agent, (server, url), stop
        self.pods[pid] = body["name"]
        self.created.append(body)
        if self.balance_after_create is not None:
            self.bal = self.balance_after_create
        if self.on_create:
            self.on_create()
        return {"id": pid, "costPerHr": 0.96}

    def delete_pod(self, pod_id, confirm):
        out = super().delete_pod(pod_id, confirm)
        self.stops[pod_id].set()
        self.servers[pod_id][0].shutdown()
        agent = self.agents[pod_id]
        for tid in list(agent.procs):  # the pod is gone: so are its processes
            agent.kill(tid, "killed-deadline")
        return out

    def close(self):
        for pid in list(self.pods):
            self.delete_pod(pid, True)


def stage_runner(world, v, rp, st, **kw):
    fp, sp = world["fp"], world["sp"]
    seed = {
        "archive_sha256": v["archive_sha"],
        "runtime_id": RID,
        "volume": {"id": "vol1", "dataCenterId": "EU-RO-1"},
        "checkpoints": [v["ckpt"]],
        "problems": [],
    }
    gov = [{"sha256": v["gov_sha"], "dest": f"ratifications/{COMMIT}.json"}]
    clock = world["clock"]
    lanes = lanes_mod.Lanes(world["tmp"] / "pods" / "ledger.json", clock=clock)
    return podrun.StageRunner(
        fp,
        sp,
        jobspec.load_allowlist(),
        world["tmp"] / "pods" / "runs" / st.name / "run-1",
        st=st,
        commit=COMMIT,
        seed=seed,
        governance=gov,
        gov_blobs={v["gov_sha"]: v["gov"]},
        lanes=lanes,
        dest_root=world["tmp"] / "macdest",
        stop_root=world["tmp"] / "pods",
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


def test_stage_runner_end_to_end_fidelity_pull_and_delete(world):
    v = make_volume(world["tmp"] / "e2e")
    rp = PodRp(v)
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        code = r.run()
        assert code == 0, (r.run_dir / "events.jsonl").read_text()[-3000:]
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and len(rp.created) == 1
    body = rp.created[0]
    assert body["vcpuCount"] == 32 and body["cpuFlavorIds"] == ["cpu3c"]
    plan = json.loads(body["env"]["FRP4_POD_PLAN_JSON"])
    assert plan["pod_name"] == body["name"] and body["name"].startswith("rpf-frp4-fidelity-")
    dest = world["tmp"] / "macdest"
    assert not (dest / FR / "verdict").exists()  # no declared output: not pulled
    for check in ("f1", "f2", "f3", "f4", "f5", "f6", "hazard"):
        res = json.loads((dest / FR / check / "result.json").read_text())
        assert res["check"] == check and res["platform"] == "runpod-pod"
    status = json.loads((dest / "pods" / body["name"] / "status.json").read_text())
    assert all(t["state"] == "ok" for t in status["tasks"])
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert (
        receipt["exit_code"] == 0 and receipt["stage"] == "fidelity" and not receipt["pull_errors"]
    )
    led = r.lanes.read()
    assert led["baseline_balance"] == 40.0
    row = led["pods"][body["name"]]
    assert row["id"] == "pod1" and row["deleted"] and row["settled_usd"] > 0
    acct = json.loads(
        (Path(world["fp"]["artifacts_root"]) / "runpod-fanout/ledger-v2.json").read_text()
    )
    assert any(run["job_id"] == r.job["job_id"] for run in acct["runs"].values())


def test_stage_runner_balance_stop_raises_stop_flag_and_deletes(world):
    v = make_volume(
        world["tmp"] / "bs",
        extra_files={"research/frp_v4_20261007/train_driver.py": "import time\ntime.sleep(5)\n"},
    )

    def setup_done():  # the GUARD_STOP marker needs the artifact tree (setup step d)
        t0 = time.time()
        while rp.agents["pod1"].setup["steps"].get("artifacts") is None:
            assert time.time() - t0 < 60, rp.agents["pod1"].setup
            time.sleep(0.05)

    rp = PodRp(v, balance_after_create=25.0, on_create=setup_done)  # $15 drop > R4 $14
    st = stages.stage("train-r4-s24")
    try:
        r = stage_runner(world, v, rp, st)
        assert r.run() == 3
    finally:
        rp.close()
    assert rp.deleted == ["pod1"]
    agent = rp.agents["pod1"]
    assert agent.stop_file.exists() and "balance stop" in agent.stop_file.read_text()
    marker = json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())
    assert "balance stop" in marker["reason"]
    led = r.lanes.read()
    assert led["lanes"]["R4"]["stopped"] and led["pods"][rp.created[0]["name"]]["deleted"]
    assert "balance stop" in r.stop_reason


# ---------------------------------------------------------------- review fixes (B-H)


def test_agent_deadline_marker_contact_idle_and_negative_content_length(tmp_path):
    import http.client

    v = make_volume(tmp_path)
    clock = Clock()
    deletes = []
    plan = make_plan(v, [stub("long", sleep=30)], vcpu=2, hard=clock() + 600, soft=clock() + 500)
    token = "tok-xyz"
    agent = make_agent(
        v,
        plan,
        clock=clock,
        token_sha=hashlib.sha256(token.encode()).hexdigest(),
        self_delete_fn=lambda: deletes.append(clock()),
    )
    agent.run_setup()
    agent.place_gov(v["gov_sha"], v["gov"])
    drive(agent, until=lambda a: a.tasks["long"]["state"] == "running", timeout=10)
    clock.t += 601
    agent.schedule_once()  # D: the marker is written BEFORE the deadline kill
    marker = json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())
    assert marker["reason"] == "hard deadline" and marker["running"] == ["long"]
    assert agent.tasks["long"]["state"] == "killed-deadline"
    assert agent.raise_stop("later") is None  # create-only: the first reason stays
    assert json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())["reason"] == "hard deadline"
    # E2: no authenticated contact for 45 min and nothing running -> self-delete
    a2 = make_agent(
        v,
        make_plan(v, [stub("x")], self_delete_epoch=0),
        work="w2",
        clock=clock,
        self_delete_fn=lambda: deletes.append("idle"),
    )
    clock.t += 2600
    assert a2.reaper_once() is None
    a2.touch()
    clock.t += 2600
    assert a2.reaper_once() is None
    clock.t += 200
    assert a2.reaper_once() == "no runner contact and nothing running" and deletes == ["idle"]
    # H: negative Content-Length is refused; authenticated requests count as contact
    server, url = serve(agent)
    try:
        port = server.server_address[1]
        for method, path in (("PUT", f"/in/gov/{v['gov_sha']}"), ("POST", "/stop")):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.putrequest(method, path)
            conn.putheader("X-Fanout-Token", token)
            conn.putheader("Content-Length", "-5")
            conn.endheaders()
            assert conn.getresponse().status == 400
            conn.close()
        before = agent.last_contact
        clock.t += 5
        podrun.StudyAgentClient(url, token).get_json("/health")
        assert agent.last_contact == before + 5
    finally:
        server.shutdown()


def test_lanes_topup_rebaseline_and_reconcile(tmp_path):
    clock = Clock(1_800_000_000.0)
    L = lanes_mod.Lanes(tmp_path / "ledger.json", clock=clock)
    assert L.set_baseline(40.0, "before seeding") is True
    assert L.set_baseline(45.0) is False and L.read()["baseline_balance"] == 40.0
    why = L.reserve("R4", "fetch", "r0", 0.06, clock() + 3600, 41.5)
    assert why and "rebaseline" in why
    row = L.rebaseline(41.5, "user topped up $10 on 2026-10-07")
    assert row["new"] == 41.5 and L.read()["rebaselines"][-1]["note"].startswith("user")
    with pytest.raises(ValueError):
        L.rebaseline(41.5, " ")

    class ListRp:
        def __init__(self):
            self.rows = []

        def list_pods(self):
            return list(self.rows)

    rp = ListRp()
    assert L.reserve("R4", "fetch", "r1", 0.06, clock() + 3600, 41.5) is None  # unknown create
    assert L.reserve("R4", "fetch", "r2", 0.96, clock() + 3600, 41.5) is None
    L.bind("r2", "pX", 0.96)
    rp.rows = [{"id": "pX", "name": "r2"}, {"id": "zz", "name": "rpf-frp4-stray--run-1"}]
    out = L.reconcile(rp)
    assert out["missing"] == ["r1"] and out["untracked"] == ["zz:rpf-frp4-stray--run-1"]
    assert L.read()["pods"]["r1"]["deleted"] is None  # one listing is not proof
    clock.t += 61
    rp.rows = [{"id": "pX", "name": "r2"}]
    out = L.reconcile(rp)
    assert out["released"] == ["r1"] and L.read()["pods"]["r1"]["settled_usd"] == 0.0
    rp.rows = [{"id": "r1-surfaced", "name": "r3"}]
    assert L.reserve("R4", "fetch", "r3", 0.06, clock() + 3600, 41.5) is None
    assert L.reconcile(rp)["bound"] == ["r3"] and L.read()["pods"]["r3"]["id"] == "r1-surfaced"
    clock.t += 61
    L.reconcile(rp)  # r2 missing twice >= 60 s apart -> released at its estimate
    assert L.read()["pods"]["r2"]["deleted"] is not None
    assert L.read()["pods"]["r2"]["settled_usd"] > 0
    accrued = sum(t["accrued_usd"] for t in L.totals(L.read()).values())
    assert L.rebaseline(50.0, "second top-up")["new"] == pytest.approx(50.0 + accrued, abs=1e-4)


def test_stage_pools_cover_task_slots():
    """One wave on the SMALLEST accepted size: every independent task starts at once."""
    for name in stages.all_stage_names():
        for n in (4, 8, 16):
            if name.startswith("phaser"):
                lo = int(name.rsplit("-", 2)[1]) // n * n
                name = stages.phaser_name(lo, min(lo + n, 60) - 1, "-b4-" in name)
            st = stages.stage(name, created=1_800_000_000)
            pool = min(st.vcpu_prefs) // 2
            assert all(t["slots"] <= pool for t in st.tasks), name
            assert stages.one_wave_slots(st.tasks) <= pool, name
            assert st.vcpu_prefs == tuple(sorted(st.vcpu_prefs)), name
            if st.kind == "phaser":
                assert len(st.tasks) <= pool and all(t["slots"] == 1 for t in st.tasks)
                assert pool // 2 < len(st.tasks) or min(st.vcpu_prefs) == 8  # no idle half
    assert stages.stage("train-r4-s24").vcpu_prefs == (8, 16, 32) and spec.TRAIN_SLOTS_POD <= 4
    # a recovery of 2 shards of a 16-block fits 8 vCPU
    st = stages.stage("phaser-16-31", created=1_800_000_000, attempt=2, only=[17, 30])
    assert st.vcpu_prefs == (8, 16) and st.shards == (17, 30)


def _launched(ctx, stage_name, pod_id, clock, attempt=1, live=False, shards=None):
    """A ledger row of a pod of ``stage_name`` that was created (bound to an id); deleted
    unless ``live``."""
    st = stages.stage(stage_name, shards=shards, attempt=attempt)
    name = f"rpf-frp4-{stage_name}-x--run-{pod_id}"
    why = ctx.lanes.reserve(st.lane, st.name, name, 0.96, clock() + 3600, 40.0, claims=st.claims())
    assert why is None, why
    ctx.lanes.bind(name, pod_id, 0.96)
    if not live:
        ctx.lanes.release(name)
    return name


def test_phaser_recovery_attempts_and_stage_success_refusal(world, capsys, monkeypatch):
    st = stages.stage("phaser-16-31", created=1_800_000_000, attempt=2, only=[20, 16])
    assert [t["id"] for t in st.tasks] == ["shard-16", "shard-20"] and st.shards == (16, 20)
    assert st.pull == ("phaseR/run-v1/shard-16.recovery-1", "phaseR/run-v1/shard-20.recovery-1")
    assert st.claims()["once"] == ["phaser/R4/shard-16/attempt-2", "phaser/R4/shard-20/attempt-2"]
    argv = st.tasks[0]["argv"]
    assert argv[argv.index("--out") + 1].endswith("phaseR/run-v1/shard-16.recovery-1")
    b4 = stages.stage("phaser-b4-0-3", created=1_800_000_000, attempt=3, only=[2])
    assert b4.pull == ("phaseR/run-v1/b4-shard-2.recovery-2",)
    for bad in ([], [3]):
        with pytest.raises(stages.StageError):
            stages.stage("phaser-16-31", attempt=2, only=bad)
    complete = {k for k in range(16, 32)} - {16, 20}
    ctx = world["ctx"](complete_fn=lambda root, k, b4_: (root / f"s{k}") if k in complete else None)
    c, clock = world["commit"], world["clock"]
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 1) == (None, [])
    run_root = podrun.phaser_run_root(ctx)
    (run_root / "shard-17").mkdir(parents=True)
    assert (
        "attempt dirs already exist"
        in podrun.phaser_selection(ctx, "phaser-16-31", c, None, 1)[1][0]
    )
    # an overlapping block of another size sees the same dirs
    assert podrun.phaser_selection(ctx, "phaser-16-19", c, None, 1)[1]
    assert podrun.phaser_selection(ctx, "phaser-20-23", c, None, 1) == (None, [])
    (run_root / "shard-17").rmdir()
    q = (
        ctx.dest_root
        / "pods"
        / "rpf-x"
        / "quarantine"
        / "phaseR"
        / "run-v1"
        / "shard-18.recovery-1"
    )
    q.mkdir(parents=True)
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 1)[1]
    assert podrun.main(["launch", "phaser-16-31", "--commit", c, "--confirm"], ctx=ctx) == 2
    q.rmdir()
    # recovery runs only LAUNCHED shards without a complete attempt
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 2)[1]  # nothing launched yet
    _launched(ctx, "phaser-16-31", "pod-a1", clock)
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 1)[1]  # attempt 1 is once
    assert podrun.phaser_selection(ctx, "phaser-16-23", c, None, 1)[1]  # in any block
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 2) == ([16, 20], [])
    assert podrun.phaser_selection(ctx, "phaser-16-19", c, None, 2) == ([16], [])
    ran = []
    monkeypatch.setattr(podrun.StageRunner, "run", lambda self: ran.append(self) or 0)
    capsys.readouterr()
    assert (
        podrun.main(
            ["launch", "phaser-16-31", "--commit", c, "--attempt", "2", "--confirm"], ctx=ctx
        )
        == 0
    )
    r = ran[0]
    assert r.only == (16, 20) and r.job["job_id"].endswith("-a2") and r.attempt == 2
    assert r.st.vcpu_prefs == (8, 16)  # 2 shards: the smallest pod fits them in one wave
    plan_st = r.stage_for(1_800_000_000)
    assert [t["output"] for t in plan_st.tasks] == list(st.pull)
    # attempt 2 is once per shard, in any block; a live pod on a shard blocks every attempt
    _launched(ctx, "phaser-16-31", "pod-a2", clock, attempt=2, shards=None)
    assert "already had attempt 2" in " ".join(
        podrun.phaser_selection(ctx, "phaser-16-19", c, None, 2)[1]
    )
    live = _launched(ctx, "phaser-16-31", "pod-a3", clock, attempt=3, live=True)
    assert "held by a live pod" in " ".join(
        podrun.phaser_selection(ctx, "phaser-16-31", c, None, 4)[1]
    )
    ctx.lanes.release(live)
    assert podrun.phaser_selection(ctx, "phaser-16-31", c, None, 4) == ([16, 20], [])
    everything = world["ctx"](complete_fn=lambda root, k, b4_: root)
    assert (
        podrun.main(
            ["launch", "phaser-16-31", "--commit", c, "--attempt", "5", "--confirm"],
            ctx=everything,
        )
        == 2
    )
    assert "nothing to recover" in capsys.readouterr().err
    # --attempt refuses once the stage succeeded
    fresh = world["ctx"](dest_root=world["tmp"] / "dest2")
    jid = podrun.job_id_for(stages.stage("fidelity"), c, 1)
    rdir = fresh.root / "runs" / jid / "run-1"
    rdir.mkdir(parents=True)
    (rdir / "receipt.json").write_text(json.dumps({"exit_code": 0}))
    capsys.readouterr()
    assert podrun.main(["launch", "fidelity", "--commit", c, "--attempt", "2"], ctx=fresh) == 2
    assert "already succeeded" in capsys.readouterr().err


def test_claims_keep_seeds_and_shards_on_one_pod(world):
    """reserve() refuses a clash under the ledger lock: one pod per seed / shard at a time,
    one pod per shard attempt ever; a create proven absent holds nothing."""
    ctx, clock = world["ctx"](), world["clock"]
    L = ctx.lanes
    t20 = stages.stage("train-r4-s20")
    assert L.reserve("R4", t20.name, "a", 0.24, clock() + 3600, 40.0, claims=t20.claims()) is None
    why = L.reserve("R4", t20.name, "b", 0.24, clock() + 3600, 40.0, claims=t20.claims())
    assert "claim conflict" in why and "train/R4/seed-20" in why
    t21 = stages.stage("train-r4-s21")
    assert L.reserve("R4", t21.name, "c", 0.24, clock() + 3600, 40.0, claims=t21.claims()) is None
    b20 = stages.stage("train-b4-s20")  # another arm: independent
    assert L.reserve("B4", b20.name, "d", 0.24, clock() + 3600, 40.0, claims=b20.claims()) is None
    L.release("a", absent=True)  # proven absent: the seed is free again
    assert L.reserve("R4", t20.name, "e", 0.24, clock() + 3600, 40.0, claims=t20.claims()) is None
    L.bind("e", "pod-e", 0.24)
    L.release("e")  # it ran and was deleted: a new pod may run the seed (next attempt)
    assert L.reserve("R4", t20.name, "f", 0.24, clock() + 3600, 40.0, claims=t20.claims()) is None
    # legacy rows (no claims recorded): derived from the stage name
    with L.locked() as state:
        state["pods"]["old"] = dict(state["pods"]["c"], name="old", stage="train-r4-a")
        state["pods"]["old"].pop("claims")
        state["pods"]["c"]["deleted"] = clock()
    t22 = stages.stage("train-r4-s22")
    assert "claim conflict" in L.reserve(
        "R4", t22.name, "g", 0.24, clock() + 3600, 40.0, claims=t22.claims()
    )
    t24 = stages.stage("train-r4-s24")
    assert L.reserve("R4", t24.name, "h", 0.24, clock() + 3600, 40.0, claims=t24.claims()) is None
    assert stages.legacy_claims("phaser-1", "rpf-frp4-phaser-1-abcdef12-a2--run-1")["once"][0] == (
        "phaser/R4/shard-15/attempt-2"
    )
    assert stages.legacy_claims("fidelity")["live"] == ["fidelity/fidelity"]
    # a fidelity stage holds one pod at a time (the live poller's rows carry no claims)
    with L.locked() as state:
        state["pods"]["fid-old"] = dict(state["pods"]["c"], name="fid-old", stage="fidelity")
        state["pods"]["fid-old"].pop("claims")
        state["pods"]["fid-old"]["deleted"] = None
    fid = stages.stage("fidelity")
    assert "fidelity/fidelity" in L.reserve(
        "R4", "fidelity", "i", 0.24, clock() + 3600, 40.0, claims=fid.claims()
    )


def test_stage_runner_reserves_with_claims(world, monkeypatch):
    """The runner's reservation carries the stage's claims, so a second runner of the same
    seed is refused before any create."""
    v = make_volume(world["tmp"] / "cl")
    rp = PodRp(v)
    st = stages.stage("train-r4-s23")
    try:
        r = stage_runner(world, v, rp, st)
        L = r.lanes
        assert (
            L.reserve(
                "R4", st.name, "other", 0.24, world["clock"]() + 3600, 40.0, claims=st.claims()
            )
            is None
        )
        r.start = world["clock"]()
        assert (
            r.create_pod({"flavor": "cpu3c", "vcpu": 8, "usd_per_hr": 0.24, "dc": "EU-RO-1"})
            is False
        )
        assert any("claim conflict" in x for x in r.lane_refusals) and rp.created == []
    finally:
        rp.close()


def test_b4_floor_once_review_needs_confirm_and_fetch_needs_rel(world, capsys):
    ctx = world["ctx"]()
    c = world["commit"]
    rp = world["rp"]
    assert (
        ctx.lanes.reserve("B4", "fidelity-b4", "b-first", 0.06, world["clock"]() + 600, 40.0)
        is None
    )
    ctx.lanes.bind("b-first", "pod-bf", 0.06)  # its create succeeded: floor recorded
    ctx.lanes.release("b-first")
    rp.bal = 30.0  # below $36, but B4's floor was checked at its first launch
    ctx = world["ctx"](checks=dataclasses.replace(ctx.checks, train_status_fn=lambda s, a: None))
    assert podrun.main(["launch", "train-b4-s24", "--commit", c], ctx=ctx) == 0
    ctx.lanes.mark_stopped("R4", "x")
    capsys.readouterr()
    assert (
        podrun.main(["launch", "fetch", "--commit", c, "--lane-stop-reviewed", "ok"], ctx=ctx) == 2
    )
    assert "only with --confirm" in capsys.readouterr().err and ctx.lanes.stopped("R4")
    assert podrun.main(["fetch", "--commit", c, "--confirm"], ctx=ctx) == 2
    assert "at least one --rel" in capsys.readouterr().err
    # fetch routing: the newest status row decides (ok -> study tree, else quarantine)
    for pod, state, ended in (("podA", "failed", 10), ("podB", "ok", 20)):
        d = ctx.dest_root / "pods" / pod
        d.mkdir(parents=True)
        (d / "status.json").write_text(
            json.dumps(
                {
                    "pod_name": pod,
                    "tasks": [
                        {"id": "f1", "output": "fidelity/f1", "state": state, "ended": ended}
                    ],
                }
            )
        )
    rows = podrun.latest_task_rows(ctx.dest_root)
    assert rows["fidelity/f1"]["pod_name"] == "podB" and rows["fidelity/f1"]["state"] == "ok"


def test_runner_aborts_when_its_lane_is_stopped_elsewhere(world):
    v = make_volume(world["tmp"] / "e1")
    other = lanes_mod.Lanes(world["tmp"] / "pods" / "ledger.json", clock=world["clock"])
    rp = PodRp(v, on_create=lambda: other.mark_stopped("R4", "another runner's balance stop"))
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        assert r.run() == 3
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and rp.agents["pod1"].stop_file.exists()
    assert "lane R4 is stopped" in r.stop_reason
    assert r.lanes.read()["pods"][rp.created[0]["name"]]["deleted"]


def test_runner_deletes_a_pod_that_cannot_self_delete(world):
    v = make_volume(world["tmp"] / "e2")
    rp = PodRp(v, key=False)
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        assert r.run() == 3
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and "cannot delete itself" in r.stop_reason
    assert rp.agents["pod1"].stop_file.exists()  # stop flag raised before the delete


def test_runner_setup_deadline(world):
    v = make_volume(world["tmp"] / "e6")
    rp = PodRp(v, setup=False)  # the agent never becomes setup-ready
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        assert r.run() == 3
    finally:
        rp.close()
    assert rp.deleted == ["pod1"] and "not setup-ready" in r.stop_reason
    assert "runner exit" in rp.agents["pod1"].stop_file.read_text()


def test_runner_releases_lane_reservations_only_for_confirmed_absent_creates(world):
    v = make_volume(world["tmp"] / "e5")
    rp = PodRp(
        v,
        errors=[
            RunPodError("bad", {"http_status": 400}),
            RunPodError("boom", {"http_status": 500}),
        ],
    )
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        assert r.run() == 3
    finally:
        rp.close()
    rows = r.lanes.read()["pods"]
    assert len(rows) == 2 and not rp.created
    assert all(p["deleted"] is not None and p["settled_usd"] == 0.0 for p in rows.values())
    assert any(
        e
        for e in (r.run_dir / "events.jsonl").read_text().splitlines()
        if "failed_create_confirmed_absent" in e
    )


def test_failed_task_outputs_are_quarantined(world):
    v = make_volume(world["tmp"] / "q", fail=["f3"])
    rp = PodRp(v)
    try:
        r = stage_runner(world, v, rp, stages.stage("fidelity"))
        assert r.run() == 4
    finally:
        rp.close()
    dest = world["tmp"] / "macdest"
    name = rp.created[0]["name"]
    assert not (dest / FR / "f3").exists()
    q = dest / "pods" / name / "quarantine" / FR / "f3" / "result.json"
    assert json.loads(q.read_text())["check"] == "f3"
    assert (dest / FR / "f1" / "result.json").exists()
    receipt = json.loads((r.run_dir / "receipt.json").read_text())
    assert receipt["quarantined"] == [f"{FR}/f3"]
    states = {t["id"]: t["state"] for t in receipt["tasks"]}
    assert states["f3"] == "failed" and states["verdict"] == "skipped"


def test_seed_only_ckpts_is_opt_in(monkeypatch):
    allow = jobspec.load_allowlist()
    assert serverless.seed_checkpoints(allow) == sorted(allow)
    five = [r["sha256"] for r in stages.plan_checkpoints(allow)]
    assert serverless.seed_checkpoints(allow, ",".join(five)) == sorted(five)
    with pytest.raises(SystemExit):
        serverless.seed_checkpoints(allow, "0" * 64)
    seen = []
    monkeypatch.setattr(serverless, "cmd_seed", lambda a, fp, sp: seen.append(a) or 0)
    assert serverless.main(["seed", "--commit", COMMIT, "--only-ckpts", ",".join(five)]) == 0
    assert serverless.main(["seed", "--commit", COMMIT]) == 0
    assert seen[0].only_ckpts == ",".join(five) and seen[1].only_ckpts is None
    assert "--only-ckpts " + ",".join(five) in podrun.seed_command(
        COMMIT, stages.plan_checkpoints(allow)
    )


# ---------------------------------------------------------------- re-review fixes


def test_topup_detected_against_accounted_spend(tmp_path):
    clock = Clock(1_800_000_000.0)
    L = lanes_mod.Lanes(tmp_path / "ledger.json", clock=clock)
    until = clock() + 12 * 3600
    assert L.reserve("R4", "train-r4-a", "r1", 0.96, until, 40.0) is None
    L.bind("r1", "p1", 0.96)
    clock.t += 9.5 * 3600 / (1.02 * 0.96) - 60  # R4 has accounted ~$9.50
    L.release("r1")
    spent = L.totals(L.read())["R4"]["settled_usd"]
    assert spent == pytest.approx(9.5, abs=0.01)
    # the balance fell by 9.5 to 30.5, then the user topped up $10: 40.5 is NOT above the old
    # baseline + $1 (41), but it is above baseline - accounted spend + $1 (31.5) -> locked
    why = L.reserve("R4", "phaser-0", "r2", 0.96, clock() + 3600, 40.5)
    assert why and "top-up" in why and "rebaseline" in why
    assert L.reserve("R4", "phaser-0", "r2", 0.96, clock() + 3600, 30.5 + 0.9) is None  # no top-up
    L.release("r2", absent=True)
    row = L.rebaseline(40.5, "user topped up $10 on 2026-10-07")
    assert row["new"] == pytest.approx(50.0, abs=0.01)
    assert L.topup_problem(L.read(), 40.5) is None
    assert L.reserve("R4", "phaser-0", "r3", 0.96, clock() + 3600, 40.5) is None


def test_phaser_attempt_dirs_sort_numerically_without_contiguity(tmp_path):
    root = tmp_path / "run-v1"
    for name in (
        "shard-7",
        "shard-7.recovery-10",
        "shard-7.recovery-2",
        "shard-7.recovery-x",
        "shard-70",
        "b4-shard-7.recovery-3",
    ):
        (root / name).mkdir(parents=True)
    got = [p.name for p in stages.phaser_attempt_dirs(root, 7)]
    assert got == ["shard-7", "shard-7.recovery-2", "shard-7.recovery-10"]
    assert [p.name for p in stages.phaser_attempt_dirs(root, 7, b4=True)] == [
        "b4-shard-7.recovery-3"
    ]
    assert stages.stage("phaser-b4-0-3", created=0).max_runtime_seconds == int(1.5 * 3600)
    assert stages.stage("phaser-0-3", created=0).max_runtime_seconds == 3 * 3600
    b4 = stages.stage("phaser-b4-4-7", created=1_800_000_000)
    argv = b4.tasks[0]["argv"]
    assert argv[argv.index("--deadline-utc") + 1] == stages.iso_utc(
        1_800_000_000 + 1.5 * 3600 - 1200
    )


def test_balance_stop_waits_for_owning_runners_before_deleting(tmp_path):
    clock = Clock(1_800_000_000.0)
    L = lanes_mod.Lanes(tmp_path / "ledger.json", clock=clock)
    for name, pid in (("mine", "pM"), ("theirs", "pT"), ("orphan", "pO")):
        assert L.reserve("R4", "phaser-0", name, 0.96, clock() + 3 * 3600, 40.0) is None
        L.bind(name, pid, 0.96)
    rp, events = StopRp(), []

    def stop_fn(pod):
        events.append(("stop", pod["name"]))
        return pod["name"] == "mine"  # only "mine" is this caller's (it holds the token)

    def sleep(seconds):
        events.append(("sleep", seconds, list(rp.deleted)))
        L.release("theirs")  # the owning runner stops + deletes its pod meanwhile

    out = podrun.enforce_balance_stops(L, rp, 40.0 - 14.5, stop_fn=stop_fn, sleep=sleep)
    assert [o["lane"] for o in out] == ["R4"] and L.stopped("R4")
    assert sorted(events[:3]) == [("stop", "mine"), ("stop", "orphan"), ("stop", "theirs")]
    assert events[3] == ("sleep", podrun.OWNER_WAIT_SECONDS, ["pM"])  # others not yet deleted
    assert rp.deleted == ["pM", "pO"]  # "theirs" was handled by its owner


def test_stop_delete_waits_one_heartbeat(world, capsys):
    ctx = world["ctx"]()
    rp = world["rp"]
    assert (
        ctx.lanes.reserve("R4", "fidelity", "rpf-frp4-x", 0.96, world["clock"]() + 3600, 40.0)
        is None
    )
    ctx.lanes.bind("rpf-frp4-x", "px", 0.96)
    rp.pods["px"] = "rpf-frp4-x"
    t0 = world["clock"]()
    assert (
        podrun.main(["stop", "--lane", "R4", "--reason", "r", "--confirm", "--delete"], ctx=ctx)
        == 0
    )
    assert world["clock"]() - t0 >= podrun.OWNER_WAIT_SECONDS and rp.deleted == ["px"]


def test_agent_guard_thread_survives_a_broken_scheduler(tmp_path):
    v = make_volume(tmp_path)
    clock = Clock()
    deletes = []
    plan = make_plan(
        v,
        [stub("a", sleep=30), stub("b")],
        vcpu=4,
        hard=clock() + 600,
        soft=clock() + 500,
        self_delete_epoch=clock() + 900,
    )
    agent = make_agent(v, plan, clock=clock, self_delete_fn=lambda: deletes.append(clock()))
    agent.run_setup()
    agent.place_gov(v["gov_sha"], v["gov"])
    calls = []

    def broken_start(tid):
        calls.append(tid)
        if tid != "a":
            raise RuntimeError("start exploded")
        return real_start(tid)

    real_start, agent.start = agent.start, broken_start
    agent.tick = 0.05
    stop = threading.Event()
    threads = [
        threading.Thread(target=agent.loop, args=(stop,), daemon=True),
        threading.Thread(target=agent.guard_loop, args=(stop,), daemon=True),
    ]
    for t in threads:
        t.start()
    try:
        t0 = time.time()
        while calls.count("b") < 3 and time.time() - t0 < 10:
            time.sleep(0.05)
        assert calls.count("b") >= 3 and agent.tasks["a"]["state"] == "running"
        clock.t += 601  # hard deadline: the guard thread kills "a" (marker first)
        t0 = time.time()
        while agent.tasks["a"]["state"] == "running" and time.time() - t0 < 10:
            time.sleep(0.05)
        assert agent.tasks["a"]["state"] == "killed-deadline"
        marker = json.loads((agent.pod_dir / "GUARD_STOP.json").read_text())
        assert marker["reason"] == "hard deadline" and marker["running"] == ["a"]
        clock.t += 300  # self-delete epoch
        t0 = time.time()
        while not deletes and time.time() - t0 < 10:
            time.sleep(0.05)
        assert deletes and agent.deleted_reason == "self-delete epoch"
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
    assert "loop error" in (tmp_path / "work" / "agent.log").read_text()


def test_gov_upload_limit_fits_the_real_training_exclusions():
    """2026-10-06 live failure: the 9.3 MB training_exclusions.json hit an 8 MiB cap (HTTP 400)."""
    from research.frp_v4_20261007.pods import task_agent

    assert task_agent.GOV_MAX_BYTES >= 32 << 20
    real = Path(
        "/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v4-20261007/namespaces/"
        "training_exclusions.json"
    )
    if real.is_file():
        assert real.stat().st_size * 2 <= task_agent.GOV_MAX_BYTES


# ---------------------------------------------------------------- resumable fidelity stages


def _attempt(d: Path, result=None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "intent.json").write_text(json.dumps({"platform": {"pod_id": "elsewhere"}}))
    if result is not None:
        (d / "result.json").write_text(json.dumps(result))


OK, FAIL, GUARD = {"pass": True}, {"pass": False}, {"pass": False, "guard_stopped": True}
R4_CHECKS = ("f1", "f2", "f3", "f4", "f5", "f6", "hazard")


def _study_ok(dest: Path, checks=R4_CHECKS) -> None:
    for c in checks:
        _attempt(dest / FR / c, OK)


def _quarantined(dest: Path, pod: str, check: str, attempts, ended=100.0) -> Path:
    """A pod status row that started ``check`` and its pulled quarantine copy."""
    d = dest / "pods" / pod
    d.mkdir(parents=True, exist_ok=True)
    path = d / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {"pod_name": pod, "tasks": []}
    status["tasks"].append(
        {
            "id": check,
            "output": f"{FR}/{check}",
            "state": "failed",
            "started": 1.0,
            "ended": ended,
        }
    )
    path.write_text(json.dumps(status))
    base = d / "quarantine" / FR / check
    for i, res in enumerate(attempts):
        _attempt(base if i == 0 else base / f"recovery-{i}", res)
    return base


def _argvs(st):
    return [t["argv"][2:] for t in st.tasks]


def test_fidelity_next_run_mode_follows_the_attempt_rule(tmp_path):
    from research.frp_v4_20261007 import common, fidelity

    base = tmp_path / "hazard"
    assert fidelity.next_run_mode(base) == "run"  # never ran
    _attempt(base, FAIL)
    assert fidelity.next_run_mode(base) == "recovery"
    _attempt(base / "recovery-1", GUARD)
    assert fidelity.next_run_mode(base) == "run"  # guard stop: plain rerun, recovery unused
    _attempt(base / "recovery-2", OK)
    assert fidelity.next_run_mode(base) == "skip"
    used = tmp_path / "f3"
    _attempt(used, FAIL)
    _attempt(used / "recovery-1", FAIL)
    with pytest.raises(common.AttemptRefused, match="KILL"):
        fidelity.next_run_mode(used)
    incomplete = tmp_path / "f4"
    _attempt(incomplete)  # no result.json, driver elsewhere: incomplete = a non-guard failure
    assert fidelity.next_run_mode(incomplete) == "recovery"


def test_fidelity_stage_modes_build_the_task_list():
    st = stages.stage("fidelity", modes={c: "skip" for c in R4_CHECKS})
    assert [t["id"] for t in st.tasks] == ["verdict"] and st.tasks[0]["after"] == []
    assert st.pull == () and st.public()["fidelity_modes"]["hazard"] == "skip"
    modes = dict({c: "skip" for c in R4_CHECKS}, hazard="recovery", f3="run")
    st = stages.stage("fidelity", modes=modes)
    assert _argvs(st) == [["f3"], ["hazard", "--recovery"], ["verdict"]]
    assert st.tasks[-1]["after"] == ["f3", "hazard"] and st.pull == (
        f"{FR}/f3",
        f"{FR}/hazard",
    )
    assert st.tasks[1]["slots"] == spec.TRAIN_SLOTS_POD
    b4 = stages.stage("fidelity-b4", modes={"b4cap": "skip"})
    assert _argvs(b4) == [["verdict", "--arm", "B4"]] and b4.tasks[0]["after"] == []
    b4 = stages.stage("fidelity-b4", modes={"b4cap": "recovery"})
    assert _argvs(b4) == [["b4cap", "--recovery"], ["verdict", "--arm", "B4"]]
    assert b4.tasks[1]["after"] == ["b4cap"]
    # the catalogue (no modes) is unchanged: every check, then the verdict
    assert _argvs(stages.stage("fidelity")) == [[c] for c in R4_CHECKS] + [["verdict"]]
    for bad in ({"hazard": "run"}, dict({c: "run" for c in R4_CHECKS}, f1="maybe")):
        with pytest.raises(stages.StageError):
            stages.stage("fidelity", modes=bad)
    with pytest.raises(stages.StageError):
        stages.stage("train-r4-s20", modes={"f1": "run"})


def test_fidelity_selection_from_the_mac_study_state(world):
    dest = world["tmp"] / "dest"
    ctx = world["ctx"]()
    # nothing ran yet: every check plain
    assert podrun.fidelity_selection(ctx, "fidelity") == ({c: "run" for c in R4_CHECKS}, [])
    # G8: the superseded root (study tree, pod quarantines, status rows) is never read
    old = spec.FIDELITY_ROOT_SUPERSEDED.name
    for c in R4_CHECKS:
        _attempt(dest / old / c, OK)
        q = dest / "pods" / "rpf-old" / "quarantine" / old / c
        _attempt(q, FAIL)
        _attempt(q / "recovery-1", FAIL)
    (dest / "pods/rpf-old/status.json").write_text(
        json.dumps(
            {
                "pod_name": "rpf-old",
                "tasks": [
                    {"id": c, "output": f"{old}/{c}", "state": "failed", "started": 1.0}
                    for c in R4_CHECKS
                ],
            }
        )
    )
    assert podrun.fidelity_selection(ctx, "fidelity") == ({c: "run" for c in R4_CHECKS}, [])
    for c in R4_CHECKS:
        assert podrun.fidelity_state_dir(dest, c) == (None, None)
    # all ok -> verdict only
    _study_ok(dest)
    modes, problems = podrun.fidelity_selection(ctx, "fidelity")
    assert problems == [] and set(modes.values()) == {"skip"}
    assert _argvs(stages.stage("fidelity", modes=modes)) == [["verdict"]]
    # hazard failed (quarantined, the live case) -> hazard --recovery + verdict
    import shutil

    shutil.rmtree(dest / FR / "hazard")
    _quarantined(dest, "rpf-old", "hazard", [GUARD], ended=50.0)
    q = _quarantined(dest, "rpf-new", "hazard", [GUARD, FAIL], ended=None)
    assert podrun.fidelity_state_dir(dest, "hazard") == (q, None)  # most attempts = newest
    modes, problems = podrun.fidelity_selection(ctx, "fidelity")
    assert problems == [] and modes["hazard"] == "recovery"
    st = stages.stage("fidelity", modes=modes)
    assert _argvs(st) == [["hazard", "--recovery"], ["verdict"]]
    assert st.tasks[-1]["after"] == ["hazard"]
    # guard-stopped recovery -> plain rerun
    _attempt(q / "recovery-2", GUARD)
    assert podrun.fidelity_selection(ctx, "fidelity")[0]["hazard"] == "run"
    # recovery used up -> refused (KILL), fail closed; a fetch pod's copy counts too
    fetched = dest / "pods" / "rpf-fetch" / "quarantine" / FR / "hazard"
    for i, res in enumerate([GUARD, FAIL, GUARD, FAIL]):
        _attempt(fetched if i == 0 else fetched / f"recovery-{i}", res)
    assert podrun.fidelity_state_dir(dest, "hazard") == (fetched, None)
    modes, problems = podrun.fidelity_selection(ctx, "fidelity")
    assert len(problems) == 1 and "hazard" in problems[0] and "KILL" in problems[0]
    # a started check with no pulled copy anywhere -> refused
    bare = world["tmp"] / "bare"
    _quarantined(bare, "rpf-x", "f2", [])
    assert "no copy" in podrun.fidelity_state_dir(bare, "f2")[1]
    # a stage pod newer than the newest pulled status -> refused (its attempts are unseen)
    name = "rpf-frp4-fidelity-zz--run-2-1"
    ctx.lanes.reserve("R4", "fidelity", name, 0.96, world["clock"]() + 3600, 40.0)
    ctx.lanes.bind(name, "pod-z", 0.96)
    problems = podrun.fidelity_selection(ctx, "fidelity")[1]
    assert any("ran after the newest pulled status" in p for p in problems)
    (dest / "pods" / name).mkdir(parents=True)
    (dest / "pods" / name / "status.json").write_text(json.dumps({"tasks": []}))
    assert podrun.unpulled_stage_pods(ctx, "fidelity") == []
    # B4: b4cap ok -> verdict --arm B4 only
    _attempt(dest / FR / "b4cap", OK)
    modes, problems = podrun.fidelity_selection(ctx, "fidelity-b4")
    assert problems == [] and _argvs(stages.stage("fidelity-b4", modes=modes)) == [
        ["verdict", "--arm", "B4"]
    ]


def test_fidelity_plan_launch_and_job_attempts(world, capsys, monkeypatch):
    dest = world["tmp"] / "dest"
    c = world["commit"]
    ctx = world["ctx"]()
    _study_ok(dest, R4_CHECKS[:-1])
    _quarantined(dest, "rpf-frp4-fidelity-x--run-1", "hazard", [FAIL])
    assert podrun.main(["plan", "fidelity", "--commit", c], ctx=ctx) == 0
    out = json.loads(capsys.readouterr().out)
    assert [t["argv"][2:] for t in out["stage"]["tasks"]] == [
        ["hazard", "--recovery"],
        ["verdict"],
    ]
    assert out["attempt_problems"] == [] and out["job_id"] == f"frp4-fidelity-{c[:8]}"
    plan = out["pod_body"]["env"]["FRP4_POD_PLAN_JSON"]
    plan = json.loads(plan) if isinstance(plan, str) else plan
    assert [t["id"] for t in plan["tasks"]] == ["hazard", "verdict"]
    ran = []
    monkeypatch.setattr(podrun.StageRunner, "run", lambda self: ran.append(self) or 1)
    assert podrun.main(["launch", "fidelity", "--commit", c, "--confirm"], ctx=ctx) == 1
    r = ran[0]
    assert r.job["job_id"] == f"frp4-fidelity-{c[:8]}"
    assert _argvs(r.stage_for(1_800_000_000)) == [["hazard", "--recovery"], ["verdict"]]
    # the earlier job's run dir exists: the next launch derives attempt 2 (no collision)
    (ctx.root / "runs" / r.job["job_id"]).mkdir(parents=True, exist_ok=True)
    assert podrun.main(["launch", "fidelity", "--commit", c, "--confirm"], ctx=ctx) == 1
    assert ran[1].job["job_id"] == f"frp4-fidelity-{c[:8]}-a2"
    capsys.readouterr()
    assert podrun.main(["plan", "fidelity", "--commit", c, "--attempt", "1"], ctx=ctx) == 0
    assert json.loads(capsys.readouterr().out)["job_id"].endswith("-a2")
    # an explicit attempt must be the next one (no reuse, no gap)
    assert podrun.main(["plan", "fidelity", "--commit", c, "--attempt", "2"], ctx=ctx) == 0
    (ctx.root / "runs" / f"frp4-fidelity-{c[:8]}-a2").mkdir(parents=True)
    capsys.readouterr()
    for n in ("2", "4"):
        assert podrun.main(["launch", "fidelity", "--commit", c, "--attempt", n], ctx=ctx) == 2
        assert "not the next job attempt 3" in capsys.readouterr().err
    # recovery used up: launch refuses (KILL), plan reports it
    q = dest / "pods" / "rpf-frp4-fidelity-x--run-1" / "quarantine" / FR / "hazard"
    _attempt(q / "recovery-1", FAIL)
    assert podrun.main(["launch", "fidelity", "--commit", c, "--confirm"], ctx=ctx) == 2
    assert "KILL" in capsys.readouterr().err and len(ran) == 2
    assert podrun.main(["plan", "fidelity", "--commit", c], ctx=ctx) == 0
    assert "KILL" in json.loads(capsys.readouterr().out)["attempt_problems"][0]


def test_fidelity_b4_needs_the_r4_verdict_pass(tmp_path):
    gov = tmp_path / "g.json"
    gov.write_text("{}")
    kw = dict(
        repo=tmp_path,
        git_fn=lambda r: {"head": COMMIT, "dirty": []},
        governance=[(gov, "ratifications/x.json")],
    )
    st = stages.stage("fidelity-b4", modes={"b4cap": "skip"})
    ok = stages.Checks(fidelity_fn=lambda: "PASS", **kw)
    assert stages.preconditions(st, COMMIT, ok, balance=40.0) == []
    no = stages.Checks(fidelity_fn=lambda: "NOT_PASSED", **kw)
    assert any("R4 fidelity verdict" in p for p in stages.preconditions(st, COMMIT, no, 40.0))


# ---------------------------------------------------------------- fidelity commit-equivalence
from research.frp_v4_20261007.pods import fidelity_equivalence as fe  # noqa: E402

_GIT_ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
_FID = """\"\"\"fidelity stand-in.\"\"\"
from research.frp_v4_20261007 import common

LIMIT = 3


def helper():
    return LIMIT


def run_f1(out):
    return helper() + common.util()


def run_f2(out):
    return 0


def run_f3(out):
    return 0


def run_f4(out):
    return 0


def run_f5(out):
    return 0


def run_f6(out):
    return 0


def run_hazard(out):
    return 0


def run_b4cap(out):
    return 0


def verdict():
    return 0


def gate_fn():
    return 1


def fidelity_problems():
    return []


def main():
    return run_f1(None)


if __name__ == "__main__":
    raise SystemExit(main())
"""
_COMMON = """def util():
    return 1


def via_callback():
    from research.frp_v4_20261007.fidelity import gate_fn

    return gate_fn()
"""


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=_GIT_ENV
    ).stdout.strip()


def _commit(repo, files, msg="c"):
    for rel, text in files.items():
        p = Path(repo) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", msg)
    return _git(repo, "rev-parse", "HEAD")


def eq_repo(tmp_path):
    repo = tmp_path / "eqrepo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "frp-v4")
    x = _commit(
        repo,
        {
            "research/frp_v4_20261007/__init__.py": "",
            "research/frp_v4_20261007/fidelity.py": _FID,
            "research/frp_v4_20261007/common.py": _COMMON,
            "research/frp_v4_20261007/pods/__init__.py": "",
            "research/frp_v4_20261007/pods/stages.py": "A = 1\n",
            "research/frp_v4_20261007/governance/decisions.md": "# d\n",
            "src/game.py": "SPEED = 1\n",
            "configs/arm.yaml": "a: 1\n",
        },
        "x",
    )
    return repo, x


def _certify(repo, x, y):
    return fe.certify_pair(repo, x, y, branch="refs/heads/frp-v4")


def test_equivalence_accepts_a_pod_only_diff(tmp_path):
    repo, x = eq_repo(tmp_path)
    fid = _FID.replace(
        "def main():", "def next_run_mode(base):\n    return 'skip'\n\n\ndef main():"
    ).replace("def fidelity_problems():\n    return []", "def fidelity_problems():\n    return [1]")
    y = _commit(
        repo,
        {
            "research/frp_v4_20261007/pods/stages.py": "A = 2\n",
            "research/frp_v4_20261007/pods/new.py": "B = 1\n",
            "research/frp_v4_20261007/fidelity.py": fid,
            "research/frp_v4_20261007/governance/g6.md": "# rule\n",
            "tests/test_x.py": "\n",
            "docs/n.md": "n\n",
        },
    )
    rec = _certify(repo, x, y)
    assert rec["x"] == x and rec["y"] == y
    assert "research/frp_v4_20261007/pods/stages.py" in rec["diff_names"]
    units = {k.split("::")[1] for k in rec["reachable_sha256"]}
    assert {"run_f1", "helper", "main", "<module>", "<main>"} <= units
    assert "fidelity_problems" not in units and "next_run_mode" not in units
    assert "research/frp_v4_20261007/common.py::util" in rec["reachable_sha256"]


@pytest.mark.parametrize(
    "files, match",
    [
        ({"src/game.py": "SPEED = 2\n"}, "outside the allowed set"),
        ({"configs/arm.yaml": "a: 2\n"}, "outside the allowed set"),
        ({"research/frp_v4_20261007/spec.py": "X = 1\n"}, "outside the allowed set"),
        ({"research/frp_v4_20261007/governance/x.json": "{}"}, "outside the allowed set"),
        ({"research/frp_v4_20261007/governance/sub/x.md": "x"}, "outside the allowed set"),
        ({"README.md": "x\n"}, "outside the allowed set"),
    ],
)
def test_equivalence_refuses_protected_paths(tmp_path, files, match):
    repo, x = eq_repo(tmp_path)
    y = _commit(repo, files)
    with pytest.raises(fe.EquivalenceError, match=match):
        _certify(repo, x, y)


@pytest.mark.parametrize(
    "old, new",
    [
        ("    return LIMIT", "    return LIMIT + 1"),  # a callee of run_f1
        ("LIMIT = 3", "LIMIT = 4"),  # a module-level constant
        ("def gate_fn():\n    return 1", "def gate_fn():\n    return 2"),  # gate_fn is not reached
        ("    return 0\n\n\ndef run_f3", "    return 9\n\n\ndef run_f3"),  # run_f2 itself
        ("    raise SystemExit(main())", "    raise SystemExit(0)"),  # the __main__ block
    ],
)
def test_equivalence_refuses_reachable_fidelity_changes(tmp_path, old, new):
    repo, x = eq_repo(tmp_path)
    assert old in _FID
    y = _commit(repo, {"research/frp_v4_20261007/fidelity.py": _FID.replace(old, new)})
    if "gate_fn" in old:  # unreachable from the checks: accepted
        assert _certify(repo, x, y)["y"] == y
        return
    with pytest.raises(fe.EquivalenceError, match="reachable from the checks differs"):
        _certify(repo, x, y)


def test_equivalence_follows_callbacks_through_protected_modules(tmp_path):
    repo, x0 = eq_repo(tmp_path)
    # run_f1 reaches common.via_callback, which imports fidelity.gate_fn: gate_fn is reachable.
    x = _commit(
        repo,
        {
            "research/frp_v4_20261007/common.py": _COMMON.replace(
                "def util():\n    return 1", "def util():\n    return via_callback()"
            )
        },
    )
    y = _commit(
        repo,
        {
            "research/frp_v4_20261007/fidelity.py": _FID.replace(
                "def gate_fn():\n    return 1", "def gate_fn():\n    return 2"
            )
        },
    )
    with pytest.raises(fe.EquivalenceError, match="gate_fn"):
        _certify(repo, x, y)


def test_equivalence_refuses_dynamic_and_string_module_references(tmp_path):
    repo, x = eq_repo(tmp_path)
    y = _commit(
        repo,
        {
            "research/frp_v4_20261007/fidelity.py": _FID.replace(
                "    return 0\n\n\ndef run_f3",
                "    return ['-m', 'research.frp_v4_20261007.pods.stages']\n\n\ndef run_f3",
            )
        },
    )
    with pytest.raises(fe.EquivalenceError, match="string names"):
        _certify(repo, x, y)
    files = {}
    for code in ("globals()['helper']()", "__import__('os')"):
        files["research/frp_v4_20261007/fidelity.py"] = _FID.replace(
            "    return LIMIT", f"    {code}\n    return LIMIT"
        )
        with pytest.raises(fe.EquivalenceError, match="cannot follow"):
            fe.reachable_hashes({k: v.encode() for k, v in _pkg_files(repo, files).items()})


def _pkg_files(repo, overrides):
    out = {
        str(p.relative_to(repo)): p.read_text()
        for p in (Path(repo) / "research/frp_v4_20261007").rglob("*.py")
    }
    out.update(overrides)
    return out


def test_equivalence_refuses_when_x_is_not_an_ancestor(tmp_path):
    repo, x = eq_repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "side")
    side = _commit(repo, {"research/frp_v4_20261007/pods/stages.py": "A = 3\n"})
    _git(repo, "checkout", "-q", "frp-v4")
    y = _commit(repo, {"research/frp_v4_20261007/pods/stages.py": "A = 2\n"})
    with pytest.raises(fe.EquivalenceError, match="not an ancestor"):
        _certify(repo, side, y)
    _git(repo, "checkout", "-q", "side")  # Y off the frp-v4 branch
    with pytest.raises(fe.EquivalenceError, match="not on"):
        _certify(repo, x, side)


def _ratification(commit, package, **over):
    doc = {
        "schema": "s",
        "study": spec.STUDY_ID,
        "by": "owner",
        "exploration_filter": "route",
        "acknowledgements": {"a": "t"},
        "protocol_sha256": "p",
        "decision_rule_sha256": "d",
        "time_box_end_utc": "t",
        "note": None,
        "commit": commit,
        "created_utc": commit[:6],
        "package": package,
    }
    doc.update(over)
    return doc


def _equivalence_world(tmp_path, monkeypatch):
    """Repo with X (results) and Y (pods-only change, HEAD), X's ratification file, a snapshot
    with f1 ok at X and the certificate written for Y."""
    from research.frp_v4_20261007 import common, ratify

    repo, x = eq_repo(tmp_path)
    y = _commit(repo, {"research/frp_v4_20261007/pods/stages.py": "A = 2\n"})
    rat_dir = tmp_path / "rats"
    rat_dir.mkdir()
    pkg_x = {"research/frp_v4_20261007/pods/stages.py": "1", "research/frp_v4_20261007/a.py": "k"}
    pkg_y = {**pkg_x, "research/frp_v4_20261007/pods/stages.py": "2"}
    (rat_dir / f"{x}.json").write_text(json.dumps(_ratification(x, pkg_x)))
    monkeypatch.setattr(ratify, "ratification_path", lambda c, root=None: rat_dir / f"{c}.json")
    monkeypatch.setattr(common, "git_state", lambda: {"commit": y})
    froot = tmp_path / spec.FIDELITY_RUN  # G9: only results inside the G8 root are in scope
    monkeypatch.setattr(spec, "FIDELITY_ROOT", froot)
    (froot / "f1").mkdir(parents=True)
    result = froot / "f1" / "result.json"
    result.write_text('{"pass": true}')
    (froot / "f1" / "intent.json").write_text("{}")
    snapshot = {
        "root": str(froot),
        "arm": "R4",
        "checks": {
            "f1": {
                "status": "ok",
                "result": {"path": str(result), "sha256": common.sha256_file(result)},
                "intent": {
                    "commit": x,
                    "ratification": {
                        "path": str(rat_dir / f"{x}.json"),
                        "sha256": common.sha256_file(rat_dir / f"{x}.json"),
                        "commit": x,
                    },
                },
            },
            "f2": {"status": "ok", "intent": {"commit": y}},
        },
    }
    y_rat = {**_ratification(y, pkg_y), "sha256": "e" * 64}
    monkeypatch.chdir(repo)
    cert = fe.build_certificate(snapshot, y_rat, repo=repo, branch="refs/heads/frp-v4")
    assert set(cert["records"]) == {"f1"} and cert["fidelity_run"] == "fidelity-r2"
    cert_root = tmp_path / "gov"
    path = fe.certificate_path(y, cert_root)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(cert))
    kw = dict(repo=repo, cert_root=cert_root, branch="refs/heads/frp-v4")
    return repo, x, y, snapshot, y_rat, kw, path


def test_equivalence_certificate_verifies_on_mac_and_pod(tmp_path, monkeypatch):
    repo, x, y, snapshot, y_rat, kw, path = _equivalence_world(tmp_path, monkeypatch)
    accepted, refused = fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)
    assert not refused and accepted["f1"]["x"] == x and accepted["f1"]["y"] == y
    manifest = tmp_path / "manifest.json"
    files = _git(repo, "ls-files").split("\n")
    manifest.write_text(json.dumps({"files": {f: "-" for f in files}}))
    monkeypatch.setenv(podenv.MANIFEST_ENV, str(manifest))
    accepted, refused = fe.verify_rows(snapshot, y_rat, on_cloud=True, **kw)
    assert not refused and set(accepted) == {"f1"}
    # A protected file differing on the pod's disk refuses every earlier result.
    (repo / "src/game.py").write_text("SPEED = 9\n")
    accepted, refused = fe.verify_rows(snapshot, y_rat, on_cloud=True, **kw)
    assert not accepted and "protected files" in refused["f1"]
    (repo / "src/game.py").write_text("SPEED = 1\n")
    # Another result file / another Y ratification / a changed ratified field refuse.
    other = json.loads(json.dumps(snapshot))
    other["checks"]["f1"]["result"]["sha256"] = "0" * 64
    assert "another result file" in fe.verify_rows(other, y_rat, on_cloud=False, **kw)[1]["f1"]
    bad = {**y_rat, "sha256": "f" * 64}
    assert "another ratification" in fe.verify_rows(snapshot, bad, on_cloud=False, **kw)[1]["f1"]
    path.write_text("{}")  # a certificate that is not one
    assert "schema" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]


def test_equivalence_ratification_fields_must_match(tmp_path, monkeypatch):
    pkg = {"research/frp_v4_20261007/fidelity.py": "1", "research/frp_v4_20261007/spec.py": "s"}
    x_doc, y_doc = _ratification("x" * 40, pkg), _ratification("y" * 40, dict(pkg))
    assert fe.ratification_problems(x_doc, y_doc) == []
    y_doc["package"]["research/frp_v4_20261007/fidelity.py"] = "2"
    assert fe.ratification_problems(x_doc, y_doc) == []
    y_doc["package"]["research/frp_v4_20261007/spec.py"] = "t"
    assert "outside the allowed paths" in fe.ratification_problems(x_doc, y_doc)[0]
    for field in ("exploration_filter", "protocol_sha256", "by", "acknowledgements"):
        changed = _ratification("y" * 40, pkg, **{field: "other"})
        assert any(field in p for p in fe.ratification_problems(x_doc, changed))


def test_fidelity_problems_uses_the_equivalence_records(monkeypatch):
    """G9 reinstates G6 (unchanged): an earlier-commit result counts only through a verified
    certificate record; the gate still reads only the G8 root."""
    from research.frp_v4_20261007 import fidelity

    snapshot = {
        "arm": "R4",
        "checks": {
            c: {
                "status": "ok",
                "intent": {
                    "commit": "x" if c == "f1" else "y",
                    "ratification": {"sha256": "rx" if c == "f1" else "ry"},
                    "step0_sha256": spec.STEP0_SHA256,
                    "training_exclusions_sha256": "e",
                    "exploration_filter": "route",
                    "roster_mode": spec.ROSTER_MODE,
                },
            }
            for c in fidelity.CHECKS
        },
    }
    args = (
        {"checkpoint": {"sha256": spec.STEP0_SHA256}},
        {"training_exclusions": {"sha256": "e"}},
        {"commit": "y", "sha256": "ry", "exploration_filter": "route"},
    )
    monkeypatch.setattr(fe, "verify_rows", lambda s, r: ({"f1": {"x": "x", "y": "y"}}, {}))
    assert fidelity.fidelity_problems(snapshot, *args) == []
    assert snapshot["commit_equivalence"]["accepted"]["f1"]["x"] == "x"
    monkeypatch.setattr(fe, "verify_rows", lambda s, r: ({}, {"f1": "no certificate"}))
    problems = fidelity.fidelity_problems(snapshot, *args)
    assert len(problems) == 2 and "no certificate" in problems[0]
    assert "another ratification file" in problems[1]

    def boom(s, r):
        raise RuntimeError("x")

    monkeypatch.setattr(fe, "verify_rows", boom)
    assert any("unverifiable" in p for p in fidelity.fidelity_problems(snapshot, *args))
    # An accepted record for another X does not count.
    monkeypatch.setattr(fe, "verify_rows", lambda s, r: ({"f1": {"x": "z", "y": "y"}}, {}))
    problems = fidelity.fidelity_problems(snapshot, *args)
    assert len(problems) == 2 and problems[0].startswith("f1: ran at commit 'x'")
    # A snapshot the gate cannot annotate never accepts.
    from types import MappingProxyType

    monkeypatch.setattr(fe, "verify_rows", lambda s, r: ({"f1": {"x": "x", "y": "y"}}, {}))
    frozen = MappingProxyType(json.loads(json.dumps({**snapshot, "commit_equivalence": None})))
    problems = fidelity.fidelity_problems(frozen, *args)
    assert any("read-only snapshot" in p for p in problems)
    assert any(p.startswith("f1: ran at commit") for p in problems)
    # the gate reads only the G8 root
    assert spec.FIDELITY_ROOT == spec.ARTIFACT_ROOT / "fidelity-r2"
    assert spec.FIDELITY_ROOT != spec.FIDELITY_ROOT_SUPERSEDED
    for fn in (fidelity.verdict_snapshot, fidelity.verdict):
        assert fn.__defaults__[0] == spec.FIDELITY_ROOT
    # the certificate builder reads the G8 root (B4's superset of checks)
    from research.frp_v4_20261007 import ratify

    seen = []
    monkeypatch.setattr(fidelity, "verdict_snapshot", lambda root, arm: seen.append((root, arm)))
    monkeypatch.setattr(ratify, "load_ratification", lambda: {})
    fe._inputs(spec.ARM_B4)
    assert seen == [(spec.ARTIFACT_ROOT / "fidelity-r2", spec.ARM_B4)]


def test_equivalence_scope_is_the_g8_root_only_g9(tmp_path, monkeypatch):
    """G9: rows of a snapshot read from another root, or whose result lies outside
    ``fidelity-r2/<check>/`` (e.g. the old ``fidelity/`` root), are never certified or accepted,
    and a certificate without the G9 scope is refused."""
    from research.frp_v4_20261007 import common

    repo, x, y, snapshot, y_rat, kw, path = _equivalence_world(tmp_path, monkeypatch)
    assert set(fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[0]) == {"f1"}
    # A snapshot read from the superseded root.
    old = json.loads(json.dumps(snapshot))
    old["root"] = str(tmp_path / "fidelity")
    assert "G9 scope" in fe.verify_rows(old, y_rat, on_cloud=False, **kw)[1]["f1"]
    with pytest.raises(fe.EquivalenceError, match="G9 scope"):
        fe.build_certificate(old, y_rat, repo=repo, branch="refs/heads/frp-v4")
    # A result file outside fidelity-r2/<check>/ (same bytes, old root).
    stray = tmp_path / "fidelity" / "f1"
    stray.mkdir(parents=True)
    src = Path(snapshot["checks"]["f1"]["result"]["path"])
    (stray / "result.json").write_bytes(src.read_bytes())
    (stray / "intent.json").write_text("{}")
    moved = json.loads(json.dumps(snapshot))
    moved["checks"]["f1"]["result"] = {
        "path": str(stray / "result.json"),
        "sha256": common.sha256_file(stray / "result.json"),
    }
    assert "outside the G9 scope" in fe.verify_rows(moved, y_rat, on_cloud=False, **kw)[1]["f1"]
    with pytest.raises(fe.EquivalenceError, match="outside the G9 scope"):
        fe.build_certificate(moved, y_rat, repo=repo, branch="refs/heads/frp-v4")
    # A certificate built without the G9 scope (e.g. a pre-G8 one) is refused.
    cert = json.loads(path.read_text())
    path.write_text(json.dumps({k: v for k, v in cert.items() if k != "fidelity_run"}))
    assert "G9 scope" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]
    path.write_text(json.dumps(cert))
    assert set(fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[0]) == {"f1"}


def test_fidelity_problems_and_helpers_are_unreachable_from_the_checks():
    files = {
        str(p.relative_to(spec.REPO)): p.read_bytes()
        for p in (spec.REPO / "research/frp_v4_20261007").rglob("*.py")
        if "__pycache__" not in p.parts
    }
    units = {k.split("::")[1] for k in fe.reachable_hashes(files) if "fidelity.py::" in k}
    assert {"run_f1", "run_hazard", "run_b4cap", "verdict", "main"} <= units
    assert not units & {"fidelity_problems", "next_run_mode"}
    reached = {k.split("::")[0] for k in fe.reachable_hashes(files)}
    assert not any("/pods/" in r for r in reached)


def test_no_code_reads_the_governance_markdown():
    """``governance/*.md`` is an allowed equivalence path only because no code reads it: no
    string in research/ or src/ names that directory or one of its markdown files (the rule
    module's own RULE_DOC is recorded, never opened)."""
    import ast

    gov = spec.REPO / "research/frp_v4_20261007/governance"
    names = {p.name for p in gov.glob("*.md")}
    assert "fidelity_commit_equivalence.md" in names and "decisions.md" in names
    hits = []
    for root in ("research", "src"):
        for p in (spec.REPO / root).rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            tree = ast.parse(p.read_text(encoding="utf-8"))
            docs = {
                id(n.body[0].value)
                for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.body
                and isinstance(n.body[0], ast.Expr)
            }
            for n in ast.walk(tree):
                if not (isinstance(n, ast.Constant) and isinstance(n.value, str)):
                    continue
                if id(n) in docs:
                    continue
                v = n.value
                named = any(v == m or v.endswith("/" + m) for m in names)
                if "frp_v4_20261007/governance" in v or named:
                    hits.append((str(p.relative_to(spec.REPO)), v))
    assert hits == [("research/frp_v4_20261007/pods/fidelity_equivalence.py", fe.RULE_DOC)]
    rel = "research/frp_v4_20261007/governance/"
    assert fe.path_allowed(rel + "decisions.md") and not fe.path_allowed(rel + "x.json")


def test_train_stages_upload_and_require_the_certificate():
    """G9 reinstates the G6 certificate upload for train stages (only)."""
    dests = [d for _, d in stages.governance_files(COMMIT, "train")]
    assert dests[0] == fe.certificate_dest(COMMIT) and len(dests) == 4
    assert len(stages.governance_files(COMMIT, "fidelity")) == 3
    st = stages.stage("train-r4-s20", created=1_800_000_000)
    checks = stages.Checks(
        git_fn=lambda r: {"head": COMMIT, "dirty": []},
        fidelity_fn=lambda: "PASS",
        b4_verdict_fn=lambda: "PASS",
        train_status_fn=lambda s, a: "ok",
        cap_fn=lambda: [],
        train_fidelity_fn=lambda commit, arm: [],
    )
    problems = stages.preconditions(st, COMMIT, checks)
    assert any("fidelity_equivalence" in p and "missing" in p for p in problems)
    # The Mac-side gate (fidelity_problems with the full git re-verification) blocks launches.
    seen = []
    checks.train_fidelity_fn = lambda commit, arm: seen.append((commit, arm)) or ["f1: refused"]
    problems = stages.preconditions(st, COMMIT, checks)
    assert seen == [(COMMIT, "R4")] and "fidelity gate: f1: refused" in problems

    def boom(commit, arm):
        raise RuntimeError("no ratification")

    checks.train_fidelity_fn = boom
    assert any("fidelity gate unreadable" in p for p in stages.preconditions(st, COMMIT, checks))
    phaser = stages.preconditions(stages.stage("fidelity", created=1_800_000_000), COMMIT, checks)
    assert not any("fidelity gate" in p for p in phaser)


@pytest.mark.parametrize(
    "addition",
    [
        "def _u(_x=common.util()):\n    pass\n",  # a default argument evaluated on import
        "@helper\ndef _u():\n    pass\n",  # a decorator runs on import
        "def _u(x: common.util()):\n    pass\n",  # an annotation call
        "def _u() -> helper():\n    pass\n",
    ],
)
def test_equivalence_refuses_import_time_code_in_unreached_defs(tmp_path, addition):
    repo, x = eq_repo(tmp_path)
    fid = _FID.replace("def main():", addition + "\n\ndef main():")
    y = _commit(repo, {"research/frp_v4_20261007/fidelity.py": fid})
    with pytest.raises(fe.EquivalenceError, match="cannot follow"):
        _certify(repo, x, y)


@pytest.mark.parametrize(
    "addition",
    [
        "class _Patch:\n    common.util = None\n",  # a class body runs on import
        "class _M(type):\n    pass\n",
        "def __getattr__(name):\n    return helper\n",  # PEP 562 hook
    ],
)
def test_equivalence_roots_classes_and_module_hooks(tmp_path, addition):
    repo, x = eq_repo(tmp_path)
    fid = _FID.replace("def main():", addition + "\n\ndef main():")
    y = _commit(repo, {"research/frp_v4_20261007/fidelity.py": fid})
    with pytest.raises(fe.EquivalenceError, match="differs"):
        _certify(repo, x, y)


def test_equivalence_accepts_inert_heads_of_unreached_defs(tmp_path):
    repo, x = eq_repo(tmp_path)
    added = (
        "def _u(a: int = LIMIT, *, b: 'str' = common.util, c=(1, -2)) -> list | None:\n    pass\n"
    )
    y = _commit(
        repo,
        {
            "research/frp_v4_20261007/fidelity.py": _FID.replace(
                "def main():", added + "\n\ndef main():"
            )
        },
    )
    assert _certify(repo, x, y)["y"] == y


@pytest.mark.parametrize(
    "line",
    [
        "import research\n",
        "from research import frp_v4_20261007 as P\n",
        "from importlib import import_module as im\n",
        "import runpy\n",
        "import research.runpod_fanout\n",
        "from operator import attrgetter\n",
    ],
)
def test_equivalence_refuses_unfollowable_imports(tmp_path, line):
    repo, x = eq_repo(tmp_path)
    files = _pkg_files(
        repo,
        {
            "research/frp_v4_20261007/fidelity.py": _FID.replace(
                "    return helper() + common.util()",
                f"    {line.strip()}\n    return helper() + common.util()",
            )
        },
    )
    with pytest.raises(fe.EquivalenceError, match="not analysed|cannot follow"):
        fe.reachable_hashes({k: v.encode() for k, v in files.items()})


def test_equivalence_refuses_changed_data_files_that_code_names(tmp_path):
    repo, x0 = eq_repo(tmp_path)
    x = _commit(
        repo,
        {
            "src/reader.py": "PATH = 'docs/amendment.md'\nDIR = 'docs/globbed'\n",
            "docs/globbed/a.md": "v1\n",
            "docs/amendment.md": "v1\n",
            "docs/free.md": "v1\n",
        },
    )
    y = _commit(repo, {"docs/free.md": "v2\n"})
    assert _certify(repo, x, y)["y"] == y  # nothing names docs/free.md
    w = _commit(repo, {"research/frp_v4_20261007/governance/decisions.md": "# d2\n"})
    assert _certify(repo, x, w)["y"] == w
    g = _commit(repo, {"docs/globbed/b.md": "new\n"})  # its directory is named
    with pytest.raises(fe.EquivalenceError, match="code names"):
        _certify(repo, x, g)
    z = _commit(repo, {"docs/amendment.md": "v2\n"})
    with pytest.raises(fe.EquivalenceError, match="code names"):
        _certify(repo, x, z)


def test_equivalence_verify_rows_fails_closed(tmp_path, monkeypatch):
    from research.frp_v4_20261007 import common, ratify

    repo, x, y, snapshot, y_rat, kw, path = _equivalence_world(tmp_path, monkeypatch)
    assert set(fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[0]) == {"f1"}
    # HEAD is not the ratified commit.
    monkeypatch.setattr(common, "git_state", lambda: {"commit": x})
    assert "not the ratified" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]
    monkeypatch.setattr(common, "git_state", lambda: {"commit": y})
    # The intent of the certified attempt changed after certification.
    intent = Path(snapshot["checks"]["f1"]["result"]["path"]).parent / "intent.json"
    intent.write_text('{"changed": 1}')
    assert "intent file changed" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]
    intent.write_text("{}")
    # X's ratification file edited on the Mac (its sha no longer matches the check's record).
    rat_x = Path(snapshot["checks"]["f1"]["intent"]["ratification"]["path"])
    original = rat_x.read_text()
    rat_x.write_text(original.replace('"route"', '"other"'))
    assert "ratification" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]
    rat_x.write_text(original)
    assert set(fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[0]) == {"f1"}
    # No certificate at all.
    path.unlink()
    assert "no commit-equivalence" in fe.verify_rows(snapshot, y_rat, on_cloud=False, **kw)[1]["f1"]
    assert ratify  # imported for the monkeypatched world


# ---------------------------------------------------------------- pod sizing (2026-10-07)


class SizedRp(FakeRp):
    """Stock only at the given vCPU sizes (cpu3c, $0.03/vCPU-hr), any data center."""

    def __init__(self, sizes, dcs=("EU-RO-1",), **kw):
        super().__init__(**kw)
        self.sizes, self.dcs, self.probes = set(sizes), set(dcs), []

    def stock(self, flavor, vcpu, ram, dc):
        self.probes.append((flavor, vcpu, dc))
        if flavor == "cpu3c" and vcpu in self.sizes and dc in self.dcs:
            return {"stockStatus": "High", "securePrice": 0.03 * vcpu}
        return {"stockStatus": None, "securePrice": None}


def test_fidelity_hazard_recovery_polls_every_size_smallest_first(world, capsys, monkeypatch):
    dest = world["tmp"] / "dest"
    c = world["commit"]
    _study_ok(dest, R4_CHECKS[:-1])
    _quarantined(dest, "rpf-frp4-fidelity-x--run-1", "hazard", [FAIL])
    rp = SizedRp({8, 16})
    ctx = world["ctx"](rp=rp)
    assert podrun.main(["plan", "fidelity", "--commit", c, "--probe"], ctx=ctx) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stage"]["vcpu_prefs"] == [8, 16, 32]
    assert [s["vcpu"] for s in out["sizes"]] == [8, 16, 32]
    # per-pod worst case at the price ceiling: 8 vCPU x $0.04 x (3 h + 6 min) x 1.02
    assert out["sizes"][0]["worst_case_at_max_usd"] == pytest.approx(
        1.02 * 0.32 * (3 * 3600 + 360) / 3600, abs=1e-3
    )
    assert json.loads(json.dumps(out["pod_body"]))["vcpuCount"] == 8
    calls = []
    monkeypatch.setattr(podrun, "launch", lambda ctx, *a, **k: calls.append((a, k)) or 0)
    assert podrun.main(["poll", "fidelity", "--commit", c, "--confirm"], ctx=ctx) == 0
    assert calls[0][0][0] == "fidelity" and rp.probes[0][1] == 8
    rows = [json.loads(x) for x in podrun.poll_log_path(ctx.root).read_text().splitlines()]
    assert rows[-1]["rows"][0]["vcpu"] == 8


def test_fidelity_runner_creates_the_smallest_stocked_pod(world, monkeypatch):
    dest = world["tmp"] / "dest"
    _study_ok(dest, R4_CHECKS[:-1])
    _quarantined(dest, "rpf-frp4-fidelity-x--run-1", "hazard", [FAIL])
    ctx = world["ctx"](rp=SizedRp({16, 32}))
    st, _only, _attempt, problems = podrun.resolve_stage(ctx, "fidelity", world["commit"], None, 1)
    assert problems == [] and st.vcpu_prefs == (8, 16, 32)
    rows = podrun.usable(podrun.probe_stock(ctx.rp, st, ctx.fp, "EU-RO-1"))
    assert [r["vcpu"] for r in rows] == [16, 32]


def test_meta_phaser_picks_the_next_free_block_for_the_stocked_size(world, capsys, monkeypatch):
    c, clock = world["commit"], world["clock"]
    calls = []
    monkeypatch.setattr(podrun, "launch", lambda ctx, *a, **k: calls.append((a, k)) or 0)
    ctx = world["ctx"](rp=SizedRp({32, 16, 8}))
    assert podrun.main(["poll", "phaser", "--commit", c, "--confirm"], ctx=ctx) == 0
    assert calls[-1][0][0] == "phaser-0-15" and calls[-1][1]["attempt"] == 1  # largest first
    _launched(ctx, "phaser-0-15", "p0", clock, live=True)
    ctx16 = world["ctx"](rp=SizedRp({16}))
    assert podrun.main(["poll", "phaser", "--commit", c, "--confirm"], ctx=ctx16) == 0
    assert calls[-1][0][0] == "phaser-16-23"
    _launched(ctx, "phaser-16-23", "p1", clock)  # ran and was deleted: still not free
    ctx8 = world["ctx"](rp=SizedRp({8}))
    assert podrun.main(["poll", "phaser", "--commit", c, "--confirm"], ctx=ctx8) == 0
    assert calls[-1][0][0] == "phaser-24-27"
    # a 32-vCPU pod after fragmentation: the largest free aligned block (16 at 32..47)
    assert podrun.main(["poll", "phaser", "--commit", c, "--confirm"], ctx=ctx) == 0
    assert calls[-1][0][0] == "phaser-32-47"
    # B4 blocks are independent of R4's
    assert podrun.main(["poll", "phaser-b4", "--commit", c, "--confirm"], ctx=ctx) == 0
    assert calls[-1][0][0] == "phaser-b4-0-15"
    # without --confirm: the launch command, nothing launched
    n = len(calls)
    capsys.readouterr()
    assert podrun.main(["poll", "phaser", "--commit", c], ctx=ctx8) == 0
    assert "launch phaser-24-27" in capsys.readouterr().out and len(calls) == n
    # plan: free shards and the block per size, read-only
    assert podrun.main(["plan", "phaser", "--commit", c], ctx=ctx) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["block_by_vcpu"] == {
        "8": "phaser-24-27",
        "16": "phaser-24-31",
        "32": "phaser-32-47",
    }
    assert out["free_shards"][:2] == [24, 25] and 0 not in out["free_shards"]
    # recovery is never meta; every shard launched -> refuse
    assert podrun.main(["poll", "phaser", "--commit", c, "--attempt", "2"], ctx=ctx) == 2
    for blk in ("phaser-24-27", "phaser-28-31", "phaser-32-47", "phaser-48-59"):
        _launched(ctx, blk, f"p-{blk}", clock)
    capsys.readouterr()
    assert podrun.main(["launch", "phaser", "--commit", c, "--confirm"], ctx=ctx) == 2
    assert "every shard was launched" in capsys.readouterr().err
    # no stock at all: exit 7 after the polls
    ctx0 = world["ctx"](rp=SizedRp(set()))
    assert podrun.main(["poll", "phaser-b4", "--commit", c, "--max-polls", "2"], ctx=ctx0) == 7


def test_launch_of_a_block_reserves_its_shard_claims(world, monkeypatch):
    """Two launches of overlapping blocks: the second is refused by the Mac-side selection
    (and, racing, by reserve under the ledger lock)."""
    c, clock = world["commit"], world["clock"]
    ctx = world["ctx"](rp=SizedRp({16}))
    _launched(ctx, "phaser-8-15", "p8", clock, live=True)
    assert podrun.main(["launch", "phaser-0-15", "--commit", c, "--confirm"], ctx=ctx) == 2
    st = stages.stage("phaser-0-7")
    assert (
        ctx.lanes.reserve("R4", st.name, "race", 0.48, clock() + 3600, 40.0, claims=st.claims())
        is None
    )
    st2 = stages.stage("phaser-0-3")
    assert "claim conflict" in ctx.lanes.reserve(
        "R4", st2.name, "race2", 0.24, clock() + 3600, 40.0, claims=st2.claims()
    )


def test_stock_command_is_read_only_across_dcs(world, capsys):
    rp = SizedRp({16}, dcs=("US-CA-2", "EU-SE-1"))
    ctx = world["ctx"](rp=rp)
    c = world["commit"]
    assert podrun.main(["stock", "train-r4-s20", "--commit", c], ctx=ctx) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["read_only"] and out["volume_dc"] == "EU-RO-1"
    assert out["by_dc"]["EU-RO-1"] == [] and out["by_dc"]["US-CA-2"][0]["vcpu"] == 16
    assert set(out["by_dc"]) == set(podrun.STOCK_DCS)
    assert rp.created == [] and rp.deleted == []
    assert podrun.main(["stock", "phaser", "--commit", c, "--dcs", "US-CA-2"], ctx=ctx) == 0
    assert list(json.loads(capsys.readouterr().out)["by_dc"]) == ["US-CA-2"]


def test_recovery_attempt_numbers_follow_time_order(world):
    """--attempt N must come after every attempt a pod held and every Mac-side attempt dir of
    each shard it reruns (the merge takes the first complete attempt by number)."""
    c, clock = world["commit"], world["clock"]
    ctx = world["ctx"](complete_fn=lambda root, k, b4_: None)
    _launched(ctx, "phaser-0-3", "a1", clock)
    _launched(ctx, "phaser-0-3", "a3", clock, attempt=3)
    only, problems = podrun.phaser_selection(ctx, "phaser-0-3", c, None, 2)
    assert any("not after shard 0's attempt 3" in p and "--attempt 4" in p for p in problems)
    assert podrun.phaser_selection(ctx, "phaser-0-3", c, None, 4) == ([0, 1, 2, 3], [])
    # a Mac-side recovery dir counts too (shard-5.recovery-4 = attempt 5)
    _launched(ctx, "phaser-4-7", "b1", clock)
    (podrun.phaser_run_root(ctx) / "shard-5.recovery-4").mkdir(parents=True)
    problems = podrun.phaser_selection(ctx, "phaser-4-7", c, None, 3)[1]
    assert any("shard 5's attempt 5" in p for p in problems)
    assert podrun.dir_attempt("x/shard-5") == 1 and podrun.dir_attempt("shard-5.recovery-4") == 5


def test_meta_poll_keeps_polling_when_the_picked_size_vanished(world, monkeypatch):
    codes = [podrun.EXIT_NO_STOCK, 0]
    calls = []
    monkeypatch.setattr(podrun, "launch", lambda ctx, *a, **k: calls.append(a[0]) or codes.pop(0))
    ctx = world["ctx"](rp=SizedRp({8}))
    assert podrun.main(["poll", "phaser", "--commit", world["commit"], "--confirm"], ctx=ctx) == 0
    assert calls == ["phaser-0-3", "phaser-0-3"]  # one pod per invocation, only after a 7


def test_meta_never_puts_a_small_block_on_a_mostly_idle_pod():
    free = list(range(56, 60))  # only the clipped tail is free
    assert podrun.pick_block(free, 60, 32) is None
    assert podrun.pick_block(free, 60, 16) == (56, 57, 58, 59)
    assert podrun.pick_block(list(range(0, 8)), 60, 32) == tuple(range(8))  # half the pool


def test_stock_takes_no_confirm():
    with pytest.raises(SystemExit):
        podrun.build_parser().parse_args(["stock", "fidelity", "--commit", COMMIT, "--confirm"])
