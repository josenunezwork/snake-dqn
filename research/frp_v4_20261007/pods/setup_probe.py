"""Pod setup probe (task agent step b3): start children exactly as hazard / training do.

The task agent runs ``<MAC_VENV>/bin/python -m research.frp_v4_20261007.pods.setup_probe
[--spawn-children N] [--forbid-prefix DIR]`` in the extracted repo with the task env. This
module starts children with the interpreter, directory and environment
``supervise.run_supervised`` gives ``apex_train`` (``spec.PYTHON``, ``cwd=spec.REPO``,
``env=supervise.child_env()`` -- which replaces ``PYTHONPATH`` with the repo; live failure
2026-10-07: the overlay was only on the agent's ``PYTHONPATH``):

* ``import``: numpy, torch, tensorboard, ``torch.utils.tensorboard`` (one event written) and
  ``src.training.apex_learner`` (the import that failed live); reports versions, module files,
  ``sys.prefix``, ``sys.path`` and the ``PYTHONPATH`` it saw;
* ``apex_help``: ``src/scripts/apex_train.py --help`` (the training entry point's module-level
  imports and argument parser);
* ``spawn`` (with ``--spawn-children N``): one child (as ``apex_train``) that starts N
  actor-like grandchildren CONCURRENTLY with the ``spawn`` start method and apex_train's 0.5 s
  stagger; each re-imports the training stack (``CHILD_MODULES``) and answers on a queue. Live
  failure #4 2026-10-07: actors that import torch from the network volume gave no heartbeat
  within apex_train's 30 s limit. The report holds each grandchild's launch-to-answer latency
  and any module it imported from under ``--forbid-prefix`` (the volume); the agent fails the
  pod setup closed on a slow or volume-importing child.

Prints one JSON line (always exit 0 when it could run them all); the agent checks it and fails
the pod setup closed. It writes nothing but a temporary TensorBoard event directory.
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from research.frp_v4_20261007 import spec
from research.frp_v4_20261007.supervise import child_env

CHILD_TIMEOUT_SECONDS = 240
# What an apex_train actor process imports before its first heartbeat (its __mp_main__ is
# apex_train.py; the pickled actor needs apex_actor / gate_world).
CHILD_MODULES = (
    "numpy",
    "torch",
    "src.training.apex_learner",
    "src.training.apex_actor",
    "src.training.gate_world",
    "src.scripts.apex_train",
)
STAGGER_SECONDS = 0.5  # apex_train's start_actors default
SPAWN_WAIT_SECONDS = 180.0  # per answer; the agent's limit is far below
FORBIDDEN_SHOWN = 20
IMPORT_CODE = (
    "import json,os,shutil,sys,tempfile\n"
    "import numpy,torch,tensorboard\n"
    "from torch.utils.tensorboard import SummaryWriter\n"
    "import src.training.apex_learner\n"
    "d=tempfile.mkdtemp();w=SummaryWriter(log_dir=d);w.add_scalar('x',1.0,0);w.close()\n"
    "n=len(os.listdir(d));shutil.rmtree(d,ignore_errors=True)\n"
    "print(json.dumps({'torch':torch.__version__,'numpy':numpy.__version__,"
    "'tensorboard':tensorboard.__version__,'events':n,'prefix':sys.prefix,"
    "'executable':sys.executable,'path':sys.path,"
    "'env_pythonpath':os.environ.get('PYTHONPATH'),"
    "'apex_learner':'src.training.apex_learner' in sys.modules,"
    "'files':{k:sys.modules[k].__file__ for k in ('numpy','torch','tensorboard')}}))"
)


def _run(cmd: List[str], env: Dict[str, str]) -> Tuple[Dict[str, Any], str]:
    """One child as ``run_supervised`` starts it: (row, stdout)."""
    try:
        r = subprocess.run(
            cmd,
            env=env,
            cwd=str(spec.REPO),
            capture_output=True,
            text=True,
            timeout=CHILD_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {"rc": "timeout", "stderr_tail": ""}, ""
    return {"rc": r.returncode, "stderr_tail": r.stderr[-1500:]}, r.stdout


def _under(path: Optional[str], prefix: str) -> bool:
    if not path or not prefix:
        return False
    return os.path.realpath(path).startswith(prefix.rstrip(os.sep) + os.sep)


def _actor_like(index: int, answers: Any, forbid: str) -> None:
    """A spawned grandchild: import what an apex actor imports, then answer (picklable)."""
    try:
        for name in CHILD_MODULES:
            importlib.import_module(name)
        files = [getattr(m, "__file__", None) for m in list(sys.modules.values())]
        bad = sorted({f for f in files if _under(f, forbid)})
        answers.put(
            {
                "index": index,
                "ok": True,
                "answered_monotonic": time.monotonic(),
                "modules": len(sys.modules),
                "forbidden_count": len(bad),
                "forbidden": bad[:FORBIDDEN_SHOWN],
                "torch": sys.modules["torch"].__file__,
            }
        )
    except BaseException as exc:  # noqa: BLE001 - reported, the agent fails closed
        answers.put(
            {
                "index": index,
                "ok": False,
                "answered_monotonic": time.monotonic(),
                "error": f"{type(exc).__name__}: {exc}"[:400],
            }
        )


def spawn_run(n: int, forbid: str) -> Dict[str, Any]:
    """Start ``n`` actor-like children as apex_train does; per-child launch-to-answer seconds
    (``p.start()`` to the child's answer, as apex_train's heartbeat age counts from launch)."""
    ctx = mp.get_context("spawn")
    answers = ctx.Queue()
    launched: Dict[int, float] = {}
    procs = []
    t0 = time.monotonic()
    for i in range(n):
        p = ctx.Process(target=_actor_like, args=(i, answers, forbid), daemon=True)
        launched[i] = time.monotonic()
        p.start()
        procs.append(p)
        if i + 1 < n:
            time.sleep(STAGGER_SECONDS)
    rows: Dict[int, Dict[str, Any]] = {}
    error = None
    deadline = time.monotonic() + SPAWN_WAIT_SECONDS
    while len(rows) < n:
        try:
            row = answers.get(timeout=1.0)
        except queue.Empty:
            dead = [i for i, p in enumerate(procs) if i not in rows and p.exitcode is not None]
            if dead:  # died before answering (crash / OOM): fail now, not after the wait
                time.sleep(0.5)  # an answer put just before a clean exit may still be in flight
                if answers.empty():
                    error = f"children {dead} exited without answering"
                    break
            elif time.monotonic() > deadline:
                error = f"no answer within {SPAWN_WAIT_SECONDS:.0f} s"
                break
            continue
        # the child's own answer time (CLOCK_MONOTONIC is system-wide): the parent reads the
        # queue only after the last stagger, its receive time would overstate early children
        answered = float(row.pop("answered_monotonic"))
        row["latency_seconds"] = round(answered - launched[int(row["index"])], 3)
        rows[int(row["index"])] = row
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
            p.join(timeout=5)
    latencies = [rows[i]["latency_seconds"] for i in sorted(rows)]
    return {
        "children": n,
        "answered": len(rows),
        "error": error,
        "latencies": latencies,
        "max_latency_seconds": max(latencies) if latencies else None,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "rows": [rows[i] for i in sorted(rows)],
        "exitcodes": [p.exitcode for p in procs],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spawn-children", type=int, default=0)
    parser.add_argument("--forbid-prefix", default="")
    parser.add_argument("--spawn-run", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    forbid = os.path.realpath(args.forbid_prefix) if args.forbid_prefix else ""
    if args.spawn_run:  # the apex_train-like child: start the grandchildren
        print(json.dumps(spawn_run(args.spawn_run, forbid), sort_keys=True))
        return 0
    env = child_env()
    python = str(spec.PYTHON)
    out: Dict[str, Any] = {"python": python, "child_pythonpath": env.get("PYTHONPATH")}
    row, stdout = _run([python, "-c", IMPORT_CODE], env)
    if row["rc"] == 0:
        try:
            row["report"] = json.loads(stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            row["rc"] = "bad-report"
    out["import"] = row
    row, stdout = _run(
        [python, str(spec.REPO / "src" / "scripts" / "apex_train.py"), "--help"], env
    )
    row["stdout_head"] = stdout[:300]
    out["apex_help"] = row
    if args.spawn_children > 0:
        cmd = [python, "-m", "research.frp_v4_20261007.pods.setup_probe"]
        cmd += ["--spawn-run", str(args.spawn_children), "--forbid-prefix", forbid]
        row, stdout = _run(cmd, env)
        if row["rc"] == 0:
            try:
                row["report"] = json.loads(stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                row["rc"] = "bad-report"
        out["spawn"] = row
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
