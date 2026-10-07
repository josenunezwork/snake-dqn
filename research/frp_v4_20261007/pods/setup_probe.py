"""Pod setup probe (task agent step b3): start children exactly as hazard / training do.

The task agent runs ``<MAC_VENV>/bin/python -m research.frp_v4_20261007.pods.setup_probe`` in
the extracted repo with the task env. This module starts two children with the interpreter,
directory and environment ``supervise.run_supervised`` gives ``apex_train`` (``spec.PYTHON``,
``cwd=spec.REPO``, ``env=supervise.child_env()`` -- which replaces ``PYTHONPATH`` with the
repo; live failure 2026-10-07: the overlay was only on the agent's ``PYTHONPATH``):

* ``import``: numpy, torch, tensorboard, ``torch.utils.tensorboard`` (one event written) and
  ``src.training.apex_learner`` (the import that failed live); reports versions, module files,
  ``sys.prefix``, ``sys.path`` and the ``PYTHONPATH`` it saw;
* ``apex_help``: ``src/scripts/apex_train.py --help`` (the training entry point's module-level
  imports and argument parser).

Prints one JSON line (always exit 0 when it could run both); the agent checks it and fails the
pod setup closed. It writes nothing but a temporary TensorBoard event directory.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, Dict, List, Tuple

from research.frp_v4_20261007 import spec
from research.frp_v4_20261007.supervise import child_env

CHILD_TIMEOUT_SECONDS = 240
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


def main() -> int:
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
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
