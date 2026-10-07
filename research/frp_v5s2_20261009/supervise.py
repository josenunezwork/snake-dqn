"""Run one ``apex_train`` child under the FRP-v5-S compute policy (fail closed; FRP-v5-H's).

On a RunPod pod the guard is the pod guard (``podenv``: soft deadline, stop flag) and there is
no ``caffeinate``; everything else is FRP-v3's supervisor.

* Before start: AC power, lid open and the pmset thermal state must all be ok.
* The caller holds the shared CPU slot locks for the whole child lifetime.
* While running, the guard is polled every ``poll_seconds``: AC power or the lid failing
  (or being unreadable) writes the child's ``--stop-file`` immediately; a thermal not-ok
  state that persists for more than ``thermal_grace_seconds`` does the same. The child stops
  cooperatively (recovery checkpoint, non-zero exit); this module never signals or kills it.
  The returned ``stop_reason`` marks the attempt as guard-stopped (rerun fresh, not a
  failure; ``common.next_attempt_dir``).
* ``caffeinate -dimsu -w <child pid>`` keeps the Mac awake for exactly the child's lifetime.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from research.frp_v5s2_20261009 import common

DEFAULT_POLL_SECONDS = 15.0
DEFAULT_THERMAL_GRACE_SECONDS = 300.0
CHILD_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "SNAKE_DQN_DEVICE": "cpu",
}


def child_env(base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The child's environment: the caller's plus 1 thread per process and CPU only."""
    env = dict(os.environ if base is None else base)
    env.update(CHILD_THREAD_ENV)
    env["PYTHONPATH"] = str(common.spec.REPO)
    return env


class GuardPoller:
    """Decides, per reading, whether the child must be asked to stop (pure; testable)."""

    def __init__(self, thermal_grace_seconds: float = DEFAULT_THERMAL_GRACE_SECONDS) -> None:
        self.thermal_grace_seconds = float(thermal_grace_seconds)
        self.thermal_bad_since: Optional[float] = None
        self.events: List[Dict[str, Any]] = []

    def observe(self, state: Mapping[str, Any], now: float) -> Optional[str]:
        """``None`` to keep running, else the stop reason."""
        if not state["power_ok"]:
            if state.get("pod_stop_reasons"):
                reason = f"pod guard: {state['pod_stop_reasons']}"
            else:
                reason = f"power: ac_power={state['ac_power']} lid_open={state['lid_open']}"
            self.events.append({"event": "stop", "reason": reason, **state})
            return reason
        if state["thermal_ok"]:
            if self.thermal_bad_since is not None:
                self.events.append({"event": "thermal_recovered", **state})
            self.thermal_bad_since = None
            return None
        if self.thermal_bad_since is None:
            self.thermal_bad_since = now
            self.events.append({"event": "thermal_not_ok", **state})
        if now - self.thermal_bad_since > self.thermal_grace_seconds:
            reason = (
                f"thermal: not ok for > {self.thermal_grace_seconds:.0f} s: "
                f"{state['thermal_reasons']}"
            )
            self.events.append({"event": "stop", "reason": reason, **state})
            return reason
        return None


def run_supervised(
    cmd: Sequence[str],
    *,
    log_path: Path,
    stop_file: Path,
    env: Optional[Mapping[str, str]] = None,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    thermal_grace_seconds: float = DEFAULT_THERMAL_GRACE_SECONDS,
    guard: Callable[[], Mapping[str, Any]] = common.guard_state,
    popen: Callable[..., Any] = subprocess.Popen,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    caffeinate: bool = True,
) -> Dict[str, Any]:
    """Start ``cmd``, poll the guard until it exits; return its exit code and guard log."""
    poller = GuardPoller(thermal_grace_seconds)
    started = clock()
    stop_reason: Optional[str] = None
    with Path(log_path).open("x", encoding="utf-8") as log:
        child = popen(
            list(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(env) if env is not None else child_env(),
            cwd=str(common.spec.REPO),
        )
        awake = None
        if caffeinate and not common.podenv.on_cloud():
            try:
                awake = popen(
                    ["caffeinate", "-dimsu", "-w", str(child.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                awake = None
        polls = 0
        while child.poll() is None:
            sleep(poll_seconds)
            polls += 1
            if stop_reason is not None or child.poll() is not None:
                # Already asked to stop, or the child exited on its own during the sleep
                # (then a later guard reading must not be blamed for its outcome).
                continue
            reason = poller.observe(guard(), clock())
            if reason is not None:
                stop_reason = reason
                with Path(stop_file).open("w", encoding="utf-8") as stream:
                    stream.write(f"{common.utc_now()} {reason}\n")
        returncode = child.wait()
        if awake is not None:
            try:
                awake.wait(timeout=30)
            except Exception:
                pass
    return {
        "returncode": int(returncode),
        "stop_reason": stop_reason,
        "guard_events": poller.events,
        "polls": polls,
        "wall_seconds": clock() - started,
    }
