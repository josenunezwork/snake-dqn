"""Shared stdlib heartbeat writer and pre-work reader-recognition barrier.

Recognition means the frozen monitor's reader accepts the saved heartbeat. It
does not mean the parent process has polled or acknowledged it. No IPC handshake
or numerical work is performed here.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

# Canonical AST of the reviewed Python 3.12 _last_heartbeat definition. Changes
# to its structure (including dependencies) require a new source review.
READER_AST_SHA256 = "229e0ecac9c1a48a7047d6c8a57d89ecd84a5dc188c4dccb4d5e07342c300848"
MONITOR_RELATIVE = "src/scripts/pqn_correctness_diagnostic.py"


def monitor_reader() -> Callable[[Path], dict | None]:
    """Compile only the exact reviewed reader from this checkout's bound source.

    Importing the full monitor would import Torch and PQN. This extracts a
    single function, validates its entire AST, and supplies only its stdlib
    dependencies. No caller-selected source path or module body is executed.
    """
    source = Path(__file__).resolve().parents[2] / MONITOR_RELATIVE
    with source.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise RuntimeError("Monitor source exceeds the reader-extraction bound")
    tree = ast.parse(payload, filename=str(source))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_last_heartbeat"
    ]
    if (
        len(nodes) != 1
        or hashlib.sha256(ast.dump(nodes[0], include_attributes=False).encode()).hexdigest()
        != READER_AST_SHA256
    ):
        raise RuntimeError("Frozen monitor reader structure/dependencies changed")
    namespace = {"json": json, "Path": Path, "Any": Any}
    isolated = ast.Module(body=nodes, type_ignores=[])
    exec(compile(isolated, str(source), "exec"), namespace)
    return namespace["_last_heartbeat"]


def write_heartbeat(path: Path, stage_id: str, *, monotonic: float, phase: str) -> dict:
    """Atomically publish a finite monotonic timestamp; never emit wall-clock time."""
    if type(monotonic) not in (int, float) or not math.isfinite(monotonic) or monotonic < 0:
        raise ValueError("Heartbeat monotonic timestamp must be finite and nonnegative")
    value = {"stage_id": stage_id, "monotonic": monotonic, "phase": phase}
    payload = json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=".heartbeat-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return value
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class StageHeartbeat:
    """One five-second writer; start synchronously recognizes the first record."""

    def __init__(
        self,
        path: Path,
        stage_id: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        reader: Callable[[Path], dict | None] | None = None,
    ) -> None:
        self.path, self.stage_id, self.clock = Path(path), stage_id, clock
        self.reader = reader
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._started = False
        self._phase = "startup"

    def pulse(self, phase: str | None = None) -> dict:
        with self._lock:
            if self.reader is None:
                raise RuntimeError("Heartbeat must pass start() before updates")
            if self._error is not None:
                raise RuntimeError("Heartbeat writer previously failed") from self._error
            if phase is not None:
                self._phase = phase
            expected = write_heartbeat(
                self.path, self.stage_id, monotonic=self.clock(), phase=self._phase
            )
            if self.reader(self.path) != expected:
                raise RuntimeError("Frozen monitor reader did not recognize written heartbeat")
            return expected

    def start(self) -> StageHeartbeat:
        if self._started:
            raise RuntimeError("Heartbeat cannot be restarted")
        self._started = True
        self.reader = self.reader or monitor_reader()
        # Synchronous barrier: caller's model/checkpoint/game work is after this.
        self.pulse("startup")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(5):
            try:
                self.pulse()
            except BaseException as exc:
                self._error = exc
                self._stop.set()
                return

    def close(self, *, check: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
            if self._thread.is_alive():
                raise RuntimeError("Heartbeat did not stop before sealing")
        if check and self._error is not None:
            raise RuntimeError("Heartbeat writer failed; stage cannot pass") from self._error

    def __enter__(self) -> StageHeartbeat:
        return self.start()

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        self.close(check=kind is None)
