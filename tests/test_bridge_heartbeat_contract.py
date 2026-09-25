"""Seven NEW hermetic heartbeat cases; execute only after separate admission.

No Torch/monitor-module import, checkpoint, model, simulator, historical evidence
or real process is used. Actual reader/monitor function definitions are isolated
from the frozen local source; clocks, process status and resource probes are fake.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import pytest

from research.task_aligned_challenger_20260924 import heartbeat as hb


class Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value


def actual_monitor(reader: Callable) -> Callable:
    """Compile only the real monitor loop; unrelated process/OS effects are stubs."""
    path = Path(hb.__file__).resolve().parents[2] / hb.MONITOR_RELATIVE
    with path.open("rb") as stream:
        source = stream.read(2 * 1024**2 + 1)
    assert len(source) <= 2 * 1024**2
    tree = ast.parse(source)
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_monitor_process"
    ]
    assert len(nodes) == 1 and not nodes[0].decorator_list

    def stop(process: Any, *args: Any) -> str:
        process.returncode = -15
        return "terminated"

    resources = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=1000),
        NoSuchProcess=LookupError,
        AccessDenied=PermissionError,
        Error=RuntimeError,
    )
    namespace = {
        "Any": Any,
        "Callable": Callable,
        "Mapping": Mapping,
        "Path": Path,
        "_last_heartbeat": reader,
        "psutil": resources,
        "stop_process": stop,
        "subprocess": subprocess,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_monitor_process"]


def monitor_until_stale(path: Path, clock: Clock, sleep: Callable) -> dict:
    class Process:
        pid = 1
        returncode = None

        def poll(self) -> int | None:
            return self.returncode

    return actual_monitor(hb.monitor_reader())(
        Process(),
        {
            "rss_bytes": 100,
            "available_bytes": 100,
            "mps_driver_bytes": 100,
            "no_heartbeat_seconds": 20,
            "term_grace_seconds": 5,
            "poll_seconds": 5,
        },
        wall_seconds=100,
        heartbeat_path=path,
        now=clock,
        sleep=sleep,
        process_factory=lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1)),
    )


class NoThread:
    """No background execution; lets tests assert barrier ordering deterministically."""

    before_start: Callable[[], None] = staticmethod(lambda: None)

    def __init__(self, **kwargs: Any) -> None:
        self.target = kwargs["target"]

    def start(self) -> None:
        self.before_start()

    def join(self, timeout: float) -> None:
        pass

    def is_alive(self) -> bool:
        return False


def test_legacy_time_only_is_unrecognized_and_times_out_with_fake_clock(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"stage_id": "shakedown", "time": 12345.0}))
    assert hb.monitor_reader()(path) is None
    clock = Clock()

    def advance(seconds: float) -> None:
        clock.value += seconds

    result = monitor_until_stale(path, clock, advance)
    assert result["cause"] == "watchdog_timeout"
    assert result["latest_heartbeat"] is None
    assert result["elapsed_at_detection_seconds"] == 25


def test_atomic_writer_is_recognized_by_actual_reader(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "heartbeat.json"
    reader = hb.monitor_reader()
    hb.write_heartbeat(path, "audit", monotonic=100.0, phase="startup")
    replace = hb.os.replace

    def observe_before_replace(source: Path, target: Path) -> None:
        assert reader(target)["monotonic"] == 100.0
        replace(source, target)

    monkeypatch.setattr(hb.os, "replace", observe_before_replace)
    expected = hb.write_heartbeat(path, "audit", monotonic=105.0, phase="saved-output-check")
    assert reader(path) == expected
    assert not list(tmp_path.glob("*.tmp"))


def test_initial_recognition_failure_prevents_work_and_thread(tmp_path: Path, monkeypatch) -> None:
    def forbidden_thread(**kwargs: Any) -> None:
        raise AssertionError("Thread started before recognition")

    monkeypatch.setattr(hb.threading, "Thread", forbidden_thread)
    work = []
    with pytest.raises(RuntimeError, match="did not recognize"):
        with hb.StageHeartbeat(
            tmp_path / "heartbeat.json", "shakedown", clock=Clock(), reader=lambda path: None
        ):
            work.append("would-load-checkpoint")
    assert work == []


def test_initial_record_precedes_thread_and_caller_work(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "heartbeat.json"
    observed = []
    reader = hb.monitor_reader()

    class OrderedThread(NoThread):
        def start(self) -> None:
            assert reader(path)["monotonic"] == 100.0
            observed.append("thread-start-after-reader-recognition")

    monkeypatch.setattr(hb.threading, "Thread", OrderedThread)
    with hb.StageHeartbeat(path, "handoff", clock=Clock()):
        observed.append("caller-work")
    assert observed == ["thread-start-after-reader-recognition", "caller-work"]


def test_repeated_updates_reset_actual_monitor_stale_reference(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat.json"
    clock = Clock()
    hb.write_heartbeat(path, "shakedown", monotonic=clock(), phase="startup")

    def advance(seconds: float) -> None:
        clock.value += seconds
        if clock.value <= 115:
            hb.write_heartbeat(path, "shakedown", monotonic=clock(), phase="running")

    result = monitor_until_stale(path, clock, advance)
    assert result["cause"] == "watchdog_timeout"
    assert result["latest_heartbeat"]["monotonic"] == 115
    assert result["elapsed_at_detection_seconds"] == 40


def test_writer_rejects_invalid_timestamps_before_publication(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat.json"
    for invalid in (True, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            hb.write_heartbeat(path, "audit", monotonic=invalid, phase="startup")
    assert not path.exists()


def test_background_failure_prevents_successful_close(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(hb.threading, "Thread", NoThread)
    reader = hb.monitor_reader()
    calls = 0

    def recognize_once(path: Path) -> dict | None:
        nonlocal calls
        calls += 1
        return reader(path) if calls == 1 else None

    writer = hb.StageHeartbeat(
        tmp_path / "heartbeat.json", "audit", clock=Clock(), reader=recognize_once
    ).start()

    class OneTick:
        def wait(self, seconds: float) -> bool:
            return False

        def set(self) -> None:
            pass

    writer._stop = OneTick()
    writer._run()
    with pytest.raises(RuntimeError, match="writer failed"):
        writer.close()
