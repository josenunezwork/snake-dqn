"""Prospective, process-local accounting for the admitted live challenge only.

Import is stdlib-only. Instrumentation is installed explicitly after admission.
Counters reserve attempted operations before execution, including failed calls;
completion/byte-observation counters are named separately. No retries are provided.
"""

from __future__ import annotations

import builtins
import contextlib
import functools
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

COUNTERS = (
    "episodes",
    "game_constructions",
    "model_constructions",
    "raster_model_constructions",
    "apex_model_constructions",
    "model_forwards",
    "model_forward_rows",
    "activation_forwards",
    "checkpoint_loads",
    "checkpoint_saves",
    "checkpoint_file_opens",
    "checkpoint_read_calls",
    "checkpoint_bytes_reserved",
    "checkpoint_bytes_read",
    "frame_attempts",
    "frames_completed",
    "hero_transition_attempts",
    "actor_transition_attempts",
    "optimizer_updates",
    "test_cases",
    "parity_frames",
    "parity_actions",
    "lifecycle_frames",
)


class PhysicalLimit(RuntimeError):
    """The attempted operation was denied before it started."""


class PhysicalLedger:
    """One create-only stage ledger with caller-frozen caps and file boundaries."""

    def __init__(
        self,
        out: Path,
        caps: Mapping[str, int],
        *,
        allowed_checkpoints: list[Path],
        synthetic_root: Path | None = None,
    ) -> None:
        if set(caps) != set(COUNTERS) or any(type(v) is not int or v < 0 for v in caps.values()):
            raise ValueError("Declare every physical counter ceiling explicitly")
        if caps["optimizer_updates"] != 0:
            raise ValueError("Challenge and qualification never update an optimizer")
        if caps["checkpoint_bytes_read"] < caps["checkpoint_bytes_reserved"]:
            raise ValueError("Observed byte cap must cover the pre-reserved byte cap")
        if caps["frames_completed"] < caps["frame_attempts"]:
            raise ValueError("Completed-frame cap must cover pre-reserved attempts")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.out, self.caps = out, dict(caps)
        self.counts = dict.fromkeys(COUNTERS, 0)
        self.allowed = {p.resolve() for p in allowed_checkpoints}
        self.synthetic_root = synthetic_root.resolve() if synthetic_root is not None else None
        self._stream = (out / "physical-events.jsonl").open("x", buffering=1)
        self._lock = threading.RLock()
        self._phases: list[str] = []
        self._started = time.monotonic()
        self._closed = False
        self._instrumented = False
        self._pending = dict.fromkeys(COUNTERS, 0)
        self._pending_operations = 0
        self.parity_probe: Any = None
        self.episode_times: list[dict[str, Any]] = []
        self._event("started", {"caps": self.caps})
        self._sync()

    def _sync(self) -> None:
        self.flush()
        self._stream.flush()
        os.fsync(self._stream.fileno())

    def _event(self, kind: str, value: dict) -> None:
        self._stream.write(
            json.dumps(
                {
                    "event": kind,
                    "journal_elapsed_seconds": time.monotonic() - self._started,
                    "phase": list(self._phases),
                    **value,
                },
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )

    def charge(self, name: str, amount: int = 1) -> None:
        self.charge_many({name: amount})

    def charge_many(self, delta: Mapping[str, int]) -> None:
        """Reserve in memory before an operation; compact journal batches follow.

        A hard kill can lose up to 1023 pending charge calls. Such a prefix is
        incomplete evidence and never admits a PASS or a retry.
        """
        with self._lock:
            if self._closed or any(
                k not in self.counts or type(v) is not int or v < 0 for k, v in delta.items()
            ):
                raise PhysicalLimit("Invalid physical charge or closed ledger")
            excess = [k for k, v in delta.items() if self.counts[k] + v > self.caps[k]]
            if excess:
                self._event("denied", {"delta": dict(delta), "exceeded": excess})
                self._sync()
                raise PhysicalLimit("Physical ceiling: " + ", ".join(excess))
            for key, value in delta.items():
                self.counts[key] += value
                self._pending[key] += value
            self._pending_operations += 1
            if self._pending_operations >= 1024:
                self.flush()

    def flush(self) -> None:
        """Persist a compact reservation batch; at most 1023 calls are pending."""
        with self._lock:
            if self._pending_operations:
                self._event(
                    "reserved",
                    {
                        "delta": {k: v for k, v in self._pending.items() if v},
                        "operations": self._pending_operations,
                    },
                )
                self._pending = dict.fromkeys(COUNTERS, 0)
                self._pending_operations = 0

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self.flush()
        self._phases.append(name)
        try:
            yield
        finally:
            self.flush()
            self._phases.pop()

    @contextlib.contextmanager
    def episode(self, label: str) -> Iterator[None]:
        with self.phase(label):
            self.charge("episodes")
            before, started = dict(self.counts), time.monotonic()
            try:
                yield
            except BaseException as exc:
                self._event("episode_failed", {"label": label, "error": repr(exc)})
                self._sync()
                raise
            else:
                self.flush()
                row = {
                    "label": label,
                    "elapsed_seconds": time.monotonic() - started,
                    "counters": {key: self.counts[key] - before[key] for key in COUNTERS},
                }
                self.episode_times.append(row)
                self._event("episode_completed", row)
                self._sync()

    def call_episode(self, label: str, operation: Callable[[], Any]) -> Any:
        with self.episode(label):
            return operation()

    def snapshot(self) -> dict:
        return {
            "schema_version": 1,
            "counter_semantics": "attempts_reserved_before_operations",
            "counters": dict(self.counts),
            "caps": dict(self.caps),
            "elapsed_seconds": time.monotonic() - self._started,
            "episodes": list(self.episode_times),
            "retry_authorized": False,
        }

    def finish(self, status: str, error: str | None = None) -> dict:
        self.flush()
        result = {**self.snapshot(), "status": status, "error": error}
        self._event("finished", result)
        self._sync()
        with (self.out / "physical-report.json").open("x") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._closed = True
        self._stream.close()
        return result

    def _checkpoint_path(self, file: Any) -> Path | None:
        if not isinstance(file, (str, bytes, os.PathLike)):
            return None
        path = Path(os.fsdecode(file))
        if path.suffix.lower() not in {".pth", ".pt"}:
            return None
        path = path.resolve()
        if path not in self.allowed and not (
            self.synthetic_root is not None and path.is_relative_to(self.synthetic_root)
        ):
            raise PhysicalLimit(f"Undeclared checkpoint path: {path}")
        return path

    @contextlib.contextmanager
    def instrument(self) -> Iterator[None]:
        """Count actual frozen-source entrypoints, including direct base forwards.

        This process-local scope must enclose pytest collection or all producer
        work. It restores every hook even on failure; it never launches a child.
        """
        if self._instrumented:
            raise RuntimeError("Instrumentation may not be nested or restarted")
        self._instrumented = True
        import torch
        from torch.optim.optimizer import register_optimizer_step_pre_hook
        from src.game.game_state import GameState
        from src.game.ai_snake import AISnake
        from src.model.apex_network import ApexNetwork
        from src.model.base_network import BaseDQNVisualization
        from src.model.raster_network import RasterDuelingNetwork
        from web.backend.raster_policy import RasterServingPolicy

        changes = []

        def patch(owner: Any, name: str, factory: Callable) -> None:
            original = getattr(owner, name)
            changes.append((owner, name, original))
            setattr(owner, name, factory(original))

        def counted(name: str):
            def factory(original):
                @functools.wraps(original)
                def wrapped(*args, **kwargs):
                    self.charge(name)
                    return original(*args, **kwargs)

                return wrapped

            return factory

        def file_open(original):
            @functools.wraps(original)
            def wrapped(file, mode="r", *args, **kwargs):
                path = self._checkpoint_path(file)
                if path is None:
                    return original(file, mode, *args, **kwargs)
                self.charge("checkpoint_file_opens")
                handle = original(file, mode, *args, **kwargs)
                return _CheckpointReader(handle, self) if "r" in mode else handle

            return wrapped

        def construction(kind: str):
            def factory(original):
                @functools.wraps(original)
                def wrapped(*args, **kwargs):
                    self.charge_many({"model_constructions": 1, kind: 1})
                    return original(*args, **kwargs)

                return wrapped

            return factory

        def checkpoint_save(original):
            @functools.wraps(original)
            def wrapped(obj, file, *args, **kwargs):
                self.charge("checkpoint_saves")
                if self._checkpoint_path(file) is None:
                    raise PhysicalLimit("Synthetic save must name a declared checkpoint file")
                # Avoid an unobserved C++ PyTorchFileWriter path open.
                with builtins.open(file, "xb") as handle:
                    return original(obj, handle, *args, **kwargs)

            return wrapped

        def forward(activation: bool = False):
            def factory(original):
                @functools.wraps(original)
                def wrapped(network, obs, *args, **kwargs):
                    sample = obs["tactical"] if isinstance(obs, Mapping) else obs
                    rows = int(sample.shape[0]) if sample.ndim > 1 else 1
                    delta = {"model_forwards": 1, "model_forward_rows": rows}
                    if activation:
                        delta["activation_forwards"] = 1
                    self.charge_many(delta)
                    result = original(network, obs, *args, **kwargs)
                    if self.parity_probe is not None:
                        self.parity_probe.forward_observed(network, obs, args, result, activation)
                    return result

                return wrapped

            return factory

        def frame(original):
            @functools.wraps(original)
            def wrapped(game, *args, **kwargs):
                snakes = list(game.snakes)
                self.charge_many(
                    {
                        "frame_attempts": 1,
                        "hero_transition_attempts": int(bool(snakes and snakes[0].is_alive)),
                        "actor_transition_attempts": len(snakes),
                    }
                )
                if self.parity_probe is not None:
                    self.parity_probe.before_frame(game, args, kwargs)
                result = original(game, *args, **kwargs)
                self.charge("frames_completed")
                if self.parity_probe is not None:
                    self.parity_probe.after_frame(game)
                return result

            return wrapped

        def prepared(original):
            @functools.wraps(original)
            def wrapped(policy, *args, **kwargs):
                result = original(policy, *args, **kwargs)
                if self.parity_probe is not None:
                    self.parity_probe.prepared(policy)
                return result

            return wrapped

        def action(original):
            @functools.wraps(original)
            def wrapped(snake, *args, **kwargs):
                expected = (
                    None if self.parity_probe is None else self.parity_probe.before_action(snake)
                )
                result = original(snake, *args, **kwargs)
                if expected is not None:
                    self.parity_probe.after_action(snake, expected)
                return result

            return wrapped

        hook = None
        try:
            patch(builtins, "open", file_open)
            patch(io, "open", file_open)
            patch(torch, "load", counted("checkpoint_loads"))
            patch(torch, "save", checkpoint_save)
            patch(GameState, "__init__", counted("game_constructions"))
            patch(GameState, "update", frame)
            patch(RasterDuelingNetwork, "__init__", construction("raster_model_constructions"))
            patch(ApexNetwork, "__init__", construction("apex_model_constructions"))
            patch(RasterDuelingNetwork, "forward", forward())
            patch(RasterDuelingNetwork, "forward_with_activations", forward(True))
            patch(ApexNetwork, "forward", forward())
            patch(BaseDQNVisualization, "forward_with_activations", forward(True))
            patch(RasterServingPolicy, "_ensure_frame", prepared)
            patch(AISnake, "update", action)
            hook = register_optimizer_step_pre_hook(
                lambda *args, **kwargs: self.charge("optimizer_updates")
            )
            yield
        finally:
            if hook is not None:
                hook.remove()
            for owner, name, original in reversed(changes):
                setattr(owner, name, original)


class _CheckpointReader:
    """Proxy that reserves every bounded checkpoint read before calling the file."""

    def __init__(self, handle: Any, ledger: PhysicalLedger) -> None:
        self.handle, self.ledger = handle, ledger

    def __getattr__(self, name: str) -> Any:
        return getattr(self.handle, name)

    def __enter__(self) -> _CheckpointReader:
        self.handle.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        return self.handle.__exit__(*args)

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, os.fstat(self.handle.fileno()).st_size - self.handle.tell())
        reserved = remaining if size is None or size < 0 else min(size, remaining)
        self.ledger.charge_many({"checkpoint_read_calls": 1, "checkpoint_bytes_reserved": reserved})
        value = self.handle.read(reserved)
        self.ledger.charge("checkpoint_bytes_read", len(value))
        return value

    def readinto(self, buffer: Any) -> int:
        value = self.read(len(buffer))
        buffer[: len(value)] = value
        return len(value)

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def readall(self) -> bytes:
        return self.read()

    def readinto1(self, buffer: Any) -> int:
        return self.readinto(buffer)

    def readline(self, size: int = -1) -> bytes:
        # Pickle fallback is bounded one byte at a time; no unmetered delegated read.
        result = bytearray()
        while size < 0 or len(result) < size:
            value = self.read(1)
            if not value:
                break
            result.extend(value)
            if value == b"\n":
                break
        return bytes(result)
