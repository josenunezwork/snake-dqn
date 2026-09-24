"""Create-only, separately admitted byte capture for the original6102 challenge.

This module imports only the standard library. Merely importing it performs no
IO. The byte-copy helper never deserializes a checkpoint or creates a model.
The admitted CLI then performs a separately counted input-freeze metadata load.
Its five fixed sources are copied and hashed in a single bounded capture pass.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping

STUDY_ID = "task-aligned-bridge-qualification-20260924"
CAPTURE_SCHEMA = "task-aligned-challenger-byte-capture/v1"
MAIN_REPO = Path("/Users/josenunez/Projects/ml/snake-dqn")
ARTIFACTS = MAIN_REPO.parent / "snake-dqn-artifacts/ongoing-research-20260913"
ORIGINAL = ARTIFACTS / "task-aligned-cz-integration-20260924/admission-v2"
SOURCE_SHA256 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"
CHAMPION_SHA256 = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"
CHUNK_BYTES = 1024 * 1024
CHECKPOINT_BYTES = 34_519_927
CHECKPOINT_READ_CALLS = 36
# These are source descriptors only, not identities authenticated by this code yet.
CHECKPOINT_SOURCES = (
    {
        "name": "champion",
        "path": str(MAIN_REPO / "saved_snakes/champion_a5_freespace_20260621.pth"),
        "size_bytes": 6_898_955,
        "expected_sha256": CHAMPION_SHA256,
    },
    {
        "name": "best_apex_fs",
        "path": str(MAIN_REPO / "saved_snakes/best_apex_fs.pth"),
        "size_bytes": 3_451_633,
        "expected_sha256": None,
    },
    {
        "name": "best_apex_stage1_fs",
        "path": str(MAIN_REPO / "saved_snakes/best_apex_stage1_fs.pth"),
        "size_bytes": 3_451_651,
        "expected_sha256": None,
    },
    {
        "name": "best_apex_pre_fs",
        "path": str(MAIN_REPO / "saved_snakes/best_apex_pre_fs.pth"),
        "size_bytes": 3_449_513,
        "expected_sha256": None,
    },
    {
        "name": "candidate",
        "path": str(ORIGINAL / "run/train_2026096102/output/checkpoint_rollout_31005.pth"),
        "size_bytes": 17_268_175,
        "expected_sha256": SOURCE_SHA256,
    },
)
ROLE_ORDER = (
    "champion",
    "champion",
    "best_apex_fs",
    "best_apex_stage1_fs",
    "best_apex_pre_fs",
    "candidate",
)
METADATA_BINDINGS = {
    "completed_evaluation": {
        "path": str(ORIGINAL / "run/eval_parent_2026096102/output/evaluation-spec.json"),
        "sha256": "ef9eed61a9cd42b508e98bc9459461c008362e37b12d99013da6fcde54bbeb4a",
        "size_bytes": 642843,
        "fields": [
            "study_id",
            "lineages",
            "training_world_seeds",
            "world_seeds.solo",
            "world_seeds.food_pressure",
            "world_seeds.mixed",
        ],
    },
    "preview": {
        "path": str(ARTIFACTS / "task-aligned-first-lineage-preview-20260924/intent.json"),
        "sha256": "a485165ae97658be860f06fab2f1d39d49b217872ba046fc672d63b2e8b73d0a",
        "size_bytes": 33461,
        "fields": ["study_id", "profiles.solo.world_seeds", "profiles.mixed.world_seeds"],
    },
    "training_intent": {
        "path": str(ORIGINAL / "intent.json"),
        "sha256": "9ea0f3b4e7fd449bde4cd95ba91827a6b1b3897770a86ba2db58c72939955099",
        "size_bytes": 41127,
        "fields": [
            "study_id",
            "runtime_seeds.2026096102",
            "parents.2026096102.report_path",
            "parents.2026096102.report_sha256",
        ],
    },
    "cz_report": {
        "path": str(
            ARTIFACTS
            / "solo-food-pqn-enemy-access/training/enemy_visible-seed2026096102/report.json"
        ),
        "sha256": "df20feb71c8a31903bfcdbb69b45379d292d3befbd13ba3930544da70a88b244",
        "size_bytes": 5621722,
        "fields": ["schema", "seed", "config.seed", "config.sgd_seed", "provenance.seed"],
    },
}


def capture_spec() -> dict[str, Any]:
    """Return the exact prospective input/role/physical declaration, without IO."""
    return {
        "schema_version": CAPTURE_SCHEMA,
        "sources": copy.deepcopy(list(CHECKPOINT_SOURCES)),
        "role_order": list(ROLE_ORDER),
        "source_open_attempts": 5,
        "snapshot_open_attempts": 5,
        "checkpoint_read_calls": CHECKPOINT_READ_CALLS,
        "checkpoint_bytes": CHECKPOINT_BYTES,
        "checkpoint_hash_passes": 5,
        "snapshot_copies": 5,
        "checkpoint_loads": 0,
        "model_forwards": 0,
        "optimizer_updates": 0,
        "retry_authorized": False,
    }


def _require(value: bool, message: str) -> None:
    if not value:
        raise ValueError("checkpoint capture: " + message)


def _identity(value: os.stat_result) -> dict[str, int]:
    return {
        "device": value.st_dev,
        "inode": value.st_ino,
        "size_bytes": value.st_size,
        "mtime_ns": value.st_mtime_ns,
    }


def _stable_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
        value.st_mode,
    )


def _no_symlinks(path: Path) -> os.stat_result:
    _require(path.is_absolute() and ".." not in path.parts, "absolute traversal-free path required")
    for part in reversed((path, *path.parents)):
        value = part.lstat()
        _require(not stat.S_ISLNK(value.st_mode), "symlink in declared source path")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _directory_sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _source_freeze(intent: Mapping[str, Any]) -> str:
    """Verify the committed code/config closure before any checkpoint access."""
    repo = Path(intent["repo"])
    _require(
        repo.is_absolute() and repo == Path(__file__).resolve().parents[2], "repository boundary"
    )
    revision = intent["source_revision"]
    _require(
        isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
        "declared commit required",
    )
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, text=True
    )
    _require(actual == revision and not dirty, "source must be the clean frozen commit")
    closure = intent["source_sha256"]
    _require(isinstance(closure, Mapping) and 0 < len(closure) <= 1000, "bounded source closure")
    required = {
        str(Path(__file__).resolve()),
        *(
            str(Path(__file__).resolve().parent / name)
            for name in ("physical.py", "public_artifacts.py", "namespaces.py")
        ),
        str(repo / "src/evaluation/seed_provenance.py"),
    }
    _require(required <= set(closure), "capture transitive helpers are not frozen")
    supervisor = Path(intent["supervisor_source"])
    total = 0
    before_stats = {}
    for name in closure:
        path = Path(name)
        _require(
            path.is_absolute()
            and (path.is_relative_to(repo) or path == supervisor)
            and path.suffix in {".py", ".md", ".yaml", ".yml"},
            "source closure must contain local code/config or the exact declared supervisor",
        )
        before = _no_symlinks(path)
        _require(stat.S_ISREG(before.st_mode), "source closure file is not regular")
        total += before.st_size
        _require(total <= 32 * 1024**2, "source closure byte ceiling")
        before_stats[path] = _stable_identity(before)
    from research.task_aligned_challenger_20260924.admission import authenticate_source_closure

    authenticate_source_closure(dict(intent))
    for path, before in before_stats.items():
        _require(
            before == _stable_identity(_no_symlinks(path)), "source changed during authentication"
        )
    return revision


def capture_checkpoints(
    intent: Mapping[str, Any], out: Path, ledger: Any, *, authenticated_revision: str | None = None
) -> dict[str, Any]:
    """Copy the five admitted sources once; caller owns deadlines and ledger closeout.

    Use an uninstrumented PhysicalLedger: this function charges each checkpoint
    open/read directly and emits supplemental copy/hash counters. It does not
    call torch.save; snapshot copies are not serializer calls. ``out`` must be a
    new, nonexistent capture subdirectory outside the source repository. The CLI
    supplies its already authenticated revision to avoid a duplicate source pass;
    standalone callers omit that keyword and authenticate here.
    """
    _require(
        intent.get("admitted") is True and intent.get("study_id") == STUDY_ID,
        "separate challenge admission required",
    )
    _require(intent.get("capture") == capture_spec(), "fixed capture declaration differs")
    _require(not getattr(ledger, "_instrumented", False), "capture must not be double instrumented")
    out = Path(out)
    _require(out.is_absolute() and not out.is_relative_to(Path(intent["repo"])), "output boundary")
    _require(out.is_relative_to(Path(intent["output_root"])), "declared output root differs")
    _no_symlinks(out.parent)
    out.mkdir(parents=False, exist_ok=False)
    before_counts = dict(ledger.counts)
    counts = dict.fromkeys(
        (
            "source_open_attempts",
            "source_open_successes",
            "snapshot_open_attempts",
            "snapshot_open_successes",
            "hash_passes_started",
            "hash_passes_completed",
            "hash_bytes",
            "snapshot_bytes_written",
            "snapshots_completed",
        ),
        0,
    )
    snapshots: list[dict[str, Any]] = []
    events = (out / "capture-events.jsonl").open("x")

    def event(kind: str, **detail: Any) -> None:
        events.write(
            json.dumps(
                {"event": kind, "capture_counters": dict(counts), **detail},
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        events.flush()
        os.fsync(events.fileno())

    try:
        event("started", declaration=capture_spec())
        revision = (
            authenticated_revision if authenticated_revision is not None else _source_freeze(intent)
        )
        _require(revision == intent["source_revision"], "authenticated source revision differs")
        for source in CHECKPOINT_SOURCES:
            path = Path(source["path"])
            expected_size = source["size_bytes"]
            before = _no_symlinks(path)
            _require(
                stat.S_ISREG(before.st_mode) and before.st_size == expected_size,
                "declared source kind/size differs",
            )
            counts["source_open_attempts"] += 1
            counts["hash_passes_started"] += 1
            ledger.charge("checkpoint_file_opens")
            event("source_open_reserved", source=source)
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                opened = os.fstat(descriptor)
                counts["source_open_successes"] += 1
                _require(
                    stat.S_ISREG(opened.st_mode)
                    and _stable_identity(before) == _stable_identity(opened),
                    "source changed before open",
                )
                temporary = out / (source["name"] + ".partial")
                counts["snapshot_open_attempts"] += 1
                ledger.charge("checkpoint_file_opens")
                event("snapshot_open_reserved", source=source["name"], path=str(temporary))
                destination = os.open(
                    temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                try:
                    counts["snapshot_open_successes"] += 1
                    digest = hashlib.sha256()
                    remaining = expected_size
                    while remaining:
                        amount = min(CHUNK_BYTES, remaining)
                        ledger.charge_many(
                            {"checkpoint_read_calls": 1, "checkpoint_bytes_reserved": amount}
                        )
                        event("read_reserved", source=source["name"], bytes=amount)
                        data = os.read(descriptor, amount)
                        ledger.charge("checkpoint_bytes_read", len(data))
                        _require(len(data) == amount, "short read; no retry is authorized")
                        digest.update(data)
                        counts["hash_bytes"] += len(data)
                        view = memoryview(data)
                        while view:
                            written = os.write(destination, view)
                            _require(written > 0, "snapshot write made no progress")
                            counts["snapshot_bytes_written"] += written
                            view = view[written:]
                        remaining -= len(data)
                    os.fsync(destination)
                    final_stat = os.fstat(descriptor)
                    path_stat = _no_symlinks(path)
                    _require(
                        _stable_identity(opened)
                        == _stable_identity(final_stat)
                        == _stable_identity(path_stat),
                        "source changed during capture",
                    )
                    value = digest.hexdigest()
                    counts["hash_passes_completed"] += 1
                    _require(
                        source["expected_sha256"] is None or value == source["expected_sha256"],
                        "known checkpoint digest differs",
                    )
                finally:
                    os.close(destination)
                target = out / (value + ".pth")
                # Hard-link publication is create-only; unlike rename it never
                # overwrites an existing target. Both names reference these exact bytes.
                os.link(temporary, target, follow_symlinks=False)
                os.chmod(target, 0o444, follow_symlinks=False)
                temporary.unlink()
                _directory_sync(out)
                snapshot = {
                    "artifact_kind": "checkpoints",
                    "source_path": str(path),
                    "source_identity": _identity(opened),
                    "sha256": value,
                    "size_bytes": expected_size,
                    "snapshot_path": str(target),
                }
                snapshots.append(snapshot)
                counts["snapshots_completed"] += 1
                event("snapshot_completed", snapshot=snapshot)
            finally:
                os.close(descriptor)
        physical = {key: ledger.counts[key] - before_counts[key] for key in before_counts}
        _require(
            counts["snapshots_completed"] == counts["hash_passes_completed"] == 5
            and counts["hash_bytes"] == counts["snapshot_bytes_written"] == CHECKPOINT_BYTES,
            "capture delivery differs",
        )
        _require(
            physical["checkpoint_file_opens"] == 10
            and physical["checkpoint_read_calls"] == CHECKPOINT_READ_CALLS
            and physical["checkpoint_bytes_reserved"]
            == physical["checkpoint_bytes_read"]
            == CHECKPOINT_BYTES,
            "physical checkpoint accounting differs",
        )
        _require(
            all(
                value == 0
                for key, value in physical.items()
                if key
                not in {
                    "checkpoint_file_opens",
                    "checkpoint_read_calls",
                    "checkpoint_bytes_reserved",
                    "checkpoint_bytes_read",
                }
            ),
            "capture performed undeclared numerical work",
        )
        paths = {row["name"]: row["path"] for row in CHECKPOINT_SOURCES}
        result = {
            "schema_version": CAPTURE_SCHEMA,
            "study_id": STUDY_ID,
            "status": "PASS",
            "source_revision": revision,
            "checkpoint_snapshots": snapshots,
            "source_agents": [
                {"kind": "checkpoint", "reference": paths[name]} for name in ROLE_ORDER
            ],
            "capture_counters": counts,
            "physical_counters": physical,
            "known_digest_policy": (
                "candidate-and-champion-required;" "three-pool-identities-newly-captured"
            ),
            "retry_authorized": False,
        }
        _write_json(out / "capture.json", result)
        event("completed", receipt="capture.json")
        _directory_sync(out)
        return result
    except BaseException as exc:
        event("failed", error=f"{type(exc).__name__}: {exc}")
        _write_json(
            out / "capture-failure.json",
            {
                "schema_version": CAPTURE_SCHEMA,
                "status": "INVALID_STOP",
                "error": f"{type(exc).__name__}: {exc}",
                "capture_counters": counts,
                "physical_counters": {
                    key: ledger.counts[key] - before_counts[key] for key in before_counts
                },
                "checkpoint_snapshots": snapshots,
                "retry_authorized": False,
            },
        )
        _directory_sync(out)
        raise
    finally:
        events.close()


class _Heartbeat:
    """Stdlib-only liveness during bounded IO, without numerical imports."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                temporary = self.path.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps({"monotonic": time.monotonic(), "phase": "checkpoint_byte_capture"})
                    + "\n"
                )
                temporary.replace(self.path)
            except BaseException as exc:
                self.error = exc
                return
            self.stop.wait(2)

    def __enter__(self) -> _Heartbeat:
        self.thread.start()
        return self

    def __exit__(self, *error: Any) -> None:
        self.stop.set()
        self.thread.join(timeout=5)
        if error[0] is None and self.error is not None:
            raise RuntimeError("capture heartbeat failed") from self.error


def main() -> None:
    """Run only the separately admitted capture stage; never prepare an intent."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("intent", "root", "out", "heartbeat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-id", required=True)
    args = parser.parse_args()

    def nonfinite(value: str) -> None:
        raise ValueError("nonfinite intent JSON: " + value)

    intent_bytes = args.intent.read_bytes()
    intent_sha256 = hashlib.sha256(intent_bytes).hexdigest()
    intent = json.loads(intent_bytes, parse_constant=nonfinite)
    _require(args.stage_id == "capture", "only the fixed capture stage is implemented")
    stage = next(item for item in intent["stages"] if item["id"] == args.stage_id)
    root, out = args.root.resolve(), args.out.resolve()
    _require(
        root == Path(intent["output_root"]).resolve() and out == root / args.stage_id / "output",
        "stage output boundary",
    )
    _require(out.is_dir() and not (out / "report.json").exists(), "new stage output required")
    _require(args.heartbeat.resolve() == out / "heartbeat.json", "heartbeat boundary")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from research.task_aligned_challenger_20260924.physical import PhysicalLedger

    ledger = PhysicalLedger(
        out,
        stage["counter_caps"],
        allowed_checkpoints=[Path(item["path"]) for item in CHECKPOINT_SOURCES],
    )
    ledger_finished = False
    with _Heartbeat(args.heartbeat):
        try:
            source_revision = _source_freeze(intent)
            from research.task_aligned_challenger_20260924.namespaces import materialize_namespaces

            namespaced = materialize_namespaces(intent, out / "namespaces", ledger)
            namespace_receipt = namespaced["namespace_materialization_receipt"]
            _require(namespace_receipt["status"] == "PASS", "namespace materialization failed")
            result = capture_checkpoints(
                namespaced, out / "capture", ledger, authenticated_revision=source_revision
            )
            os.environ["SNAKE_DQN_DEVICE"] = "cpu"
            import torch

            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            from research.task_aligned_challenger_20260924.public_artifacts import (
                freeze_inputs,
                resolve_captured_producer,
            )

            resolved = resolve_captured_producer(namespaced, result)
            _write_json(out / "resolved-intent.json", resolved)
            # These are exactly the five just-created immutable snapshots; no
            # arbitrary checkpoint path is added to the instrumentation boundary.
            ledger.allowed.update(
                Path(row["snapshot_path"]).resolve() for row in result["checkpoint_snapshots"]
            )
            freeze_before = dict(ledger.counts)
            with ledger.instrument():
                inputs = freeze_inputs(resolved, result, out / "freeze", ledger)
            freeze_counts = {key: ledger.counts[key] - freeze_before[key] for key in freeze_before}
            _require(
                freeze_counts["checkpoint_file_opens"] == 6
                and freeze_counts["checkpoint_read_calls"] == 6
                and freeze_counts["checkpoint_loads"] == 1
                and freeze_counts["checkpoint_bytes_reserved"] == 51_788_102
                and freeze_counts["checkpoint_bytes_read"] == 51_788_102,
                "input-freeze checkpoint accounting differs",
            )
            _require(
                all(
                    value == 0
                    for key, value in freeze_counts.items()
                    if key
                    not in {
                        "checkpoint_file_opens",
                        "checkpoint_read_calls",
                        "checkpoint_loads",
                        "checkpoint_bytes_reserved",
                        "checkpoint_bytes_read",
                    }
                ),
                "input freeze performed undeclared numerical work",
            )
            input_bytes = (out / "freeze/inputs.json").read_bytes()
            _require(json.loads(input_bytes) == inputs, "input-freeze saved result differs")
            with (out / "inputs.json").open("xb") as stream:
                stream.write(input_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            physical = ledger.finish("PASS")
            ledger_finished = True
            _require(
                all(
                    physical["counters"][key]
                    == result["physical_counters"][key] + freeze_counts[key]
                    for key in physical["counters"]
                ),
                "capture plus input-freeze ledger differs",
            )
            # Deliberately enumerate metadata only. Never hash copied checkpoints
            # into the controller's generic artifacts inventory.
            metadata = [
                out / "physical-events.jsonl",
                out / "physical-report.json",
                out / "capture/capture-events.jsonl",
                out / "capture/capture.json",
            ]
            metadata += [
                out / "namespaces/events.jsonl",
                out / "namespaces/namespace-materialization.json",
                out / "namespaces/resolved-namespaces-intent.json",
                out / "resolved-intent.json",
                out / "inputs.json",
                out / "freeze/inputs.json",
                Path(inputs["e0"]["path"]),
                Path(inputs["config_path"]),
            ]
            _require(len(set(metadata)) == len(metadata), "duplicate metadata output")
            for path in metadata:
                _require(
                    path.is_relative_to(out) and path.suffix in {".json", ".jsonl", ".yaml"},
                    "metadata manifest must never hash checkpoint payloads",
                )
            artifacts = [
                {
                    "path": str(path.relative_to(out)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for path in metadata
            ]
            _write_json(
                out / "report.json",
                {
                    "schema_version": 1,
                    "study_id": STUDY_ID,
                    "stage_id": "capture",
                    "status": "PASS",
                    "kind": "checkpoint_byte_capture",
                    "counters": physical["counters"],
                    "artifacts": artifacts,
                    "checkpoint_snapshots": result["checkpoint_snapshots"],
                    "source_agents": result["source_agents"],
                    "capture_counters": result["capture_counters"],
                    "byte_capture_counters": result["physical_counters"],
                    "input_freeze_counters": freeze_counts,
                    "checkpoint_hash_passes_completed": 11,
                    "checkpoint_hash_bytes": 86_308_029,
                    "resolved_intent_path": "resolved-intent.json",
                    "inputs_path": "inputs.json",
                    "source_revision": result["source_revision"],
                    "retry_authorized": False,
                    "known_digest_policy": result["known_digest_policy"],
                    "intent_sha256": intent_sha256,
                    "namespace_materialization": namespace_receipt,
                    "metadata_counters": namespace_receipt["counters"],
                },
            )
            _directory_sync(out)
        except BaseException as exc:
            if not ledger_finished:
                ledger.finish("INVALID_STOP", f"{type(exc).__name__}: {exc}")
            _write_json(
                out / "failure.json",
                {
                    "schema_version": 1,
                    "study_id": STUDY_ID,
                    "stage_id": "capture",
                    "status": "INVALID_STOP",
                    "error": f"{type(exc).__name__}: {exc}",
                    "retry_authorized": False,
                },
            )
            raise


if __name__ == "__main__":
    main()
