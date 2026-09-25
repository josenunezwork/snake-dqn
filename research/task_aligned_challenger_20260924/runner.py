"""Create-only admission of NEW bridge qualification; never resume a stage."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.task_aligned_challenger_20260924.admission import (
    authenticate_source_closure,
    validate_counter_schema,
    validate_remaining_declaration,
)
from research.task_aligned_challenger_20260924.capture import capture_spec

STUDY = "task-aligned-bridge-qualification-20260924"
STAGE_CAPS = {
    "heartbeat": 60,
    "shakedown": 3600,
    "watch": 600,
    "play": 600,
    "audit": 900,
}
SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".md"}


def digest(path: Path) -> str:
    """Hash bytes without deserializing model payloads."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> dict[str, Any]:
    """Read a JSON object, rejecting nonfinite JSON constants."""

    def reject(value: str) -> None:
        raise ValueError(f"nonfinite JSON: {value}")

    value = json.loads(path.read_text(), parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def durable(path: Path, value: dict[str, Any]) -> None:
    """Create a receipt exactly once, fsync its content and directory."""
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def now() -> str:
    """Return an aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def timestamp(value: str) -> datetime:
    """Require an explicit timezone in authority timestamps."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("naive authority timestamp")
    return parsed


def require(condition: bool, message: str) -> None:
    """Do not let Python optimization disable admission checks."""
    if not condition:
        raise RuntimeError(message)


def check_sources(intent: dict[str, Any]) -> None:
    """Authenticate source/config only; checkpoint access belongs to admitted children."""
    authenticate_source_closure(intent)


def validate_intent(intent: dict[str, Any]) -> None:
    """Reject any plan except the new finite, zero-recovery qualification."""
    require(intent["schema_version"] == 1 and intent["admitted"] is True, "not admitted")
    require(intent["study_id"] == STUDY, "study identity")
    require(intent["device"] == "cpu", "bridge qualification is CPU-only")
    require(intent["recovery_seconds"] == 0, "no recovery")
    require(intent["handoff_seconds"] == 120, "separate handoff reserve")
    require(intent["elapsed_window_seconds"] == 7200, "two-hour elapsed window")
    require(list(STAGE_CAPS) == [stage["id"] for stage in intent["stages"]], "five stages")
    validate_counter_schema(intent)
    validate_remaining_declaration(intent["remaining_qualification"])
    require(intent.get("attempt_id") == "admission-v4", "new remaining-qualification attempt only")
    auth_binding = intent["remaining_qualification"]["authorization"]
    require(isinstance(auth_binding, dict), "explicit new approval must replace placeholder")
    auth_path = Path(auth_binding["path"])
    require(
        auth_path.is_absolute()
        and not auth_path.is_symlink()
        and auth_path.stat().st_size <= 1024**2,
        "bounded approval metadata",
    )
    auth = read(auth_path)
    require(digest(auth_path) == auth_binding["sha256"], "approval identity")
    require(
        auth.get("status") == "EXPLICIT_USER_AUTHORIZED_REMAINING_BRIDGE_QUALIFICATION"
        and auth.get("attempt_id") == "admission-v4"
        and auth.get("plan_sha256") == intent["preparation_plan_sha256"]
        and auth.get("one_new_attempt_only") is True
        and auth.get("further_automatic_retry_authorized") is False,
        "exact unused remaining qualification approval",
    )

    counters = intent["counter_keys"]
    require(isinstance(counters, list) and len(counters) == len(set(counters)), "counter keys")
    require("optimizer_updates" in counters, "missing forbidden-learning counter")
    for stage in intent["stages"]:
        require(stage["cap_seconds"] == STAGE_CAPS[stage["id"]], "fixed stage cap")
        require(stage.get("device", "cpu") == "cpu", "stage device")
        require(set(stage["counter_caps"]) == set(counters), "complete physical caps")
        require(stage["counter_caps"]["optimizer_updates"] == 0, "zero training")
        for cap in stage["counter_caps"].values():
            require(type(cap) is int and cap >= 0, "invalid counter cap")
        require(bool(stage["argv"]) and all(isinstance(x, str) for x in stage["argv"]), "argv")
        script = (
            "remaining_qualification"
            if stage["id"] == "heartbeat"
            else "audit" if stage["id"] == "audit" else "qualify"
        )
        expected_argv = [
            intent["python"],
            *(["-I"] if stage["id"] == "heartbeat" else []),
            str(
                Path(intent["repo"])
                / "research/task_aligned_challenger_20260924"
                / (script + ".py")
            ),
            "--intent",
            "{intent}",
            "--root",
            "{root}",
            "--out",
            "{out}",
            "--heartbeat",
            "{heartbeat}",
            "--stage-id",
            "{stage_id}",
        ]
        require(stage["argv"] == expected_argv, "canonical isolated stage command")

    require(sum(STAGE_CAPS.values()) + 120 <= 7200, "full reservation")
    frozen = timestamp(intent["frozen_utc"])
    deadline = timestamp(intent["deadline"])
    require(frozen <= datetime.now(timezone.utc), "future freeze")
    require((deadline - frozen).total_seconds() == 7200, "new prospective deadline")
    closure = intent["source_sha256"]
    require(str(Path(__file__).resolve()) in closure, "runner not bound")
    require(intent["supervisor_source"] in closure, "supervisor not bound")
    require(
        str(Path(intent["repo"]) / "src/scripts/pqn_correctness_diagnostic.py") in closure,
        "monitor not bound",
    )
    capture = capture_spec()  # Readless canonical declaration; no checkpoint access.
    candidates = [source for source in capture["sources"] if source["name"] == "candidate"]
    require(
        len(candidates) == 1
        and capture["role_order"].count("candidate") == 1
        and capture["role_order"][-1] == "candidate",
        "one canonical nominated candidate role",
    )
    candidate_sha256 = candidates[0]["expected_sha256"]
    require(
        isinstance(candidate_sha256, str)
        and re.fullmatch(r"[0-9a-f]{64}", candidate_sha256) is not None,
        "canonical candidate identity must be 64 lowercase hexadecimal characters",
    )
    require(intent["capture"] == capture, "canonical capture declaration differs")
    require(
        isinstance(intent["candidate_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", intent["candidate_sha256"]) is not None
        and intent["candidate_sha256"] == candidate_sha256,
        "original nominated candidate only",
    )
    require(
        intent["producer"]["candidate"]
        == {"path": candidates[0]["path"], "sha256": candidate_sha256},
        "producer candidate must match the canonical capture role",
    )
    require(intent["qualification_only"] is True, "not strict challenge or promotion")
    require(intent["prior_continuation_closed"] is True, "active continuation has priority")
    require(
        isinstance(intent["independent_review_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", intent["independent_review_sha256"]) is not None,
        "implementation review identity",
    )


def check_remaining(intent: dict[str, Any], index: int) -> float:
    """Reserve every remaining stage, including audit, plus handoff."""
    needed = sum(s["cap_seconds"] for s in intent["stages"][index:]) + 120
    require(
        (timestamp(intent["deadline"]) - datetime.now(timezone.utc)).total_seconds() >= needed,
        "remaining caps and handoff do not fit",
    )
    return needed


def report_ok(path: Path, intent: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    """Validate complete physical counters and fixed output identity."""
    report = read(path)
    require(
        report["schema_version"] == 1
        and report["study_id"] == STUDY
        and report["stage_id"] == stage["id"]
        and report["status"] == "PASS",
        "stage report identity/status",
    )
    require(set(report["counters"]) == set(intent["counter_keys"]), "report counter closure")
    for key, cap in stage["counter_caps"].items():
        count = report["counters"][key]
        require(type(count) is int and 0 <= count <= cap, f"counter violation: {key}")
    for key, expected in stage.get("expected_report_fields", {}).items():
        require(report.get(key) == expected, f"required report field: {key}")
    require(report["counters"]["optimizer_updates"] == 0, "forbidden learning")
    return report


def load_supervisor(path: Path) -> Any:
    """Load reviewed helpers only; never invoke an old supervisor's main."""
    spec = importlib.util.spec_from_file_location("bridge_qualification_supervisor_helpers", path)
    require(spec is not None and spec.loader is not None, "supervisor import specification")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(intent_path: Path, root: Path) -> None:
    """Admit the ordered plan once and stop on the first uncertainty."""
    intent_path = intent_path.resolve()
    payload = intent_path.read_bytes()
    intent_hash = hashlib.sha256(payload).hexdigest()
    intent = json.loads(payload)
    validate_intent(intent)
    require(root == Path(intent["output_root"]).resolve(), "root differs from frozen intent")
    check_sources(intent)
    root.mkdir(parents=False, exist_ok=False)
    require(digest(intent_path) == intent_hash, "intent changed before root creation")
    durable(
        root / "started.json",
        {
            "study_id": intent["study_id"],
            "utc": now(),
            "intent_sha256": intent_hash,
            "pid": os.getpid(),
        },
    )
    try:
        supervisor = load_supervisor(Path(intent["supervisor_source"]))
        environment = os.environ.copy()
        environment.update(supervisor.capacity_environment(2))
        environment["SNAKE_DQN_DEVICE"] = intent["device"]
        environment["PYTHONPATH"] = intent["repo"]
        os.environ.update(supervisor.capacity_environment(2))
        supervisor.capacity_preflight(9.6)
        monitor, _ = supervisor.load_monitor(Path(intent["repo"]))
        limits = {
            "rss_bytes": 8 * 1024**3,
            "available_bytes": math.ceil(9.6 * 1024**3),
            "mps_driver_bytes": 24 * 1024**3,
            "no_heartbeat_seconds": 20.0,
            "term_grace_seconds": 5.0,
            "poll_seconds": 0.2,
        }
        totals = {key: 0 for key in intent["counter_keys"]}
        prior = {}
        for index, stage in enumerate(intent["stages"]):
            check_sources(intent)
            require(digest(intent_path) == intent_hash, "intent drift")
            for path, expected in prior.items():
                require(digest(Path(path)) == expected, f"completed output drift: {path}")
            needed = check_remaining(intent, index)
            directory = root / stage["id"]
            directory.mkdir(exist_ok=False)
            out = directory / "output"
            out.mkdir(exist_ok=False)
            values = {
                "root": str(root),
                "out": str(out),
                "intent": str(intent_path),
                "heartbeat": str(out / "heartbeat.json"),
                "stage_id": stage["id"],
            }
            command = [item.format_map(values) for item in stage["argv"]]
            child_environment = environment.copy()
            child_environment["SNAKE_DQN_DEVICE"] = stage.get("device", intent["device"])
            require(
                len(command) >= 2
                and command[0] == intent["python"]
                and (
                    command[2] if stage["id"] == "heartbeat" and command[1] == "-I" else command[1]
                )
                in intent["source_sha256"],
                "unbound stage entrypoint",
            )
            durable(
                directory / "started.json",
                {
                    "schema_version": 1,
                    "stage_id": stage["id"],
                    "utc": now(),
                    "intent_sha256": intent_hash,
                    "argv": command,
                    "cap_seconds": stage["cap_seconds"],
                    "remaining_required_seconds": needed,
                    "device": child_environment["SNAKE_DQN_DEVICE"],
                },
            )
            handles = []
            child = None
            result = None
            hardware = None
            try:
                handles = supervisor.acquire_all_slots()
                check_remaining(intent, index)
                check_sources(intent)
                require(digest(intent_path) == intent_hash, "intent drift after lock")
                for path, expected in prior.items():
                    require(digest(Path(path)) == expected, f"post-lock output drift: {path}")
                hardware = supervisor.capacity_preflight(9.6)
                check_remaining(intent, index)
                durable(directory / "admitted.json", {"utc": now(), "hardware": hardware})
                with (directory / "child.log").open("x") as log:
                    child = subprocess.Popen(
                        command,
                        cwd=intent["repo"],
                        env=child_environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    result = monitor._monitor_process(
                        child,
                        limits,
                        wall_seconds=stage["cap_seconds"],
                        heartbeat_path=out / "heartbeat.json",
                        now=time.monotonic,
                        sleep=time.sleep,
                        process_factory=monitor.psutil.Process,
                    )
                    result["observed_returncode"] = child.poll()
            except BaseException as exc:
                result = {
                    "cause": "harness_error",
                    "confirmed_exit": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                if child is not None and child.poll() is None:
                    termination = monitor.stop_process(child, 5.0, diagnostics=[])
                    result = result or {"cause": "unconfirmed_exit", "confirmed_exit": False}
                    result["finally_termination"] = termination
                if handles:
                    supervisor.close_slots(handles)
            durable(
                directory / "supervisor.json",
                {"result": result, "limits": limits, "hardware": hardware, "utc": now()},
            )
            require(
                result is not None
                and result.get("cause") is None
                and result.get("confirmed_exit") is True
                and result.get("termination") == "natural_exit"
                and result.get("observed_returncode") == 0,
                "failed or ambiguous child",
            )
            require(result["elapsed_seconds"] <= stage["cap_seconds"], "stage cap exceeded")
            check_sources(intent)
            require(digest(intent_path) == intent_hash, "intent drift after child")
            for path, expected in prior.items():
                require(digest(Path(path)) == expected, f"prior output drift after child: {path}")
            report_path = out / "report.json"
            report = report_ok(report_path, intent, stage)
            artifacts = {}
            for artifact in report["artifacts"]:
                path = (out / artifact["path"]).resolve()
                require(path.is_relative_to(out.resolve()), "artifact outside stage output")
                require(
                    path.suffix in {".json", ".jsonl", ".txt", ".md", ".yaml", ".yml"},
                    "controller only authenticates small saved metadata",
                )
                require(
                    path.is_file() and path.stat().st_size <= 32 * 1024**2,
                    "metadata artifact bound",
                )
                require(digest(path) == artifact["sha256"], "artifact drift")
                artifacts[str(path)] = artifact["sha256"]
            for key in intent["counter_keys"]:
                totals[key] += report["counters"][key]
            complete = {
                "schema_version": 1,
                "stage_id": stage["id"],
                "utc": now(),
                "intent_sha256": intent_hash,
                "report_sha256": digest(report_path),
                "supervisor_sha256": digest(directory / "supervisor.json"),
                "artifacts": artifacts,
                "counters": report["counters"],
            }
            durable(directory / "completed.json", complete)
            prior[str(report_path)] = complete["report_sha256"]
            prior.update(artifacts)
            for name in ("started.json", "admitted.json", "supervisor.json", "completed.json"):
                prior[str(directory / name)] = digest(directory / name)
        for path, expected in prior.items():
            require(digest(Path(path)) == expected, f"final output drift: {path}")
        require(
            (timestamp(intent["deadline"]) - datetime.now(timezone.utc)).total_seconds() >= 120,
            "handoff reserve exhausted",
        )
        durable(
            root / "completed.json",
            {
                "status": "QUALIFIED_PENDING_ROOT_CLOSEOUT",
                "utc": now(),
                "intent_sha256": intent_hash,
                "counters": totals,
                "audit_report_sha256": digest(root / "audit/output/report.json"),
            },
        )
    except BaseException as exc:
        durable(
            root / "failure.json",
            {
                "status": "INVALID_STOP",
                "utc": now(),
                "error": f"{type(exc).__name__}: {exc}",
                "retry_authorized": False,
            },
        )
        raise


def main() -> None:
    """Parse the explicit new intent and new evidence root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.intent, args.root.resolve())


if __name__ == "__main__":
    main()
