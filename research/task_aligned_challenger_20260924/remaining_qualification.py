"""Finite metadata carry-forward and seven NEW heartbeat cases, admission-only.

No historical journal, checkpoint payload, namespace generator, or old test runner
is called. Original E0 and successful receipts remain historical evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research.task_aligned_challenger_20260924.heartbeat import StageHeartbeat
from research.task_aligned_challenger_20260924.physical import COUNTERS, PhysicalLedger

STUDY = "task-aligned-bridge-qualification-20260924"
TEST = "tests/test_bridge_heartbeat_contract.py"
ROLES = (
    "previous_intent",
    "closeout",
    "failure_attestation",
    "tail_clarification",
    "persisted_prefix_counters",
    "handoff_started",
    "handoff_admitted",
    "handoff_completed",
    "handoff_supervisor",
    "handoff_report",
    "handoff_physical",
    "fixtures_started",
    "fixtures_admitted",
    "fixtures_completed",
    "fixtures_supervisor",
    "fixtures_report",
    "fixtures_physical",
    "handoff_manifest",
    "handoff_fixtures",
    "fixtures_results",
    "inputs",
    "resolved_intent",
    "e0",
    "config",
)
MAX_BYTES = 1024**2
SOURCE_CHANGES = {
    "research/task_aligned_challenger_20260924/" + name
    for name in (
        "admission.py",
        "assemble.py",
        "prepare.py",
        "runner.py",
        "qualify.py",
        "public_artifacts.py",
        "saved_prefix.py",
        "audit.py",
        "heartbeat.py",
        "remaining_qualification.py",
        "protocol.md",
        "remaining-contract.md",
        "audit-contract.md",
        "counter-caps.json",
    )
} | {"tests/test_bridge_heartbeat_contract.py", "pytest.ini"}


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError("remaining qualification: " + message)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path: Path, expected: str | None = None, max_bytes: int = MAX_BYTES) -> tuple[Any, bytes]:
    require(not path.is_symlink() and path.is_absolute(), "absolute nonsymlink metadata required")
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    require(len(raw) <= max_bytes, "metadata byte cap")
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, "metadata identity differs")
    return (json.loads(raw) if path.suffix == ".json" else raw.decode()), raw


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_binding(binding: dict) -> None:
    require(binding.get("schema_version") == "remaining-qualification/v1", "version")
    require(
        binding.get("authorization") is None or isinstance(binding["authorization"], dict),
        "authorization placeholder",
    )
    require(binding.get("carried_stages") == ["handoff", "fixtures"], "only completed stages")
    require(binding.get("retired_shakedown_indices") == [0, 1], "retired worlds")
    require(binding.get("shakedown_seed_indices") == [2, 3], "fixed new shakedown indices")
    require(binding.get("serving_seed_indices") == {"watch": 2, "play": 3}, "shared serving worlds")
    require(binding.get("coverage") == "shared-world-interface-qualification", "honest coverage")
    require(binding.get("retry_authorized") is False, "no retry")
    inv = binding["inventory"]
    require(set(inv) == set(ROLES), "exact named metadata inventory")
    base = Path(inv["previous_intent"]["path"]).parent
    require(
        str(base).endswith("/task-aligned-bridge-qualification-20260924/admission-v3"),
        "fixed previous admission",
    )
    expected_paths = {
        "previous_intent": "intent.json",
        "closeout": "closeout.json",
        "failure_attestation": "failure-attestation.json",
        "tail_clarification": "failure-tail-note.md",
        "persisted_prefix_counters": "persisted-prefix-counters.json",
        "handoff_manifest": "run/handoff/output/handoff.json",
        "handoff_fixtures": "run/handoff/output/handoff-fixtures.json",
        "fixtures_results": "run/fixtures/output/synthetic-results.json",
        "inputs": "run/handoff/output/inputs.json",
        "resolved_intent": "run/handoff/output/resolved-intent.json",
        "e0": "run/handoff/output/prefix/e0.json",
        "config": "run/handoff/output/prefix/config.yaml",
    }
    for stage in ("handoff", "fixtures"):
        for kind in ("started", "admitted", "completed", "supervisor"):
            expected_paths[stage + "_" + kind] = f"run/{stage}/{kind}.json"
        expected_paths[stage + "_report"] = f"run/{stage}/output/report.json"
        expected_paths[stage + "_physical"] = f"run/{stage}/output/physical-report.json"
    total = 0
    for role, row in inv.items():
        path = Path(row["path"])
        require(path == base / expected_paths[role], "exact historical metadata path")
        suffix = ".yaml" if role == "config" else ".md" if role == "tail_clarification" else ".json"
        require(
            path.is_absolute() and path.suffix == suffix and ".." not in path.parts,
            "metadata path type",
        )
        require(re.fullmatch("[0-9a-f]{64}", row["sha256"]) is not None, "metadata SHA")
        require(
            type(row["size_bytes"]) is int and 0 < row["size_bytes"] <= MAX_BYTES,
            "exact finite metadata size",
        )
        total += row["size_bytes"]
    require(
        binding["metadata_caps"]
        == {
            "files": len(ROLES),
            "per_file_bytes": MAX_BYTES,
            "total_bytes": total,
            "max_read_bytes": total + len(ROLES),
        },
        "exact metadata allowance",
    )


def _success(records: dict, stage: str, intent_sha: str, inv: dict) -> None:
    done, report = records[stage + "_completed"], records[stage + "_report"]
    require(
        done["stage_id"] == stage and done["intent_sha256"] == intent_sha,
        "inherited stage identity",
    )
    require(report["status"] == "PASS" and report["stage_id"] == stage, "inherited stage not PASS")
    require(done["report_sha256"] == inv[stage + "_report"]["sha256"], "inherited report link")
    require(
        done["supervisor_sha256"] == inv[stage + "_supervisor"]["sha256"],
        "inherited supervisor link",
    )
    result = records[stage + "_supervisor"]["result"]
    require(
        result.get("cause") is None
        and result.get("confirmed_exit") is True
        and result.get("termination") == "natural_exit"
        and result.get("observed_returncode") == 0,
        "inherited natural exit",
    )
    expected = {
        str(Path(inv[stage + "_report"]["path"]).parent / a["path"]): a["sha256"]
        for a in report["artifacts"]
    }
    require(done["artifacts"] == expected, "inherited manifest agreement")
    require(
        done["counters"] == report["counters"] == records[stage + "_physical"]["counters"],
        "inherited counter agreement",
    )
    require(records[stage + "_physical"]["status"] == "PASS", "inherited physical status")
    for role, entry in inv.items():
        if entry["path"] in expected:
            require(
                expected[entry["path"]] == entry["sha256"], "selected inherited artifact differs"
            )


def carry_forward(intent: dict, out: Path) -> dict:
    """Read each of the 24 frozen metadata records once, copy exactly those bytes."""
    binding = intent["remaining_qualification"]
    validate_binding(binding)
    inv = binding["inventory"]
    destination = out / "carried"
    destination.mkdir(exist_ok=False)
    records, copied = {}, {}
    for role in ROLES:
        entry = inv[role]
        value, raw = read(Path(entry["path"]), entry["sha256"], entry["size_bytes"])
        require(len(raw) == entry["size_bytes"], "metadata size drift")
        target = destination / (role + Path(entry["path"]).suffix)
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        records[role] = value
        copied[role] = {
            "source_path": entry["path"],
            "path": str(target),
            "sha256": entry["sha256"],
            "size_bytes": len(raw),
        }
    prior = records["previous_intent"]
    require(
        prior["attempt_id"] == "admission-v3" and prior["admitted"] is True, "historical admission"
    )
    old_sources = {
        str(Path(p).relative_to(prior["repo"])) if Path(p).is_relative_to(prior["repo"]) else p: h
        for p, h in prior["source_sha256"].items()
    }
    new_sources = {
        str(Path(p).relative_to(intent["repo"])) if Path(p).is_relative_to(intent["repo"]) else p: h
        for p, h in intent["source_sha256"].items()
    }
    changed = {
        p
        for p in old_sources.keys() | new_sources.keys()
        if old_sources.get(p) != new_sources.get(p)
    }
    require(
        changed <= SOURCE_CHANGES, "previously qualified model/fixture/production source changed"
    )
    closeout = records["closeout"]
    require(
        closeout["window_status"] == "CLOSED"
        and closeout["completed_stages"] == ["handoff", "fixtures"]
        and closeout["failed_stage"] == "shakedown"
        and closeout["qualification_passed"] is False,
        "historical closure",
    )
    require(
        closeout["intent"]
        == {"path": inv["previous_intent"]["path"], "sha256": inv["previous_intent"]["sha256"]},
        "closeout intent binding",
    )
    for stage in ("handoff", "fixtures"):
        _success(records, stage, inv["previous_intent"]["sha256"], inv)
    require(
        records["handoff_report"]["synthetic_case_count"] == 4
        and records["fixtures_results"]["collected"] == 75
        and records["fixtures_results"]["status"] == "PASS",
        "79 completed cases retained",
    )
    # Compare the two unmaterialized templates first; only execution/config paths change.
    old_template, new_template = copy.deepcopy(prior["producer"]), copy.deepcopy(intent["producer"])
    for template in (old_template, new_template):
        template.pop("evaluator_source")
        template["config"].pop("path")
    require(old_template == new_template, "science/template drift")
    producer = copy.deepcopy(records["resolved_intent"]["producer"])
    original_inputs = records["inputs"]
    require(original_inputs["producer_sha256"] == digest(producer), "inherited resolved producer")
    require(
        original_inputs["config_path"] == inv["config"]["path"]
        and original_inputs["e0"]["path"] == inv["e0"]["path"],
        "inherited config/E0 path identity",
    )
    require(
        original_inputs["config_sha256"] == inv["config"]["sha256"]
        and original_inputs["e0"]["sha256"] == inv["e0"]["sha256"],
        "copied config/E0 identities",
    )
    producer["evaluator_source"] = copy.deepcopy(intent["producer"]["evaluator_source"])
    producer["config"]["path"] = copied["config"]["path"]
    inputs = copy.deepcopy(original_inputs)
    inputs["config_path"] = copied["config"]["path"]
    inputs["e0"]["path"] = copied["e0"]["path"]
    inputs["producer_sha256"] = digest(producer)
    inputs["serving_contract"]["source_closure_sha256"] = producer["evaluator_source"][
        "closure_sha256"
    ]
    resolved = copy.deepcopy(intent)
    resolved["producer"] = producer
    snapshots = records["handoff_manifest"]["checkpoint_snapshots"]
    expected_specs = {s["sha256"]: ["checkpoint", s["snapshot_path"]] for s in snapshots}
    require(
        len(expected_specs) == 5 and inputs["specs"] == expected_specs,
        "five inherited checkpoint paths",
    )
    snapshot_root = (
        Path(inv["previous_intent"]["path"]).parent.parent
        / "admission-v2/run/capture/output/capture"
    )
    for sha, spec in expected_specs.items():
        p = Path(spec[1])
        require(
            re.fullmatch("[0-9a-f]{64}", sha) is not None
            and p == snapshot_root / (sha + ".pth")
            and not p.is_symlink()
            and p.resolve() == p,
            "old captured snapshot boundary",
        )
    write(out / "inputs.json", inputs)
    write(out / "resolved-intent.json", resolved)
    result = {
        "schema_version": "remaining-qualification-carry/v1",
        "status": "PASS",
        "inventory": copied,
        "inherited_stages": ["handoff", "fixtures"],
        "inherited_counters": {
            s: records[s + "_report"]["counters"] for s in ("handoff", "fixtures")
        },
        "inherited_prefix_counters": records["handoff_report"]["inherited_counters"],
        "failed_shakedown": {
            "status": "INVALID_STOP",
            "exact_counts_known": False,
            "persisted_lower_bounds": records["persisted_prefix_counters"],
            "tail_clarification": copied["tail_clarification"],
        },
        "original_e0": original_inputs["e0"],
        "executable_source": producer["evaluator_source"],
        "source_changes": sorted(changed),
        "checkpoint_snapshots": snapshots,
        "input_rebindings": [
            "e0.path",
            "config_path",
            "producer_sha256",
            "serving_contract.source_closure_sha256",
        ],
        "checkpoint_payload_reauthenticated": False,
        "retry_authorized": False,
        "metadata_counters": {
            "reads": len(ROLES),
            "copies": len(ROLES),
            "bytes": sum(e["size_bytes"] for e in copied.values()),
        },
    }
    write(out / "carry-forward.json", result)
    return result


def consume_carried(intent: dict, root: Path, intent_sha256: str) -> tuple[dict, dict, set[Path]]:
    """Use only new heartbeat outputs; never revisit previous admission files."""
    out = root / "heartbeat/output"
    done, _ = read(root / "heartbeat/completed.json")
    require(
        done["stage_id"] == "heartbeat" and done["intent_sha256"] == intent_sha256,
        "heartbeat receipt identity",
    )
    report, _ = read(out / "report.json", done["report_sha256"])
    require(report["status"] == "PASS" and report["stage_id"] == "heartbeat", "heartbeat not PASS")
    manifest = {str((out / row["path"]).resolve()): row["sha256"] for row in report["artifacts"]}
    require(manifest == done["artifacts"], "heartbeat artifact links")
    values = {}
    for name in ("inputs", "resolved-intent", "carry-forward"):
        path = out / (name + ".json")
        values[name], _ = read(path, manifest[str(path)])
    for key, filename in (
        ("inputs_path", "inputs.json"),
        ("resolved_intent_path", "resolved-intent.json"),
    ):
        require(
            intent["qualification"][key] == str(out / filename), "fixed qualification input path"
        )
    inputs, resolved, carry = values["inputs"], values["resolved-intent"], values["carry-forward"]
    expected = copy.deepcopy(intent)
    expected["producer"] = resolved["producer"]
    require(
        expected == resolved
        and resolved["producer"]["evaluator_source"] == intent["producer"]["evaluator_source"],
        "resolved executable identity",
    )
    require(inputs["producer_sha256"] == digest(resolved["producer"]), "resolved producer digest")
    require(
        inputs["config_path"] == carry["inventory"]["config"]["path"]
        and inputs["e0"]["path"] == carry["inventory"]["e0"]["path"],
        "new metadata paths",
    )
    require(len(inputs["specs"]) == 5, "five snapshots")
    expected_specs = {
        row["sha256"]: ["checkpoint", row["snapshot_path"]] for row in carry["checkpoint_snapshots"]
    }
    require(inputs["specs"] == expected_specs, "inherited snapshot manifest")
    snapshot_root = (
        Path(
            intent["remaining_qualification"]["inventory"]["previous_intent"]["path"]
        ).parent.parent
        / "admission-v2/run/capture/output/capture"
    )
    allowed = set()
    for sha, spec in inputs["specs"].items():
        p = Path(spec[1])
        require(
            re.fullmatch("[0-9a-f]{64}", sha) is not None
            and p == snapshot_root / (sha + ".pth")
            and not p.is_symlink()
            and p.resolve() == p,
            "exact inherited snapshot path",
        )
        allowed.add(p)
    return resolved, inputs, allowed


def pytest_worker(out: Path) -> int:
    """Separate isolated process so test monkeypatches cannot affect live heartbeat."""
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for key in ("PYTEST_PLUGINS", "PYTEST_ADDOPTS"):
        os.environ.pop(key, None)
    import pytest

    caps = {key: 7 if key == "test_cases" else 0 for key in COUNTERS}
    ledger = PhysicalLedger(out, caps, allowed_checkpoints=[])

    class Results:
        collected = 0
        rows: list[dict] = []

        def pytest_collection_finish(self, session: Any) -> None:
            self.collected = len(session.items)
            require(self.collected == 7, "exactly seven new heartbeat cases")

        def pytest_runtest_logstart(self, nodeid: str, location: Any) -> None:
            ledger.charge("test_cases")
            ledger.flush()

        def pytest_runtest_logreport(self, report: Any) -> None:
            self.rows.append(
                {"nodeid": report.nodeid, "when": report.when, "outcome": report.outcome}
            )

    results = Results()
    try:
        code = int(
            pytest.main(
                [
                    "-x",
                    "-q",
                    "--noconftest",
                    "-o",
                    "addopts=",
                    "--import-mode=prepend",
                    "-c",
                    str(REPO / "pytest.ini"),
                    "-p",
                    "no:cacheprovider",
                    "--basetemp",
                    str(out / "pytest-tmp"),
                    str(REPO / TEST),
                ],
                plugins=[results],
            )
        )
        passed = (
            code == 0
            and results.collected == 7
            and len(results.rows) == 21
            and all(row["outcome"] == "passed" for row in results.rows)
        )
        write(
            out / "heartbeat-results.json",
            {
                "status": "PASS" if passed else "FAIL",
                "exit_code": code,
                "collected": results.collected,
                "modules": [TEST],
                "results": results.rows,
            },
        )
        ledger.finish("PASS" if passed else "FAIL")
        return 0 if passed else 1
    except BaseException as exc:
        ledger.finish("FAIL", repr(exc))
        raise


def run_worker(command: list[str], environment: dict[str, str], out: Path) -> dict:
    """Bound the parent+worker RSS omitted by the legacy direct-child monitor."""
    import psutil

    child = None
    start = time.monotonic()
    summary = {
        "subprocess_count": 1,
        "returncode": None,
        "timeout_seconds": 45,
        "timed_out": False,
        "same_process_group": True,
        "rss_limit_bytes": 8 * 1024**3,
        "peak_aggregate_rss_bytes": 0,
        "poll_seconds": 0.2,
        "confirmed_exit": False,
        "termination": None,
    }
    try:
        child = subprocess.Popen(command, env=environment, cwd=REPO)
        own = psutil.Process(os.getpid())
        while True:
            total = own.memory_info().rss
            for process in own.children(recursive=True):
                try:
                    total += process.memory_info().rss
                except psutil.NoSuchProcess:
                    pass  # Exit between enumeration and sampling is not a guard failure.
            summary["peak_aggregate_rss_bytes"] = max(summary["peak_aggregate_rss_bytes"], total)
            require(total <= summary["rss_limit_bytes"], "heartbeat worker aggregate RSS cap")
            code = child.poll()
            observed_elapsed = time.monotonic() - start
            if observed_elapsed > 45:
                summary["timed_out"] = True
                raise TimeoutError("heartbeat worker exceeded 45 seconds")
            if code is not None:
                summary.update(
                    returncode=child.wait(),
                    confirmed_exit=True,
                    termination="natural_exit",
                    elapsed_seconds=observed_elapsed,
                )
                return summary
            time.sleep(0.2)
    except BaseException as exc:
        summary["error"] = repr(exc)
        raise
    finally:
        try:
            if child is not None and child.poll() is None:
                child.terminate()
                summary["termination"] = "terminated"
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    summary["termination"] = "killed"
                    child.wait(timeout=2)
        except BaseException as cleanup_error:
            summary["cleanup_error"] = repr(cleanup_error)
            raise
        finally:
            if child is not None:
                summary["returncode"] = child.poll()
                summary["confirmed_exit"] = child.poll() is not None
            summary.setdefault("elapsed_seconds", time.monotonic() - start)
            write(out / "worker-result.json", summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytest-worker", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    for name in ("intent", "root", "heartbeat"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--stage-id")
    args = parser.parse_args()
    intent, _ = read(args.intent.resolve())
    root, out = args.root.resolve(), args.out.resolve()
    require(
        intent.get("admitted") is True
        and intent.get("attempt_id") == "admission-v4"
        and args.stage_id == "heartbeat",
        "new admission required",
    )
    require(
        root == Path(intent["output_root"])
        and out == root / "heartbeat/output"
        and REPO == Path(intent["repo"]),
        "stage boundary",
    )
    if args.pytest_worker:
        return pytest_worker(out)
    heartbeat = StageHeartbeat(args.heartbeat, "heartbeat")
    try:
        heartbeat.start()
        carry = carry_forward(intent, out)
        environment = os.environ.copy()
        environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        for key in ("PYTEST_PLUGINS", "PYTEST_ADDOPTS", "PYTHONPATH"):
            environment.pop(key, None)
        worker = run_worker(
            [
                intent["python"],
                "-I",
                str(Path(__file__).resolve()),
                "--pytest-worker",
                "--out",
                str(out),
                "--intent",
                str(args.intent.resolve()),
                "--root",
                str(root),
                "--stage-id",
                "heartbeat",
            ],
            environment,
            out,
        )
        code = worker["returncode"]
        require(code == 0, "new heartbeat qualification failed; no retry")
        heartbeat.close()
        physical, _ = read(out / "physical-report.json")
        artifacts = [
            {"path": str(p.relative_to(out)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(out.rglob("*"))
            if p.is_file()
            and "pytest-tmp" not in p.parts
            and p != args.heartbeat
            and p.name != "report.json"
        ]
        write(
            out / "report.json",
            {
                "schema_version": 1,
                "study_id": STUDY,
                "stage_id": "heartbeat",
                "status": "PASS",
                "counters": physical["counters"],
                "artifacts": artifacts,
                "evidence": {
                    "carry": "carry-forward.json",
                    "fixtures": "heartbeat-results.json",
                    "physical_report": "physical-report.json",
                    "physical_events": "physical-events.jsonl",
                },
                "metadata_counters": carry["metadata_counters"],
                "worker": worker,
            },
        )
        return 0
    except BaseException as exc:
        write(
            out / "failure.json",
            {"status": "INVALID_STOP", "error": repr(exc), "retry_authorized": False},
        )
        raise
    finally:
        heartbeat.close(check=False)


if __name__ == "__main__":
    raise SystemExit(main())
