"""Fresh observation followed by the unchanged served panel, without manual receipt reuse."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from research.bl_paced_identity.record import export_json, read_export
from research.bl_served_search.served_tick_probe import (
    W0_MANIFEST_ID,
    W1_K1_MANIFEST_ID,
    source_binding,
)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).with_name("DESKTOP_APP_REGISTRY_20261030.json")
LAUNCHER = Path(__file__).with_name("run_tick_probe.sh")


def main(argv: list[str] | None = None) -> int:
    """Stop at the first refusal; never retry, reclassify, or select timing cells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "control", "contention"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ordinary-desktop-use",
        action="store_true",
        help=(
            "Operator declaration: admitted GUI apps are used only for ordinary mail, browsing, "
            "and remote-chat UI; no deliberate in-process compute or local supervision."
        ),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not args.check and not args.ordinary_desktop_use:
        parser.error("read --help and confirm actual permitted GUI use with --ordinary-desktop-use")
    # A receipt from a different commit/worktree is deliberately never reused.
    binding = source_binding()
    output = args.output.resolve()
    selected = W1_K1_MANIFEST_ID if args.mode == "contention" else W0_MANIFEST_ID
    common = [str(LAUNCHER), "--desktop-app-registry", str(REGISTRY)]
    if args.check:
        return subprocess.run([*common, "--manifest-id", selected, "--check"], cwd=ROOT).returncode
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    export_json(
        output / "operator-intent.json",
        {
            "mode": args.mode,
            "source": binding,
            "ordinary_desktop_use_declared": True,
            "registry": str(REGISTRY),
            "scope": "fresh observation then requested exposure; first refusal stops; no retries",
        },
    )
    steps = [
        [*common, "--host-only-seconds", "120", "--output", str(output / "host-observation")],
    ]
    observation = output / "host-observation" / "observation.json"
    for manifest_id in (
        [W0_MANIFEST_ID, W1_K1_MANIFEST_ID] if args.mode == "smoke" else [selected]
    ):
        steps.append(
            [
                *common,
                "--manifest-id",
                manifest_id,
                "--desktop-observation-receipt",
                str(observation),
                *(["--pipeline-smoke"] if args.mode == "smoke" else []),
                "--output",
                str(output / manifest_id),
            ]
        )
    returncode = 0
    completed = []
    for command in steps:
        print(json.dumps({"starting": command}), flush=True)
        # Read-only check is intentionally repeated immediately before exposure.
        # Parent wrapper only waits while the monitor samples the actual workload.
        returncode = subprocess.run(command, cwd=ROOT).returncode
        completed.append({"argv": command, "returncode": returncode})
        if returncode:
            break
    receipt = {
        "status": "COMPLETE" if returncode == 0 else "REFUSED_OR_INVALID",
        "mode": args.mode,
        "elapsed_seconds": time.monotonic() - started,
        "steps": completed,
        "source_unchanged": source_binding() == binding,
        "scope": "SMOKE_NOT_TIMING" if args.mode == "smoke" else "engineering timing only",
    }
    if returncode and (output / "host-observation" / "host.json.complete").exists():
        host = read_export(output / "host-observation" / "host.json")
        last = (host.get("cpu_samples") or [{}])[-1]
        receipt["host_diagnostic"] = {
            "status": host.get("status"),
            "reason": host.get("reason"),
            "last_background_cpu_percent": last.get("background_cpu_percent"),
            "largest_last_interval_processes": [
                {key: row.get(key) for key in ("pid", "command", "kind", "cpu_percent")}
                for row in sorted(
                    last.get("processes", []), key=lambda row: row["cpu_percent"], reverse=True
                )[:5]
            ],
        }
    if returncode == 0 and args.mode == "smoke":
        for manifest_id in (W0_MANIFEST_ID, W1_K1_MANIFEST_ID):
            report = read_export(output / manifest_id / "smoke.json")
            if report.get("status") != "SMOKE_OK_NOT_TIMING":
                raise ValueError("pipeline smoke receipt differs")
    export_json(output / "operator-receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    return returncode


if __name__ == "__main__":
    sys.exit(main())
