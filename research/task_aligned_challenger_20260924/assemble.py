"""Assemble an UNADMITTED source plan after review and prior-study closure.

No checkpoint, historical provenance JSON, fixture, model, or game is opened.
The already captured namespace and checkpoint prefix is inherited explicitly. This does
not create a deadline or start a controller. Independently review its output
before using prepare.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.task_aligned_challenger_20260924.admission import (
    mandatory_sources,
    validate_remaining_declaration,
)
from research.task_aligned_challenger_20260924.capture import CHECKPOINT_SOURCES, capture_spec
from research.task_aligned_challenger_20260924.namespaces import namespace_spec
from research.task_aligned_challenger_20260924.physical import COUNTERS

STUDY = "task-aligned-bridge-qualification-20260924"
STAGES = {
    "heartbeat": 60,
    "shakedown": 3600,
    "watch": 600,
    "play": 600,
    "audit": 900,
}


def digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def profile() -> dict:
    """Declare, without running production code, the reviewed exact live profile."""
    world = dict(
        width=1450,
        height=830,
        segment_size=10,
        wall_thickness=10,
        arena_type="rectangular",
        mechanics_version=2,
        num_snakes=6,
        max_frames=5000,
        initial_food=300,
        max_food=300,
        min_boost_length=5,
        boost_length_cost_frames=3,
        frame_rate=1,
        max_length=150,
        starvation_max_frames=500,
        arena_radius=400,
        arena_center_x=0,
        arena_center_y=0,
        max_capacity=10400,
        kill_scale=0.3,
        death_value=-3.0,
        normalization={"max_frames": 5000.0, "starvation_max": 500.0, "max_length": 150.0},
    )
    semantics = {
        k: v
        for k, v in world.items()
        if k not in {"arena_radius", "arena_center_x", "arena_center_y"}
    }
    semantics["circular_geometry"] = None
    runtime = dict(
        mode="watch",
        training=False,
        respawn=True,
        hero_terminal=True,
        population_floor=False,
        reset_strategy="manual",
    )
    descriptor = dict(
        name="promotion-v2-watch-rect",
        evaluator_version="promotion-v2-evaluator/v1",
        world=world,
        world_digest=digest(semantics),
        runtime=runtime,
        runtime_digest=digest(runtime),
        scored_horizon=5000,
        observation_progress_horizon=5000,
        metric_version="logical-mass/v1",
        anchor_version="scripted-anchor/v1",
        learn=False,
        legacy_diagnostic=False,
    )
    return {"descriptor": descriptor, "digest": digest(descriptor)}


def assemble(
    run_root: Path, prior_closeout: Path, closed_field: str, out: Path, recovery_bindings: Path
) -> None:
    if recovery_bindings.stat().st_size > 1024**2:
        raise ValueError("oversized saved-prefix declaration")
    remaining = json.loads(recovery_bindings.read_bytes())
    validate_remaining_declaration(remaining)
    repo = Path(__file__).resolve().parents[2]
    local = Path(__file__).resolve().parent
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip():
        raise ValueError("commit the reviewed isolated source before assembling E0")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    run_root = run_root.resolve()
    if run_root.exists() or run_root.is_relative_to(repo):
        raise ValueError("require a new external evidence root")
    if prior_closeout.suffix != ".json" or prior_closeout.stat().st_size > 1024**2:
        raise ValueError("require the small named administrative closeout")
    closed_bytes = prior_closeout.read_bytes()
    closed = json.loads(closed_bytes)
    if closed["study_id"] != "task-aligned-continuation-20260924":
        raise ValueError("wrong prior study")
    closed_value = closed[closed_field]
    if not isinstance(closed_value, str) or "CLOSED" not in closed_value:
        raise ValueError("prior administrative window is not explicitly closed")
    required_fields = {"study_id": closed["study_id"], closed_field: closed_value}
    for key in ("schema", "schema_version", "status"):
        if key in closed:
            required_fields[key] = closed[key]
    supervisor = Path(
        "/Users/josenunez/Projects/ml/snake-dqn-artifacts/ongoing-research-20260913/"
        "apex-scaling-h256-diagnostic/supervise.py"
    )
    closure = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in sorted(mandatory_sources(repo, supervisor))
    }
    manifest = {
        str(Path(path).relative_to(repo)): sha
        for path, sha in closure.items()
        if Path(path).is_relative_to(repo)
    }
    capture = capture_spec()
    sources = [
        {"path": row["path"], "sha256": row["expected_sha256"]} for row in CHECKPOINT_SOURCES
    ]
    caps = json.loads((local / "counter-caps.json").read_text())
    python = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"
    stages = []
    for name, seconds in STAGES.items():
        script = (
            "remaining_qualification"
            if name == "heartbeat"
            else ("audit" if name == "audit" else "qualify")
        )
        stages.append(
            {
                "id": name,
                "cap_seconds": seconds,
                "device": "cpu",
                "counter_caps": caps[name],
                "expected_report_fields": {},
                "argv": [
                    python,
                    *(["-I"] if name == "heartbeat" else []),
                    str(local / (script + ".py")),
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
                ],
            }
        )
    result = dict(
        schema_version=1,
        study_id=STUDY,
        admitted=False,
        qualification_only=True,
        recovery_seconds=0,
        handoff_seconds=120,
        elapsed_window_seconds=7200,
        device="cpu",
        repo=str(repo),
        python=python,
        source_revision=revision,
        supervisor_source=str(supervisor),
        source_sha256=closure,
        counter_keys=list(COUNTERS),
        stages=stages,
        capture=capture,
        remaining_qualification=remaining,
        attempt_id="admission-v4",
        output_root=str(run_root),
        candidate_sha256=sources[-1]["sha256"],
        namespace_materialization=namespace_spec(),
        qualification={
            "allowed_checkpoint_paths": [],
            "expected_test_cases": 7,
            "inherited_test_cases": 79,
            "resolved_intent_path": str(run_root / "heartbeat/output/resolved-intent.json"),
            "inputs_path": str(run_root / "heartbeat/output/inputs.json"),
        },
        prior_continuation_closeout={
            "path": str(prior_closeout.resolve()),
            "sha256": hashlib.sha256(closed_bytes).hexdigest(),
            "study_id": closed["study_id"],
            "required_fields": required_fields,
            "closed_field": closed_field,
            "closed_value": closed_value,
        },
        producer={
            "candidate": sources[-1],
            "incumbent": sources[0],
            "checkpoint_pool": sources[:4],
            "config": {
                "path": str(local / "deployment.yaml"),
                "sha256": closure[str(local / "deployment.yaml")],
            },
            "profile": profile(),
            "seed_namespaces": None,
            "seed_provenance": None,
            "serving_plan": None,
            "evaluator_source": {
                "evaluator_sha256": manifest["src/scripts/tournament_eval.py"],
                "source_manifest": manifest,
                "closure_sha256": digest(manifest),
                "git_commit": revision,
            },
        },
    )
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--prior-closeout", type=Path, required=True)
    parser.add_argument("--closed-field", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recovery-bindings", type=Path, required=True)
    args = parser.parse_args()
    assemble(
        args.run_root, args.prior_closeout, args.closed_field, args.out, args.recovery_bindings
    )


if __name__ == "__main__":
    main()
