"""Freeze one reviewed bridge-qualification plan after the active learner closes.

This module is stdlib-only. It never reads checkpoint payloads, imports the
simulator/model stack, runs fixtures, or launches a child. The complete plan is
assembled and reviewed separately; missing physical caps are not guessed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.task_aligned_challenger_20260924.admission import (
    authenticate_source_closure,
    validate_counter_schema,
    validate_remaining_declaration,
)

STUDY = "task-aligned-bridge-qualification-20260924"
STAGES = {
    "heartbeat": 60,
    "shakedown": 3600,
    "watch": 600,
    "play": 600,
    "audit": 900,
}


def read(path: Path) -> tuple[dict, str]:
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("oversized preparation JSON")
    payload = path.read_bytes()
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("preparation JSON must be an object")
    return value, hashlib.sha256(payload).hexdigest()


def write(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare(
    plan_path: Path, review_path: Path, campaign_path: Path, out: Path, authorization_path: Path
) -> None:
    plan, plan_sha = read(plan_path)
    review, review_sha = read(review_path)
    campaign, campaign_sha = read(campaign_path)
    if "active_numeric" not in campaign or campaign["active_numeric"] is not None:
        raise ValueError("active research has priority; do not admit a second controller")
    if review.get("status") != "PASS" or review.get("plan_sha256") != plan_sha:
        raise ValueError("exact complete plan lacks independent implementation review")
    if plan["study_id"] != STUDY or plan["admitted"] is not False:
        raise ValueError("expected this study's unadmitted plan")
    if plan["qualification_only"] is not True or plan["recovery_seconds"] != 0:
        raise ValueError("qualification only, zero recovery")
    if {s["id"]: s["cap_seconds"] for s in plan["stages"]} != STAGES:
        raise ValueError("wrong finite qualification stage caps")
    if [s["id"] for s in plan["stages"]] != list(STAGES):
        raise ValueError("wrong qualification order")
    validate_counter_schema(plan)
    validate_remaining_declaration(plan["remaining_qualification"])
    if plan.get("attempt_id") != "admission-v4":
        raise ValueError("new remaining-qualification attempt only")
    counter_keys = set(plan["counter_keys"])
    for stage in plan["stages"]:
        if set(stage["counter_caps"]) != counter_keys:
            raise ValueError("unresolved physical caps")
        if any(type(v) is not int or v < 0 for v in stage["counter_caps"].values()):
            raise ValueError("invalid physical cap")
        if stage["counter_caps"]["optimizer_updates"] != 0:
            raise ValueError("no learning in bridge qualification")
    if plan["handoff_seconds"] != 120 or plan["elapsed_window_seconds"] != 7200:
        raise ValueError("full five-stage caps plus separate handoff required")
    repo = Path(plan["repo"]).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    if dirty or revision != plan["source_revision"]:
        raise ValueError("E0 requires the exact clean committed isolated evaluator checkout")
    if review.get("source_sha256") != plan["source_sha256"]:
        raise ValueError("review source closure differs from plan")
    authenticate_source_closure(plan)
    # The prior study must have an administrative closed handoff as well as no
    # live numerical admission. A boolean in the new plan alone is insufficient.
    closure, closure_sha = read(Path(plan["prior_continuation_closeout"]["path"]))
    if closure_sha != plan["prior_continuation_closeout"]["sha256"]:
        raise ValueError("prior continuation closeout identity changed")
    binding = plan["prior_continuation_closeout"]
    if binding["study_id"] != "task-aligned-continuation-20260924":
        raise ValueError("wrong prior continuation")
    if not binding["required_fields"] or any(
        key not in closure or closure[key] != expected
        for key, expected in binding["required_fields"].items()
    ):
        raise ValueError("prior administrative closure does not match the reviewed schema")
    if (
        binding["closed_field"] not in binding["required_fields"]
        or binding["required_fields"][binding["closed_field"]] != binding["closed_value"]
    ):
        raise ValueError("closed administrative field/value is not explicitly bound")
    if "CLOSED" not in binding["closed_value"]:
        raise ValueError("explicit closed-window status is required")
    if Path(plan["output_root"]).resolve() != out.resolve() / "run":
        raise ValueError("admission output differs from reviewed plan and captured-input paths")
    auth, auth_sha = read(authorization_path)
    auth_binding = {"path": str(authorization_path.resolve()), "sha256": auth_sha}
    if (
        auth.get("plan_sha256") != plan_sha
        or auth.get("status") != "EXPLICIT_USER_AUTHORIZED_REMAINING_BRIDGE_QUALIFICATION"
        or auth.get("attempt_id") != "admission-v4"
        or auth.get("one_new_attempt_only") is not True
        or auth.get("further_automatic_retry_authorized") is not False
    ):
        raise ValueError("exact new user authorization is missing")
    recovery = campaign.get("task_aligned_bridge_remaining_qualification", {})
    if (
        recovery.get("authorization") != auth_binding
        or recovery.get("numerical_execution_started") is not False
    ):
        raise ValueError("campaign does not authorize this unused recovery")
    frozen = datetime.now(timezone.utc)
    intent = dict(plan)
    intent["remaining_qualification"] = dict(
        plan["remaining_qualification"], authorization=auth_binding
    )
    intent.update(
        admitted=True,
        frozen_utc=frozen.isoformat(),
        deadline=(frozen + timedelta(seconds=7200)).isoformat(),
        prior_continuation_closed=True,
        independent_review_sha256=review_sha,
        preparation_plan_sha256=plan_sha,
        campaign_at_freeze_sha256=campaign_sha,
        output_root=str((out.resolve() / "run")),
    )
    out.mkdir(parents=False, exist_ok=False)
    write(out / "intent.json", intent)
    write(
        out / "freeze.json",
        {
            "study_id": STUDY,
            "frozen_utc": frozen.isoformat(),
            "intent_sha256": hashlib.sha256((out / "intent.json").read_bytes()).hexdigest(),
            "review_sha256": review_sha,
            "source_revision": revision,
            "prior_continuation_closeout_sha256": closure_sha,
            "numerical_execution_started": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.plan, args.review, args.campaign, args.out, args.authorization)


if __name__ == "__main__":
    main()
