#!/usr/bin/env python3
"""FRP-v2 Stage 0 training driver: 2 arms x 5 seeds, one run at a time (Tier-1, Mac only).

Each run is ``src/scripts/apex_train.py`` with the pre-declared FRP-v2 recipe:

* weights-only resume of the step-0 checkpoint (champion_a5 x 0.25 heads; ``rescale.py``),
  learner contract 61/512/6/3/0.99 checked by the learner on load;
* the arm config (``configs/arm_<A>.yaml``: deployment world, A5's June reward unfloored
  x 0.25, death-length cap 2 (C) or 8 (M), Ape-X epsilon 0.1 ... 0.01 over 5 actors);
* gate-world actors (``--gate-world-spec``): full board, food x1.0, frozen ``dev_screen.POOL``
  opponents that respawn (strict frozen-mix rotation), terminal hero, v8 (lambda 8) on the
  hero with veto-routed exploration, hero-only transitions, H5000 (C) / H10000 (M) episodes
  with non-terminal truncation, world seeds from the fresh training stream
  ``apex-frp-v2-train-v1/seed<k>/actor<i>`` skipping every excluded seed;
* ``--max-replay-ratio 16``, ``--max-learner-updates 60000``, marks saved create-only at
  0 / 15000 / 30000 / 60000 updates (u0 = the loaded step-0 weights, F2 in situ);
* run seed ``2026100500 + k`` in both arms (paired PER / torch / actor streams).

Compute policy: the driver holds 3 shared CPU slot locks (pool 3) for the whole child
lifetime; the child runs 5 actors + learner + buffer at 1 thread each (<= 6 threads); AC
power, lid open and pmset thermal state are checked before start and polled fail-closed
during the run (``supervise.py``: power failure -> immediate cooperative stop; thermal
not-ok for > 5 min -> stop); ``caffeinate`` keeps the Mac awake. Outputs are create-only
under ``<root>/arm-<A>/seed-<k>/`` (attempts: ``.``, ``recovery-1``, ``recovery-2``, ...).

Before a run starts (``preflight``): a ratification for this clean checkout
(``ratify.py``: the exploration filter and the acknowledgements; it also enforces the time
box), the step-0 checkpoint and namespace report re-verified, and the Stage 0 fidelity
verdict PASS (F1-F5 and both hazard checks, read in-process and matched to these inputs and
the ratified filter); the hazard check's wall-time projection must fit the wall cap.

After the child exits the driver verifies: exit code 0, exit cause
``learner_update_budget``, every mark saved and hashing to its sidecar, and the u0 weights
bit-identical to the step-0 checkpoint. ``result.json`` records ``status`` ``ok``,
``guard_stopped`` (the compute guard stopped it: rerun fresh, not a failure) or ``failed``
with the reasons, plus each actor's effective exploration. Attempts live in ``<run>/``,
``<run>/recovery-1``, ...: guard stops rerun automatically; at most one attempt may fail for
any other reason (``run --recovery``); a second such failure is a KILL. ``run-all`` stops at
the first failure.

Usage::

    ./venv/bin/python -m research.frp_v2_20261004.train_driver run-all
    ./venv/bin/python -m research.frp_v2_20261004.train_driver run --arm C --seed 0
    ./venv/bin/python -m research.frp_v2_20261004.train_driver plan      # print the commands
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/train-run/v1"
STOP_FILE = "STOP"
SLOT_TIMEOUT_SECONDS = 600.0
EXPECTED_EXIT_CAUSE = "learner_update_budget"


def gate_world_spec(
    arm: str,
    seed: int,
    exclusions: Mapping[str, Any],
    *,
    purpose: Optional[str] = None,
    domain: str = spec.TRAIN_DOMAIN,
    horizon: Optional[int] = None,
    explore_filter: str = "route",
) -> Dict[str, Any]:
    """The run's gate-world spec (JSON for ``apex_train --gate-world-spec``).

    ``explore_filter`` is the ratified filter (drivers pass it from ``ratify``)."""
    from src.training.gate_world import GateWorldSpec

    built = GateWorldSpec(
        horizon=int(spec.ARM_HORIZON[arm] if horizon is None else horizon),
        pool=spec.pool_paths(),
        seed_domain=domain,
        seed_purpose=spec.train_purpose(seed) if purpose is None else purpose,
        excluded_seeds_path=str(exclusions["path"]),
        excluded_seeds_sha256=str(exclusions["sha256"]),
        roster_width=spec.ROSTER_WIDTH,
        veto=spec.VETO,
        veto_lambda=spec.VETO_LAMBDA,
        explore_through_veto=True,
        profile_digest=spec.PROFILE_DIGEST,
        explore_filter=explore_filter,
    )
    return built.to_dict()


def apex_train_command(
    arm: str,
    seed: int,
    out: Path,
    resume: Path,
    *,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    learning_off_frames: Optional[int] = None,
) -> List[str]:
    """The exact child command (paths inside ``out``)."""
    cmd = [
        str(spec.PYTHON),
        str(spec.REPO / "src" / "scripts" / "apex_train.py"),
        "--config",
        str(spec.ARM_CONFIGS[arm]),
        "--num-actors",
        str(spec.NUM_ACTORS),
        "--resume",
        str(resume),
        "--resume-mode",
        "weights-only",
        "--seed",
        str(spec.run_seed(seed)),
        "--checkpoint-dir",
        str(out / "checkpoints"),
        "--log-dir",
        str(out / "tensorboard"),
        "--save-interval",
        "1000000000",
        "--log-interval",
        str(spec.LOG_INTERVAL),
        "--actor-env-num-snakes",
        str(spec.ROSTER_WIDTH + 1),
        "--actor-board-scale",
        "1.0",
        "--actor-food-multiplier",
        "1.0",
        "--actor-boost-exploration-rate",
        str(spec.BOOST_EXPLORATION),
        "--actor-danger-exploration-rate",
        str(spec.DANGER_EXPLORATION),
        "--gate-world-spec",
        str(out / "gate_world.json"),
        "--stop-file",
        str(out / STOP_FILE),
        "--run-summary-out",
        str(out / "run_summary.json"),
        "--checkpoint-metadata",
        str(out / "checkpoint_metadata.json"),
        "--max-wall-time-seconds",
        str(spec.TRAIN_WALL_CAP_SECONDS),
    ]
    if learning_off_frames is not None:
        cmd += [
            "--learning-off",
            "--max-environment-transitions",
            str(int(learning_off_frames)),
            "--max-learner-updates",
            "1",
        ]
    else:
        cmd += [
            "--max-learner-updates",
            str(int(max_updates)),
            "--max-replay-ratio",
            str(spec.MAX_REPLAY_RATIO),
            "--save-at-updates",
            ",".join(str(int(m)) for m in marks),
        ]
    return cmd


def verify_u0(u0_path: Path, step0_path: Path) -> Dict[str, Any]:
    """F2 in situ: the u0 mark's online and target weights equal the step-0 online weights."""
    import torch

    u0 = torch.load(u0_path, map_location="cpu", weights_only=False)
    step0 = torch.load(step0_path, map_location="cpu", weights_only=False)
    reference = step0["dqn_state_dict"]
    problems = []
    for key in ("dqn_state_dict", "target_dqn_state_dict"):
        weights = u0.get(key) or {}
        if set(weights) != set(reference):
            problems.append(f"{key}: tensor names differ")
            continue
        for name, tensor in reference.items():
            if not torch.equal(weights[name], tensor):
                problems.append(f"{key}.{name} differs from the step-0 checkpoint")
    for key, expected in spec.CONTRACT.items():
        value = u0.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"contract {key}={value!r}")
    if int(u0.get("step_count", -1)) != 0:
        problems.append(f"u0 step_count={u0.get('step_count')!r}")
    return {"identical": not problems, "problems": problems}


def verify_run(
    out: Path, step0_path: Path, marks: Sequence[int], expected_cause: str = EXPECTED_EXIT_CAUSE
) -> Dict[str, Any]:
    """Post-run checks; ``{"ok": bool, "reasons": [...], "marks": {...}, ...}``."""
    reasons: List[str] = []
    summary_path = out / "run_summary.json"
    if not summary_path.is_file():
        return {"ok": False, "reasons": ["run_summary.json missing"], "marks": {}}
    summary = common.read_json(summary_path)
    if summary.get("exit_cause") != expected_cause or not summary.get("completed"):
        reasons.append(
            f"exit cause {summary.get('exit_cause')!r} completed={summary.get('completed')}"
        )
    saved = summary.get("marks_saved") or {}
    marks_out: Dict[str, Any] = {}
    for mark in marks:
        row = saved.get(str(int(mark)))
        if row is None:
            reasons.append(f"mark {mark} not saved")
            continue
        path = Path(row["path"])
        if not path.is_file() or common.sha256_file(path) != row["sha256"]:
            reasons.append(f"mark {mark} does not hash to its recorded sha256")
            continue
        sidecar = Path(f"{path}.sha256")
        if not sidecar.is_file() or sidecar.read_text().split()[0] != row["sha256"]:
            reasons.append(f"mark {mark} sidecar missing or different")
        marks_out[str(int(mark))] = {"path": str(path), "sha256": row["sha256"]}
    u0 = None
    if "0" in marks_out:
        u0 = verify_u0(Path(marks_out["0"]["path"]), step0_path)
        if not u0["identical"]:
            reasons.extend(u0["problems"])
    replay = summary.get("replay") or {}
    ratio = replay.get("replay_ratio")
    if ratio is not None and ratio > spec.MAX_REPLAY_RATIO * 1.0001:
        reasons.append(f"replay ratio {ratio} exceeds the cap {spec.MAX_REPLAY_RATIO}")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "marks": marks_out,
        "u0_check": u0,
        "exit_cause": summary.get("exit_cause"),
        "learner_updates": summary.get("learner_updates"),
        "replay": replay,
        "gate_world_hazard": (summary.get("gate_world") or {}).get("hazard"),
        "exploration_merged": (summary.get("gate_world") or {}).get("exploration"),
        "exploration_by_actor": exploration_by_actor(summary),
    }


def preflight(
    arm: str,
    seed: int,
    out: Path,
    *,
    fidelity_root: Path = spec.FIDELITY_ROOT,
) -> Dict[str, Any]:
    """Inputs every run needs (raises on any problem; no side effects).

    Fail closed on: no valid ratification for this clean checkout (or the time box has
    ended), the step-0 checkpoint or namespace report not verifying, a pool checkpoint
    changing, the Stage 0 fidelity verdict not being PASS (F1-F5 and both hazard checks,
    read in-process from their result files) or not matching these inputs and the ratified
    exploration filter, or the hazard check projecting this arm's run past the wall cap.
    """
    from research.frp_v2_20261004.fidelity import fidelity_problems, verdict_snapshot
    from research.frp_v2_20261004.namespaces import load_namespace_report
    from research.frp_v2_20261004.ratify import load_ratification
    from research.frp_v2_20261004.rescale import load_step0

    if arm not in spec.ARMS or int(seed) not in spec.SEEDS:
        raise ValueError(f"unknown arm/seed {arm}/{seed}")
    if out.exists():
        raise FileExistsError(f"{out} already exists (create-only)")
    ratification = load_ratification()
    step0 = load_step0()
    report = load_namespace_report()
    for path, sha in spec.pool_paths():
        if common.sha256_file(path) != sha:
            raise ValueError(f"pool checkpoint {path} does not match its pinned sha256")
    fidelity = verdict_snapshot(fidelity_root)
    problems = fidelity_problems(fidelity, step0, report, ratification)
    if fidelity["stage0_fidelity"] != "PASS" or problems:
        raise RuntimeError(
            f"refusing: Stage 0 fidelity is {fidelity['stage0_fidelity']} "
            f"(no training before fidelity PASS){'; ' + '; '.join(problems) if problems else ''}"
        )
    projection = (fidelity.get("wall_projection") or {}).get(arm) or {}
    if projection.get("exceeds_cap"):
        raise RuntimeError(
            f"refusing: the hazard check projects arm {arm}'s run at "
            f"{projection.get('projected_seconds'):.0f} s, past the "
            f"{spec.TRAIN_WALL_CAP_SECONDS} s wall cap (raise it only with a new intent)"
        )
    return {
        "step0": step0,
        "exclusions": report["training_exclusions"],
        "ratification": ratification,
        "fidelity": fidelity,
        "wall_projection": projection,
    }


def exploration_by_actor(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Per-actor effective exploration rows of a run summary's ``gate_world`` block."""
    rows = []
    for row in (summary.get("gate_world") or {}).get("per_actor") or []:
        rows.append({"actor_id": row.get("actor_id"), **(row.get("exploration") or {})})
    return rows


def run_one(
    arm: str,
    seed: int,
    *,
    out: Optional[Path] = None,
    resume: Optional[Path] = None,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    purpose: Optional[str] = None,
    label: str = "train",
    attempt_kind: str = "first",
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """One supervised training run; returns (and writes) its ``result.json``.

    ``status`` is ``ok``, ``guard_stopped`` (the compute guard asked the child to stop:
    rerun fresh, not a failure) or ``failed``.
    """
    from research.frp_v2_20261004.ratify import ratification_record
    from research.frp_v2_20261004.supervise import child_env, run_supervised

    out = Path(out or spec.train_dir(arm, seed))
    inputs = preflight(arm, seed, out)
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    resume = Path(resume or step0_path)
    explore_filter = inputs["ratification"]["exploration_filter"]
    with common.guarded_slots(spec.TRAIN_SLOTS, SLOT_TIMEOUT_SECONDS) as state:
        out.mkdir(parents=True)
        gate = gate_world_spec(
            arm, seed, inputs["exclusions"], purpose=purpose, explore_filter=explore_filter
        )
        common.write_new_json(out / "gate_world.json", gate)
        metadata = {
            "study": spec.STUDY_ID,
            "label": label,
            "arm": arm,
            "seed": int(seed),
            "run_seed": spec.run_seed(seed),
            "resume": {"path": str(resume), "sha256": common.sha256_file(resume)},
            "step0_sha256": inputs["step0"]["checkpoint"]["sha256"],
            "exploration_filter": explore_filter,
            **dict(extra_metadata or {}),
        }
        common.write_new_json(out / "checkpoint_metadata.json", metadata)
        cmd = apex_train_command(arm, seed, out, resume, max_updates=max_updates, marks=marks)
        intent = {
            "schema": SCHEMA,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "driver_pid": os.getpid(),
            "git": common.git_state(),
            "package": common.package_hashes(),
            "ratification": ratification_record(inputs["ratification"]),
            "fidelity_verdict": inputs["fidelity"],
            "wall_projection": inputs["wall_projection"],
            "arm": arm,
            "seed": int(seed),
            "label": label,
            "attempt": {"dir": str(out), "kind": attempt_kind},
            "attempt_rule": ATTEMPT_RULE,
            "command": cmd,
            "command_shell": shlex.join(cmd),
            "env_overrides": dict(sorted(child_env({}).items())),
            "gate_world": gate,
            "metadata": metadata,
            "guard_at_start": state,
            "slots": {"root": str(spec.SLOT_LOCK_ROOT), "held": spec.TRAIN_SLOTS, "pool": 3},
            "marks": [int(m) for m in marks],
            "max_updates": int(max_updates),
        }
        common.write_new_json(out / "intent.json", intent)
        outcome = run_supervised(cmd, log_path=out / "train.log", stop_file=out / STOP_FILE)
    check = verify_run(out, step0_path if label == "train" else resume, marks)
    if label != "train" and "0" in check.get("marks", {}):
        # Extension: u0 must equal the resumed checkpoint's weights (not step-0's).
        check["u0_check"] = verify_u0(Path(check["marks"]["0"]["path"]), resume)
    reasons = list(check["reasons"])
    if outcome["returncode"] != 0:
        reasons.insert(0, f"apex_train exit code {outcome['returncode']}")
    if outcome["stop_reason"]:
        reasons.insert(0, f"stopped by guard: {outcome['stop_reason']}")
    status = "ok" if not reasons else ("guard_stopped" if outcome["stop_reason"] else "failed")
    result = {
        "schema": SCHEMA,
        "finished_utc": common.utc_now(),
        "status": status,
        "reasons": reasons,
        "arm": arm,
        "seed": int(seed),
        "label": label,
        "attempt_kind": attempt_kind,
        "exploration_filter": explore_filter,
        "supervision": outcome,
        **{k: v for k, v in check.items() if k not in ("ok", "reasons")},
    }
    common.write_new_json(out / "result.json", result)
    print(
        f"[frp-v2] {label} arm {arm} seed {seed} ({out.name}): {result['status']}"
        + (f" ({'; '.join(reasons)})" if reasons else "")
    )
    return result


ATTEMPT_RULE = (
    "guard-stopped attempts (AC, lid, thermal) rerun fresh into recovery-N with the same seeds "
    "and streams; at most one attempt may fail for any other reason (--recovery); a second "
    "such failure is a KILL"
)


def run_status(arm: str, seed: int, root: Optional[Path] = None) -> Optional[str]:
    """The latest attempt's status (``ok`` / ``failed`` / ``guard_stopped`` / ``incomplete``
    / ``running``), or ``None`` when the run has not started."""
    return common.attempt_summary(spec.train_dir(arm, seed, root), common.run_attempt_status)[
        "latest"
    ]


def completed_attempt_dir(base: Path) -> Path:
    """The attempt under ``base`` whose ``result.json`` says ok."""
    for candidate in common.attempt_dirs(base):
        if common.run_attempt_status(candidate) == "ok":
            return candidate
    raise FileNotFoundError(f"no completed attempt under {base}")


def completed_run_dir(arm: str, seed: int, root: Optional[Path] = None) -> Path:
    """The training attempt whose ``result.json`` says ok (the original or a recovery-N)."""
    return completed_attempt_dir(spec.train_dir(arm, seed, root))


def extension_dir(arm: str, seed: int, root: Optional[Path] = None) -> Path:
    return spec.train_dir(arm, seed, root) / spec.EXTENSION_LABEL


def start_attempt(base: Path, recovery: bool) -> tuple:
    """``(dir, kind)`` of the next attempt under ``base`` (``common.next_attempt_dir``)."""
    return common.next_attempt_dir(base, common.run_attempt_status, recovery)


def run_all() -> int:
    """The 10 runs in RUN_ORDER: skip ok runs, rerun guard-stopped ones, stop on a failure."""
    for arm, seed in spec.RUN_ORDER:
        base = spec.train_dir(arm, seed)
        while True:
            status = run_status(arm, seed)
            if status == "ok":
                print(f"[frp-v2] arm {arm} seed {seed}: ok")
                break
            try:
                out, kind = start_attempt(base, recovery=False)
            except common.AttemptRefused as exc:
                return common.die(f"arm {arm} seed {seed}: {exc}", 1)
            try:
                result = run_one(arm, seed, out=out, attempt_kind=kind)
            except Exception as exc:  # refusals before start (guard, ratification, ...)
                return common.die(f"arm {arm} seed {seed}: not started: {exc}", 1)
            if result["status"] == "failed":
                return 1
            # ok -> next run; guard_stopped -> loop: a fresh attempt once the guard is ok
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the 10 run commands (no side effects)")
    one = sub.add_parser("run", help="one run (a guard-stopped run is rerun automatically)")
    one.add_argument("--arm", choices=spec.ARMS, required=True)
    one.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    one.add_argument(
        "--recovery",
        action="store_true",
        help="the one mechanical recovery after a non-guard failure (next recovery-N)",
    )
    sub.add_parser("run-all", help="the 10 runs in RUN_ORDER (skip ok, rerun guard stops)")
    sub.add_parser("status", help="print every run's attempts")
    ext = sub.add_parser("extend", help="the one pre-declared extension (Phase 2 EXTEND_ONCE)")
    ext.add_argument("--arm", choices=spec.ARMS, required=True)
    ext.add_argument("--phase2-summary", type=Path, required=True)
    ext.add_argument(
        "--recovery",
        action="store_true",
        help="the one mechanical recovery of a seed's extension after a non-guard failure",
    )
    args = parser.parse_args(argv)

    if args.command == "plan":
        for arm, seed in spec.RUN_ORDER:
            out = spec.train_dir(arm, seed)
            print(shlex.join(apex_train_command(arm, seed, out, spec.STEP0_DIR / spec.STEP0_NAME)))
        return 0
    if args.command == "status":
        for arm, seed in spec.RUN_ORDER:
            summary = common.attempt_summary(spec.train_dir(arm, seed), common.run_attempt_status)
            print(arm, seed, summary["latest"], [r["status"] for r in summary["attempts"]])
        return 0
    if args.command == "run":
        try:
            out, kind = start_attempt(spec.train_dir(args.arm, args.seed), args.recovery)
        except common.AttemptRefused as exc:
            return common.die(f"refusing: {exc}")
        result = run_one(args.arm, args.seed, out=out, attempt_kind=kind)
        return 0 if result["status"] == "ok" else 1
    if args.command == "run-all":
        return run_all()
    if args.command == "extend":
        return extend(args.arm, args.phase2_summary, recovery=args.recovery)
    return 2


def extend(arm: str, phase2_summary: Path, recovery: bool = False) -> int:
    """The single pre-declared extension: 60k more updates from each seed's u60000.

    Allowed only when the Phase 2 summary's decision is ``EXTEND_ONCE`` for ``arm``. It is
    a ``spec.EXTENSION_SEMANTICS`` (fresh Adam and replay warm-up, beta restarted; the
    distributed recipe cannot resume its optimizer across a changed beta horizon) on the
    fresh actor stream ``seed<k>/ext/actor<i>``; its marks are u0 (= u60000) and u60000
    (= 120k updates in total). Each seed's extension follows the attempt rule under
    ``<run>/extension/`` (guard stops rerun; one mechanical recovery with ``--recovery``).
    """
    summary = common.read_json(phase2_summary)
    decision = summary.get("decision") or {}
    if decision.get("status") != "EXTEND_ONCE" or decision.get("cell", "").split("@")[0] != arm:
        return common.die(f"refusing: Phase 2 decision is {decision.get('status')!r} for {arm}")
    for seed in spec.SEEDS:
        base = completed_run_dir(arm, seed)
        while True:
            if run_status_at(extension_dir(arm, seed)) == "ok":
                break
            try:
                out, kind = start_attempt(extension_dir(arm, seed), recovery)
            except common.AttemptRefused as exc:
                return common.die(f"extension seed {seed}: {exc}", 1)
            u60 = Path(
                common.read_json(base / "result.json")["marks"][str(spec.MAX_UPDATES)]["path"]
            )
            result = run_one(
                arm,
                seed,
                out=out,
                resume=u60,
                max_updates=spec.EXTENSION_UPDATES - spec.MAX_UPDATES,
                marks=(0, spec.EXTENSION_UPDATES - spec.MAX_UPDATES),
                purpose=spec.train_purpose(seed, extension=True),
                label="extension",
                attempt_kind=kind,
                extra_metadata={
                    "extension_of": str(base),
                    "extension_semantics": spec.EXTENSION_SEMANTICS,
                    "total_updates_at_last_mark": spec.EXTENSION_UPDATES,
                    "phase2_summary_sha256": common.sha256_file(phase2_summary),
                },
            )
            if result["status"] == "failed":
                return 1
            if kind == "recovery":
                recovery = False  # the one recovery is used at most once per invocation
    return 0


def run_status_at(base: Path) -> Optional[str]:
    return common.attempt_summary(base, common.run_attempt_status)["latest"]


if __name__ == "__main__":
    raise SystemExit(main())
