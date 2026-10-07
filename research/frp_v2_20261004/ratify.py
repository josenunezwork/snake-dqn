#!/usr/bin/env python3
"""The loop owner's ratification of FRP-v2 Stage 0 (create-only, one file per code commit).

The independent review of the Stage 0 build found choices the memo leaves open or that
change how a result reads; they are recorded here by the research loop owner before any
fidelity check, training run or screen shard (every one of them refuses without it):

* ``exploration_filter`` -- how an epsilon-random proposal is filtered through v8
  (``src/training/explore_filter.py``):

  - ``route``: the memo's literal "routed through safety_veto.apply" (the proposal is v8's
    base action). v7's re-rank reverts much of it to the greedy direction. Pre-ratification
    probe (step-0 weights, smoke worlds, 5 actors x >= 2000 hero frames, 2026-10-04): v8
    changed 60% of routed proposals and kept 0.62x of the non-greedy ones, so the effective
    non-greedy rates were 0.049 / 0.026 / 0.015 / 0.008 / 0.003 for nominal epsilons
    0.1 / 0.056 / 0.032 / 0.018 / 0.01 (the last two below the memo's "epsilon < 0.01"
    do-not floor in effect); 1 hero death in 26,644 frames.
  - ``safety``: keep the random proposal unless v5 or v8's head layer would veto it (then
    v8 decides with it as base); v7's soft space preference is not applied to a kept
    proposal. Same probe: 99% of proposals kept (8 of 739 v5 vetoes, no head vetoes),
    effective rates 0.086 / 0.046 / 0.024 / 0.013 / 0.009 (about the unfiltered ones); 4
    hero deaths in 17,529 frames (0.23 per 1k, Poisson 95% CI about 0.06-0.58, against the
    hazard acceptance limit 0.15 per 1k; route: 0.04 per 1k).

  The choice is made once for the study: every ratification must name the same filter.
* four acknowledgements (``spec.RATIFICATION_ACKS``; texts below and in ``protocol.md``).

A ratification binds to the checkout's commit (the tree must be clean), ``protocol.md``'s
sha256 and the package hashes; a code change needs a new ratification for the new commit.
Drivers call :func:`load_ratification`, which also enforces the time box.

Usage::

    ./venv/bin/python -m research.frp_v2_20261004.ratify show
    ./venv/bin/python -m research.frp_v2_20261004.ratify write --by "<who>" \\
        --exploration-filter route|safety --ack effective_exploration --ack optimizer_scale \\
        --ack guard_stop_rule --ack extension_weights_only [--note "..."]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/ratification/v1"
ACK_TEXT: Dict[str, str] = {
    "effective_exploration": (
        "The ratified exploration filter's effective non-greedy rate (final action != masked "
        "greedy argmax, per hero frame) is measured per actor by the hazard check and every "
        "training run summary and may be well below the nominal Ape-X epsilon (route probe: "
        "0.62x of the non-greedy proposals kept; 0.049 / 0.026 / 0.015 / 0.008 / 0.003 for "
        "nominal 0.1 ... 0.01). A KILL is scoped to v8-filtered exploration at that measured "
        "rate (spec.KILL_SCOPE); the memo's post-KILL rules are unchanged."
    ),
    "optimizer_scale": (
        "Heads x0.25 with rewards x0.25 keep step 0 bit-exact but not A5's learning dynamics: "
        "Adam normalizes gradient size, so the x0.25 heads move about LR per step, about 4x "
        "faster relative to the Q scale (a head LR near 4e-4 in A5 units; trunk near 1e-4); the "
        "share of TD errors in Huber's linear regime drops (review probe: 51% -> 15%); Adam-eps "
        "(1.5e-4) attenuates trunk steps more (advantage_stream.0 |g|/(|g|+eps) 0.43 -> 0.30). "
        "Both arms share it. A KILL and the 'destructive' label are scoped to this setup."
    ),
    "guard_stop_rule": (
        "A run or hazard check stopped by the compute guard (AC power, lid, thermal not ok for "
        "> 5 min) is not a failure: it is rerun fresh into the next recovery-N with the same "
        "seeds and streams. At most one attempt may fail for any other reason (the one "
        "mechanical recovery); a second such failure is a KILL. Extension runs follow the "
        "same rule."
    ),
    "extension_weights_only": (
        "EXTEND_ONCE (if it fires) is " + spec.EXTENSION_SEMANTICS + "; its re-test is labelled "
        "<arm>@120000 for continuity of the plan but measures that restart."
    ),
}


class RatificationError(RuntimeError):
    """No valid ratification for this checkout (or the time box has ended)."""


def ratification_path(commit: str, root: Path = spec.RATIFICATION_DIR) -> Path:
    return Path(root) / f"{commit}.json"


def _current_code() -> Dict[str, Any]:
    git = common.git_state()
    dirty = common.code_dirty_paths()
    if not git["commit"]:
        raise RatificationError("cannot read the checkout's commit")
    if dirty:
        raise RatificationError(f"the checkout is not clean: {dirty[:10]}")
    return {"commit": git["commit"]}


def write_ratification(
    by: str,
    exploration_filter: str,
    acks: Sequence[str],
    note: Optional[str] = None,
    root: Path = spec.RATIFICATION_DIR,
) -> Path:
    """Write ``<root>/<commit>.json`` create-only (raises on any problem)."""
    if not str(by).strip():
        raise RatificationError("--by must name who ratifies")
    if exploration_filter not in spec.EXPLORATION_FILTERS:
        raise RatificationError(f"exploration filter must be one of {spec.EXPLORATION_FILTERS}")
    if sorted(set(acks)) != sorted(spec.RATIFICATION_ACKS):
        missing = sorted(set(spec.RATIFICATION_ACKS) - set(acks))
        unknown = sorted(set(acks) - set(spec.RATIFICATION_ACKS))
        raise RatificationError(f"acknowledgements missing {missing} / unknown {unknown}")
    refusal = common.time_box_refusal()
    if refusal:
        raise RatificationError(refusal)
    code = _current_code()
    for earlier in sorted(Path(root).glob("*.json")) if Path(root).exists() else []:
        previous = common.read_json(earlier).get("exploration_filter")
        if previous != exploration_filter:
            raise RatificationError(
                f"{earlier} ratified exploration filter {previous!r}; the choice is made once"
            )
    Path(root).mkdir(parents=True, exist_ok=True)
    path = ratification_path(code["commit"], root)
    common.write_new_json(
        path,
        {
            "schema": SCHEMA,
            "study": spec.STUDY_ID,
            "created_utc": common.utc_now(),
            "by": str(by),
            "exploration_filter": exploration_filter,
            "acknowledgements": {ack: ACK_TEXT[ack] for ack in spec.RATIFICATION_ACKS},
            "commit": code["commit"],
            "protocol_sha256": common.sha256_file(spec.PROTOCOL),
            "package": common.package_hashes(),
            "time_box_end_utc": spec.TIME_BOX_END_UTC,
            "note": note,
        },
    )
    return path


def load_ratification(root: Path = spec.RATIFICATION_DIR) -> Dict[str, Any]:
    """The ratification of the current (clean) commit, re-verified; raises otherwise."""
    refusal = common.time_box_refusal()
    if refusal:
        raise RatificationError(refusal)
    code = _current_code()
    path = ratification_path(code["commit"], root)
    if not path.is_file():
        raise RatificationError(
            f"no ratification for commit {code['commit']} ({path}); the loop owner runs "
            "'python -m research.frp_v2_20261004.ratify write ...' first"
        )
    doc = common.read_json(path)
    problems = []
    if doc.get("schema") != SCHEMA or doc.get("commit") != code["commit"]:
        problems.append("schema/commit")
    if doc.get("exploration_filter") not in spec.EXPLORATION_FILTERS:
        problems.append("exploration_filter")
    if sorted(doc.get("acknowledgements") or {}) != sorted(spec.RATIFICATION_ACKS):
        problems.append("acknowledgements")
    if doc.get("protocol_sha256") != common.sha256_file(spec.PROTOCOL):
        problems.append("protocol.md changed after the ratification")
    if doc.get("package") != common.package_hashes():
        problems.append("package files changed after the ratification")
    if problems:
        raise RatificationError(f"{path} is not valid for this checkout: {problems}")
    return {**doc, "path": str(path), "sha256": common.sha256_file(path)}


def ratification_record(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """The short form every intent records."""
    return {
        "path": doc["path"],
        "sha256": doc["sha256"],
        "commit": doc["commit"],
        "by": doc["by"],
        "exploration_filter": doc["exploration_filter"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="print the choices and acknowledgement texts")
    write = sub.add_parser("write", help="write this commit's ratification (create-only)")
    write.add_argument("--by", required=True)
    write.add_argument("--exploration-filter", choices=spec.EXPLORATION_FILTERS, required=True)
    write.add_argument("--ack", action="append", default=[], choices=spec.RATIFICATION_ACKS)
    write.add_argument("--note", default=None)
    sub.add_parser("check", help="verify this checkout's ratification")
    args = parser.parse_args(argv)
    if args.command == "show":
        print(
            json.dumps(
                {
                    "exploration_filters": list(spec.EXPLORATION_FILTERS),
                    "acknowledgements": ACK_TEXT,
                    "time_box_end_utc": spec.TIME_BOX_END_UTC,
                },
                indent=1,
            )
        )
        return 0
    try:
        if args.command == "write":
            path = write_ratification(args.by, args.exploration_filter, args.ack, args.note)
            print(f"[frp-v2] ratification written: {path}")
            return 0
        doc = load_ratification()
    except (RatificationError, FileExistsError) as exc:
        return common.die(f"refusing: {exc}")
    print(json.dumps(ratification_record(doc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
