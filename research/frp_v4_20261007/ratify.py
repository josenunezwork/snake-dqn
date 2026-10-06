#!/usr/bin/env python3
"""The loop owner's ratification of FRP-v4 (create-only, one file per code commit).

The research loop owner records, before any fidelity check, training run or screen shard
(every one of them refuses without it), what changes how a result reads:

* ``exploration_filter`` -- pre-declared ``route`` (FRP-v2's ratified filter: the epsilon-random
  proposal is v8's base action, so v8 decides exactly as for a greedy action; v7's re-rank reverts
  much of it to the greedy direction, which makes the effective non-greedy rate about 0.6x of the
  proposals kept: 0.049 / 0.026 / 0.015 / 0.008 / 0.003 for nominal 0.1 ... 0.01 in FRP-v2's
  hazard check). v4 (like v3) offers no other filter; the field stays so fidelity and training
  can match it.
* six acknowledgements (``spec.RATIFICATION_ACKS``; texts below; the two v4 ones are
  ``second_round`` and ``runpod_platform``).

A ratification binds to the checkout's commit (the tree must be clean), ``README.md``'s sha256
(the protocol and the pre-registration), the pinned decision-rule block's sha256 and the package
hashes; a code change needs a new ratification for the new commit. Drivers call
:func:`load_ratification`, which also enforces the time box. **Nobody but the loop owner writes
one**: this module never writes a ratification on its own.

Usage::

    ./venv/bin/python -m research.frp_v4_20261007.ratify show
    ./venv/bin/python -m research.frp_v4_20261007.ratify write --by "<who>" \\
        --exploration-filter route --ack effective_exploration --ack optimizer_scale \\
        --ack guard_stop_rule --ack scripted_opponents --ack second_round \\
        --ack runpod_platform [--note "..."]
    ./venv/bin/python -m research.frp_v4_20261007.ratify check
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

from research.frp_v4_20261007 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/ratification/v1"
ACK_TEXT: Dict[str, str] = {
    "effective_exploration": (
        "The route filter's effective non-greedy rate (final action != masked greedy argmax, per "
        "hero frame) is measured per actor by the hazard check and every training run summary and "
        "is well below the nominal Ape-X epsilon (FRP-v2: 0.62x of the non-greedy proposals kept; "
        "0.049 / 0.026 / 0.015 / 0.008 / 0.003 for nominal 0.1 ... 0.01). A result is scoped to "
        "v8-routed exploration at that measured rate (spec.KILL_SCOPE)."
    ),
    "optimizer_scale": (
        "Heads x0.25 with rewards x0.25 keep step 0 bit-exact but not A5's learning dynamics: "
        "Adam normalizes gradient size, so the x0.25 heads move about LR per step, about 4x "
        "faster relative to the Q scale (a head LR near 4e-4 in A5 units; trunk near 1e-4); the "
        "share of TD errors in Huber's linear regime drops (FRP-v2 review probe: 51% -> 15%); "
        "Adam-eps (1.5e-4) attenuates trunk steps more (advantage_stream.0 |g|/(|g|+eps) 0.43 -> "
        "0.30). A result and a KILL-v4 are scoped to this setup."
    ),
    "guard_stop_rule": (
        "A run or hazard check stopped by the compute guard (on a pod: its soft deadline or the "
        "runner's stop flag; on the Mac: AC power, lid, thermal not ok for > 5 min) is not a "
        "failure: it is rerun fresh into the next recovery-N with the same seeds and streams. At "
        "most one attempt may fail for any other reason (the one mechanical recovery); "
        "a second such failure is a KILL-v4 (no science)."
    ),
    "second_round": (
        "FRP-v4 continues the served incumbent frp3-s12 (itself FRP-v3's M3@60000) for another "
        "60k updates with the unchanged recipe (fresh Adam, weights-only). Any drift of the first"
        " round compounds; clause (6) guards the cumulative change against champion + v8(8) on "
        "seed 20's 96 episodes only (a coarse guard). B4 is measurement only and never a "
        "candidate."
    ),
    "runpod_platform": (
        "Every FRP-v4 step runs on RunPod pods (the Mac is off AC): the pod guard (soft deadline,"
        " stop flag) replaces AC / lid / thermal and its stops count as guard stops; uploads are "
        "the ratified commit's git archive, the already-approved allow-listed checkpoints and "
        "this ratification, the namespace report and the training exclusions (sha256-pinned); G1 "
        "(FRP-v3's identity record accepted for the strict gate) and G3 (LH-1 / band v2 carried "
        "over to the frp3-s12 incumbent) are recorded assumptions."
    ),
    "scripted_opponents": (
        "Training opponents are sampled per episode from the three evaluation mixes (frozen / "
        "scripted / mixed, equal probability, strict balanced rosters with the greedy_food and "
        "random_safe anchors). Scripted opponents push no transitions: only the hero's rows enter "
        "replay. The training distribution is therefore a mixture with unequal hero frames per "
        "mix (reported per run), not the evaluation distribution, and a result is scoped to it."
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
    if spec.decision_rule_sha256() != spec.DECISION_RULE_SHA256:
        raise RatificationError("README.md's decision rule is not the pinned pre-registered one")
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
            "decision_rule_sha256": spec.decision_rule_sha256(),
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
            "'python -m research.frp_v4_20261007.ratify write ...' first"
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
        problems.append("README.md changed after the ratification")
    if (
        doc.get("decision_rule_sha256") != spec.decision_rule_sha256()
        or spec.decision_rule_sha256() != spec.DECISION_RULE_SHA256
    ):
        problems.append("the pre-registered decision rule is not the pinned one")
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
            print(f"[frp-v4] ratification written: {path}")
            return 0
        doc = load_ratification()
    except (RatificationError, FileExistsError) as exc:
        return common.die(f"refusing: {exc}")
    print(json.dumps(ratification_record(doc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
