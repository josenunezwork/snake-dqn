#!/usr/bin/env python3
"""The loop owner's ratification of FRP-v5-S (create-only, one file per code commit).

The research loop owner records, before any fidelity check, training run or screen shard
(every one of them refuses without it), what changes how a result reads:

* ``exploration_filter`` -- pre-declared ``route`` (FRP-v2's ratified filter: the epsilon-random
  proposal is v8's base action, so v8 decides exactly as for a greedy action; v7's re-rank reverts
  much of it to the greedy direction, which makes the effective non-greedy rate about 0.6x of the
  proposals kept: 0.049 / 0.026 / 0.015 / 0.008 / 0.003 for nominal 0.1 ... 0.01 in FRP-v2's
  hazard check). v5s (like v3/v4/v5h) offers no other filter; the field stays so fidelity and
  training can match it.
* eight acknowledgements (``spec.RATIFICATION_ACKS``; texts below; the v5s ones are
  ``sight_inputs`` and ``horizon_switch``; FRP-v5-H's ``horizon_bundle`` is replaced by the
  switch).

A ratification binds to the checkout's commit (the tree must be clean), ``README.md``'s sha256
(the protocol and the pre-registration), the pinned decision-rule block's sha256, the package
hashes and the **horizon switch record** (``switch.py``; its sha256 and value; it must exist
before ratification); a code change needs a new ratification for the new commit, and a switch
record that differs from the ratified one refuses every driver (README D4). Drivers call
:func:`load_ratification`, which also enforces the time box. **Nobody but the loop owner writes
one**: this module never writes a ratification on its own.

Usage::

    ./venv/bin/python -m research.frp_v5s2_20261009.ratify show
    ./venv/bin/python -m research.frp_v5s2_20261009.ratify write --by "<who>" \\
        --exploration-filter route --ack effective_exploration --ack optimizer_scale \\
        --ack guard_stop_rule --ack scripted_opponents --ack second_round \\
        --ack mac_platform --ack sight_inputs --ack horizon_switch [--note "..."]
    ./venv/bin/python -m research.frp_v5s2_20261009.ratify check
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

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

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
        "0.30). A result and a KILL-S are scoped to this setup (both arms share it)."
    ),
    "guard_stop_rule": (
        "A run or check stopped by the compute guard (on the Mac: AC power, lid or thermal not "
        "ok) is not a failure: it is rerun fresh into the next recovery-N with the same seeds and "
        "streams. At most one attempt may fail for any other reason (the one mechanical "
        "recovery); a second such failure kills that run (no science; the study is INCOMPLETE)."
    ),
    "second_round": (
        "Both arms continue the served incumbent frp3-s12 (itself FRP-v3's M3@60000; under switch "
        "ON through FRP-v5-H's exact x2-head H5 step 0) for another 60k updates (fresh Adam, "
        "weights-only). Any drift of the first round compounds; clause (6) guards the cumulative "
        "change against champion + v8(8) on seed 40's 96 episodes only (a coarse guard)."
    ),
    "sight_inputs": (
        "S appends E0's six length-aware inputs (log length, three tail-aware move counts / L, "
        "tail reachability, own free space / L; E0's definitions and constants exactly) as state "
        "61-66 for the hero only; opponents keep their exact 61-D states and checkpoints (per-"
        "snake layout, live and SIMD). S starts from C's step 0 with zero columns (Q bitwise "
        "equal at step 0); the inputs are computed at state-build time (post-step capture), not "
        "at decision time (F8 reports the mismatch share). The hero's state build costs about 4 "
        "ms at L ~ 1000 (S's actors are slower; the hazard check projects S's wall time). MAR is "
        "not paired (D5). A KILL-S is scoped to this dose (60k updates, these six inputs, zero-"
        "column warm start, the recorded switch)."
    ),
    "horizon_switch": (
        "Both arms train under the horizon switch recorded before launch by switch.py from "
        "FRP-v5-H's merged Phase R summary (ON iff GO_H / GO_H_RECIPE: gamma 0.995, target 1000, "
        "C's step 0 = FRP-v5-H's H5 step 0; OFF otherwise or by the owner's explicit 'no FRP-v5-H "
        "decision at launch': gamma 0.99, target 2500, C's step 0 = frp3-s12). The record is never "
        "re-resolved; this ratification binds its sha256 and every check, run and shard refuses "
        "(and the analysis is INVALID_ANALYSIS) on a different record. Under ON a GO-S candidate "
        "carries both levers (attribution of S - C stays with sight)."
    ),
    "mac_platform": (
        "Fidelity and all 16 training runs run on the Mac, one run at a time on the 3 shared CPU "
        "slots (5 actors + learner + buffer at 1 thread), never on battery and only after "
        "FRP-v5-H's Mac use has finished (README D7): AC power, lid and pmset thermal are checked"
        " fail-closed before every start and polled every 15 s (a failing guard is a guard stop);"
        " other agents' slot locks are respected. Phase R runs on the Mac unless a pod addendum "
        "is ratified under the >= 4x rule (hard stop $10). G3 (LH-1 / band v2 carried over to the"
        " frp3-s12 incumbent) is a recorded assumption; a strict gate on pods needs a fresh "
        "Mac<->RunPod identity check."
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


def _switch(switch_root: Path) -> Dict[str, Any]:
    """The verified horizon switch record (raises :class:`RatificationError` if absent)."""
    from research.frp_v5s2_20261009.switch import SwitchError, load_switch

    try:
        return load_switch(switch_root)
    except SwitchError as exc:
        raise RatificationError(str(exc)) from exc


def switch_record(doc: Mapping[str, Any]) -> Dict[str, Any]:
    from research.frp_v5s2_20261009.switch import switch_record as short

    return short(doc)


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
    switch_root: Path = spec.SWITCH_DIR,
) -> Path:
    """Write ``<root>/<commit>.json`` create-only (raises on any problem; the horizon switch
    record must exist and verify)."""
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
    switch_doc = _switch(switch_root)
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
            "horizon_switch": switch_record(switch_doc),
            "note": note,
        },
    )
    return path


def load_ratification(
    root: Path = spec.RATIFICATION_DIR, switch_root: Path = spec.SWITCH_DIR
) -> Dict[str, Any]:
    """The ratification of the current (clean) commit, re-verified (the horizon switch record
    included: it must still verify and hash to the ratified sha256); raises otherwise."""
    refusal = common.time_box_refusal()
    if refusal:
        raise RatificationError(refusal)
    code = _current_code()
    path = ratification_path(code["commit"], root)
    if not path.is_file():
        raise RatificationError(
            f"no ratification for commit {code['commit']} ({path}); the loop owner runs "
            "'python -m research.frp_v5s2_20261009.ratify write ...' first"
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
    switch_doc = _switch(switch_root)
    ratified_switch = doc.get("horizon_switch") or {}
    if (
        ratified_switch.get("sha256") != switch_doc["sha256"]
        or ratified_switch.get("value") != switch_doc["value"]
    ):
        problems.append(
            "the horizon switch record differs from the ratified one (README D4: refuse)"
        )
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
        "horizon_switch": doc.get("horizon_switch"),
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
            print(f"[frp-v5s2] ratification written: {path}")
            return 0
        doc = load_ratification()
    except (RatificationError, FileExistsError) as exc:
        return common.die(f"refusing: {exc}")
    print(json.dumps(ratification_record(doc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
