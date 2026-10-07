"""Pin the trained FRP-v3 checkpoints on the RunPod upload allow-list (owner, after training).

The runner uploads only checkpoints listed by sha256 in
``research/runpod_fanout/checkpoint_allowlist.json``. The FRP-v3 Phase R heroes do not exist
until training finishes, so this command derives the entries from the training results and
refuses unless every run is complete and verified:

* each seed's latest attempt is ``ok`` (``train_driver`` status) and its ``result.json`` says
  ``ok``;
* ``train_driver.verify_run`` passes again now (exit cause, every mark saved and hashing to its
  sidecar, u0 bit-identical to the step-0 checkpoint, replay ratio, mixed-roster realisation);
* the run's intent binds THE ratified training commit (``jobs.RATIFIED_TRAIN_COMMIT``,
  41a1608; its ratification file still hashes as recorded) and each pinned mark re-hashes to
  the sha256 in ``result.json``.

Tier 1 pins the five M3@60000 checkpoints (the approved uploads, owner decision 2026-10-05);
``--tiers 1,2`` also pins the five M3@30000 checkpoints (descriptive cell) and REQUIRES
``--tier2-approval "<the user's approval, e.g. chat date + quote>"``: those uploads are not
approved yet, and ``serverless seed`` uploads every allow-listed checkpoint, so the entry's
``approved`` field must carry the evidence (refused without it). Entries use
``"root": "artifacts_root"`` (the checkpoints stay where training wrote them). Dry run by
default; ``--write`` updates the allow-list, ``--commit`` also commits exactly that file (the
job commit must contain it before seeding).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v3_phaser_rp.jobs import RATIFIED_TRAIN_COMMIT  # noqa: E402
from research.runpod_fanout import jobspec  # noqa: E402

APPROVAL = (
    "user decision 2026-10-05 (FRP-v3: train on the Mac, Phase R on RunPod serverless; upload "
    "the FRP-v3 M@60000 checkpoints to the private volume, pinned by sha256)"
)
ALLOWLIST_NOTE = (
    "Only these checkpoints may be uploaded to RunPod. Paths are relative to the policy's "
    'checkpoint_root, or to the root an entry names ("root": "artifacts_root" for a '
    "study's trained checkpoint, pinned by research.frp_v3_phaser_rp.pin from verified "
    "training). Add entries only after the user approves the upload in chat."
)
MIN_APPROVAL_CHARS = 12  # a real reference (date + who/what), not a placeholder
PLACEHOLDER = "confirm the user's approval"  # the reminder an earlier pin wrote; never evidence
APPROVAL_TIER2_PREFIX = "user approval of the M3@30000 uploads: "


class PinRefused(RuntimeError):
    """Training is not complete/verified, or the allow-list cannot take the entries."""


def marks_for(tiers: Sequence[int]) -> List[int]:
    from research.frp_v3_20261005 import spec

    marks = [spec.PRIMARY_MARK]
    if 2 in {int(t) for t in tiers}:
        marks.append(spec.DESCRIPTIVE_MARK)
    return marks


def tier2_approval_text(approval: Optional[str]) -> str:
    """The user's approval of the M3@30000 uploads as recorded evidence, or refused."""
    text = " ".join(str(approval or "").split())
    if len(text) < MIN_APPROVAL_CHARS or PLACEHOLDER in text.lower():
        raise PinRefused(
            "--tiers 1,2 uploads the five M3@30000 checkpoints, which are not approved yet: "
            'pass --tier2-approval "<the user\'s approval: chat date + quote>" (recorded as '
            "the entries' 'approved' field)"
        )
    return APPROVAL_TIER2_PREFIX + text


def training_entries(
    tiers: Sequence[int] = (1,),
    train_root: Optional[Path] = None,
    artifacts_root: Optional[Path] = None,
    verify: bool = True,
    tier2_approval: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Allow-list entries for the trained marks, or :class:`PinRefused`."""
    from research.frp_v3_20261005 import common, spec, train_driver

    approved_t2 = tier2_approval_text(tier2_approval) if 2 in {int(t) for t in tiers} else None
    art = Path(artifacts_root or jobspec.load_policy()["artifacts_root"]).resolve()
    step0 = spec.STEP0_DIR / spec.STEP0_NAME
    out: List[Dict[str, Any]] = []
    problems: List[str] = []
    for _arm, seed in spec.RUN_ORDER:
        base = spec.train_dir(seed, train_root)
        summary = common.attempt_summary(base, common.run_attempt_status)
        if summary["latest"] != "ok":
            problems.append(f"seed {seed}: training status {summary['latest']!r} (not ok)")
            continue
        run = train_driver.completed_run_dir(seed, train_root)
        result = common.read_json(run / "result.json")
        if result.get("status") != "ok":
            problems.append(f"seed {seed}: {run}/result.json status {result.get('status')!r}")
            continue
        intent = common.read_json(run / "intent.json")
        ratif = intent.get("ratification") or {}
        commit = (intent.get("git") or {}).get("commit")
        if not commit or ratif.get("commit") != commit:
            problems.append(f"seed {seed}: training intent not bound to a ratified commit")
            continue
        if commit != RATIFIED_TRAIN_COMMIT:
            problems.append(
                f"seed {seed}: trained at {commit[:12]}, not the ratified training commit "
                f"{RATIFIED_TRAIN_COMMIT[:12]}"
            )
            continue
        if not Path(str(ratif.get("path"))).is_file() or common.sha256_file(
            ratif["path"]
        ) != ratif.get("sha256"):
            problems.append(f"seed {seed}: the training ratification file changed or is gone")
            continue
        if verify:
            check = train_driver.verify_run(run, step0, spec.SAVED_MARKS)
            if not check["ok"]:
                problems.append(f"seed {seed}: verify_run fails now: {check['reasons'][:3]}")
                continue
        for mark in marks_for(tiers):
            row = (result.get("marks") or {}).get(str(mark))
            if not row:
                problems.append(f"seed {seed}: mark {mark} missing in result.json")
                continue
            path = Path(row["path"]).resolve()
            if common.sha256_file(path) != row["sha256"]:
                problems.append(f"seed {seed}: mark {mark} does not hash to result.json's sha")
                continue
            try:
                rel = path.relative_to(art)
            except ValueError:
                problems.append(f"seed {seed}: {path} is not under the artifacts root {art}")
                continue
            cell = spec.cell_label(mark)
            out.append(
                {
                    "path": str(rel),
                    "root": "artifacts_root",
                    "sha256": row["sha256"],
                    "role": f"FRP-v3 {cell} seed {seed} (Phase R candidate hero)",
                    "approved": APPROVAL if mark == spec.PRIMARY_MARK else approved_t2,
                    "pinned_from": {
                        "train_result": str(run / "result.json"),
                        "result_sha256": common.sha256_file(run / "result.json"),
                        "train_commit": commit,
                        "train_ratification_sha256": ratif.get("sha256"),
                        "verify_run_ok": bool(verify),
                    },
                }
            )
    if problems:
        raise PinRefused("; ".join(problems))
    return out


def merged_allowlist(raw: Dict[str, Any], entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """``raw`` plus the new entries (an identical existing entry is kept, a sha with another
    path is refused)."""
    rows = list(raw["checkpoints"])
    by_sha = {r["sha256"]: r for r in rows}
    for e in entries:
        old = by_sha.get(e["sha256"])
        if old is None:
            rows.append(dict(e))
            by_sha[e["sha256"]] = e
        elif old.get("path") != e["path"] or old.get("root", "checkpoint_root") != e["root"]:
            raise PinRefused(f"{e['sha256'][:12]} is already allow-listed at {old.get('path')}")
    return {**raw, "note": ALLOWLIST_NOTE, "checkpoints": rows}


def write_allowlist(path: Path, raw: Dict[str, Any]) -> None:
    data = json.dumps(raw, indent=2) + "\n"
    tmp = Path(f"{path}.tmp-{os.getpid()}")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)
    jobspec.load_allowlist(path)  # it must still load


def commit_allowlist(repo: Path, path: Path, n: int) -> str:
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    others = [line for line in status if line.strip() and not line.endswith(rel)]
    if others:
        raise PinRefused(f"other tracked changes in the checkout: {others[:5]}")
    subprocess.run(["git", "-C", str(repo), "add", "--", rel], check=True)
    msg = (
        f"frp-v3 Phase R RunPod: pin {n} trained FRP-v3 checkpoint(s) on the upload allow-list "
        "(from train_driver status, verified)"
    )
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg, "--", rel], check=True)
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def allowlist_uncommitted(repo: Path, path: Path) -> bool:
    """True when the allow-list differs from HEAD's copy (e.g. an earlier ``pin --write``)."""
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    out = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel])
    return out.returncode != 0


def add_arguments(p: argparse.ArgumentParser) -> None:
    """The pin options (shared by ``pin.py`` and ``cli.py pin``)."""
    p.add_argument("--tiers", default="1", help="1 (M3@60000, default) or 1,2 (+ M3@30000)")
    p.add_argument("--train-root", type=Path, default=None)
    p.add_argument("--write", action="store_true", help="update checkpoint_allowlist.json")
    p.add_argument("--commit", action="store_true", help="--write and commit that one file")
    p.add_argument(
        "--tier2-approval",
        default=None,
        help="--tiers 1,2 only: the user's approval of the five M3@30000 uploads (chat date + "
        "quote), recorded in the entries",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_arguments(p)
    return run(p.parse_args(argv))


def run(a: argparse.Namespace) -> int:
    try:
        tiers = sorted({int(t) for t in str(a.tiers).split(",") if t.strip()})
    except ValueError:
        tiers = []
    if tiers not in ([1], [1, 2]):
        print("--tiers must be 1 or 1,2", file=sys.stderr)
        return 2
    try:
        entries = training_entries(tiers, a.train_root, tier2_approval=a.tier2_approval)
        raw = json.loads(jobspec.ALLOWLIST_PATH.read_text(encoding="utf-8"))
        new = merged_allowlist(raw, entries)
    except PinRefused as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    added = len(new["checkpoints"]) - len(raw["checkpoints"])
    print(json.dumps({"tiers": tiers, "entries": entries, "new_entries": added}, indent=1))
    if not (a.write or a.commit):
        print("dry run: --write updates the allow-list, --commit also commits it", file=sys.stderr)
        return 0
    if added:
        write_allowlist(jobspec.ALLOWLIST_PATH, new)
    # nothing new but an earlier --write left the pins uncommitted: commit them now (export
    # refuses a dirty checkout)
    pending = a.commit and not added and allowlist_uncommitted(REPO, jobspec.ALLOWLIST_PATH)
    if a.commit and not added and not pending:
        print(json.dumps({"committed": None, "note": "allow-list already committed"}))
    if a.commit and (added or pending):
        try:
            head = commit_allowlist(REPO, jobspec.ALLOWLIST_PATH, added or len(entries))
        except (PinRefused, subprocess.CalledProcessError) as exc:
            print(f"refusing to commit: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"committed": head}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
