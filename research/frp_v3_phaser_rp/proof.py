"""Mac byte-identity proof of the ``frp-v3-phase-r-v1`` wrapper (``cli proof``).

Plays the units of reference directories through the RUNNER's own path on this Mac
(``runner.run_local``: git archive of the clean HEAD commit, ``research.runpod_fanout.episode``
in a subprocess with the runner's numerics env, record stamps, per-world publish; ONE shared
CPU slot of pool 3, waiting for it), unpacks the bundles with the intake's
``bundle_entries`` and writes each frp-v3 entry with frp-v3's own ``common.write_new_json``,
then compares every file with the reference's file of the same name:

* ``--ref-smoke DIR`` (repeatable): a shard dir written by frp-v3's own CLI
  (``evaluate run --smoke-frames F --smoke-candidate C --shard K --shards N --out DIR``),
  i.e. literally what frp-v3 evaluate.py writes for those units;
* ``--ref-real DIR``: real (non-smoke) units written by ``_run_shard_body``'s per-unit path
  (``evaluate.run_unit`` + the shard's entry update + ``write_new_json``), for units whose
  hero exists before training (the incumbent).

A file passes when the only JSON paths that differ are timing keys (any key containing
``seconds``: ``unit_wall_seconds`` and the veto's own ``*_seconds_*`` diagnostics), and the
reference's timing values transplanted into the runner's copy give the reference's BYTES.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v3_phaser_rp import intake as intake_mod  # noqa: E402
from research.frp_v3_phaser_rp import jobs  # noqa: E402
from research.runpod_fanout import jobspec, runner  # noqa: E402

PROOF_SCHEMA = "frp-v3-phaser-rp/proof/v1"


def differing_paths(a: Any, b: Any, path: str = "") -> List[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for k in sorted(set(a) | set(b)):
            if (k in a) != (k in b):
                out.append(f"{path}/{k}")
                continue
            out += differing_paths(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            p for i, (x, y) in enumerate(zip(a, b)) for p in differing_paths(x, y, f"{path}/{i}")
        ]
    return [] if a == b and type(a) is type(b) else [path]


def _set(doc: Any, path: str, value: Any) -> None:
    parts = [p for p in path.split("/") if p != ""]
    node = doc
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _get(doc: Any, path: str) -> Any:
    node = doc
    for part in [p for p in path.split("/") if p != ""]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def compare_record_bytes(ref: bytes, got: bytes) -> Dict[str, Any]:
    """Timing-only equality of two frp-v3 record files (see the module docstring)."""
    ja, jb = json.loads(ref), json.loads(got)
    paths = differing_paths(ja, jb)
    timing_only = all(any("seconds" in comp for comp in p.split("/")) for p in paths)
    transplanted = copy.deepcopy(jb)
    if timing_only:
        for p in paths:
            _set(transplanted, p, copy.deepcopy(_get(ja, p)))
    again = (json.dumps(transplanted, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    return {
        "identical_bytes": ref == got,
        "timing_only": timing_only,
        "differing_paths": paths,
        "bytes_equal_after_timing_transplant": timing_only and again == ref,
        "deterministic_equal": jobspec.deterministic_bytes(ja) == jobspec.deterministic_bytes(jb),
        "ok": timing_only and again == ref,
    }


def _hero_entry(sha: str, path: Path, policy: Mapping[str, Any]) -> Dict[str, str]:
    path = Path(path).resolve()
    for root in jobspec.ALLOWLIST_ROOTS:
        base = Path(policy[root]).resolve()
        if path.is_relative_to(base):
            return {"path": str(path.relative_to(base)), "root": root, "sha256": sha}
    raise ValueError(f"{path} is under no allow-list root")


def references(
    smoke_dirs: Sequence[Path], real_dir: Optional[Path]
) -> Tuple[Optional[int], List[str], Dict[Tuple[str, int], Tuple[str, str]], List[Path]]:
    """(smoke frames, unit ids, heroes, reference record dirs)."""
    from research.frp_v3_20261005 import analysis, common, spec

    if bool(smoke_dirs) == bool(real_dir):
        raise ValueError("give --ref-smoke DIR... or --ref-real DIR")
    if real_dir:
        ref = common.read_json(Path(real_dir) / "reference.json")
        units = list(ref["units"])
        champion = (str(spec.CHECKPOINT_DIR / spec.PARENT[0]), spec.PARENT[1])
        heroes = {(analysis.INCUMBENT, s): champion for s in spec.SEEDS}
        return None, units, heroes, [Path(real_dir) / "records"]
    smoke: Optional[int] = None
    units: List[str] = []
    heroes: Dict[Tuple[str, int], Tuple[str, str]] = {}
    for d in smoke_dirs:
        intent = common.read_json(Path(d) / "intent.json")
        if intent.get("smoke_frames") is None:
            raise ValueError(f"{d} is not a smoke shard")
        if smoke is not None and intent["smoke_frames"] != smoke:
            raise ValueError("the reference shards differ in --smoke-frames")
        smoke = int(intent["smoke_frames"])
        units += [u for u in intent["my_units"] if u not in units]
        for key, row in intent["heroes"].items():
            label, _, seed = key.rpartition("|s")
            heroes[(label, int(seed))] = (row["path"], row["sha256"])
    return smoke, units, heroes, [Path(d) / "records" for d in smoke_dirs]


def prove(
    smoke_dirs: Sequence[Path],
    real_dir: Optional[Path],
    out: Path,
    slot_timeout: float,
    repo: Path = REPO,
) -> Dict[str, Any]:
    from research.frp_v3_20261005 import common

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists (create-only)")
    # The episodes run HEAD's git archive (run_local); this process builds the job and
    # compares, so only uncommitted edits of the code it imports would be a problem.
    state = jobs.checkout_state(repo)
    tracked = jobs._git(repo, "diff", "--name-only", "HEAD", "--", *jobs.PROOF_CODE_PATHS)
    if tracked.returncode != 0 or tracked.stdout.strip():
        raise ValueError(f"uncommitted changes in the proof's code: {tracked.stdout.split()[:5]}")
    smoke, unit_ids, heroes, ref_dirs = references(smoke_dirs, real_dir)
    units = jobs.select_units((1, 2), smoke, unit_ids)
    kind = "real" if real_dir else "smoke"
    job = jobs.build_job(units, heroes, f"frp3-proof-{kind}", state["commit"], 60, smoke)
    policy = jobspec.load_policy()
    allow = dict(jobspec.load_allowlist())
    for (_label, _seed), (path, sha) in heroes.items():
        if sha not in allow:  # local proof only (the file allow-list is not changed)
            allow[sha] = _hero_entry(sha, Path(path), policy)
    job = jobspec.validate_job(job, policy, allow)
    out.mkdir(parents=True)
    jobs.write_create_only(out / "job.json", jobs.json_bytes(job))
    rc = runner.run_local(job, policy, allow, out / "run", slot_timeout=slot_timeout)
    records = runner.load_records(out / "run")
    units_by_key = intake_mod.job_units(job)
    shard = out / "shard"
    (shard / "records").mkdir(parents=True)
    names: List[str] = []
    for key in sorted(records):
        ep, unit = units_by_key[key]
        intake_mod.check_stamps(key, records[key], ep, job)
        for name, entry in intake_mod.bundle_entries(records[key], ep, unit):
            common.write_new_json(shard / "records" / name, entry)
            names.append(name)
    compared: Dict[str, Any] = {}
    for name in sorted(names):
        ref = next((d / name for d in ref_dirs if (d / name).is_file()), None)
        if ref is None:
            compared[name] = {"ok": False, "why": "no reference record"}
            continue
        compared[name] = compare_record_bytes(
            ref.read_bytes(), (shard / "records" / name).read_bytes()
        )
    expected = sum(len(u.worlds) for u in units)
    report = {
        "schema": PROOF_SCHEMA,
        "kind": kind,
        "created_utc": jobs.utc_now(),
        "commit": state["commit"],
        "smoke_frames": smoke,
        "units": unit_ids,
        "records_expected": expected,
        "records_compared": len(compared),
        "run_local_exit_code": rc,
        "all_ok": rc == 0 and len(compared) == expected and all(c["ok"] for c in compared.values()),
        "identical_bytes": sum(bool(c.get("identical_bytes")) for c in compared.values()),
        "timing_only_differences": sum(
            bool(c.get("ok")) and not c.get("identical_bytes") for c in compared.values()
        ),
        "differing_timing_paths": sorted(
            {p for c in compared.values() for p in c.get("differing_paths", [])}
        ),
        "references": [str(d) for d in ref_dirs],
        "rule": "equal up to timing keys (any key containing 'seconds'); reference timing "
        "values transplanted into the runner's copy reproduce the reference's bytes",
        "records": compared,
        "platform": sorted(
            {(r.get("platform") or {}).get("platform_id") for r in records.values()}
        ),
    }
    jobs.write_create_only(out / "proof.json", jobs.json_bytes(report))
    return report


def main(a) -> int:
    try:
        report = prove(list(a.ref_smoke), a.ref_real, a.out, a.slot_timeout)
    except (ValueError, FileExistsError, jobspec.JobError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=1))
    return 0 if report["all_ok"] else 1
