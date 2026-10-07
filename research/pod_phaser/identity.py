#!/usr/bin/env python3
"""Blinded Mac <-> pod identity check of the Phase R engine (addendum P1 section 5).

The sample is fixed by the profile and re-derived here (fail closed): 8 fresh worlds from the
study's fidelity domain (``dev_screen.screen_seeds``, checked disjoint from every bank of the
namespace report and from the training exclusion file) and six nested units (8 worlds, H10000
with the exact H5000 prefix) + six direct-H5000 controls, each played through the study's own
``evaluate.run_unit`` with exactly a Phase R shard's settings (pinned config and profile digests,
2 torch threads, v8(8), row-wise vector61, checkpoints snapshotted by sha256, strict balanced
rosters ``common.design_rows``).

Blinding: each side keeps, per episode, only HMAC-SHA256 under a random key ``K`` (``prepare``,
create-only, 0600; uploaded to the identity pod as a declared JSON) of the entry's canonical JSON
with every key containing ``seconds`` removed at any depth, plus one HMAC per top-level field, and
per-unit wall seconds (the 4x rule's input). No record and no metric is kept or printed.

Usage (``--study`` defaults to this branch's profile, FRP-v5-S2)::

    python -m research.pod_phaser.identity plan     [--commit P]       # read-only: the sample
    python -m research.pod_phaser.identity prepare  --commit P         # the key (create-only)
    python -m research.pod_phaser.identity mac      --commit P         # the Mac half (3 slots)
    python -m research.pod_phaser.identity unit     --commit P --index I --side mac|pod
    python -m research.pod_phaser.identity compare  --commit P [--final]
    python -m research.pod_phaser.identity verdict  --commit P

``unit --side pod`` is what the identity pod's tasks run; ``mac`` runs the six Mac units as
children (at most 3 at a time; each holds one shared slot and checks the AC / lid / thermal
guard itself). ``compare`` refuses while a side is incomplete unless ``--final`` (then FAIL);
it writes the verdict create-only and deletes the Mac copy of ``K``.
"""

from __future__ import annotations

import os

THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
}
os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
if __name__ == "__main__":  # a unit: cap BLAS/OpenMP threads before numpy/torch load (as a shard)
    os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
import json  # noqa: E402
import secrets  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.pod_phaser import profile as profiles  # noqa: E402
from research.pod_phaser.profile import StudyProfile  # noqa: E402

KEY_SCHEMA = "pod-phaser-identity-key/v1"
DIGEST_SCHEMA = "pod-phaser-identity-digests/v1"
VERDICT_SCHEMA = "pod-phaser-identity-verdict/v1"
SIDES = ("mac", "pod")
SLOT_TIMEOUT_SECONDS = {"mac": 3600.0, "pod": 600.0}
MAC_WORKERS = 3
DROPPED_KEY_FRAGMENT = "seconds"


class IdentityError(RuntimeError):
    """The identity check cannot run or conclude (fail closed)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- the sample


def identity_worlds(profile: StudyProfile) -> List[int]:
    """The profile's identity worlds, re-derived and equal to the addendum's printed list."""
    spec, ns = profile.spec, profile.mod("namespaces")
    worlds = [
        int(w)
        for w in ns.bank(spec.FIDELITY_DOMAIN, profile.identity_purpose, profile.identity_worlds)
    ]
    if tuple(worlds) != tuple(profile.identity_worlds_pinned):
        raise IdentityError(f"identity worlds {worlds} differ from the addendum's")
    return worlds


def world_problems(profile: StudyProfile, worlds: Sequence[int]) -> List[str]:
    """The identity worlds must be disjoint from every bank of the namespace report and from the
    training exclusion file (fail closed: an unreadable report is a problem)."""
    try:
        report = profile.mod("namespaces").load_namespace_report()
        exclusions = set(
            json.loads(Path(report["training_exclusions"]["path"]).read_text(encoding="utf-8"))
        )
    except Exception as exc:  # noqa: BLE001
        return [f"namespace report unreadable: {exc}"]
    problems = []
    for name, bank in sorted((report.get("banks") or {}).items()):
        clash = sorted(set(worlds) & {int(v) for v in bank})
        if clash:
            problems.append(f"identity worlds in bank {name}: {clash}")
    clash = sorted(set(worlds) & {int(v) for v in exclusions})
    if clash:
        problems.append(f"identity worlds in the training exclusion file: {clash}")
    if len(set(worlds)) != len(worlds):
        problems.append("identity worlds repeat")
    return problems


def plan_units(profile: StudyProfile) -> List[Tuple[Any, Any]]:
    """``[(nested unit, control unit)]`` of the sample, in the profile's order."""
    spec, ev = profile.spec, profile.mod("evaluate")
    worlds = tuple(identity_worlds(profile))
    out = []
    for i, (hero, seed, mix) in enumerate(profile.identity_units):
        if mix not in spec.MIXES:
            raise IdentityError(f"unknown mix {mix}")
        group = f"identity|{i}"
        nested = ev.Unit(
            unit_id=f"identity|{hero}|s{int(seed)}|{mix}",
            hero=hero,
            seed=int(seed),
            mix=mix,
            worlds=worlds,
            horizon=spec.H10000,
            prefix=spec.H5000,
            tier=spec.TIER_PRIMARY,
            group=group,
        )
        control = ev.Unit(
            unit_id=f"identity-control|{hero}|s{int(seed)}|{mix}",
            hero=hero,
            seed=int(seed),
            mix=mix,
            worlds=(worlds[0],),
            horizon=spec.H5000,
            control=True,
            tier=spec.TIER_PRIMARY,
            group=group,
        )
        out.append((nested, control))
    return out


def plan_digest(profile: StudyProfile) -> str:
    units = [[dataclasses.asdict(u) for u in pair] for pair in plan_units(profile)]
    payload = {
        "study": profile.study_id,
        "purpose": profile.identity_purpose,
        "units": units,
        "dropped_key_fragment": DROPPED_KEY_FRAGMENT,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def expected_episodes(profile: StudyProfile, index: int) -> List[str]:
    ev = profile.mod("evaluate")
    nested, control = plan_units(profile)[int(index)]
    return ev.unit_record_names(nested) + ev.unit_record_names(control)


def unit_cost(unit: Any) -> int:
    return int(unit.horizon) * len(unit.worlds)


# ---------------------------------------------------------------- blinding


def strip_seconds(value: Any) -> Any:
    """Drop every mapping key that contains ``seconds`` (wall timings), at any depth."""
    if isinstance(value, Mapping):
        return {
            str(k): strip_seconds(v) for k, v in value.items() if DROPPED_KEY_FRAGMENT not in str(k)
        }
    if isinstance(value, (list, tuple)):
        return [strip_seconds(v) for v in value]
    return value


def canonical(value: Any) -> bytes:
    return json.dumps(
        strip_seconds(value), sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")


def salted_digests(key: bytes, entry: Mapping[str, Any]) -> Dict[str, Any]:
    """HMAC-SHA256 under ``key`` of the whole entry and of each top-level field."""
    clean = strip_seconds(dict(entry))
    return {
        "digest": hmac.new(key, canonical(clean), hashlib.sha256).hexdigest(),
        "fields": {
            str(k): hmac.new(key, canonical({"v": v}), hashlib.sha256).hexdigest()
            for k, v in sorted(clean.items())
        },
    }


def key_path(profile: StudyProfile, commit: str) -> Path:
    return profile.identity_root(commit) / "key.json"


def load_key(profile: StudyProfile, commit: str) -> bytes:
    path = key_path(profile, commit)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IdentityError(f"identity key unreadable at {path}: {exc}") from exc
    if doc.get("schema") != KEY_SCHEMA or doc.get("commit") != commit:
        raise IdentityError(f"{path} is not this commit's identity key")
    key = str(doc.get("key") or "")
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise IdentityError(f"{path}: malformed key")
    return bytes.fromhex(key)


def prepare(profile: StudyProfile, commit: str) -> Path:
    """Write the identity key create-only (0600); refuses once a verdict exists."""
    if verdict_path(profile, commit).exists():
        raise IdentityError("a verdict exists: the identity check is concluded")
    path = key_path(profile, commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        {"schema": KEY_SCHEMA, "commit": commit, "key": secrets.token_hex(32)}, sort_keys=True
    ).encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise IdentityError(f"{path} exists (create-only)") from exc
    with os.fdopen(fd, "wb") as fh:
        fh.write(body)
    return path


# ---------------------------------------------------------------- one unit on one side


def side_dir(profile: StudyProfile, commit: str, side: str, index: int) -> Path:
    return profile.identity_root(commit) / side / f"unit-{int(index)}"


def snapshot_dir(profile: StudyProfile, commit: str, index: int) -> Path:
    """Both sides snapshot to the SAME absolute path (any path in a record is then equal)."""
    return profile.identity_root(commit) / "snap" / f"unit-{int(index)}"


def run_side(profile: StudyProfile, commit: str, index: int, side: str) -> Path:
    """Play one sample unit (+ its control) on this machine; write the digests create-only."""
    if side not in SIDES:
        raise IdentityError(f"--side must be one of {SIDES}")
    common, ev, spec = profile.mod("common"), profile.mod("evaluate"), profile.spec
    on_cloud = common.podenv.on_cloud()
    if (side == "pod") != on_cloud:
        raise IdentityError(f"--side {side} on a {'pod' if on_cloud else 'Mac'}")
    units = plan_units(profile)
    if not 0 <= int(index) < len(units):
        raise IdentityError(f"--index must be in 0..{len(units) - 1}")
    nested, control = units[int(index)]
    out = side_dir(profile, commit, side, index)
    if out.exists():
        raise IdentityError(f"{out} exists (create-only)")
    git = common.git_state()
    if git.get("commit") != commit or common.code_dirty_paths():
        raise IdentityError(f"code is not the clean commit {commit[:12]}: {git}")
    from research.pod_phaser import codeid

    ratify = profile.mod("ratify")
    try:
        ratification = ratify.load_ratification()
    except Exception as exc:  # noqa: BLE001
        raise IdentityError(f"ratification: {exc}") from exc
    if ratification.get("commit") != commit:
        raise IdentityError("the ratification does not bind this commit")
    if not on_cloud:  # the git objects are on the Mac only; the pod re-checks the archive tree
        problems = codeid.ratification_problems(profile, commit, ratification)
        if problems:
            raise IdentityError("; ".join(problems))
    worlds = identity_worlds(profile)
    problems = world_problems(profile, worlds)
    if problems:
        raise IdentityError("; ".join(problems))
    key = load_key(profile, commit)
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        raise IdentityError(f"refusing to start: {refusal}")
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise IdentityError("deployment config bytes differ from the pinned config")
    slots = common.acquire_slots(1, SLOT_TIMEOUT_SECONDS[side])
    try:
        state = common.guard_state()  # re-read after the slot wait
        refusal = common.require_guard_ok(state)
        if refusal:
            raise IdentityError(f"refusing to start after the slot wait: {refusal}")
        common.configure_torch(2)
        load_and_initialize_config(str(ds.DEFAULT_CONFIG))
        base = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
        if base.digest != spec.PROFILE_DIGEST:
            raise IdentityError("profile digest differs from the pinned promotion-v2 digest")
        if (
            dataclasses.replace(base, scored_horizon=spec.H10000).digest
            != spec.PROFILE_DIGEST_H10000
        ):
            raise IdentityError("H10000 profile digest differs from the pinned digest")
        heroes = ev.resolve_heroes([nested, control])
        path, sha = heroes[(nested.hero, int(nested.seed))]
        needed = {s: str(spec.CHECKPOINT_DIR / n) for n, s in ds.POOL}
        needed[sha] = path
        snap = snapshot_dir(profile, commit, index)
        snap.mkdir(parents=True, exist_ok=True)
        snapshots = ev.snapshot(needed, snap)
        lookup = ds.agent_lookup(snapshots)
        rows = {(r["mix"], int(r["world_seed"])): r for r in common.design_rows(worlds)}
        episodes: Dict[str, Any] = {}
        walls: Dict[str, float] = {}
        costs: Dict[str, int] = {}
        for unit in (nested, control):
            entries, wall = ev.run_unit(unit, ("checkpoint", snapshots[sha]), rows, lookup, base)
            walls[unit.unit_id], costs[unit.unit_id] = float(wall), unit_cost(unit)
            for entry in entries:
                entry["hero_sha256"] = sha
                episodes[ev.record_name(entry)] = salted_digests(key, entry)
        for s, p in snapshots.items():
            if common.sha256_file(p) != s:
                raise IdentityError(f"snapshot {p} changed during the unit")
    finally:
        common.release_slots(slots)
    want = expected_episodes(profile, index)
    if sorted(episodes) != sorted(want):
        raise IdentityError(f"episodes {sorted(episodes)} != plan {sorted(want)}")
    doc = {
        "schema": DIGEST_SCHEMA,
        "study": profile.study_id,
        "commit": commit,
        "side": side,
        "index": int(index),
        "plan_digest": plan_digest(profile),
        "units": [nested.unit_id, control.unit_id],
        "hero_sha256": sha,
        "key_sha256": hashlib.sha256(key).hexdigest(),
        "episodes": episodes,
        "unit_wall_seconds": walls,
        "unit_cost_frame_worlds": costs,
        "platform": common.podenv.platform_record(),
        "cpu_model": os.environ.get(f"{profile.env_prefix}CPU_MODEL"),
        "ratification_sha256": ratification.get("sha256"),
        "guard_at_start": state,
        "created_utc": utc_now(),
    }
    out.mkdir(parents=True)
    common.write_new_json(out / "digests.json", doc)
    return out / "digests.json"


# ---------------------------------------------------------------- the Mac half


def mac_half(profile: StudyProfile, commit: str, workers: int = MAC_WORKERS) -> Dict[str, Any]:
    """Run every Mac unit still missing as a child (at most ``workers`` at once)."""
    if verdict_path(profile, commit).exists():
        raise IdentityError("a verdict exists: the identity check is concluded")
    todo = [
        i
        for i in range(len(profile.identity_units))
        if not (side_dir(profile, commit, "mac", i) / "digests.json").is_file()
    ]
    running: List[Tuple[int, subprocess.Popen]] = []
    codes: Dict[int, int] = {}
    env = dict(os.environ, **THREAD_ENV, PYTHONDONTWRITEBYTECODE="1")
    queue = list(todo)
    while queue or running:
        while queue and len(running) < int(workers):
            i = queue.pop(0)
            argv = [
                sys.executable,
                "-m",
                "research.pod_phaser.identity",
                "unit",
                "--study",
                profile.study_id,
                "--commit",
                commit,
                "--index",
                str(i),
                "--side",
                "mac",
            ]
            running.append((i, subprocess.Popen(argv, cwd=str(REPO), env=env)))
            time.sleep(1.0)
        for i, proc in list(running):
            rc = proc.poll()
            if rc is not None:
                codes[i] = rc
                running.remove((i, proc))
        time.sleep(2.0)
    return {"ran": todo, "exit_codes": codes, "ok": all(c == 0 for c in codes.values())}


# ---------------------------------------------------------------- comparison / verdict


def verdict_path(profile: StudyProfile, commit: str) -> Path:
    return profile.identity_root(commit) / "verdict.json"


def load_side(profile: StudyProfile, commit: str, side: str, index: int) -> Optional[Dict]:
    path = side_dir(profile, commit, side, index) / "digests.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def side_problems(doc: Mapping[str, Any], profile, commit, side, index, digest) -> List[str]:
    problems = []
    for key, want in (
        ("schema", DIGEST_SCHEMA),
        ("study", profile.study_id),
        ("commit", commit),
        ("side", side),
        ("index", int(index)),
        ("plan_digest", digest),
    ):
        if doc.get(key) != want:
            problems.append(f"{side} unit {index}: {key} {doc.get(key)!r} != {want!r}")
    platform = (doc.get("platform") or {}).get("platform")
    if (side == "pod") != (platform == "runpod-pod"):
        problems.append(f"{side} unit {index}: platform {platform!r}")
    return problems


def unit_rates(docs: Sequence[Mapping[str, Any]], nested_only: bool) -> List[float]:
    """Seconds per frame-world of every timed entry (``nested_only``: the nested H10000 units,
    i.e. not the small direct-H5000 controls whose fixed overhead dominates)."""
    out = []
    for d in docs:
        walls = d.get("unit_wall_seconds") or {}
        costs = d.get("unit_cost_frame_worlds") or {}
        for uid, wall in walls.items():
            cost = costs.get(uid)
            if not cost or (nested_only and str(uid).startswith("identity-control")):
                continue
            out.append(float(wall) / float(cost))
    return out


def unit_hero(unit_id: str) -> str:
    """The hero label of an identity unit id (``identity|<hero>|s<seed>|<mix>``)."""
    parts = str(unit_id).split("|")
    return parts[1] if len(parts) > 1 else ""


def class_rates(docs: Sequence[Mapping[str, Any]], slow_heroes: Sequence[str]) -> Dict[str, Any]:
    """S2 P1 section 3: the nested units' rates (s/fw) per speed class, ``slow`` = a hero in
    ``slow_heroes`` (the 67-D sight hero), ``base`` = every other hero: slowest and mean."""
    rates: Dict[str, List[float]] = {"base": [], "slow": []}
    for d in docs:
        walls = d.get("unit_wall_seconds") or {}
        costs = d.get("unit_cost_frame_worlds") or {}
        for uid, wall in walls.items():
            cost = costs.get(uid)
            if not cost or str(uid).startswith("identity-control"):
                continue
            cls = "slow" if unit_hero(uid) in set(slow_heroes) else "base"
            rates[cls].append(float(wall) / float(cost))
    return {
        k: {
            "units": len(v),
            "slowest_seconds_per_frame_world": max(v) if v else None,
            "mean_seconds_per_frame_world": (sum(v) / len(v)) if v else None,
        }
        for k, v in rates.items()
    }


def timing(docs: Sequence[Mapping[str, Any]], slow_heroes: Sequence[str] = ()) -> Dict[str, Any]:
    wall = sum(sum((d.get("unit_wall_seconds") or {}).values()) for d in docs)
    cost = sum(sum((d.get("unit_cost_frame_worlds") or {}).values()) for d in docs)
    nested = unit_rates(docs, nested_only=True)
    every = unit_rates(docs, nested_only=False)
    return {
        "units": len(docs),
        "wall_seconds": round(wall, 3),
        "frame_worlds": int(cost),
        "seconds_per_frame_world": (wall / cost) if cost else None,
        # P1 E3: Phase R pod lifetimes are sized from the slowest nested unit
        "slowest_unit_seconds_per_frame_world": max(nested) if nested else None,
        "slowest_entry_seconds_per_frame_world": max(every) if every else None,
        "cpu_models": sorted({str(d.get("cpu_model")) for d in docs}),
        # S2 P1 section 3: per speed class (recorded for every profile; sizing reads it only for
        # a profile with slow_heroes)
        "classes": class_rates(docs, slow_heroes),
    }


def compare(profile: StudyProfile, commit: str, final: bool = False) -> Dict[str, Any]:
    """The verdict (create-only); refuses while a side is incomplete unless ``final``."""
    vpath = verdict_path(profile, commit)
    if vpath.exists():
        raise IdentityError(f"{vpath} exists: the identity check is concluded")
    digest = plan_digest(profile)
    n = len(profile.identity_units)
    docs = {s: {i: load_side(profile, commit, s, i) for i in range(n)} for s in SIDES}
    missing_units = [f"{s}/unit-{i}" for s in SIDES for i in range(n) if docs[s][i] is None]
    if missing_units and not final:
        raise IdentityError(f"incomplete: {missing_units} (run them, or --final to conclude FAIL)")
    problems: List[str] = []
    mismatched: Dict[str, List[str]] = {}
    missing_eps: List[str] = []
    compared = 0
    keys = set()
    for i in range(n):
        want = expected_episodes(profile, i)
        mac, pod = docs["mac"][i], docs["pod"][i]
        for side, doc in (("mac", mac), ("pod", pod)):
            if doc is not None:
                problems += side_problems(doc, profile, commit, side, i, digest)
                keys.add(doc.get("key_sha256"))
        for name in want:
            a = ((mac or {}).get("episodes") or {}).get(name)
            b = ((pod or {}).get("episodes") or {}).get(name)
            if a is None or b is None:
                missing_eps.append(f"unit-{i}/{name}")
                continue
            compared += 1
            if a.get("digest") != b.get("digest"):
                fa, fb = a.get("fields") or {}, b.get("fields") or {}
                mismatched[f"unit-{i}/{name}"] = sorted(
                    k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)
                )
    if len(keys) > 1:
        problems.append("the sides used different keys")
    expected = sum(len(expected_episodes(profile, i)) for i in range(n))
    ok = not problems and not mismatched and not missing_eps and compared == expected
    present = {s: [d for d in docs[s].values() if d is not None] for s in SIDES}
    kpath = key_path(profile, commit)
    key_sha = None
    if kpath.is_file():
        key_sha = hashlib.sha256(load_key(profile, commit)).hexdigest()
    verdict = {
        "schema": VERDICT_SCHEMA,
        "study": profile.study_id,
        "commit": commit,
        "plan_digest": digest,
        "status": "PASS" if ok else "FAIL",
        "expected_episodes": expected,
        "compared": compared,
        "mismatched": mismatched,
        "missing_episodes": missing_eps[:100],
        "missing_units": missing_units,
        "problems": problems,
        "final_flag": bool(final),
        "timing": {s: timing(present[s], profile.slow_heroes) for s in SIDES},
        "key_sha256": key_sha or (sorted(k for k in keys if k) or [None])[0],
        "rule": "PASS iff every planned episode is present on both sides and every salted "
        "digest is equal (addendum P1 section 5)",
        "created_utc": utc_now(),
    }
    profile.mod("common").write_new_json(vpath, verdict)
    if kpath.is_file():
        kpath.unlink()  # the Mac copy of K is discarded (its sha256 is in the verdict)
    return verdict


def load_verdict(profile: StudyProfile, commit: str) -> Optional[Dict[str, Any]]:
    path = verdict_path(profile, commit)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verdict_status(profile: StudyProfile, commit: str) -> str:
    """PASS / FAIL / NOT_RUN / INVALID (the verdict must be this commit's and this sample's)."""
    doc = load_verdict(profile, commit)
    if doc is None:
        return "NOT_RUN"
    if (
        doc.get("schema") != VERDICT_SCHEMA
        or doc.get("commit") != commit
        or doc.get("plan_digest") != plan_digest(profile)
    ):
        return "INVALID"
    return "PASS" if doc.get("status") == "PASS" else "FAIL"


# ---------------------------------------------------------------- CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "prepare", "mac", "unit", "compare", "verdict"):
        s = sub.add_parser(name)
        s.add_argument("--study", default=profiles.DEFAULT)
        s.add_argument("--commit", required=name != "plan")
        if name == "unit":
            s.add_argument("--index", type=int, required=True)
            s.add_argument("--side", choices=SIDES, required=True)
        if name == "compare":
            s.add_argument("--final", action="store_true")
        if name == "mac":
            s.add_argument("--workers", type=int, default=MAC_WORKERS)
    a = p.parse_args(argv)
    profile = profiles.get(a.study)
    try:
        if a.cmd == "plan":
            worlds = identity_worlds(profile)
            print(
                json.dumps(
                    {
                        "study": profile.study_id,
                        "worlds": worlds,
                        "world_problems": world_problems(profile, worlds),
                        "units": [[u.unit_id for u in pair] for pair in plan_units(profile)],
                        "episodes": sum(
                            len(expected_episodes(profile, i))
                            for i in range(len(profile.identity_units))
                        ),
                        "plan_digest": plan_digest(profile),
                        "verdict": verdict_status(profile, a.commit) if a.commit else None,
                    },
                    indent=1,
                )
            )
            return 0
        if a.cmd == "prepare":
            print(json.dumps({"key": str(prepare(profile, a.commit))}))
            return 0
        if a.cmd == "unit":
            print(json.dumps({"digests": str(run_side(profile, a.commit, a.index, a.side))}))
            return 0
        if a.cmd == "mac":
            out = mac_half(profile, a.commit, a.workers)
            print(json.dumps(out))
            return 0 if out["ok"] else 3
        if a.cmd == "compare":
            v = compare(profile, a.commit, a.final)
            print(json.dumps({k: v[k] for k in ("status", "compared", "expected_episodes")}))
            return 0 if v["status"] == "PASS" else 4
        print(json.dumps({"verdict": verdict_status(profile, a.commit)}))
        return 0
    except IdentityError as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
