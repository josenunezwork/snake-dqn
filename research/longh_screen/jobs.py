"""LH-1 job files: the fixed design, the episode list and its validation (pure + config).

A job (``lh1-job/v1``) is the complete, hashable episode plan of one LH-1 screen or of the
shared calibration. Its intent (``<job>.intent.json``) is written beside it, create-only,
before any episode runs. Episodes are paired across arms on shared worlds (the strict
balanced rosters of ``dev_screen._design_rows``; one seed list shared by the three mixes).

Roles:

* ``main`` -- every arm on every world, SIMD, nested horizon ``horizon`` (10000);
* ``prefix_control`` -- the first ``k`` worlds per mix of an arm, SIMD, horizon
  ``prefix_frames`` (5000): each record must equal the H5000 prefix of its ``main`` episode;
* ``live_parity`` -- calibration only: the incumbent on the first worlds per mix on the
  live engine at ``horizon``; each record must equal its SIMD ``main`` record.

``rules`` is the LH-1 rule set the analysis applies (``decide.REGISTERED_RULES`` for the
calibration, which derives the adopted set itself; for a real screen, the set an ADOPTABLE
calibration summary froze, named by ``rules_source``).

Shards: every episode of one paired (world, mix) row -- all arms, all roles -- goes to the
same shard, rows round-robin over the shards (:func:`shard_of`). With 3 shards and 3 mixes a
shard is one mix: every arm is spread over all shards, and each shard sees every
(arm, mix) key's 32 main episodes (the thermal guard's slowdown detector arms at 20).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from research.longh_screen import arms as arms_mod
from research.longh_screen import decide

JOB_SCHEMA = "lh1-job/v1"
ENTRY_SCHEMA = "lh1-episode/v1"
INTENT_SCHEMA = "lh1-intent/v1"
AUTHORITY = {
    "screen": "screen (Tier-1, non-authoritative): LH-1 long-horizon screen",
    "calibration": "Tier-1 calibration (non-authoritative; no candidate, no promotion claim)",
}
KINDS = ("screen", "calibration")
ROLES = ("main", "prefix_control", "live_parity")
ENGINES = ("simd", "live")
MIXES = ("frozen", "scripted", "mixed")
PROFILE_NAME = "promotion-v2-watch-rect"
HORIZON = 10000
PREFIX_FRAMES = 5000
TRAJECTORY_STRIDE = 50
# promotion-v2-watch-rect with only scored_horizon = 10000 (observation_progress_horizon and
# world max_frames stay 5000). New digest: no strict or screen package pins it. It equals the
# derived profile of the RunPod v8 long-horizon bank (Tier-1 planning data, same recipe).
PROFILE_DIGEST_H10000 = "c882e07fb7179c01feed5380aeae228113975442bb10ab8840bc58a0011f5b15"
PROFILE_DIGEST_H5000 = "d396d3ed93e3a264d050674887eb47e59de67d3c6696c2c41fa5f8b145ea0e8b"
PINNED_PROFILE_DIGESTS = {HORIZON: PROFILE_DIGEST_H10000, PREFIX_FRAMES: PROFILE_DIGEST_H5000}

SCREEN_WORLDS_PER_MIX = 48
SCREEN_PREFIX_CONTROL_WORLDS = 3  # per mix, per arm
MAX_CANDIDATES = 3  # candidates declared together may share one incumbent arm
CALIBRATION_WORLDS_PER_MIX = 32
CALIBRATION_PREFIX_CONTROL_WORLDS = 8  # per mix, incumbent: 24 H5000 episodes (gate-1 b)
CALIBRATION_OTHER_PREFIX_CONTROL_WORLDS = 1  # per mix, V7 and T: 6 more (their C1 prefixes)
CALIBRATION_LIVE_WORLDS = 4  # per mix, incumbent only: 12 live H10000 episodes

CALIBRATION_DOMAIN = "apex-lh1-calibration-v1"
CALIBRATION_SMOKE_DOMAIN = "apex-lh1-calibration-smoke-v1"
LH1_FIXED_DOMAINS = (CALIBRATION_DOMAIN, CALIBRATION_SMOKE_DOMAIN)
SCREEN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,30}[a-z0-9]$")
NAMESPACE = "worlds"
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
CALIBRATION_ROOT = ARTIFACTS / "lh1-calibration-20261004" / "run-v1"
CALIBRATION_JOB = Path(__file__).resolve().parent / "calibration_v1.json"
CALIBRATION_CONTRASTS = (
    # Negative control: the released v8 against the v7 it replaced -- the real promotion
    # LH-1 must not block (memo B: "v7 comes out CLEAR").
    {"name": "negative_control", "candidate": "I", "reference": "V7"},
    # Positive control: the growth-ceiling front-loading arm T against the released v8,
    # which LH-1 exists to stop (memo B: "T is BLOCKed").
    {"name": "positive_control", "candidate": "T", "reference": "I"},
)
EPISODE_KEYS = {
    "study",
    "arm",
    "role",
    "engine",
    "mix",
    "world_seed",
    "world_index",
    "horizon",
    "roster_member_sha256s",
}
JOB_KEYS = {
    "schema",
    "kind",
    "job_id",
    "study",
    "repo_commit",
    "smoke",
    "domain",
    "namespace",
    "worlds_per_mix",
    "seeds",
    "mixes",
    "horizon",
    "prefix_frames",
    "trajectory_stride",
    "profile_name",
    "profile_digests",
    "arms",
    "contrasts",
    "prefix_control_worlds",
    "live_parity_worlds",
    "max_wall_minutes",
    "rules",
    "rules_source",
    "checkpoints",
    "episodes",
}
RULES_SOURCE_REGISTERED = "registered (memo B, LH-1 as pre-registered)"
CALIBRATION_SUMMARY_SOURCE = re.compile(r"^calibration-summary:[0-9a-f]{64}$")


def screen_domain(screen_id: str, smoke: bool = False) -> str:
    if not SCREEN_ID_RE.match(screen_id):
        raise ValueError(f"screen id {screen_id!r} must match {SCREEN_ID_RE.pattern}")
    return f"apex-lh1-screen-{screen_id}-{'smoke-' if smoke else ''}v1"


def screen_root(screen_id: str) -> Path:
    return ARTIFACTS / f"lh1-screen-{screen_id}" / "run-v1"


def load_profile(horizon: int, *, smoke: bool = False) -> Any:
    """The pinned promotion-v2-watch-rect profile with ``scored_horizon = horizon``.

    Real runs accept only the two pinned horizons and verify their digests (H10000's is new
    and pinned here; H5000's is the governance profile). Smoke runs may use any horizon.
    """
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    if ds.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise SystemExit("deployment config sha256 differs from the pinned config")
    if ds.PROFILE_DIGEST != PROFILE_DIGEST_H5000:
        raise SystemExit("dev_screen's pinned H5000 profile digest changed")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(PROFILE_NAME, ds.HORIZON)
    if profile.digest != PROFILE_DIGEST_H5000:
        raise SystemExit("profile digest differs from the pinned promotion-v2 profile")
    if int(horizon) != ds.HORIZON:
        profile = dataclasses.replace(profile, scored_horizon=int(horizon))
    pinned = PINNED_PROFILE_DIGESTS.get(int(horizon))
    if pinned is None and not smoke:
        raise SystemExit(f"horizon {horizon} has no pinned profile digest (smoke only)")
    if pinned is not None and profile.digest != pinned:
        raise SystemExit(f"H{horizon} profile digest {profile.digest} differs from the pin")
    return profile


def episode_key(ep: Mapping[str, Any]) -> str:
    return (
        f"{ep['role']}/{ep['engine']}-h{int(ep['horizon'])}/"
        f"{ep['arm']}-{ep['mix']}-{int(ep['world_seed'])}.json"
    )


def spec_sha256(ep: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(ep, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_job(
    kind: str,
    commit: str,
    arms: Mapping[str, Mapping[str, Any]],
    contrasts: Sequence[Mapping[str, str]],
    *,
    domain: str,
    job_id: str,
    worlds_per_mix: int,
    prefix_control_worlds: Mapping[str, int],
    live_parity_worlds: Mapping[str, int],
    horizon: int = HORIZON,
    prefix_frames: int = PREFIX_FRAMES,
    trajectory_stride: int = TRAJECTORY_STRIDE,
    max_wall_minutes: float = 120.0,
    smoke: bool = False,
    mixes: Sequence[str] = MIXES,
    rules: Optional[Mapping[str, Any]] = None,
    rules_source: str = RULES_SOURCE_REGISTERED,
) -> Dict[str, Any]:
    """The paired episode plan (live first, then main, then prefix controls)."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.evaluation.strict_promotion import scripted_agent

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    seeds = ds.screen_seeds(int(worlds_per_mix), domain, NAMESPACE)
    index = {seed: i for i, seed in enumerate(seeds)}
    rows = [r for r in ds._design_rows(seeds) if r["mix"] in mixes]
    rows.sort(key=lambda r: (index[int(r["world_seed"])], MIXES.index(r["mix"])))
    scripted = {scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")}
    used = {arms_mod.checkpoint_sha256(arm) for arm in arms.values()}
    study = f"lh1-{kind}"
    episodes: List[Dict[str, Any]] = []

    def add(row: Mapping[str, Any], arm: str, role: str, engine: str, h: int) -> None:
        roster = [slot["member_sha256"] for slot in row["slots"]]
        used.update(s for s in roster if s not in scripted)
        episodes.append(
            {
                "study": study,
                "arm": arm,
                "role": role,
                "engine": engine,
                "mix": row["mix"],
                "world_seed": int(row["world_seed"]),
                "world_index": index[int(row["world_seed"])],
                "horizon": int(h),
                "roster_member_sha256s": roster,
            }
        )

    for row in rows:
        for arm, worlds in live_parity_worlds.items():
            if index[int(row["world_seed"])] < int(worlds):
                add(row, arm, "live_parity", "live", horizon)
    for row in rows:
        for arm in arms:
            add(row, arm, "main", "simd", horizon)
    for row in rows:
        for arm, worlds in prefix_control_worlds.items():
            if index[int(row["world_seed"])] < int(worlds):
                add(row, arm, "prefix_control", "simd", prefix_frames)
    return {
        "schema": JOB_SCHEMA,
        "kind": kind,
        "job_id": job_id,
        "study": study,
        "repo_commit": commit,
        "smoke": bool(smoke),
        "domain": domain,
        "namespace": NAMESPACE,
        "worlds_per_mix": int(worlds_per_mix),
        "seeds": list(seeds),
        "mixes": list(mixes),
        "horizon": int(horizon),
        "prefix_frames": int(prefix_frames),
        "trajectory_stride": int(trajectory_stride),
        "profile_name": PROFILE_NAME,
        "profile_digests": {
            str(h): PINNED_PROFILE_DIGESTS.get(int(h)) for h in sorted({horizon, prefix_frames})
        },
        "arms": {label: dict(spec) for label, spec in arms.items()},
        "contrasts": [dict(c) for c in contrasts],
        "prefix_control_worlds": {k: int(v) for k, v in prefix_control_worlds.items()},
        "live_parity_worlds": {k: int(v) for k, v in live_parity_worlds.items()},
        "max_wall_minutes": float(max_wall_minutes),
        "rules": {
            k: (list(v) if k == "c3_bands" else v)
            for k, v in (rules or decide.REGISTERED_RULES).items()
        },
        "rules_source": str(rules_source),
        "checkpoints": sorted(used),
        "episodes": episodes,
    }


def calibration_job(commit: str, *, smoke: bool = False, **overrides: Any) -> Dict[str, Any]:
    """The shared calibration (memo B): 32 worlds/mix nested H10000, arms v8 (I), v7 (V7)
    and growth-ceiling T; 24 + 6 H5000 prefix controls and 12 live H10000 parity episodes."""
    params: Dict[str, Any] = {
        "domain": CALIBRATION_SMOKE_DOMAIN if smoke else CALIBRATION_DOMAIN,
        "job_id": "lh1-calibration-smoke" if smoke else "lh1-calibration-v1",
        "worlds_per_mix": CALIBRATION_WORLDS_PER_MIX,
        "prefix_control_worlds": calibration_prefix_control_worlds(),
        "live_parity_worlds": {arms_mod.INCUMBENT_LABEL: CALIBRATION_LIVE_WORLDS},
        "max_wall_minutes": 120.0,
    }
    params.update(overrides)
    arms = {
        arms_mod.INCUMBENT_LABEL: arms_mod.INCUMBENT,
        "V7": arms_mod.V7_ARM,
        "T": arms_mod.T_ARM,
    }
    return build_job("calibration", commit, arms, CALIBRATION_CONTRASTS, smoke=smoke, **params)


def calibration_prefix_control_worlds() -> Dict[str, int]:
    return {
        arms_mod.INCUMBENT_LABEL: CALIBRATION_PREFIX_CONTROL_WORLDS,
        "V7": CALIBRATION_OTHER_PREFIX_CONTROL_WORLDS,
        "T": CALIBRATION_OTHER_PREFIX_CONTROL_WORLDS,
    }


def screen_job(
    commit: str,
    screen_id: str,
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    smoke: bool = False,
    **overrides: Any,
) -> Dict[str, Any]:
    """An LH-1 screen: up to 3 candidates declared together vs one incumbent arm, 48 worlds
    per mix nested H10000, prefix controls on 3 worlds per mix per arm. ``rules`` and
    ``rules_source`` (overrides) carry the rule set an ADOPTABLE calibration froze."""
    if not 1 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError(f"an LH-1 intent declares 1..{MAX_CANDIDATES} candidates")
    if arms_mod.INCUMBENT_LABEL in candidates:
        raise ValueError(f"candidate label {arms_mod.INCUMBENT_LABEL!r} is the incumbent's")
    arms = {arms_mod.INCUMBENT_LABEL: arms_mod.INCUMBENT, **candidates}
    params: Dict[str, Any] = {
        "domain": screen_domain(screen_id, smoke),
        "job_id": f"lh1-{screen_id}{'-smoke' if smoke else ''}",
        "worlds_per_mix": SCREEN_WORLDS_PER_MIX,
        "prefix_control_worlds": {label: SCREEN_PREFIX_CONTROL_WORLDS for label in arms},
        "live_parity_worlds": {},
        "max_wall_minutes": 120.0,
    }
    params.update(overrides)
    contrasts = [
        {"name": label, "candidate": label, "reference": arms_mod.INCUMBENT_LABEL}
        for label in candidates
    ]
    return build_job("screen", commit, arms, contrasts, smoke=smoke, **params)


def validate_job(job: Any) -> List[str]:
    """Problems with a job (shape, arms, pairing, controls); empty = valid."""
    if not isinstance(job, Mapping) or set(job) != JOB_KEYS:
        return [f"job keys must be exactly {sorted(JOB_KEYS)}"]
    errors: List[str] = []
    if job["schema"] != JOB_SCHEMA or job["kind"] not in KINDS:
        errors.append("schema/kind")
    if not re.match(r"^[0-9a-f]{40}$", str(job["repo_commit"])):
        errors.append("repo_commit must be a full commit id")
    if not re.match(r"^[a-z0-9][a-z0-9-]{2,40}$", str(job["job_id"])):
        errors.append("job_id")
    if not job["smoke"]:
        if job["horizon"] != HORIZON or job["prefix_frames"] != PREFIX_FRAMES:
            errors.append(f"real jobs use H{HORIZON} with an H{PREFIX_FRAMES} prefix")
        if job["trajectory_stride"] != TRAJECTORY_STRIDE:
            errors.append(f"real jobs use trajectory stride {TRAJECTORY_STRIDE}")
        expected = {str(h): d for h, d in PINNED_PROFILE_DIGESTS.items()}
        if job["profile_digests"] != expected:
            errors.append("profile digests differ from the pins")
        wanted = SCREEN_WORLDS_PER_MIX if job["kind"] == "screen" else CALIBRATION_WORLDS_PER_MIX
        if job["worlds_per_mix"] != wanted:
            errors.append(f"real {job['kind']} jobs use {wanted} worlds per mix")
        if list(job["mixes"]) != list(MIXES):
            errors.append("real jobs use all three mixes")
    if not 1 <= int(job["prefix_frames"]) < int(job["horizon"]):
        errors.append("prefix_frames must be below the horizon")
    errors.extend(decide.validate_rules(job["rules"]))
    if job["kind"] == "calibration" and job["rules"] != decide.REGISTERED_RULES:
        errors.append("the calibration runs LH-1 as registered (it derives the adopted rules)")
    if not job["smoke"]:
        errors.extend(_real_job_errors(job))
    arms = job["arms"]
    if not isinstance(arms, Mapping) or arms_mod.INCUMBENT_LABEL not in arms:
        return errors + ["arms must include the incumbent"]
    if dict(arms[arms_mod.INCUMBENT_LABEL]) != arms_mod.INCUMBENT:
        errors.append("the incumbent arm differs from the fixed LH-1 incumbent")
    for label, spec in arms.items():
        if not arms_mod.LABEL_RE.match(str(label)):
            errors.append(f"arm label {label!r}")
        errors.extend(f"arm {label}: {e}" for e in arms_mod.validate_arm(spec))
    if job["kind"] == "screen" and not 2 <= len(arms) <= MAX_CANDIDATES + 1:
        errors.append(f"a screen has the incumbent plus 1..{MAX_CANDIDATES} candidates")
    for contrast in job["contrasts"]:
        if set(contrast) != {"name", "candidate", "reference"} or not (
            contrast["candidate"] in arms and contrast["reference"] in arms
        ):
            errors.append(f"contrast {contrast}")
    if job["kind"] == "screen" and job["live_parity_worlds"]:
        errors.append("screens have no live episodes")
    if len(set(job["seeds"])) != len(job["seeds"]) or len(job["seeds"]) != job["worlds_per_mix"]:
        errors.append("seeds must be worlds_per_mix distinct values")
    keys = set()
    cells: Dict[tuple, set] = {}
    for i, ep in enumerate(job["episodes"]):
        if not isinstance(ep, Mapping) or set(ep) != EPISODE_KEYS:
            errors.append(f"episodes[{i}] keys")
            continue
        if ep["arm"] not in arms or ep["role"] not in ROLES or ep["engine"] not in ENGINES:
            errors.append(f"episodes[{i}] arm/role/engine")
            continue
        if ep["mix"] not in job["mixes"] or int(ep["world_seed"]) not in job["seeds"]:
            errors.append(f"episodes[{i}] mix/seed")
        want_h = job["prefix_frames"] if ep["role"] == "prefix_control" else job["horizon"]
        want_engine = "live" if ep["role"] == "live_parity" else "simd"
        if int(ep["horizon"]) != int(want_h) or ep["engine"] != want_engine:
            errors.append(f"episodes[{i}] horizon/engine for role {ep['role']}")
        if ep["engine"] == "live" and arms[ep["arm"]]["kind"] != "vector61":
            errors.append(f"episodes[{i}] live episodes need a vector61 arm")
        key = episode_key(ep)
        if key in keys:
            errors.append(f"duplicate episode {key}")
        keys.add(key)
        cells.setdefault((ep["role"], ep["arm"]), set()).add((ep["mix"], int(ep["world_seed"])))
    full = {(m, int(s)) for m in job["mixes"] for s in job["seeds"]}
    for arm in arms:
        if cells.get(("main", arm)) != full:
            errors.append(f"arm {arm} main episodes do not cover every (mix, world)")
    for role in ("prefix_control", "live_parity"):
        for arm, worlds in job[f"{role}_worlds"].items():
            if arm not in arms:
                errors.append(f"{role} arm {arm!r} is not an arm")
                continue
            first = set(job["seeds"][: int(worlds)])
            want = {(m, s) for m, s in full if s in first}
            if cells.get((role, arm), set()) != want:
                errors.append(f"{role} episodes of arm {arm} differ from the first {worlds}")
    extra = {k for k in cells if k[0] != "main" and k[1] not in job[f"{k[0]}_worlds"]}
    if extra:
        errors.append(f"undeclared control episodes {sorted(extra)}")
    return errors


def _real_job_errors(job: Mapping[str, Any]) -> List[str]:
    """Real jobs: seeds re-derived from the domain, fixed domain, control and live counts."""
    from research.apex_safety_20260926 import dev_screen as ds

    errors: List[str] = []
    try:
        seeds = ds.screen_seeds(int(job["worlds_per_mix"]), str(job["domain"]), NAMESPACE)
    except Exception as exc:  # pragma: no cover - defensive
        return [f"cannot derive seeds: {exc}"]
    if list(job["seeds"]) != list(seeds) or job["namespace"] != NAMESPACE:
        errors.append("seeds differ from screen_seeds(worlds_per_mix, domain, 'worlds')")
    labels = list(job["arms"]) if isinstance(job["arms"], Mapping) else []
    if job["kind"] == "calibration":
        if job["domain"] != CALIBRATION_DOMAIN or job["job_id"] != "lh1-calibration-v1":
            errors.append(f"the real calibration uses domain {CALIBRATION_DOMAIN}")
        if dict(job["prefix_control_worlds"]) != calibration_prefix_control_worlds():
            errors.append("calibration prefix controls differ from the pre-registered design")
        if dict(job["live_parity_worlds"]) != {arms_mod.INCUMBENT_LABEL: CALIBRATION_LIVE_WORLDS}:
            errors.append("calibration live parity differs from the pre-registered design")
        if job["rules_source"] != RULES_SOURCE_REGISTERED:
            errors.append("the calibration's rules_source must be the registered rules")
    else:
        screen_id = str(job["job_id"])[len("lh1-") :]
        try:
            want_domain = screen_domain(screen_id)
        except ValueError as exc:
            errors.append(str(exc))
            want_domain = None
        if want_domain is not None and job["domain"] != want_domain:
            errors.append(f"a real screen {screen_id!r} uses domain {want_domain}")
        if dict(job["prefix_control_worlds"]) != {k: SCREEN_PREFIX_CONTROL_WORLDS for k in labels}:
            errors.append(f"screens run {SCREEN_PREFIX_CONTROL_WORLDS} prefix worlds per arm")
        if not CALIBRATION_SUMMARY_SOURCE.match(str(job["rules_source"])):
            errors.append("a real screen's rules come from an ADOPTABLE calibration summary")
        if not decide.binding_rules(job["rules"]):
            errors.append("a real screen needs a binding C2 or C3")
    return errors


def job_counts(job: Mapping[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for ep in job["episodes"]:
        key = f"{ep['role']}/{ep['engine']}-h{ep['horizon']}"
        out[key] = out.get(key, 0) + 1
    out["total"] = len(job["episodes"])
    return out


def intent_path(job_path: Path) -> Path:
    return Path(job_path).with_suffix(".intent.json")


def load_job(path: Path) -> Dict[str, Any]:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_job(job)
    if errors:
        raise SystemExit(f"refusing: invalid job: {errors}")
    return job


def shard_of(job: Mapping[str, Any], ep: Mapping[str, Any], shards: int) -> int:
    """1-based shard of an episode: its paired (world, mix) row, rows round-robin."""
    row = int(ep["world_index"]) * len(job["mixes"]) + list(job["mixes"]).index(ep["mix"])
    return row % int(shards) + 1


def shard_episodes(job: Mapping[str, Any], shard: int, shards: int) -> List[Dict[str, Any]]:
    """The shard's episodes in job order (live, main, prefix controls); see :func:`shard_of`."""
    return [dict(e) for e in job["episodes"] if shard_of(job, e, shards) == int(shard)]


def default_root(job: Mapping[str, Any]) -> Optional[Path]:
    if job["kind"] == "calibration" and not job["smoke"]:
        return CALIBRATION_ROOT
    if job["kind"] == "screen" and not job["smoke"]:
        screen_id = str(job["job_id"])[len("lh1-") :]
        return screen_root(screen_id)
    return None
