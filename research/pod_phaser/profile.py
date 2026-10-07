"""Study profiles of the generic Phase R pod path (one per pre-registered pod addendum).

A profile names everything study-specific the runner needs; the study's own package is only
imported (never changed). FRP-v5-H (its addendum P1 + errata E1-E4) was the first profile;
**FRP-v5-S2** (``research/frp_v5s2_20261009/governance/P1_phase_r_pods_addendum.md``) is the
second, and the default on this branch (``frp-v5s2-phaser-rp``). What a study's reuse needs:

* ``study_id``, ``module``, ``env_prefix`` (its forked ``podenv``), ``short`` and its lane / cap /
  balance stop; ``train_commit`` (its ratified training commit), ``allowed_diff`` (what its pod
  branch may add or change), ``addendum`` (its governance file), ``identity_units`` /
  ``identity_purpose`` (its own heroes and a fresh purpose in its fidelity domain);
* ``extra_governance``: files its Phase R shards read beyond the namespace report, the
  ratification and the runs' ``result.json`` (S2: the horizon switch record), each mapped to its
  Mac path and its destination under the study's artifact root;
* the task agent's ``STUDIES`` table gets the same study id, module and env prefix (the agent is
  stdlib-only and reads no profile), and ``codeid`` checks its diff against ``train_commit``.

S2 additions (all default to FRP-v5-H's behaviour): ``plan_digest`` (checked before a launch),
``slow_heroes`` (per-hero speed classes for sizing: the 67-D sight hero), ``one_wave`` (False: a
block launches when its own reservation fits), ``phaser_runtime_cap_seconds`` (14 h),
``exclusive_pod_prefixes`` (no launch while another study's pods are listed),
``switch_bound`` (pin re-verifies runs under the recorded horizon switch) and
``incumbent_attrs`` (the spec names of the incumbent checkpoint).

Everything else (stages, lanes, identity check, launch rule, pin, pulls) is shared.
"""

from __future__ import annotations

import fnmatch
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class StudyProfile:
    study_id: str
    module: str  # the study package (imported, never changed)
    env_prefix: str  # its podenv's env prefix (the agent sets <prefix>PLATFORM, ...)
    short: str  # job ids "<short>-...", pod names "rpf-<short>-..."
    lane: str
    lane_cap_usd: float
    train_commit: str  # the ratified commit every training run of the study ran at
    addendum: str  # repo-relative path of the pod addendum (pre-registered)
    allowed_diff: Tuple[str, ...]  # fnmatch patterns: what P may change vs train_commit
    shards: int  # Phase R shards on pods (one world group each)
    tiers: str  # evaluate --tiers
    mac_shards: int  # the study's own Mac platform (the 4x rule's Mac projection)
    pinned_cells: Tuple[str, ...]  # hero cells whose checkpoints are uploaded (per seed)
    identity_purpose: str  # dev_screen.screen_seeds purpose in the study's fidelity domain
    identity_worlds: int
    identity_units: Tuple[Tuple[str, int, str], ...]  # (hero label, seed, mix)
    identity_worlds_pinned: Tuple[int, ...]  # the addendum's printed worlds (re-derived)
    other_study_job_prefixes: Tuple[str, ...]  # shared-ledger runs subtracted from our drop
    approval: str  # the user's upload approval (recorded in the allow-list entries)
    extra_governance: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    # the same, named by spec attributes ``(dir attr, file-name attr)`` and resolved at use (the
    # Mac path then always equals the study's own; S2: the horizon switch record)
    extra_governance_spec: Tuple[Tuple[str, str], ...] = ()
    # P1 E3: the balance-delta hard stop may sit BELOW the reservation cap (a separate trip
    # wire); None = the stop trips at the lane cap (the original P1 rule).
    balance_stop_usd: Optional[float] = None
    # P1 E4: a floor (s per frame-world) under the verdict's slowest pod unit for Phase R pod
    # sizing and spend projection (hosts of one CPU model vary ~10x); None = no floor
    phaser_speed_floor: Optional[float] = None
    # S2 P1 section 1: the study's full-plan digest (checked before every launch); None = unchecked
    plan_digest: Optional[str] = None
    # S2 P1 section 3: heroes sized at their own measured speed class ("slow"); others are "base"
    slow_heroes: Tuple[str, ...] = ()
    # FRP-v5-H P1 E3: every block still to launch must fit one wave; S2 P1 section 6: False = a
    # block launches when its own worst case fits the headroom (several waves)
    one_wave: bool = True
    # S2 P1 section 3: a block's max runtime cap (None = stages.PHASER_RUNTIME_CAP_SECONDS, 12 h)
    phaser_runtime_cap_seconds: Optional[int] = None
    # S2 P1 section 7: no identity / Phase R launch while a pod with one of these name prefixes is
    # listed (another study's lane would attribute this study's spend to itself)
    exclusive_pod_prefixes: Tuple[str, ...] = ()
    # S2 P1 section 4: pin re-verifies runs under the recorded horizon switch (switch.py)
    switch_bound: bool = False
    # the spec attribute names of the incumbent checkpoint (name, sha256) the pods need
    incumbent_attrs: Tuple[str, str] = ("STEP0_NAME", "STEP0_SHA256")
    # S2 P1 E3: a Phase R pod gets its /go only if the network volume has at least
    # shards x volume_shard_bytes + volume_margin_bytes free (each shard snapshots its ~7 MB
    # checkpoints, 6-8 of them, onto the volume at start); None = no check (FRP-v5-H)
    volume_shard_bytes: Optional[int] = None
    volume_margin_bytes: int = 1 << 30
    # S2 P1 E3 rev: the network volume's size (its quota; statfs does not show it): free =
    # quota - the bytes the agent counted on the volume at setup
    volume_quota_bytes: Optional[int] = None

    def volume_need_bytes(self, shards: int) -> Optional[int]:
        if not self.volume_shard_bytes:
            return None
        return int(shards) * int(self.volume_shard_bytes) + int(self.volume_margin_bytes)

    # ------------------------------------------------------------ study modules
    def mod(self, name: str) -> Any:
        return importlib.import_module(f"{self.module}.{name}")

    @property
    def spec(self) -> Any:
        return self.mod("spec")

    @property
    def job_prefix(self) -> str:
        return f"{self.short}-"

    @property
    def name_prefix(self) -> str:
        return f"rpf-{self.short}-"

    @property
    def artifact_root(self) -> Path:
        return Path(self.spec.ARTIFACT_ROOT)

    @property
    def pods_root(self) -> Path:
        return Path(self.spec.PODS_ROOT)

    def rel_of(self, path: Path) -> str:
        """``path`` relative to the study's artifact root (raises outside it)."""
        return str(Path(path).relative_to(self.artifact_root))

    def allowed(self, rel: str) -> bool:
        """``rel`` matches an allowed pattern at the SAME depth (fnmatch's ``*`` crosses ``/``;
        S2 review: ``governance/*.md`` must not admit ``governance/sub/x.md``)."""
        return any(
            rel.count("/") == pat.count("/") and fnmatch.fnmatchcase(rel, pat)
            for pat in self.allowed_diff
        )

    def extra_governance_files(self) -> List[Tuple[Path, str]]:
        """``(Mac path, destination under the artifact root)`` of every extra governance file."""
        out = [(Path(src), dest) for src, dest in self.extra_governance]
        for dir_attr, name_attr in self.extra_governance_spec:
            path = Path(getattr(self.spec, dir_attr)) / str(getattr(self.spec, name_attr))
            out.append((path, self.rel_of(path)))
        return out

    def incumbent_checkpoint(self) -> Tuple[str, str]:
        """``(file name in saved_snakes, sha256)`` of the incumbent (read in place)."""
        name_attr, sha_attr = self.incumbent_attrs
        return str(getattr(self.spec, name_attr)), str(getattr(self.spec, sha_attr))

    def speed_class(self, hero: str) -> str:
        """``"slow"`` for the profile's ``slow_heroes``, else ``"base"`` (S2 P1 section 3)."""
        return "slow" if str(hero) in self.slow_heroes else "base"

    def phaser_run_root(self) -> Path:
        return Path(self.spec.PHASE_R_ROOT) / "run-v1"

    def identity_root(self, commit: str) -> Path:
        return self.pods_root / "identity" / str(commit)[:12]

    def rule4x_root(self) -> Path:
        return self.pods_root / "rule4x"

    # ------------------------------------------------------------ heroes / training
    def run_cells(self) -> List[Tuple[str, int, int]]:
        """``(arm, seed, mark)`` of every pinned checkpoint (cell x study seed)."""
        spec = self.spec
        out = []
        for cell in self.pinned_cells:
            arm, mark = spec.parse_cell(cell)
            for seed in spec.SEEDS:
                out.append((arm, int(seed), int(mark)))
        return out

    def run_dirs(self) -> List[Tuple[str, int]]:
        """``(arm, seed)`` of every training run whose checkpoints are pinned."""
        seen: List[Tuple[str, int]] = []
        for arm, seed, _mark in self.run_cells():
            if (arm, seed) not in seen:
                seen.append((arm, seed))
        return seen


FRP_V5H = StudyProfile(
    study_id="frp-v5h-20261008",
    module="research.frp_v5h_20261008",
    env_prefix="FRP_V5H_",
    short="frp5h",
    lane="V5H",
    lane_cap_usd=60.0,  # P1 E3 (user 2026-10-07, option A): reservations; was $10
    balance_stop_usd=40.0,  # P1 E3: the balance-drop hard stop, a separate trip wire
    phaser_speed_floor=0.052,  # P1 E4: the slow identity host at P (d48cd84), >= 0.052 s/fw
    train_commit="9bb2e11b36e9b80fdade44fa048e00407d844f0d",
    addendum="research/frp_v5h_20261008/governance/P1_phase_r_pods_addendum.md",
    allowed_diff=(
        "research/pod_phaser/*",
        "tests/test_pod_phaser*.py",
        "research/frp_v5h_20261008/governance/*.md",
        "research/runpod_fanout/checkpoint_allowlist.json",
        "docs/research/e0_sight_premise_result_2026-10-07.md",
        # P1 E3: the user's project-cap raise ($77.47 -> $100) and the test that pins it
        "research/runpod_fanout/fanout_policy.json",
        "tests/test_runpod_fanout.py",
    ),
    shards=96,
    tiers="1",
    mac_shards=3,
    pinned_cells=("H5@60000", "C@60000"),
    identity_purpose="pod-identity-p1",
    identity_worlds=8,
    identity_units=(
        ("incumbent", 30, "frozen"),
        ("incumbent", 30, "scripted"),
        ("H5@60000", 30, "mixed"),
        ("H5@60000", 30, "frozen"),
        ("C@60000", 30, "scripted"),
        ("champion", 30, "mixed"),
    ),
    identity_worlds_pinned=(
        1237063076,
        2934559127,
        698998416,
        4048427646,
        4077167951,
        3027228800,
        3644956996,
        3927279454,
    ),
    other_study_job_prefixes=("frp4-",),
    approval=(
        "user chat 2026-10-07 (FRP-v5-H: Phase R on RunPod cheap CPU pods; upload the trained "
        "checkpoints to the private network volume 9ybxzl88ve, EU-RO-1; addendum P1)"
    ),
)

FRP_V5S2 = StudyProfile(
    study_id="frp-v5s2-20261009",
    module="research.frp_v5s2_20261009",
    env_prefix="FRP_V5S2_",
    short="frp5s2",
    lane="V5S2",
    lane_cap_usd=40.0,  # S2 P1 section 7 (pending user confirmation): worst-case reservations
    balance_stop_usd=30.0,  # S2 P1 section 7: the balance-drop hard stop
    phaser_speed_floor=0.052,  # FRP-v5-H P1 E4's slow host (s/fw), the base class floor
    train_commit="d1432123ea596cae67c15397e0100ccec11cbfa4",
    addendum="research/frp_v5s2_20261009/governance/P1_phase_r_pods_addendum.md",
    allowed_diff=(
        "research/pod_phaser/*",
        "tests/test_pod_phaser*.py",
        "research/frp_v5s2_20261009/governance/*.md",
        "research/runpod_fanout/checkpoint_allowlist.json",
        # the account's $100 project cap (user 2026-10-07, FRP-v5-H P1 E3), byte-identical to
        # 0db78ba, and the test that pins it
        "research/runpod_fanout/fanout_policy.json",
        "tests/test_runpod_fanout.py",
    ),
    shards=96,
    tiers="1",
    mac_shards=3,
    pinned_cells=("S@60000", "C@60000"),
    identity_purpose="pod-identity-s2p1",
    identity_worlds=8,
    identity_units=(
        ("incumbent", 40, "frozen"),
        ("S@60000", 40, "frozen"),
        ("S@60000", 40, "scripted"),
        ("S@60000", 40, "mixed"),
        ("C@60000", 40, "scripted"),
        ("champion", 40, "mixed"),
    ),
    identity_worlds_pinned=(
        1371494547,
        2849680211,
        1737851225,
        1628800207,
        1255805667,
        3076494142,
        2197951544,
        1672616710,
    ),
    other_study_job_prefixes=("frp4-", "frp5h-"),
    approval=(
        "user chat 2026-10-07 (pods approved for FRP-v5-S's Phase R incl. checkpoint uploads to "
        "the private network volume 9ybxzl88ve, EU-RO-1; FRP-v5-S2 superseded FRP-v5-S; S2 "
        "addendum P1)"
    ),
    extra_governance_spec=(("SWITCH_DIR", "SWITCH_NAME"),),  # the horizon switch record
    plan_digest="0eed3852e963349dd4b9dce8b2041f7d77fdebc48e0a3559241a475b8a625c86",
    slow_heroes=("S@60000",),
    one_wave=False,
    phaser_runtime_cap_seconds=50400,  # 14 h
    exclusive_pod_prefixes=("rpf-frp5h-",),
    switch_bound=True,
    incumbent_attrs=("FRP3_NAME", "FRP3_SHA256"),
    volume_shard_bytes=128 << 20,  # S2 P1 E3: ~50 MB measured need per shard, x2.5
    volume_quota_bytes=30 * 10**9,  # S2 P1 E3: 9ybxzl88ve resized to 30 GB (decimal, cautious)
)

PROFILES: Dict[str, StudyProfile] = {FRP_V5H.study_id: FRP_V5H, FRP_V5S2.study_id: FRP_V5S2}
DEFAULT = FRP_V5S2.study_id  # this branch (frp-v5s2-phaser-rp) serves FRP-v5-S2


def get(study_id: Optional[str] = None) -> StudyProfile:
    key = study_id or DEFAULT
    if key not in PROFILES:
        raise KeyError(f"no pod profile for study {key!r} (known: {sorted(PROFILES)})")
    return PROFILES[key]


def identity_hero_labels(profile: StudyProfile) -> Sequence[str]:
    return sorted({h for h, _s, _m in profile.identity_units})


Reader = Callable[[], Mapping[str, Any]]
