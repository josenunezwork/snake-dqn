"""Study profiles of the generic Phase R pod path (one per pre-registered pod addendum).

A profile names everything study-specific the runner needs; the study's own package is only
imported (never changed). FRP-v5-H (addendum P1) is the first profile. **FRP-v5-S** reuses the
path with a thin addendum of its own and one more entry in :data:`PROFILES`:

* ``study_id`` ``frp-v5s-20261009``, ``module`` ``research.frp_v5s_20261009``, ``env_prefix``
  ``FRP_V5S_`` (its forked ``podenv``), ``short`` ``frp5s`` and its lane / cap (a week-2 pod round
  needs the user's cap decision);
* ``train_commit`` (its ratified training commit), ``allowed_diff`` (the files its pod branch may
  add or change), ``addendum`` (its governance file), ``identity_units`` / ``identity_purpose``
  (its own heroes, e.g. S@60000 instead of H5@60000, and a fresh purpose in its fidelity domain);
* ``extra_governance``: the files its Phase R shards read beyond the namespace report, the
  ratification and the runs' ``result.json`` (FRP-v5-S: the horizon-switch record and FRP-v5-H's
  merged Phase R summary it binds), each mapped to its Mac path;
* the task agent's ``STUDIES`` table gets the same study id, module and env prefix (the agent is
  stdlib-only and reads no profile), and ``codeid`` checks its diff against ``train_commit``.

Everything else (stages, lanes, identity check, 4x rule, pin, pulls) is shared.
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
    # P1 E3: the balance-delta hard stop may sit BELOW the reservation cap (a separate trip
    # wire); None = the stop trips at the lane cap (the original P1 rule).
    balance_stop_usd: Optional[float] = None
    # P1 E4: a floor (s per frame-world) under the verdict's slowest pod unit for Phase R pod
    # sizing and spend projection (hosts of one CPU model vary ~10x); None = no floor
    phaser_speed_floor: Optional[float] = None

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
        return any(fnmatch.fnmatchcase(rel, pat) for pat in self.allowed_diff)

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

PROFILES: Dict[str, StudyProfile] = {FRP_V5H.study_id: FRP_V5H}
DEFAULT = FRP_V5H.study_id


def get(study_id: Optional[str] = None) -> StudyProfile:
    key = study_id or DEFAULT
    if key not in PROFILES:
        raise KeyError(f"no pod profile for study {key!r} (known: {sorted(PROFILES)})")
    return PROFILES[key]


def identity_hero_labels(profile: StudyProfile) -> Sequence[str]:
    return sorted({h for h, _s, _m in profile.identity_units})


Reader = Callable[[], Mapping[str, Any]]
