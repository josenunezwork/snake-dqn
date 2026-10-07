"""FRP-v4 constants: everything pre-declared in ``README.md`` lives here.

Tier-1 (non-authoritative). User decision 2026-10-06 after the frp3-s12 release: FRP-v4 runs
arm R4 (the FRP-v3 recipe unchanged, warm-started from frp3-s12, +60k updates, seeds 20-24; the
only decision arm) and, when funded, arm B4 (death-length cap 10, H20000 training episodes;
measurement only, never a candidate). Phase R compares R4@60000 with the incumbent frp3-s12 +
v8(8) on fresh worlds, with a champion + v8(8) reference cell on seed 20's worlds. Nothing here
can promote. All real compute runs on RunPod pods (``podenv``; the Mac is off AC power).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY_ID = "frp-v4-20261007"
SCHEMA_PREFIX = "frp-v4-20261007"
AUTHORITY = "tier-1 screen (non-authoritative; cannot promote)"
PROTOCOL = HERE / "README.md"  # the protocol and the pre-registration (ratification binds it)
DECISION_RULE_BEGIN = "<!-- DECISION-RULE-BEGIN -->\n"
DECISION_RULE_END = "\n<!-- DECISION-RULE-END -->"
# sha256 of the README's decision-rule block (memo rev 2 §6, copied unchanged), pinned at the
# pre-registration commit ae77ece; a test and every summary check it.
DECISION_RULE_SHA256 = "6e460030b7a3dd1ec52f5f65acf01537cec41a12e01566304263b7a38d93a049"
MEMO = {
    "path": "docs/research/next_lever_memo_2026-10-06.md",
    "branch": "next-lever",
    "commit": "2be75bb1492668532b3a244b2e55dc21e4770fc8",
    "sha256": "683bf1ec46048f1ac80b6e0d9b547931c77a41fd255f0724f4627d44b598d6eb",
}

# ----------------------------------------------------------------- locations
# Mac paths. On a pod the task agent mirrors them (podenv): the artifact root is a symlink to the
# study tree on the private network volume, saved_snakes holds sha-verified copies.
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
ARTIFACT_ROOT = ARTIFACTS / STUDY_ID
NAMESPACE_DIR = ARTIFACT_ROOT / "namespaces"
EXCLUSIONS_NAME = "training_exclusions.json"
NAMESPACE_REPORT_NAME = "namespace_report.json"
# G8 (governance/G8_fidelity_infrastructure_restart.md): the fidelity stage restarted from
# scratch at one commit in a fresh root. The earlier root ARTIFACT_ROOT / "fidelity" stays
# preserved untouched and is never read (FIDELITY_ROOT_SUPERSEDED: recorded, not used).
FIDELITY_RUN = "fidelity-r2"
FIDELITY_ROOT = ARTIFACT_ROOT / FIDELITY_RUN
FIDELITY_ROOT_SUPERSEDED = ARTIFACT_ROOT / "fidelity"
TRAIN_ROOT = ARTIFACT_ROOT / "train"
PHASE_R_ROOT = ARTIFACT_ROOT / "phaseR"
PODS_ROOT = ARTIFACT_ROOT / "pods"
GOVERNANCE_ROOT = ARTIFACT_ROOT / "governance"  # create-only cap record (clause 7)
RATIFICATION_DIR = ARTIFACT_ROOT / "ratifications"  # <commit>.json, create-only
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
SLOT_LOCK_ROOT = ARTIFACTS / "pqn-followup-20260909"  # Mac only (pods use podenv slots)
SLOT_POOL = 3
TRAIN_SLOTS = 3  # Mac: 5 actors + learner + buffer process at 1 thread each (<= 6 threads)
TRAIN_SLOTS_POD = 4  # pod slots (2 vCPU each) per training run / hazard check: 7 procs, 8 vCPU
CHECKPOINT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")
PYTHON = Path("/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python")

# FRP-v3's artifacts and package are read-only inputs (its banks, streams and written exclusion
# file are excluded; FRP-v2's too, through FRP-v3's own preflight functions).
FRP_V3_ROOT = ARTIFACTS / "frp-v3-20261005"
FRP_V3_NAMESPACE_DIR = FRP_V3_ROOT / "namespaces"
FRP_V2_ROOT = ARTIFACTS / "frp-v2-20261004"
FRP_V2_NAMESPACE_DIR = FRP_V2_ROOT / "namespaces"

# ----------------------------------------------------------------- step 0 and contract
# Step 0 = the served incumbent frp3-s12 (FRP-v3 arm M3 seed 12 @60000), read in place. It
# already carries FRP-v2's 0.25 head / reward scale, so there is no rescale.
STEP0_NAME = "frp3_m3_s12_u60000_20261005.pth"
STEP0_SHA256 = "eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723"
STEP0_PROVENANCE = {
    "study": "frp-v3-20261005",
    "cell": "M3@60000",
    "seed": 12,
    "train_commit": "41a160840231ff059965a6ba47e24f2382a46fc4",
    "artifact_path": "frp-v3-20261005/train/arm-M3/seed-12/checkpoints/apex_mark_u60000.pth",
    "strict": "STRICT_PASS frp3-m3s12-strict-20261005/run-v1 (band v2)",
    "released": "main 1cec648 (2026-10-06)",
}
CHAMPION = (
    "champion_a5_freespace_20260621.pth",
    "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93",
)
PARENT = CHAMPION  # the lineage root (FRP-v2 rescaled it); the champion reference cell's hero
CONTRACT = {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}
HEAD_SCALE = 0.25  # inherited from FRP-v2's step 0 (no new rescale)
REWARD_SCALE = 0.25  # configs/arm_*.yaml rewards.scale (paired with the head scale)

# ----------------------------------------------------------------- arms and training
ARM_R4 = "R4"  # the decision arm: FRP-v3 arm M3's recipe unchanged, warm start frp3-s12
ARM_B4 = "B4"  # measurement only (conditional on funding): cap 10 + H20000 training episodes
ARMS = (ARM_R4, ARM_B4)
DECISION_ARM = ARM_R4
ARM_CONFIGS = {
    ARM_R4: HERE / "configs" / "arm_R4.yaml",
    ARM_B4: HERE / "configs" / "arm_B4.yaml",
}
V3_ARM_M3_CONFIG = REPO / "research" / "frp_v3_20261005" / "configs" / "arm_M3.yaml"
HORIZONS = {ARM_R4: 10000, ARM_B4: 20000}  # actor episode horizon (non-terminal truncation)
DEATH_LENGTH_CAPS = {ARM_R4: 8.0, ARM_B4: 10.0}
B4_MAX_SCALED_DEATH = 93.0  # |0.25 x -12 x (1 + 3 x 10)| = 93 (inside the +-100 Q clip)
Q_VALUE_CLIP = 100.0
B4_CLIP_PROBE_LENGTHS = (1200, 1500, 3000)
WORLD_MAX_CAPACITY = 10400  # configs pqn.max_capacity (the gate world raises past it)
ROSTER_MODE = "mix_sampled"  # src.training.gate_roster (per-episode mix, strict rosters)
SEEDS = (20, 21, 22, 23, 24)
RUN_SEED_BASES = {ARM_R4: 2026100600, ARM_B4: 2026100630}  # + seed: R4 ..620-624, B4 ..650-654
NUM_ACTORS = 5
EPSILON_BASE = 0.1  # Ape-X 0.1^(1 + i/4): 0.1 ... 0.01 over 5 actors
EPSILON_ALPHA = 1.0
MAX_REPLAY_RATIO = 16.0
PRIMARY_MARK = 60000
DESCRIPTIVE_MARK = 30000
MARKS = (DESCRIPTIVE_MARK, PRIMARY_MARK)
SAVED_MARKS = (0, *MARKS)  # u0 = the loaded step-0 weights (F2 in situ), an integrity mark
MAX_UPDATES = 60000
RUN_ORDER = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
TRAIN_WALL_CAP_SECONDS = 2 * 3600  # Mac (unused: the Mac is off AC)
TRAIN_WALL_CAP_SECONDS_POD = 6 * 3600  # per run on a pod (cloud cores ~3.6x slower)
TRAIN_WALL_CONCERN_SECONDS = 90 * 60
TRAIN_WALL_CONCERN_SECONDS_POD = 5 * 3600  # hazard-check projection above this is flagged
TRAIN_BATCH_SIZE = 256
TRAIN_MIN_BUFFER = 10000
VETO = "v8"
VETO_LAMBDA = 8.0
EXPLORATION_FILTER = "route"
EXPLORATION_FILTERS = (EXPLORATION_FILTER,)
BOOST_EXPLORATION = 0.0
DANGER_EXPLORATION = 0.0
ROSTER_WIDTH = 5
SCRIPTED_SLOTS_PER_EPISODE = {
    "frozen": 0,
    "scripted": ROSTER_WIDTH,
    "mixed": ROSTER_WIDTH // 2,
}
LOG_INTERVAL = 1000

# ----------------------------------------------------------------- namespaces
TRAIN_DOMAIN = "apex-frp-v4-train-v1"
HAZARD_DOMAIN = "apex-frp-v4-hazard-v1"
FIDELITY_DOMAIN = "apex-frp-v4-fidelity-v1"
EVAL_DOMAIN = "apex-frp-v4-eval-v1"
SMOKE_DOMAIN = "apex-frp-v4-smoke-v1"
FRP_DOMAINS = (TRAIN_DOMAIN, HAZARD_DOMAIN, FIDELITY_DOMAIN, EVAL_DOMAIN, SMOKE_DOMAIN)


def train_purpose(seed: int, arm: str = ARM_R4) -> str:
    """Training-world stream purpose (``{actor_id}`` filled per actor)."""
    prefix = "" if arm == ARM_R4 else f"{arm}/"
    return f"{prefix}seed{int(seed)}/actor{{actor_id}}"


def hazard_purpose() -> str:
    return "actor{actor_id}"


EVAL_WORLDS_PER_MIX = 32
F1_WORLDS_PER_MIX = 4
F4_WORLDS = 3
F4_FRAMES = 500
F3_MIN_TRANSITIONS = 1000
F5_EPISODES = 6
F6_SAMPLER_DRAWS = 3000
F6_SIGMA = 4.0
RUN_ROSTER_SIGMA = 5.0
F6_ROSTER_PERIODS = 3
F6_EPISODE_FRAMES = 300
B4CAP_FRAMES = 20000  # one B4 gate-world episode per mix, learning off
STREAM_PREFIX = 2000

# ----------------------------------------------------------------- governance
TIME_BOX_END_UTC = "2026-10-17T07:00:00+00:00"
RATIFICATION_ACKS = (
    "effective_exploration",
    "optimizer_scale",
    "guard_stop_rule",
    "scripted_opponents",
    "second_round",  # v4: a second round from frp3-s12 (cumulative drift; clause 6)
    "runpod_platform",  # v4: every step on RunPod pods (pod guard; uploads; G1/G3 notes)
)
MAX_NON_GUARD_FAILURES = 1
MAX_ATTEMPTS = 6

# Budget lanes (G5) and the B4 funding floor (user decision 2026-10-06).
LANE_CAPS_USD = {ARM_R4: 14.0, ARM_B4: 8.0}
B4_MIN_BALANCE_USD = 36.0

# ----------------------------------------------------------------- hazard acceptance
HAZARD_FRAMES = 300_000
HAZARD_MAX_PER_1K = 0.15

# ----------------------------------------------------------------- evaluation (Phase R)
PROFILE_NAME = "promotion-v2-watch-rect"
PROFILE_DIGEST = "d396d3ed93e3a264d050674887eb47e59de67d3c6696c2c41fa5f8b145ea0e8b"
PROFILE_DIGEST_H10000 = "c882e07fb7179c01feed5380aeae228113975442bb10ab8840bc58a0011f5b15"
DEPLOYMENT_CONFIG = REPO / "research" / "apex_safety_20260926" / "deployment.yaml"
MIXES = ("frozen", "scripted", "mixed")
H5000 = 5000
H10000 = 10000
VECTOR61_FORWARD = "rowwise"
EVAL_SHARDS = 3
REFERENCE_SEED = SEEDS[0]  # the champion reference cell plays seed 20's worlds (clause 6)

HAZARD_BANDS: Tuple[str, ...] = ("0-300", "300-500", "500-1000", "1000-1500", "1500+")
HAZARD_BAND_EDGES: Tuple[int, ...] = (0, 300, 500, 1000, 1500)
BIG_BANDS_300: Tuple[str, ...] = ("300-500", "500-1000", "1000-1500", "1500+")
BIG_BANDS_500: Tuple[str, ...] = ("500-1000", "1000-1500", "1500+")
BIG_BANDS_1000: Tuple[str, ...] = ("1000-1500", "1500+")
SMALL_BANDS: Tuple[str, ...] = ("0-300",)
HAZARD_SPLIT = H5000
HAZARD_WINDOWS: Tuple[str, ...] = ("pre", "post")

# The pre-registered decision rule (README; sha pinned above).
ONE_SIDED = 0.90
GO_POOLED_DELTA = 20.0  # (1) pooled H5000 delta point >= +20 and HK one-sided 90% LB > 0
KILL_UPPER_DELTA = 20.0  # KILL-v4 iff the HK one-sided 90% UPPER bound < +20
SCRIPTED_MEAN_FLOOR = 0.0  # (2)
SURVIVAL_FLOOR = -0.03  # (2) scripted, (3) frozen and mixed
SURVIVAL_TOLERANCE = 1e-9
MIN_POSITIVE_SEEDS = 4  # (4)
GO_MI10_DELTA = 20.0  # (5)
CHAMPION_GUARD_DELTA = 0.0  # (6) R4 - champion pooled H5000 delta point > 0
CHAMPION_GUARD_SCRIPTED_SURVIVAL = -0.05  # (6) scripted survival delta point >= -0.05
WINNERS_CURSE_SHRINK = 0.6  # (7) MDE* = max(LB90, 0.6 x point)
SEQUENTIAL_INFLATION = 1.02  # (7) N_max = ceil(1.02 x n_fixed)
STRICT_CAP_DEFAULT = 600  # (7) cap in force (G4)
STRICT_CAP_TOPUP = 1300  # only with a pre-Phase-R cap record (>= $15 top-up approval)
STRICT_CAPS = (STRICT_CAP_DEFAULT, STRICT_CAP_TOPUP)
SELECTION_CONFIDENCE = 0.80

CELL_PRIMARY = f"{ARM_R4}@{PRIMARY_MARK}"
CELL_DESCRIPTIVE = f"{ARM_R4}@{DESCRIPTIVE_MARK}"
CELL_B4 = f"{ARM_B4}@{PRIMARY_MARK}"
CELL_CHAMPION = "champion"  # champion_a5 + v8(8), seed 20's worlds only (tier 1, clause 6)
CELL_ORDER: Tuple[str, ...] = (CELL_PRIMARY, CELL_DESCRIPTIVE, CELL_B4)
TIER_PRIMARY = 1  # incumbent + R4@60000 + champion reference (+ controls): the decision
TIER_DESCRIPTIVE = 2  # R4@30000 (+ control)
TIER_B4 = 3  # B4@60000 (+ control), only when B4 ran


def time_box_end():
    from datetime import datetime

    return datetime.fromisoformat(TIME_BOX_END_UTC)


def decision_rule_block(text: Optional[str] = None) -> str:
    text = PROTOCOL.read_text(encoding="utf-8") if text is None else text
    if DECISION_RULE_BEGIN not in text or DECISION_RULE_END not in text:
        raise ValueError("README.md has no decision-rule block")
    return text.split(DECISION_RULE_BEGIN, 1)[1].split(DECISION_RULE_END, 1)[0]


def decision_rule_sha256(text: Optional[str] = None) -> str:
    return hashlib.sha256(decision_rule_block(text).encode("utf-8")).hexdigest()


def train_transitions_needed(updates: int = MAX_UPDATES) -> int:
    return int(-(-int(updates) * TRAIN_BATCH_SIZE // int(MAX_REPLAY_RATIO))) + TRAIN_MIN_BUFFER


def run_seed(seed: int, arm: str = ARM_R4) -> int:
    return RUN_SEED_BASES[arm] + int(seed)


def train_wall_cap_seconds() -> int:
    from research.frp_v4_20261007 import podenv

    return TRAIN_WALL_CAP_SECONDS_POD if podenv.on_cloud() else TRAIN_WALL_CAP_SECONDS


def train_wall_concern_seconds() -> int:
    from research.frp_v4_20261007 import podenv

    return TRAIN_WALL_CONCERN_SECONDS_POD if podenv.on_cloud() else TRAIN_WALL_CONCERN_SECONDS


def train_slots() -> int:
    from research.frp_v4_20261007 import podenv

    return TRAIN_SLOTS_POD if podenv.on_cloud() else TRAIN_SLOTS


def cell_label(mark: int, arm: str = ARM_R4) -> str:
    return f"{arm}@{int(mark)}"


def parse_cell(label: str) -> Tuple[str, int]:
    """``"R4@60000" -> ("R4", 60000)``; B4 has only the 60000 cell."""
    arm, _, mark = str(label).partition("@")
    if arm not in ARMS or not mark.isdigit() or int(mark) not in MARKS:
        raise ValueError(f"unknown cell {label!r}")
    if arm == ARM_B4 and int(mark) != PRIMARY_MARK:
        raise ValueError(f"unknown cell {label!r}")
    return arm, int(mark)


def train_dir(seed: int, root: Optional[Path] = None, arm: str = ARM_R4) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return Path(root or TRAIN_ROOT) / f"arm-{arm}" / f"seed-{int(seed)}"


def step0_path(checkpoint_dir: Optional[Path] = None) -> Path:
    return Path(checkpoint_dir or CHECKPOINT_DIR) / STEP0_NAME


def pool_paths(checkpoint_dir: Optional[Path] = None) -> Tuple[Tuple[str, str], ...]:
    """``dev_screen.POOL`` as ``((path, sha256), ...)`` in its (roster rotation) order."""
    from research.apex_safety_20260926 import dev_screen

    base = Path(checkpoint_dir or CHECKPOINT_DIR)
    return tuple((str(base / name), sha) for name, sha in dev_screen.POOL)


def summary_rules() -> Dict[str, object]:
    return {
        "one_sided_confidence": ONE_SIDED,
        "go_pooled_delta": GO_POOLED_DELTA,
        "kill_upper_delta": KILL_UPPER_DELTA,
        "scripted_mean_floor": SCRIPTED_MEAN_FLOOR,
        "survival_floor": SURVIVAL_FLOOR,
        "survival_tolerance": SURVIVAL_TOLERANCE,
        "min_positive_seeds": MIN_POSITIVE_SEEDS,
        "go_mi10_delta": GO_MI10_DELTA,
        "champion_guard_delta": CHAMPION_GUARD_DELTA,
        "champion_guard_scripted_survival": CHAMPION_GUARD_SCRIPTED_SURVIVAL,
        "winners_curse_shrink": WINNERS_CURSE_SHRINK,
        "sequential_inflation": SEQUENTIAL_INFLATION,
        "strict_cap_default": STRICT_CAP_DEFAULT,
        "strict_cap_topup": STRICT_CAP_TOPUP,
        "selection_confidence": SELECTION_CONFIDENCE,
        "decision_cell": CELL_PRIMARY,
        "reference_seed": REFERENCE_SEED,
        "decision_rule_sha256": DECISION_RULE_SHA256,
        "kill_scope": KILL_SCOPE,
    }


KILL_SCOPE = (
    "evidence about a second round of FRP-v3 arm M3's recipe (vector61 continuation of frp3-s12, "
    "60k more updates, heads/rewards x0.25 under fresh Adam at LR 1e-4, death-length cap 8, H10000 "
    "episodes, route-filtered epsilon exploration at the measured effective rate, per-episode "
    "sampled frozen / scripted / mixed strict rosters, hero-only rows), trained on RunPod pods and "
    "evaluated with v8(8) on both sides on fresh worlds; it closes no other line"
)


def env_override_note() -> Dict[str, str]:
    """Nothing in this module reads the environment except through podenv (recorded)."""
    return {k: v for k, v in os.environ.items() if k.startswith("FRP_V4_")}
