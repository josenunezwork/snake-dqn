"""FRP-v5-H constants: everything pre-declared in ``README.md`` lives here.

Tier-1 (non-authoritative). Train-smarter memo rev 2 §3.1/§6 (branch ``train-smarter``
``2637a21``), owner decisions O1-O5 (README): the credit-horizon bundle H5 (gamma 0.995, value /
advantage output layers x2 at step 0, target period 1000) vs the dose-matched control C (FRP-v4's
arm R4 recipe unchanged), both warm-started from frp3-s12, 60k updates, seeds 30-37, trained on
the Mac. Phase R compares H5@60000 and C@60000 with the incumbent frp3-s12 + v8(8) on fresh
worlds, with a champion + v8(8) reference cell on seed 30's worlds. Nothing here can promote.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY_ID = "frp-v5h-20261008"
SCHEMA_PREFIX = "frp-v5h-20261008"
AUTHORITY = "tier-1 screen (non-authoritative; cannot promote)"
PROTOCOL = HERE / "README.md"  # the protocol and the pre-registration (ratification binds it)
DECISION_RULE_BEGIN = "<!-- DECISION-RULE-BEGIN -->\n"
DECISION_RULE_END = "\n<!-- DECISION-RULE-END -->"
# sha256 of the README's decision-rule block (memo rev 2 §6, copied verbatim), pinned at the
# pre-registration commit; a test and every summary check it.
DECISION_RULE_SHA256 = "3881acdfe9cdea399da3c32339a0a25c296707cf98287367d42e3347735777dd"
MEMO = {
    "path": "docs/research/train_smarter_memo_2026-10-07.md",
    "branch": "train-smarter",
    "commit": "2637a217ca86b3a67ccef064c0ae416a2e7e553f",
    "sha256": "1461672e2a203f61b07777da3231034292fbad410ea093c7744637b00fdb5e3e",
}

# ----------------------------------------------------------------- locations
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
ARTIFACT_ROOT = ARTIFACTS / STUDY_ID
# Amendment A2 (README): the first preflight (``namespaces``, preserved, never read) failed closed
# on one eval-bank collision; the report and exclusion file live in ``namespaces-r2``.
NAMESPACE_DIR = ARTIFACT_ROOT / "namespaces-r2"
NAMESPACE_DIR_SUPERSEDED = ARTIFACT_ROOT / "namespaces"
EXCLUSIONS_NAME = "training_exclusions.json"
NAMESPACE_REPORT_NAME = "namespace_report.json"
STEP0_DIR = ARTIFACT_ROOT / "step0"  # the H5 step-0 checkpoint (create-only, step0.py)
# Amendment A3 (README): main's byte-identical perf-sim speed-up was merged before any training
# run; every fidelity check reruns at the new ratified commit in a fresh root. The first root
# (checks F1'-F7 at a050e91, all PASS, hazard never started) is preserved and never read.
FIDELITY_ROOT = ARTIFACT_ROOT / "fidelity-r2"
FIDELITY_ROOT_SUPERSEDED = ARTIFACT_ROOT / "fidelity"
TRAIN_ROOT = ARTIFACT_ROOT / "train"
PHASE_R_ROOT = ARTIFACT_ROOT / "phaseR"
PODS_ROOT = ARTIFACT_ROOT / "pods"  # unused unless a pod addendum is ratified (O3)
GOVERNANCE_ROOT = ARTIFACT_ROOT / "governance"
RATIFICATION_DIR = ARTIFACT_ROOT / "ratifications"  # <commit>.json, create-only
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
SLOT_LOCK_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
TRAIN_SLOTS = 3  # Mac: 5 actors + learner + buffer process at 1 thread each (<= 6 threads)
TRAIN_SLOTS_POD = 4  # kept for the forked podenv contract; no pod training in this study
CHECKPOINT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")
PYTHON = Path("/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python")

# Earlier studies' artifacts (read-only inputs to the namespace preflight).
FRP_V4_ROOT = ARTIFACTS / "frp-v4-20261007"
FRP_V4_NAMESPACE_DIR = FRP_V4_ROOT / "namespaces"
FRP_V3_ROOT = ARTIFACTS / "frp-v3-20261005"
FRP_V3_NAMESPACE_DIR = FRP_V3_ROOT / "namespaces"
FRP_V2_ROOT = ARTIFACTS / "frp-v2-20261004"
FRP_V2_NAMESPACE_DIR = FRP_V2_ROOT / "namespaces"

# ----------------------------------------------------------------- arms, step 0 and contracts
ARM_H5 = "H5"  # the decision arm: the horizon bundle
ARM_C = "C"  # the in-study dose-matched control: FRP-v4's R4 recipe unchanged
ARMS = (ARM_H5, ARM_C)
DECISION_ARM = ARM_H5
CONTROL_ARM = ARM_C

# frp3-s12 = FRP-v3 arm M3 seed 12 @60000 (the served incumbent; C's step 0, read in place).
FRP3_NAME = "frp3_m3_s12_u60000_20261005.pth"
FRP3_SHA256 = "eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723"
STEP0_NAME = FRP3_NAME  # FRP-v4 name kept for the forked code paths (C's step 0)
STEP0_SHA256 = FRP3_SHA256
STEP0_PROVENANCE = {
    "study": "frp-v3-20261005",
    "cell": "M3@60000",
    "seed": 12,
    "train_commit": "41a160840231ff059965a6ba47e24f2382a46fc4",
    "artifact_path": "frp-v3-20261005/train/arm-M3/seed-12/checkpoints/apex_mark_u60000.pth",
    "strict": "STRICT_PASS frp3-m3s12-strict-20261005/run-v1 (band v2)",
    "released": "main 1cec648 (2026-10-06)",
}
H5_STEP0_NAME = "frp3_s12_head2_gamma0995.pth"  # written by step0.py under STEP0_DIR
HEAD_KEYS = (
    "value_stream.2.weight",
    "value_stream.2.bias",
    "advantage_stream.2.weight",
    "advantage_stream.2.bias",
)
H5_HEAD_FACTOR = 2.0  # a power of two: Q_H5(step 0) == 2 x Q_frp3 exactly
CHAMPION = (
    "champion_a5_freespace_20260621.pth",
    "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93",
)
PARENT = CHAMPION
GAMMAS = {ARM_H5: 0.995, ARM_C: 0.99}
TARGET_PERIODS = {ARM_H5: 1000, ARM_C: 2500}
N_STEP = 3
CONTRACT = {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}


def contract(arm: str) -> Dict[str, object]:
    """The learner contract a checkpoint of ``arm`` must carry (gamma differs by arm)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return {**CONTRACT, "gamma": GAMMAS[arm]}


HEAD_SCALE = 0.25  # inherited from FRP-v2's step 0 (frp3-s12 carries it)
REWARD_SCALE = 0.25  # configs/arm_*.yaml rewards.scale (paired with the 0.25 head scale)
Q_VALUE_CLIP = 100.0  # the learner's TD-target clamp (apex_learner q_value_clip)

# ----------------------------------------------------------------- training
ARM_CONFIGS = {
    ARM_H5: HERE / "configs" / "arm_H5.yaml",
    ARM_C: HERE / "configs" / "arm_C.yaml",
}
V4_ARM_R4_CONFIG = REPO / "research" / "frp_v4_20261007" / "configs" / "arm_R4.yaml"
# The only parsed differences H5 may have from C (README "Arm configs").
H5_CONFIG_DELTA = {
    ("training", "gamma"): 0.995,
    ("apex", "gamma"): 0.995,
    ("training", "target_update_frequency"): 1000,
    ("apex", "target_update_freq"): 1000,
}
HORIZONS = {ARM_H5: 10000, ARM_C: 10000}  # actor episode horizon (non-terminal truncation)
DEATH_LENGTH_CAPS = {ARM_H5: 8.0, ARM_C: 8.0}
WORLD_MAX_CAPACITY = 10400
ROSTER_MODE = "mix_sampled"
SEEDS = (30, 31, 32, 33, 34, 35, 36, 37)
RUN_SEED_BASES = {ARM_H5: 2026100800, ARM_C: 2026100830}  # H5 ..830-837, C ..860-867
NUM_ACTORS = 5
EPSILON_BASE = 0.1
EPSILON_ALPHA = 1.0
MAX_REPLAY_RATIO = 16.0
PRIMARY_MARK = 60000
DESCRIPTIVE_MARK = 30000
MARKS = (DESCRIPTIVE_MARK, PRIMARY_MARK)
SAVED_MARKS = (0, *MARKS)
MAX_UPDATES = 60000
# Interleaved per seed: (H5, 30), (C, 30), (H5, 31), (C, 31), ...
RUN_ORDER = tuple((arm, seed) for seed in SEEDS for arm in ARMS)
TRAIN_WALL_CAP_SECONDS = 2 * 3600  # Mac, per run
TRAIN_WALL_CAP_SECONDS_POD = 6 * 3600  # unused (no pod training)
TRAIN_WALL_CONCERN_SECONDS = 90 * 60
TRAIN_WALL_CONCERN_SECONDS_POD = 5 * 3600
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
TRAIN_DOMAIN = "apex-frp-v5h-train-v1"
HAZARD_DOMAIN = "apex-frp-v5h-hazard-v1"
FIDELITY_DOMAIN = "apex-frp-v5h-fidelity-v1"
EVAL_DOMAIN = "apex-frp-v5h-eval-v1"
SMOKE_DOMAIN = "apex-frp-v5h-smoke-v1"
FRP_DOMAINS = (TRAIN_DOMAIN, HAZARD_DOMAIN, FIDELITY_DOMAIN, EVAL_DOMAIN, SMOKE_DOMAIN)
# Domains excluded explicitly (O4) beyond what the preflight enumerates generically.
E0_DOMAINS = ("apex-train-smarter-e0-v1", "apex-train-smarter-e0-smoke-v1")


def train_purpose(seed: int, arm: str = ARM_H5) -> str:
    """Training-world stream purpose (``{actor_id}`` filled per actor); shared by both arms."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return f"seed{int(seed)}/actor{{actor_id}}"


def hazard_purpose() -> str:
    return "actor{actor_id}"


EVAL_WORLDS_PER_MIX = 32
# Amendment A2: raw stream indices skipped in an eval bank because their seed collides with an
# earlier bank (found by the fail-closed preflight before any episode; outcome-blind). Seed 35's
# index 30 = 290125039 (the v5 web-serving smoke 'watch' lane and the FRP-v2/v3/v4 exclusion
# files); the bank takes index 32 instead.
EVAL_BANK_SKIPPED_INDICES: Dict[int, Tuple[int, ...]] = {35: (30,)}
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
F7_UPDATES = 30  # horizon-contract check: a short real apex_train run per arm
F7_ACTORS = 1
STREAM_PREFIX = 2000

# ----------------------------------------------------------------- governance
TIME_BOX_END_UTC = "2026-10-21T07:00:00+00:00"
RATIFICATION_ACKS = (
    "effective_exploration",
    "optimizer_scale",
    "guard_stop_rule",
    "scripted_opponents",
    "second_round",
    "horizon_bundle",  # v5h: gamma / head x2 / target 1000 as one bundle; attribution to it
    "mac_platform",  # v5h: fidelity + training on the Mac (guards; one run at a time on 3 slots)
)
MAX_NON_GUARD_FAILURES = 1
MAX_ATTEMPTS = 6
PHASE_R_POD_HARD_STOP_USD = 10.0  # O3 (pods only after an addendum; no spend in this package)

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
REFERENCE_SEED = SEEDS[0]  # the champion reference cell plays seed 30's worlds (clause 6)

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
GO_POOLED_DELTA = 20.0  # (1)
SCRIPTED_MEAN_FLOOR = 0.0  # (2)
SURVIVAL_FLOOR = -0.03  # (2) scripted, (3) frozen and mixed
SURVIVAL_TOLERANCE = 1e-9
MIN_POSITIVE_SEEDS = 6  # (4) ">= 4 of 5" mapped to ">= 6 of 8" (README 8-seed mapping)
GO_MI10_DELTA = 20.0  # (5)
CHAMPION_GUARD_DELTA = 0.0  # (6) H5 - champion pooled H5000 delta point > 0
CHAMPION_GUARD_SCRIPTED_SURVIVAL = -0.05  # (6)
WINNERS_CURSE_SHRINK = 0.6  # (7) MDE* = max(LB90, 0.6 x point)
SEQUENTIAL_INFLATION = 1.02  # (7) N_max = ceil(1.02 x n_fixed)
STRICT_CAP_DEFAULT = 600  # (7) cap in force (no top-up route in this study)
STRICT_CAPS = (STRICT_CAP_DEFAULT,)
ATTRIBUTION_H5000_FLOOR = 0.0  # (8) H5 - C contrast point >= 0 at H5000
ATTRIBUTION_MI10_FLOOR = 0.0  # (8) ... and > 0 at MI10
RECIPE_MI10_DELTA = 20.0  # GO-H_RECIPE: contrast point MI10 >= +20
RECIPE_H5000_FLOOR = 0.0  # ... and H5000 >= 0
KILL_H5000_UPPER = 25.0  # KILL-H: Welch one-sided 90% upper bounds < +25 (H5000) ...
KILL_MI10_UPPER = 40.0  # ... and < +40 (MI10)
SELECTION_CONFIDENCE = 0.80

CELL_PRIMARY = f"{ARM_H5}@{PRIMARY_MARK}"
CELL_CONTROL = f"{ARM_C}@{PRIMARY_MARK}"
CELL_DESCRIPTIVE = f"{ARM_H5}@{DESCRIPTIVE_MARK}"
CELL_CONTROL_DESCRIPTIVE = f"{ARM_C}@{DESCRIPTIVE_MARK}"
CELL_CHAMPION = "champion"  # champion_a5 + v8(8), seed 30's worlds only (tier 1, clause 6)
CELL_ORDER: Tuple[str, ...] = (
    CELL_PRIMARY,
    CELL_CONTROL,
    CELL_DESCRIPTIVE,
    CELL_CONTROL_DESCRIPTIVE,
)
TIER_PRIMARY = 1  # incumbent + H5@60000 + C@60000 + champion reference (+ controls): the decision
TIER_DESCRIPTIVE = 2  # H5@30000 and C@30000 (+ controls), optional
CELL_TIERS = {
    CELL_PRIMARY: TIER_PRIMARY,
    CELL_CONTROL: TIER_PRIMARY,
    CELL_DESCRIPTIVE: TIER_DESCRIPTIVE,
    CELL_CONTROL_DESCRIPTIVE: TIER_DESCRIPTIVE,
}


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


def run_seed(seed: int, arm: str = ARM_H5) -> int:
    return RUN_SEED_BASES[arm] + int(seed)


def train_wall_cap_seconds() -> int:
    return TRAIN_WALL_CAP_SECONDS


def train_wall_concern_seconds() -> int:
    return TRAIN_WALL_CONCERN_SECONDS


def train_slots() -> int:
    return TRAIN_SLOTS


def cell_label(mark: int, arm: str = ARM_H5) -> str:
    return f"{arm}@{int(mark)}"


def parse_cell(label: str) -> Tuple[str, int]:
    """``"H5@60000" -> ("H5", 60000)``."""
    arm, _, mark = str(label).partition("@")
    if arm not in ARMS or not mark.isdigit() or int(mark) not in MARKS:
        raise ValueError(f"unknown cell {label!r}")
    return arm, int(mark)


def train_dir(seed: int, root: Optional[Path] = None, arm: str = ARM_H5) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return Path(root or TRAIN_ROOT) / f"arm-{arm}" / f"seed-{int(seed)}"


def step0_path(checkpoint_dir: Optional[Path] = None, arm: str = ARM_C) -> Path:
    """The arm's step-0 checkpoint: frp3-s12 in place (C) or the written H5 step 0."""
    if arm == ARM_C:
        return Path(checkpoint_dir or CHECKPOINT_DIR) / STEP0_NAME
    if arm == ARM_H5:
        return STEP0_DIR / H5_STEP0_NAME
    raise ValueError(f"unknown arm {arm!r}")


def pool_paths(checkpoint_dir: Optional[Path] = None) -> Tuple[Tuple[str, str], ...]:
    """``dev_screen.POOL`` as ``((path, sha256), ...)`` in its (roster rotation) order."""
    from research.apex_safety_20260926 import dev_screen

    base = Path(checkpoint_dir or CHECKPOINT_DIR)
    return tuple((str(base / name), sha) for name, sha in dev_screen.POOL)


def summary_rules() -> Dict[str, object]:
    return {
        "one_sided_confidence": ONE_SIDED,
        "go_pooled_delta": GO_POOLED_DELTA,
        "scripted_mean_floor": SCRIPTED_MEAN_FLOOR,
        "survival_floor": SURVIVAL_FLOOR,
        "survival_tolerance": SURVIVAL_TOLERANCE,
        "min_positive_seeds": MIN_POSITIVE_SEEDS,
        "seeds": list(SEEDS),
        "go_mi10_delta": GO_MI10_DELTA,
        "champion_guard_delta": CHAMPION_GUARD_DELTA,
        "champion_guard_scripted_survival": CHAMPION_GUARD_SCRIPTED_SURVIVAL,
        "winners_curse_shrink": WINNERS_CURSE_SHRINK,
        "sequential_inflation": SEQUENTIAL_INFLATION,
        "strict_cap": STRICT_CAP_DEFAULT,
        "attribution_h5000_floor": ATTRIBUTION_H5000_FLOOR,
        "attribution_mi10_floor": ATTRIBUTION_MI10_FLOOR,
        "recipe_mi10_delta": RECIPE_MI10_DELTA,
        "recipe_h5000_floor": RECIPE_H5000_FLOOR,
        "kill_h5000_upper": KILL_H5000_UPPER,
        "kill_mi10_upper": KILL_MI10_UPPER,
        "selection_confidence": SELECTION_CONFIDENCE,
        "decision_cell": CELL_PRIMARY,
        "control_cell": CELL_CONTROL,
        "reference_seed": REFERENCE_SEED,
        "decision_rule_sha256": DECISION_RULE_SHA256,
        "kill_scope": KILL_SCOPE,
    }


KILL_SCOPE = (
    "closed AT THIS DOSE AND PROPAGATION RATE: the credit-horizon bundle (gamma 0.995, value / "
    "advantage output layers x2 at step 0, target period 1000) on FRP-v4 arm R4's recipe "
    "(vector61 continuation of frp3-s12, 60k updates, n 3, heads/rewards x0.25 under fresh Adam at "
    "LR 1e-4, death-length cap 8, H10000 episodes, route-filtered epsilon exploration, sampled "
    "frozen / scripted / mixed strict rosters, hero-only rows), trained on the Mac, evaluated with "
    "v8(8) on fresh worlds against a dose-matched control; a larger-n or longer-dose bundle needs "
    "new evidence"
)


def env_override_note() -> Dict[str, str]:
    """Nothing in this module reads the environment except through podenv (recorded)."""
    return {k: v for k, v in os.environ.items() if k.startswith("FRP_V5H_")}
