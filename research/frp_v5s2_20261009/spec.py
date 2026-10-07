"""FRP-v5-S constants: everything pre-declared in ``README.md`` lives here.

Tier-1 (non-authoritative). Train-smarter memo rev 2 §3.2 (S) and the E0 result GO-S: arm **S**
(decision) feeds E0's six length-aware inputs to the policy as state indices 61-66 (67-D), warm
started by exact zero-column widening of arm **C**'s step 0; arm **C** (control) is FRP-v5-H's arm C
recipe unchanged. Both arms are trained under the **horizon switch** (D4: FRP-v5-H's merged Phase R
decision, recorded create-only by ``switch.py`` before launch): OFF = gamma 0.99 / target 2500 from
frp3-s12; ON = FRP-v5-H's H5 bundle (gamma 0.995 / target 1000 from H5's step 0). 60k updates, seeds
40-47 per arm, trained on the Mac. Phase R compares S@60000 and C@60000 with the incumbent
frp3-s12 + v8(8) on fresh worlds, with a champion + v8(8) reference on seed 40's worlds. Nothing
here can promote.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY_ID = "frp-v5s2-20261009"
SCHEMA_PREFIX = "frp-v5s2-20261009"
AUTHORITY = "tier-1 screen (non-authoritative; cannot promote)"
PROTOCOL = HERE / "README.md"  # the protocol and the pre-registration (ratification binds it)
DECISION_RULE_BEGIN = "<!-- DECISION-RULE-BEGIN -->\n"
DECISION_RULE_END = "\n<!-- DECISION-RULE-END -->"
# sha256 of the README's decision-rule block, pinned at the pre-registration commit (36e711d);
# computed exactly like FRP-v5-H's; a test and every summary check it.
DECISION_RULE_SHA256 = "a225e5b0dc0c507057ff88f6f068cf44cacf6af8fe4b279d8755acc0738a3b06"
PREREGISTRATION_COMMIT = "36e711d"
# FRP-v5-S2 (README header; governance/decisions.md): FRP-v5-S re-registered with fresh world
# namespaces and every rule unchanged, recorded before any S2 code at this commit.
S2_REGISTRATION_COMMIT = "3027d02"
MEMO = {
    "path": "docs/research/train_smarter_memo_2026-10-07.md",
    "branch": "train-smarter",
    "commit": "2637a217ca86b3a67ccef064c0ae416a2e7e553f",
    "sha256": "1461672e2a203f61b07777da3231034292fbad410ea093c7744637b00fdb5e3e",
}
# E0 (the sight premise probe, result GO-S) -- provenance of the six inputs (README "Sources").
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
E0_PROVENANCE = {
    "result_doc": {
        "path": "docs/research/e0_sight_premise_result_2026-10-07.md",
        "branch": "frp-v5h",
        "commit": "2890463f0df9b8f3cb82e503c4316f7387526c01",
        "sha256": "a8f2728e15714e22618cd01509035a3c251ddb804b22d558750892756989b0dc",
    },
    "result_json": {
        "path": str(ARTIFACTS / "train-smarter-20261007" / "e0" / "run-v1" / "result.json"),
        "sha256": "8460d0fd8b75614dca0332028ebd89a8d8f0b4857908a3e667d539747feb8cdd",
    },
    "code": {
        "path": "research/train_smarter_e0_20261007/e0.py",
        "sha256": "2f7c17e3f056494ca66c81864dca6bd3ff395c2b1c82ec35d9144377e166b978",
    },
    "readme": {
        "path": "research/train_smarter_e0_20261007/README.md",
        "sha256": "ffd91247b7c8fe7774f5b468bbedf9e2c2c79f8e3fd67df71a719bcdd3efa780",
    },
    "diagnose": {
        "path": "research/trap_horizon_20261001/diagnose.py",
        "sha256": "1e2f1a8e00498c76cdd24eb8fecfc224f82563fc56e1fc440f5fb0f4c948d6f4",
    },
    # The tail-aware BFS both E0's diagnose and src/game/sight_features import (review nit):
    # unchanged since before E0 (last change 0730ac4); pinned so F8 (b) cannot miss drift in it.
    "veto_v3_bfs": {
        "path": "src/evaluation/safety_veto_v3.py",
        "sha256": "ed3a6d860b09afd982bc6c87ea0a86566455dfcf9562133d1772e595b4bb5be1",
    },
    "status": "GO-S (AUC gain LB +0.045 overall, +0.0202 on L in [300, 900])",
}
E0_SAMPLES_DIR = ARTIFACTS / "train-smarter-20261007" / "e0" / "run-v1" / "sim"

# ----------------------------------------------------------------- locations
ARTIFACT_ROOT = ARTIFACTS / STUDY_ID
NAMESPACE_DIR = ARTIFACT_ROOT / "namespaces"
EXCLUSIONS_NAME = "training_exclusions.json"
NAMESPACE_REPORT_NAME = "namespace_report.json"
SWITCH_DIR = ARTIFACT_ROOT / "switch"  # the horizon switch record (create-only, switch.py)
SWITCH_NAME = "horizon_switch.json"
STEP0_DIR = ARTIFACT_ROOT / "step0"  # the S step-0 checkpoint (create-only, step0.py)
FIDELITY_ROOT = ARTIFACT_ROOT / "fidelity"
TRAIN_ROOT = ARTIFACT_ROOT / "train"
PHASE_R_ROOT = ARTIFACT_ROOT / "phaseR"
PODS_ROOT = ARTIFACT_ROOT / "pods"  # unused unless a pod addendum is ratified (D7)
GOVERNANCE_ROOT = ARTIFACT_ROOT / "governance"
RATIFICATION_DIR = ARTIFACT_ROOT / "ratifications"  # <commit>.json, create-only
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
SLOT_LOCK_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
TRAIN_SLOTS = 3  # Mac: 5 actors + learner + buffer process at 1 thread each (<= 6 threads)
TRAIN_SLOTS_POD = 4  # kept for the forked podenv contract; no pod training in this study
CHECKPOINT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")
PYTHON = Path("/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python")

# Earlier studies' artifacts (read-only inputs to the namespace preflight and the switch).
FRP_V5H_ROOT = ARTIFACTS / "frp-v5h-20261008"
FRP_V5H_NAMESPACE_DIRS = (FRP_V5H_ROOT / "namespaces", FRP_V5H_ROOT / "namespaces-r2")
FRP_V5H_STUDY_ID = "frp-v5h-20261008"
FRP_V5H_DECISION_RULE_SHA256 = "3881acdfe9cdea399da3c32339a0a25c296707cf98287367d42e3347735777dd"
FRP_V4_ROOT = ARTIFACTS / "frp-v4-20261007"
FRP_V4_NAMESPACE_DIR = FRP_V4_ROOT / "namespaces"
FRP_V3_ROOT = ARTIFACTS / "frp-v3-20261005"
FRP_V3_NAMESPACE_DIR = FRP_V3_ROOT / "namespaces"
# FRP-v5-S (superseded by this study: fidelity NOT_PASSED, hazard 0.1533): everything it defined or
# played is excluded from this study's namespaces (README header; namespaces.frp_v5s_exclusions).
FRP_V5S_ROOT = ARTIFACTS / "frp-v5s-20261009"
FRP_V5S_NAMESPACE_DIR = FRP_V5S_ROOT / "namespaces"
FRP_V5S_STUDY_ID = "frp-v5s-20261009"
FRP_V2_ROOT = ARTIFACTS / "frp-v2-20261004"
FRP_V2_NAMESPACE_DIR = FRP_V2_ROOT / "namespaces"

# ----------------------------------------------------------------- horizon switch (D4)
SWITCH_ON = "ON"
SWITCH_OFF = "OFF"
SWITCH_VALUES = (SWITCH_OFF, SWITCH_ON)
# FRP-v5-H statuses that turn the switch ON / OFF (README D4).
SWITCH_ON_STATUSES = ("GO_H", "GO_H_RECIPE")
SWITCH_OFF_STATUSES = ("KILL_H", "PARTIAL", "INCOMPLETE", "INVALID_ANALYSIS")
SWITCH_ABSENT_REASON = "no FRP-v5-H decision at launch"
GAMMAS_BY_SWITCH = {SWITCH_OFF: 0.99, SWITCH_ON: 0.995}
TARGET_PERIODS_BY_SWITCH = {SWITCH_OFF: 2500, SWITCH_ON: 1000}

# ----------------------------------------------------------------- arms, step 0 and contracts
ARM_S = "S"  # the decision arm: the six sight inputs (67-D)
ARM_C = "C"  # the in-study dose-matched control: FRP-v5-H's arm C recipe (61-D)
ARMS = (ARM_S, ARM_C)
DECISION_ARM = ARM_S
CONTROL_ARM = ARM_C
INPUT_SIZES = {ARM_S: 67, ARM_C: 61}
SIGHT_COLUMNS = (61, 67)  # [start, end) of the six inputs in S's state

# frp3-s12 = FRP-v3 arm M3 seed 12 @60000 (the served incumbent I; C's step 0 under switch OFF).
FRP3_NAME = "frp3_m3_s12_u60000_20261005.pth"
FRP3_SHA256 = "eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723"
INCUMBENT_SHA256 = FRP3_SHA256
STEP0_PROVENANCE = {
    "study": "frp-v3-20261005",
    "cell": "M3@60000",
    "seed": 12,
    "train_commit": "41a160840231ff059965a6ba47e24f2382a46fc4",
    "artifact_path": "frp-v3-20261005/train/arm-M3/seed-12/checkpoints/apex_mark_u60000.pth",
    "strict": "STRICT_PASS frp3-m3s12-strict-20261005/run-v1 (band v2)",
    "released": "main 1cec648 (2026-10-06)",
}
# C's step 0 under switch ON: FRP-v5-H's H5 step 0 (frp3-s12 heads x2, contract gamma 0.995).
V5H_H5_STEP0_DIR = FRP_V5H_ROOT / "step0"
V5H_H5_STEP0_NAME = "frp3_s12_head2_gamma0995.pth"
V5H_H5_STEP0_SHA256 = "6a1c5679ee0092f48dcfb740992f92e534a2d0b32ce3125770f8101a73bace6d"
# S's step 0 = widen(C's step 0), written by step0.py under STEP0_DIR (name per switch value).
S_STEP0_NAMES = {
    SWITCH_OFF: "frp3_s12_sight67.pth",
    SWITCH_ON: "frp3_s12_head2_gamma0995_sight67.pth",
}
CHAMPION = (
    "champion_a5_freespace_20260621.pth",
    "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93",
)
PARENT = CHAMPION
N_STEP = 3
CONTRACT = {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}


def _check_switch(switch: str) -> str:
    if switch not in SWITCH_VALUES:
        raise ValueError(f"unknown horizon switch value {switch!r}")
    return switch


def _check_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return arm


def gamma(switch: str) -> float:
    """Both arms' gamma under the recorded switch (0.99 OFF / 0.995 ON)."""
    return GAMMAS_BY_SWITCH[_check_switch(switch)]


def target_period(switch: str) -> int:
    """Both arms' target period under the recorded switch (2500 OFF / 1000 ON)."""
    return TARGET_PERIODS_BY_SWITCH[_check_switch(switch)]


def contract(arm: str, switch: str) -> Dict[str, object]:
    """The learner contract a checkpoint of ``arm`` must carry under ``switch``."""
    return {
        **CONTRACT,
        "input_size": INPUT_SIZES[_check_arm(arm)],
        "gamma": gamma(switch),
    }


HEAD_SCALE = 0.25  # inherited from FRP-v2's step 0 (frp3-s12 carries it)
REWARD_SCALE = 0.25  # configs/arm_*.yaml rewards.scale (paired with the 0.25 head scale)
Q_VALUE_CLIP = 100.0  # the learner's TD-target clamp (apex_learner q_value_clip)

# ----------------------------------------------------------------- training
CONFIG_DIR = HERE / "configs"
ARM_CONFIGS = {
    (ARM_S, SWITCH_OFF): CONFIG_DIR / "arm_S.yaml",
    (ARM_C, SWITCH_OFF): CONFIG_DIR / "arm_C.yaml",
    (ARM_S, SWITCH_ON): CONFIG_DIR / "arm_SH.yaml",
    (ARM_C, SWITCH_ON): CONFIG_DIR / "arm_CH.yaml",
}
V5H_ARM_C_CONFIG = REPO / "research" / "frp_v5h_20261008" / "configs" / "arm_C.yaml"
V5H_ARM_H5_CONFIG = REPO / "research" / "frp_v5h_20261008" / "configs" / "arm_H5.yaml"
V4_ARM_R4_CONFIG = REPO / "research" / "frp_v4_20261007" / "configs" / "arm_R4.yaml"
# The only parsed differences S may have from C (and SH from CH) (README "Arms").
SIGHT_CONFIG_DELTA = {
    ("network", "input_size"): 67,
    ("network", "use_sight"): True,
}
# CH vs C: FRP-v5-H's H5 delta (gamma and target period in both sections).
HORIZON_CONFIG_DELTA = {
    ("training", "gamma"): 0.995,
    ("apex", "gamma"): 0.995,
    ("training", "target_update_frequency"): 1000,
    ("apex", "target_update_freq"): 1000,
}


def arm_config(arm: str, switch: str) -> Path:
    """The arm's training config under the recorded switch."""
    return ARM_CONFIGS[(_check_arm(arm), _check_switch(switch))]


HORIZONS = {ARM_S: 10000, ARM_C: 10000}  # actor episode horizon (non-terminal truncation)
DEATH_LENGTH_CAPS = {ARM_S: 8.0, ARM_C: 8.0}
WORLD_MAX_CAPACITY = 10400
ROSTER_MODE = "mix_sampled"
SEEDS = (40, 41, 42, 43, 44, 45, 46, 47)
RUN_SEED_BASES = {ARM_S: 2026100900, ARM_C: 2026100950}  # S ..940-947, C ..990-997
NUM_ACTORS = 5
EPSILON_BASE = 0.1
EPSILON_ALPHA = 1.0
MAX_REPLAY_RATIO = 16.0
PRIMARY_MARK = 60000
DESCRIPTIVE_MARK = 30000
MARKS = (DESCRIPTIVE_MARK, PRIMARY_MARK)
SAVED_MARKS = (0, *MARKS)
MAX_UPDATES = 60000
# Interleaved per seed: (S, 40), (C, 40), (S, 41), (C, 41), ...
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
TRAIN_DOMAIN = "apex-frp-v5s2-train-v1"
HAZARD_DOMAIN = "apex-frp-v5s2-hazard-v1"
FIDELITY_DOMAIN = "apex-frp-v5s2-fidelity-v1"
EVAL_DOMAIN = "apex-frp-v5s2-eval-v1"
SMOKE_DOMAIN = "apex-frp-v5s2-smoke-v1"
FRP_DOMAINS = (TRAIN_DOMAIN, HAZARD_DOMAIN, FIDELITY_DOMAIN, EVAL_DOMAIN, SMOKE_DOMAIN)
# Domains excluded explicitly (D8) beyond what the preflight enumerates generically.
E0_DOMAINS = ("apex-train-smarter-e0-v1", "apex-train-smarter-e0-smoke-v1")
FRP_V5H_DOMAINS = (
    "apex-frp-v5h-train-v1",
    "apex-frp-v5h-hazard-v1",
    "apex-frp-v5h-fidelity-v1",
    "apex-frp-v5h-eval-v1",
    "apex-frp-v5h-smoke-v1",
)
FRP_V5S_DOMAINS = (
    "apex-frp-v5s-train-v1",
    "apex-frp-v5s-hazard-v1",
    "apex-frp-v5s-fidelity-v1",
    "apex-frp-v5s-eval-v1",
    "apex-frp-v5s-smoke-v1",
)


def train_purpose(seed: int, arm: str = ARM_S) -> str:
    """Training-world stream purpose (``{actor_id}`` filled per actor); shared by both arms."""
    _check_arm(arm)
    return f"seed{int(seed)}/actor{{actor_id}}"


def hazard_purpose() -> str:
    return "actor{actor_id}"


EVAL_WORLDS_PER_MIX = 32
# Raw stream indices skipped in an eval bank because their seed collides with an earlier bank
# (amended only if the fail-closed preflight finds a collision; outcome-blind). None so far.
# FRP-v5-S2 amendment B1 (README header; outcome-blind, found by the fail-closed preflight before
# anything was written): seed 43's raw index 30 = 2257643422 collides with FRP-v4's fidelity f5
# stream (and hence FRP-v5-H's / FRP-v5-S's exclusion files); the bank takes index 32 instead.
EVAL_BANK_SKIPPED_INDICES: Dict[int, Tuple[int, ...]] = {43: (30,)}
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
F7_UPDATES = 30  # runtime-contract check: a short real apex_train run per arm
F7_ACTORS = 1
STREAM_PREFIX = 2000

# ----------------------------------------------------------------- governance
TIME_BOX_END_UTC = "2026-10-23T07:00:00+00:00"
RATIFICATION_ACKS = (
    "effective_exploration",
    "optimizer_scale",
    "guard_stop_rule",
    "scripted_opponents",
    "second_round",
    "mac_platform",
    "sight_inputs",  # v5s: E0's six inputs, per-snake layout, zero-column warm start
    "horizon_switch",  # v5s: the recorded switch binds both arms; never re-resolved
)
MAX_NON_GUARD_FAILURES = 1
MAX_ATTEMPTS = 6
PHASE_R_POD_HARD_STOP_USD = 10.0  # D7 (pods only after an addendum; no spend in this package)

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
REFERENCE_SEED = SEEDS[0]  # the champion reference cell plays seed 40's worlds (clause 6)
EARLY_DEATH_FRAMES = 5000  # reported: early (frames < 5000) self deaths ...
EARLY_DEATH_BAND = (300, 900)  # ... overall and at L in [300, 900] (E0's marginal band)

HAZARD_BANDS: Tuple[str, ...] = ("0-300", "300-500", "500-1000", "1000-1500", "1500+")
HAZARD_BAND_EDGES: Tuple[int, ...] = (0, 300, 500, 1000, 1500)
BIG_BANDS_300: Tuple[str, ...] = ("300-500", "500-1000", "1000-1500", "1500+")
BIG_BANDS_500: Tuple[str, ...] = ("500-1000", "1000-1500", "1500+")
BIG_BANDS_1000: Tuple[str, ...] = ("1000-1500", "1500+")
SMALL_BANDS: Tuple[str, ...] = ("0-300",)
HAZARD_SPLIT = H5000
HAZARD_WINDOWS: Tuple[str, ...] = ("pre", "post")

# The pre-registered decision rule (README; sha pinned above). Thresholds as FRP-v5-H's.
ONE_SIDED = 0.90
GO_POOLED_DELTA = 20.0  # (1)
SCRIPTED_MEAN_FLOOR = 0.0  # (2)
SURVIVAL_FLOOR = -0.03  # (2) scripted, (3) frozen and mixed
SURVIVAL_TOLERANCE = 1e-9
MIN_POSITIVE_SEEDS = 6  # (4) ">= 6 of 8"
GO_MI10_DELTA = 20.0  # (5)
CHAMPION_GUARD_DELTA = 0.0  # (6) S - champion pooled H5000 delta point > 0
CHAMPION_GUARD_SCRIPTED_SURVIVAL = -0.05  # (6)
WINNERS_CURSE_SHRINK = 0.6  # (7) MDE* = max(LB90, 0.6 x point)
SEQUENTIAL_INFLATION = 1.02  # (7) N_max = ceil(1.02 x n_fixed)
STRICT_CAP_DEFAULT = 600  # (7) cap in force (no top-up route in this study)
STRICT_CAPS = (STRICT_CAP_DEFAULT,)
ATTRIBUTION_H5000_FLOOR = 0.0  # (8) S - C contrast point >= 0 at H5000
ATTRIBUTION_MI10_FLOOR = 0.0  # (8) ... and > 0 at MI10
RECIPE_MI10_DELTA = 20.0  # GO-S_RECIPE: contrast point MI10 >= +20
RECIPE_H5000_FLOOR = 0.0  # ... and H5000 >= 0
KILL_H5000_UPPER = 25.0  # KILL-S: Welch one-sided 90% upper bounds < +25 (H5000) ...
KILL_MI10_UPPER = 40.0  # ... and < +40 (MI10)
SELECTION_CONFIDENCE = 0.80
STATUSES = ("GO_S", "GO_S_RECIPE", "KILL_S", "PARTIAL", "INCOMPLETE", "INVALID_ANALYSIS")

CELL_PRIMARY = f"{ARM_S}@{PRIMARY_MARK}"
CELL_CONTROL = f"{ARM_C}@{PRIMARY_MARK}"
CELL_DESCRIPTIVE = f"{ARM_S}@{DESCRIPTIVE_MARK}"
CELL_CONTROL_DESCRIPTIVE = f"{ARM_C}@{DESCRIPTIVE_MARK}"
CELL_CHAMPION = "champion"  # champion_a5 + v8(8), seed 40's worlds only (tier 1, clause 6)
CELL_ORDER: Tuple[str, ...] = (
    CELL_PRIMARY,
    CELL_CONTROL,
    CELL_DESCRIPTIVE,
    CELL_CONTROL_DESCRIPTIVE,
)
TIER_PRIMARY = 1  # incumbent + S@60000 + C@60000 + champion reference (+ controls): the decision
TIER_DESCRIPTIVE = 2  # S@30000 and C@30000 (+ controls), optional
CELL_TIERS = {
    CELL_PRIMARY: TIER_PRIMARY,
    CELL_CONTROL: TIER_PRIMARY,
    CELL_DESCRIPTIVE: TIER_DESCRIPTIVE,
    CELL_CONTROL_DESCRIPTIVE: TIER_DESCRIPTIVE,
}
# The input width each Phase R hero must resolve to (asserted by the plan / shards).
HERO_INPUT_SIZES = {
    CELL_PRIMARY: 67,
    CELL_DESCRIPTIVE: 67,
    CELL_CONTROL: 61,
    CELL_CONTROL_DESCRIPTIVE: 61,
    CELL_CHAMPION: 61,
    "incumbent": 61,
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


def run_seed(seed: int, arm: str = ARM_S) -> int:
    return RUN_SEED_BASES[_check_arm(arm)] + int(seed)


def train_wall_cap_seconds() -> int:
    return TRAIN_WALL_CAP_SECONDS


def train_wall_concern_seconds() -> int:
    return TRAIN_WALL_CONCERN_SECONDS


def train_slots() -> int:
    return TRAIN_SLOTS


def cell_label(mark: int, arm: str = ARM_S) -> str:
    return f"{arm}@{int(mark)}"


def parse_cell(label: str) -> Tuple[str, int]:
    """``"S@60000" -> ("S", 60000)``."""
    arm, _, mark = str(label).partition("@")
    if arm not in ARMS or not mark.isdigit() or int(mark) not in MARKS:
        raise ValueError(f"unknown cell {label!r}")
    return arm, int(mark)


def train_dir(seed: int, root: Optional[Path] = None, arm: str = ARM_S) -> Path:
    _check_arm(arm)
    return Path(root or TRAIN_ROOT) / f"arm-{arm}" / f"seed-{int(seed)}"


def incumbent_path(checkpoint_dir: Optional[Path] = None) -> Path:
    """frp3-s12 read in place (the incumbent I; C's step 0 under switch OFF)."""
    return Path(checkpoint_dir or CHECKPOINT_DIR) / FRP3_NAME


def step0_path(arm: str, switch: str, checkpoint_dir: Optional[Path] = None) -> Path:
    """The arm's step-0 checkpoint under ``switch``.

    C: frp3-s12 in place (OFF) or FRP-v5-H's H5 step 0 in place (ON); S: the written widening of
    C's step 0 under :data:`STEP0_DIR`."""
    _check_switch(switch)
    if arm == ARM_C:
        if switch == SWITCH_OFF:
            return incumbent_path(checkpoint_dir)
        return V5H_H5_STEP0_DIR / V5H_H5_STEP0_NAME
    if arm == ARM_S:
        return STEP0_DIR / S_STEP0_NAMES[switch]
    raise ValueError(f"unknown arm {arm!r}")


def c_step0_sha256(switch: str) -> str:
    """C's pinned step-0 sha256 under ``switch``."""
    return FRP3_SHA256 if _check_switch(switch) == SWITCH_OFF else V5H_H5_STEP0_SHA256


def pool_paths(checkpoint_dir: Optional[Path] = None) -> Tuple[Tuple[str, str], ...]:
    """``dev_screen.POOL`` as ``((path, sha256), ...)`` in its (roster rotation) order."""
    from research.apex_safety_20260926 import dev_screen

    base = Path(checkpoint_dir or CHECKPOINT_DIR)
    return tuple((str(base / name), sha) for name, sha in dev_screen.POOL)


KILL_SCOPE = (
    "closed AT THIS DOSE (60k updates, E0's six inputs, zero-column warm start, under the recorded "
    "horizon switch); other inputs or a longer dose need new evidence. Recipe in scope: FRP-v5-H "
    "arm C's (vector61 continuation of frp3-s12 -- or of FRP-v5-H's H5 step 0 under switch ON -- "
    "n 3, heads/rewards x0.25 under fresh Adam at LR 1e-4, death-length cap 8, H10000 episodes, "
    "route-filtered epsilon exploration, sampled frozen / scripted / mixed strict rosters of 61-D "
    "opponents, hero-only rows), trained on the Mac, evaluated with v8(8) on fresh worlds against "
    "a dose-matched control"
)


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


def env_override_note() -> Dict[str, str]:
    """Nothing in this module reads the environment except through podenv (recorded)."""
    return {k: v for k, v in os.environ.items() if k.startswith("FRP_V5S2_")}
