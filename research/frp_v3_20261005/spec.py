"""FRP-v3 constants: everything pre-declared in ``README.md`` lives here.

Tier-1 (non-authoritative). Owner decision 2026-10-05 after FRP-v2 Phase 2 returned GO_L for arm
M@60000. FRP-v3 trains arm M's recipe on five fresh seeds (10-14) against a roster drawn from the
three evaluation mixes (frozen / scripted / mixed, strict balanced rosters) and evaluates the 30k
and 60k checkpoints in a replication-style Phase R on fresh worlds. Nothing here can promote: a
GO-R buys a strict gate on one pre-declared checkpoint, never a champion change.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY_ID = "frp-v3-20261005"
SCHEMA_PREFIX = "frp-v3-20261005"
AUTHORITY = "tier-1 screen (non-authoritative; cannot promote)"
PROTOCOL = HERE / "README.md"  # the protocol and the pre-registration (ratification binds it)
DECISION_RULE_BEGIN = "<!-- DECISION-RULE-BEGIN -->\n"
DECISION_RULE_END = "\n<!-- DECISION-RULE-END -->"
# sha256 of the README's decision-rule block, pinned at the pre-registration commit; a test and
# every summary check it (the rule cannot change after its commit without a new intent).
DECISION_RULE_SHA256 = "ee0af1ba3ee4003e5fcc033ea2d66f79426e0321f7171f584697b32c72f4dc34"

# ----------------------------------------------------------------- locations
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
ARTIFACT_ROOT = ARTIFACTS / STUDY_ID
NAMESPACE_DIR = ARTIFACT_ROOT / "namespaces"
EXCLUSIONS_NAME = "training_exclusions.json"
NAMESPACE_REPORT_NAME = "namespace_report.json"
FIDELITY_ROOT = ARTIFACT_ROOT / "fidelity"
TRAIN_ROOT = ARTIFACT_ROOT / "train"
PHASE_R_ROOT = ARTIFACT_ROOT / "phaseR"
RATIFICATION_DIR = ARTIFACT_ROOT / "ratifications"  # <commit>.json, create-only
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
SLOT_LOCK_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
TRAIN_SLOTS = 3  # 5 actors + learner + buffer process at 1 thread each (<= 6 threads)
CHECKPOINT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")
PYTHON = Path("/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python")

# FRP-v2's artifacts are read-only inputs: its step-0 checkpoint (never rewritten), its written
# training exclusion file and its namespace report (v3's disjointness covers them).
FRP_V2_ROOT = ARTIFACTS / "frp-v2-20261004"
STEP0_DIR = FRP_V2_ROOT / "step0"
STEP0_NAME = "champion_a5_head025.pth"
STEP0_SHA256 = "37e70b1b100bfdb520fa28d1443777f2db0f493a7272033b0dbf0f5ef076809c"
FRP_V2_NAMESPACE_DIR = FRP_V2_ROOT / "namespaces"

# ----------------------------------------------------------------- parent and contract
PARENT = (
    "champion_a5_freespace_20260621.pth",
    "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93",
)
CONTRACT = {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}
HEAD_SCALE = 0.25  # value_stream.2 and advantage_stream.2 (weights and biases), FRP-v2's step 0
HEAD_KEYS = (
    "value_stream.2.weight",
    "value_stream.2.bias",
    "advantage_stream.2.weight",
    "advantage_stream.2.bias",
)
REWARD_SCALE = 0.25  # configs/arm_M3.yaml rewards.scale (paired with HEAD_SCALE)

# ----------------------------------------------------------------- arm and training
ARM = "M3"  # FRP-v2's arm M recipe, third study (the only arm)
ARMS = (ARM,)
ARM_CONFIGS = {ARM: HERE / "configs" / "arm_M3.yaml"}
V2_ARM_M_CONFIG = REPO / "research" / "frp_v2_20261004" / "configs" / "arm_M.yaml"
HORIZON = 10000  # actor episode horizon (truncation is non-terminal)
DEATH_LENGTH_CAP = 8.0
ROSTER_MODE = "mix_sampled"  # src.training.gate_roster (per-episode mix, strict rosters)
SEEDS = (10, 11, 12, 13, 14)
RUN_SEED_BASE = 2026100500  # apex_train --seed = base + k (k = 10..14: disjoint from FRP-v2's 0..4)
NUM_ACTORS = 5
EPSILON_BASE = 0.1  # Ape-X 0.1^(1 + i/4): 0.1 ... 0.01 over 5 actors
EPSILON_ALPHA = 1.0
MAX_REPLAY_RATIO = 16.0
PRIMARY_MARK = 60000
DESCRIPTIVE_MARK = 30000
MARKS = (DESCRIPTIVE_MARK, PRIMARY_MARK)
SAVED_MARKS = (0, *MARKS)  # u0 = the loaded step-0 weights (F2 in situ), an integrity mark
MAX_UPDATES = 60000
RUN_ORDER = tuple((ARM, seed) for seed in SEEDS)
TRAIN_WALL_CAP_SECONDS = 2 * 3600  # per run (FRP-v2 arm M: 41 min); hitting it is a failure
TRAIN_WALL_CONCERN_SECONDS = 90 * 60  # hazard-check projection above this is flagged
TRAIN_BATCH_SIZE = 256  # configs/arm_M3.yaml apex.batch_size
TRAIN_MIN_BUFFER = 10000  # configs/arm_M3.yaml apex.min_buffer_size
VETO = "v8"
VETO_LAMBDA = 8.0
# The exploration filter is pre-declared (FRP-v2's loop owner ratified ``route``; its Phase 2
# GO_L is a statement about it); ``safety`` is not available to v3.
EXPLORATION_FILTER = "route"
EXPLORATION_FILTERS = (EXPLORATION_FILTER,)
BOOST_EXPLORATION = 0.0
DANGER_EXPLORATION = 0.0
ROSTER_WIDTH = 5
# Scripted opponent slots of one episode per mix (strict roster: 0 frozen, every slot greedy_food,
# the even slots random_safe in mixed); F6 ties these to the real StrictRosterPlan rows.
SCRIPTED_SLOTS_PER_EPISODE = {
    "frozen": 0,
    "scripted": ROSTER_WIDTH,
    "mixed": ROSTER_WIDTH // 2,
}
LOG_INTERVAL = 1000

# ----------------------------------------------------------------- namespaces
# Fresh SHA-prefix domains (dev_screen.uint32_seed recipe). Evaluation banks are checked
# fail-closed against every earlier bank (FRP-v2's and LH-1's included); training-world streams
# skip excluded seeds.
TRAIN_DOMAIN = "apex-frp-v3-train-v1"
HAZARD_DOMAIN = "apex-frp-v3-hazard-v1"
FIDELITY_DOMAIN = "apex-frp-v3-fidelity-v1"
EVAL_DOMAIN = "apex-frp-v3-eval-v1"
SMOKE_DOMAIN = "apex-frp-v3-smoke-v1"
FRP_DOMAINS = (TRAIN_DOMAIN, HAZARD_DOMAIN, FIDELITY_DOMAIN, EVAL_DOMAIN, SMOKE_DOMAIN)


def train_purpose(seed: int) -> str:
    """Training-world stream purpose (``{actor_id}`` filled per actor)."""
    return f"seed{int(seed)}/actor{{actor_id}}"


def hazard_purpose() -> str:
    return "actor{actor_id}"


EVAL_WORLDS_PER_MIX = 32  # per seed (each world is played in all three mixes)
F1_WORLDS_PER_MIX = 4
F4_WORLDS = 3  # worlds per mix (each played in the three mixes), 500-frame prefix each
F4_FRAMES = 500
F3_MIN_TRANSITIONS = 1000
F5_EPISODES = 6
F6_SAMPLER_DRAWS = 3000  # mix draws per actor checked for the equal-probability frequency
F6_SIGMA = 4.0  # tolerance of the F6 frequency checks (binomial sigmas)
# Tolerance of the per-run realised-roster gate (verify_run): the finished episodes' mix shares
# and the scripted-slot mean vs 1/3 and 7/3 (about 6e-7 two-sided false alarm per check).
RUN_ROSTER_SIGMA = 5.0
F6_ROSTER_PERIODS = 3  # roster-table parity checked over this many pool periods per mix
F6_EPISODE_FRAMES = 300  # real no-push episodes per mix
# Bound on stream indices checked/reserved per training stream (episodes per actor).
STREAM_PREFIX = 2000

# ----------------------------------------------------------------- governance
# Operational time box (not a verdict): no ratification, fidelity check, training run or screen
# shard starts after it, and shard deadlines are capped at it. The study is then INCOMPLETE and
# the owner decides. (America/Los_Angeles end of 2026-10-11 = 2026-10-12T07:00Z.)
TIME_BOX_END_UTC = "2026-10-12T07:00:00+00:00"
# Acknowledgements a ratification must carry (ratify.py; texts there and in README.md).
RATIFICATION_ACKS = (
    "effective_exploration",  # the route filter's effective rate is measured, result scope
    "optimizer_scale",  # heads x0.25 under Adam: ~4x head step vs Q scale, Huber/eps shifts
    "guard_stop_rule",  # guard stops rerun without using the one recovery
    "scripted_opponents",  # training roster mixture incl. scripted anchors (hero-only rows)
)
# Run/check attempts: <dir>, then <dir>/recovery-1, -2, ... A guard-stopped attempt (AC, lid or
# thermal stop) may be rerun fresh; at most one attempt may fail for any other reason (the one
# mechanical recovery), a second such failure is a KILL (no science).
MAX_NON_GUARD_FAILURES = 1
MAX_ATTEMPTS = 6  # bound on attempts per run/check (guard reruns included)

# ----------------------------------------------------------------- hazard acceptance
HAZARD_FRAMES = 300_000  # aggregate actor frames (learning off)
HAZARD_MAX_PER_1K = 0.15

# ----------------------------------------------------------------- evaluation (Phase R)
PROFILE_NAME = "promotion-v2-watch-rect"
PROFILE_DIGEST = "d396d3ed93e3a264d050674887eb47e59de67d3c6696c2c41fa5f8b145ea0e8b"
DEPLOYMENT_CONFIG = REPO / "research" / "apex_safety_20260926" / "deployment.yaml"
MIXES = ("frozen", "scripted", "mixed")
H5000 = 5000
H10000 = 10000
VECTOR61_FORWARD = "rowwise"
EVAL_SHARDS = 3

# Big-body hazard (descriptive): LH-1's mass bands and window split (research/longh_screen).
HAZARD_BANDS: Tuple[str, ...] = ("0-300", "300-500", "500-1000", "1000-1500", "1500+")
HAZARD_BAND_EDGES: Tuple[int, ...] = (0, 300, 500, 1000, 1500)
BIG_BANDS_300: Tuple[str, ...] = ("300-500", "500-1000", "1000-1500", "1500+")
BIG_BANDS_500: Tuple[str, ...] = ("500-1000", "1000-1500", "1500+")
HAZARD_SPLIT = H5000
HAZARD_WINDOWS: Tuple[str, ...] = ("pre", "post")

# The pre-registered decision rule (README.md "PRE-REGISTERED DECISION RULE"; sha pinned above).
ONE_SIDED = 0.90  # one-sided 90% Hartung-Knapp bounds (two-sided 80% interval)
GO_POOLED_DELTA = 25.0  # (1) pooled H5000 delta >= +25 and HK one-sided 90% LB > 0
KILL_POOLED_DELTA = 10.0  # KILL-v3 iff pooled H5000 delta < +10
SCRIPTED_MEAN_FLOOR = 0.0  # (2) scripted mix H5000 mean delta >= 0
SURVIVAL_FLOOR = -0.03  # (2) scripted, (3) frozen and mixed survival delta >= -0.03
SURVIVAL_TOLERANCE = 1e-9  # float slack on the floor (a delta at exactly -0.03 passes)
MIN_POSITIVE_SEEDS = 4  # (4) >= 4 of 5 seeds with a positive pooled H5000 delta
GO_MI10_DELTA = 20.0  # (5) pooled H10000 MI10 delta point >= +20 (and prefix controls pass)
SELECTION_CONFIDENCE = 0.80  # two-sided 80% = one-sided 90% (candidate selection)

CELL_PRIMARY = f"{ARM}@{PRIMARY_MARK}"
CELL_DESCRIPTIVE = f"{ARM}@{DESCRIPTIVE_MARK}"
CELL_ORDER: Tuple[str, ...] = (CELL_PRIMARY, CELL_DESCRIPTIVE)
TIER_PRIMARY = 1  # incumbent + M3@60000 (+ their prefix controls): the decision
TIER_DESCRIPTIVE = 2  # M3@30000 (+ its prefix control): descriptive


def time_box_end():
    from datetime import datetime

    return datetime.fromisoformat(TIME_BOX_END_UTC)


def decision_rule_block(text: str | None = None) -> str:
    """The README's decision-rule block (between the markers, markers excluded)."""
    text = PROTOCOL.read_text(encoding="utf-8") if text is None else text
    if DECISION_RULE_BEGIN not in text or DECISION_RULE_END not in text:
        raise ValueError("README.md has no decision-rule block")
    return text.split(DECISION_RULE_BEGIN, 1)[1].split(DECISION_RULE_END, 1)[0]


def decision_rule_sha256(text: str | None = None) -> str:
    return hashlib.sha256(decision_rule_block(text).encode("utf-8")).hexdigest()


def train_transitions_needed(updates: int = MAX_UPDATES) -> int:
    """Pushed transitions a run needs at the replay-ratio cap (plus the warm-up)."""
    return int(-(-int(updates) * TRAIN_BATCH_SIZE // int(MAX_REPLAY_RATIO))) + TRAIN_MIN_BUFFER


def run_seed(seed: int) -> int:
    return RUN_SEED_BASE + int(seed)


def cell_label(mark: int) -> str:
    return f"{ARM}@{int(mark)}"


def parse_cell(label: str) -> int:
    arm, _, mark = str(label).partition("@")
    if arm != ARM or int(mark) not in MARKS:
        raise ValueError(f"unknown cell {label!r}")
    return int(mark)


def train_dir(seed: int, root: Path | None = None) -> Path:
    return Path(root or TRAIN_ROOT) / f"arm-{ARM}" / f"seed-{int(seed)}"


def pool_paths(checkpoint_dir: Path | None = None) -> Tuple[Tuple[str, str], ...]:
    """``dev_screen.POOL`` as ``((path, sha256), ...)`` in its (roster rotation) order."""
    from research.apex_safety_20260926 import dev_screen

    base = Path(checkpoint_dir or CHECKPOINT_DIR)
    return tuple((str(base / name), sha) for name, sha in dev_screen.POOL)


def summary_rules() -> Dict[str, object]:
    """The pre-declared numbers every summary records."""
    return {
        "one_sided_confidence": ONE_SIDED,
        "go_pooled_delta": GO_POOLED_DELTA,
        "kill_pooled_delta": KILL_POOLED_DELTA,
        "scripted_mean_floor": SCRIPTED_MEAN_FLOOR,
        "survival_floor": SURVIVAL_FLOOR,
        "survival_tolerance": SURVIVAL_TOLERANCE,
        "min_positive_seeds": MIN_POSITIVE_SEEDS,
        "go_mi10_delta": GO_MI10_DELTA,
        "selection_confidence": SELECTION_CONFIDENCE,
        "cells": list(CELL_ORDER),
        "decision_rule_sha256": DECISION_RULE_SHA256,
        "kill_scope": KILL_SCOPE,
    }


# What a KILL-v3 (and any result) is evidence about.
KILL_SCOPE = (
    "evidence about FRP-v2 arm M's recipe (vector61 continuation of champion_a5, 60k updates, "
    "value/advantage heads x0.25 with rewards x0.25 under Adam at LR 1e-4, death-length cap 8, "
    "H10000 episodes, route-filtered epsilon exploration at the effective non-greedy rate measured "
    "per run) trained against a per-episode sampled frozen / scripted / mixed roster (strict "
    "balanced construction; scripted opponents push no transitions), evaluated with v8(8) on both "
    "sides on fresh worlds; it closes no other line"
)
