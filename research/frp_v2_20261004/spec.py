"""FRP-v2 Stage 0 constants: everything pre-declared in ``protocol.md`` lives here.

Tier-1 (non-authoritative). Decision memo 2026-10-04, section A (FRP-v2). Two arms x five
training seeds of champion_a5 continuation in the gate world with v8 in the actor loop,
three pre-declared checkpoints, a Phase 1 selection screen and a Phase 2 decision screen.
Nothing here can promote: a GO buys Stage 1 (fresh replication), never a champion change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY_ID = "frp-v2-20261004"
SCHEMA_PREFIX = "frp-v2-20261004"
AUTHORITY = "tier-1 screen (non-authoritative; cannot promote)"
PROTOCOL = HERE / "protocol.md"

# ----------------------------------------------------------------- locations
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
ARTIFACT_ROOT = ARTIFACTS / STUDY_ID
STEP0_DIR = ARTIFACT_ROOT / "step0"
STEP0_NAME = "champion_a5_head025.pth"
NAMESPACE_DIR = ARTIFACT_ROOT / "namespaces"
EXCLUSIONS_NAME = "training_exclusions.json"
NAMESPACE_REPORT_NAME = "namespace_report.json"
FIDELITY_ROOT = ARTIFACT_ROOT / "fidelity"
TRAIN_ROOT = ARTIFACT_ROOT / "train"
PHASE1_ROOT = ARTIFACT_ROOT / "phase1"
PHASE2_ROOT = ARTIFACT_ROOT / "phase2"
EXTENSION_LABEL = "extension"  # <train run dir>/extension (its own attempts inside)
RATIFICATION_DIR = ARTIFACT_ROOT / "ratifications"  # <commit>.json, create-only
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
SLOT_LOCK_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
TRAIN_SLOTS = 3  # 5 actors + learner + buffer process at 1 thread each (<= 6 threads)
CHECKPOINT_DIR = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes")
PYTHON = Path("/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python")

# ----------------------------------------------------------------- parent and contract
PARENT = (
    "champion_a5_freespace_20260621.pth",
    "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93",
)
CONTRACT = {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}
HEAD_SCALE = 0.25  # value_stream.2 and advantage_stream.2 (weights and biases)
HEAD_KEYS = (
    "value_stream.2.weight",
    "value_stream.2.bias",
    "advantage_stream.2.weight",
    "advantage_stream.2.bias",
)
REWARD_SCALE = 0.25  # configs/arm_*.yaml rewards.scale (paired with HEAD_SCALE)

# ----------------------------------------------------------------- arms and training
ARMS = ("C", "M")
ARM_CONFIGS = {arm: HERE / "configs" / f"arm_{arm}.yaml" for arm in ARMS}
ARM_HORIZON = {"C": 5000, "M": 10000}  # actor episode horizon (truncation is non-terminal)
ARM_DEATH_LENGTH_CAP = {"C": 2.0, "M": 8.0}
SEEDS = (0, 1, 2, 3, 4)
RUN_SEED_BASE = 2026100500  # apex_train --seed = base + k (same in both arms: paired streams)
NUM_ACTORS = 5
EPSILON_BASE = 0.1  # Ape-X 0.1^(1 + i/4): 0.1 ... 0.01 over 5 actors
EPSILON_ALPHA = 1.0
MAX_REPLAY_RATIO = 16.0
MARKS = (15000, 30000, 60000)
SAVED_MARKS = (0, *MARKS)  # u0 = the loaded step-0 weights (F2 in situ)
MAX_UPDATES = 60000
EXTENSION_UPDATES = 120000
RUN_ORDER = tuple((arm, seed) for seed in SEEDS for arm in ARMS)  # C0, M0, C1, M1, ...
TRAIN_WALL_CAP_SECONDS = 2 * 3600  # per run (expected ~33 min); hitting it is a failure
TRAIN_WALL_CONCERN_SECONDS = 90 * 60  # hazard-check projection above this is flagged
TRAIN_BATCH_SIZE = 256  # configs/arm_*.yaml apex.batch_size
TRAIN_MIN_BUFFER = 10000  # configs/arm_*.yaml apex.min_buffer_size
VETO = "v8"
VETO_LAMBDA = 8.0
# How a veto-routed epsilon-random proposal is filtered (src/training/explore_filter.py).
# Not pinned here: the loop owner ratifies one (ratify.py) before any fidelity check.
EXPLORATION_FILTERS = ("route", "safety")
BOOST_EXPLORATION = 0.0
DANGER_EXPLORATION = 0.0
ROSTER_WIDTH = 5
LOG_INTERVAL = 1000

# ----------------------------------------------------------------- namespaces
# Fresh SHA-prefix domains (dev_screen.uint32_seed recipe). Evaluation banks are checked
# fail-closed against every earlier bank; training-world streams skip excluded seeds.
TRAIN_DOMAIN = "apex-frp-v2-train-v1"
HAZARD_DOMAIN = "apex-frp-v2-hazard-v1"
FIDELITY_DOMAIN = "apex-frp-v2-fidelity-v1"
PHASE1_DOMAIN = "apex-frp-v2-phase1-v1"
PHASE2_DOMAIN = "apex-frp-v2-phase2-v1"
EXTENSION_DOMAIN = "apex-frp-v2-extension-v1"
SMOKE_DOMAIN = "apex-frp-v2-smoke-v1"
FRP_DOMAINS = (
    TRAIN_DOMAIN,
    HAZARD_DOMAIN,
    FIDELITY_DOMAIN,
    PHASE1_DOMAIN,
    PHASE2_DOMAIN,
    EXTENSION_DOMAIN,
    SMOKE_DOMAIN,
)


def train_purpose(seed: int, extension: bool = False) -> str:
    """Training-world stream purpose (``{actor_id}`` filled per actor); arms share it."""
    return f"seed{int(seed)}/{'ext/' if extension else ''}actor{{actor_id}}"


def hazard_purpose(arm: str) -> str:
    return f"arm{arm}/actor{{actor_id}}"


PHASE1_WORLDS_PER_MIX = 16
PHASE2_WORLDS_PER_MIX = 32
EXTENSION_WORLDS_PER_MIX = 32
F1_WORLDS_PER_MIX = 4
F4_WORLDS = 3  # frozen-mix worlds (the actor's world type), 500-frame prefix each
F4_FRAMES = 500
F3_MIN_TRANSITIONS = 1000
F5_EPISODES = 6
# Bound on stream indices checked/reserved per training stream (episodes per actor).
STREAM_PREFIX = 2000

# ----------------------------------------------------------------- governance
# Time box: Stage 0 must conclude by the end of 2026-10-08 (America/Los_Angeles, PDT);
# no fidelity check, training run or screen shard starts after it, and shard deadlines are
# capped at it.
TIME_BOX_END_UTC = "2026-10-09T07:00:00+00:00"
# Acknowledgements a ratification must carry (ratify.py; texts in protocol.md).
RATIFICATION_ACKS = (
    "effective_exploration",  # the ratified filter's effective rate is measured, KILL scope
    "optimizer_scale",  # heads x0.25 under Adam: ~4x head step vs Q scale, Huber/eps shifts
    "guard_stop_rule",  # guard stops rerun without using the one recovery
    "extension_weights_only",  # EXTEND_ONCE = u60000 + 60k weights-only restart
)
# Run/check attempts: <dir>, then <dir>/recovery-1, -2, ... A guard-stopped attempt (AC,
# lid or thermal stop) may be rerun fresh; at most one attempt may fail for any other reason
# (the one mechanical recovery), a second such failure is a KILL.
MAX_NON_GUARD_FAILURES = 1
MAX_ATTEMPTS = 6  # bound on attempts per run/check (guard reruns included)

# ----------------------------------------------------------------- hazard acceptance
HAZARD_FRAMES = 300_000  # aggregate actor frames per arm world (learning off)
HAZARD_MAX_PER_1K = 0.15

# ----------------------------------------------------------------- evaluation
PROFILE_NAME = "promotion-v2-watch-rect"
PROFILE_DIGEST = "d396d3ed93e3a264d050674887eb47e59de67d3c6696c2c41fa5f8b145ea0e8b"
DEPLOYMENT_CONFIG = REPO / "research" / "apex_safety_20260926" / "deployment.yaml"
MIXES = ("frozen", "scripted", "mixed")
H5000 = 5000
H10000 = 10000
VECTOR61_FORWARD = "rowwise"
EVAL_SHARDS = 3
BIG_MASS = 500  # big-body hazard band (memo: mass >= 500)

# Phase 1 (selection) and Phase 2 (decision) rules, pre-declared.
ONE_SIDED = 0.90  # one-sided 90% Hartung-Knapp bounds (two-sided 80% interval)
FUTILITY_DELTA = 5.0  # Phase 1: best cell pooled delta < +5 -> KILL
GO_H5000_DELTA = 15.0
GO_L_DELTA = 30.0
GO_L_PREFIX_LB = -15.0
SURVIVAL_FLOOR = -0.02  # every mix's survival point estimate must be >= this
EXTENSION_BAND = (10.0, 15.0)  # [lo, hi): one extension to 120k if the curve still rises
EXTENSION_SEMANTICS = (
    "u60000 + 60k weights-only restart: each seed's u60000 weights resumed with fresh Adam, a "
    "fresh 10k replay warm-up and the PER beta schedule restarted; not the 60k learning curve "
    "continued to 120k updates"
)
CELL_ORDER: Tuple[Tuple[str, int], ...] = tuple((arm, mark) for arm in ARMS for mark in MARKS)
DESTRUCTIVE_CELL = ("C", 60000)


def time_box_end():
    from datetime import datetime

    return datetime.fromisoformat(TIME_BOX_END_UTC)


def train_transitions_needed(updates: int = MAX_UPDATES) -> int:
    """Pushed transitions a run needs at the replay-ratio cap (plus the warm-up)."""
    return int(-(-int(updates) * TRAIN_BATCH_SIZE // int(MAX_REPLAY_RATIO))) + TRAIN_MIN_BUFFER


def run_seed(seed: int) -> int:
    return RUN_SEED_BASE + int(seed)


def cell_label(arm: str, mark: int) -> str:
    return f"{arm}@{int(mark)}"


def parse_cell(label: str) -> Tuple[str, int]:
    arm, _, mark = str(label).partition("@")
    if arm not in ARMS or int(mark) not in MARKS:
        raise ValueError(f"unknown cell {label!r}")
    return arm, int(mark)


def train_dir(arm: str, seed: int, root: Path | None = None) -> Path:
    return Path(root or TRAIN_ROOT) / f"arm-{arm}" / f"seed-{int(seed)}"


def pool_paths(checkpoint_dir: Path | None = None) -> Tuple[Tuple[str, str], ...]:
    """``dev_screen.POOL`` as ``((path, sha256), ...)`` in its (roster rotation) order."""
    from research.apex_safety_20260926 import dev_screen

    base = Path(checkpoint_dir or CHECKPOINT_DIR)
    return tuple((str(base / name), sha) for name, sha in dev_screen.POOL)


def summary_rules() -> Dict[str, object]:
    """The pre-declared numbers every summary records."""
    return {
        "one_sided_confidence": ONE_SIDED,
        "futility_delta": FUTILITY_DELTA,
        "go_h5000_delta": GO_H5000_DELTA,
        "go_l_delta": GO_L_DELTA,
        "go_l_prefix_lb": GO_L_PREFIX_LB,
        "survival_floor": SURVIVAL_FLOOR,
        "extension_band": list(EXTENSION_BAND),
        "destructive_cell": cell_label(*DESTRUCTIVE_CELL),
        "cells": [cell_label(a, m) for a, m in CELL_ORDER],
        "extension_semantics": EXTENSION_SEMANTICS,
        "kill_scope": KILL_SCOPE,
    }


# What a KILL (and the "destructive" label) is evidence about. The memo's post-KILL rules
# (no reward, epsilon, dose or slot variants; next lever = representation) are unchanged.
KILL_SCOPE = (
    "evidence about vector61 continuation of champion_a5 (<= 60-120k updates) as run here: "
    "value/advantage heads x0.25 with rewards x0.25 under Adam at LR 1e-4 (about 4x the head "
    "step relative to the Q scale, fewer TD errors in Huber's linear regime, stronger Adam-eps "
    "attenuation of trunk steps; both arms alike) and epsilon-exploration filtered through v8 "
    "with the ratified filter, at the effective non-greedy rate measured by the hazard check "
    "and every run summary"
)
