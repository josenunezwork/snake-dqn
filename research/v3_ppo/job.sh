#!/usr/bin/env bash
set -euo pipefail
: "${COLAB_CLI_ROOT:?qualified supervisor required}"
: "${COLAB_INPUT_DIR:?uploaded inputs required}"
: "${V3_PPO_SOURCE_COMMIT:?pinned source required}"
: "${SNAKE_DQN_DEVICE:?manifest device required}"

MODE="${V3_PPO_MODE:-ruler}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 OMP_THREAD_LIMIT=1 TORCHINDUCTOR_COMPILE_THREADS=1
export MAX_JOBS="${MAX_JOBS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1

LEDGER_FILE=""
if [ -f "$COLAB_CLI_ROOT/inputs/verified-ledger.json" ]; then
  LEDGER_FILE="$COLAB_CLI_ROOT/inputs/verified-ledger.json"
elif [ -f "$COLAB_INPUT_DIR/verified-ledger.json" ]; then
  LEDGER_FILE="$COLAB_INPUT_DIR/verified-ledger.json"
fi
if [ -z "$LEDGER_FILE" ]; then
  echo "Missing required verified-ledger.json in COLAB_INPUT_DIR" >&2
  exit 2
fi

if [ "${V3_PPO_TARGET_GPU:-}" = "G4" ]; then
  if ! SNAKE_COLAB_CANARY=0 python -c "import sys, torch; sys.exit(0 if any(a in {'sm_120', 'compute_120'} for a in torch.cuda.get_arch_list()) else 1)"; then
    SNAKE_COLAB_CANARY=0 python -m pip install -q --upgrade --force-reinstall \
      --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 numpy==1.26.4
  fi
fi

if [ "$MODE" = "canary" ]; then
  CANARY_ARGS=(--canary-suite --input-dir "$COLAB_INPUT_DIR" --ledger "$LEDGER_FILE")
  if [ -n "${V3_PPO_CANARY_TRAIN_ENVS:-}" ]; then
    CANARY_ARGS+=(--canary-train-envs "$V3_PPO_CANARY_TRAIN_ENVS")
  fi
  if [ -n "${V3_PPO_CANARY_EVAL_TICKS:-}" ]; then
    export V3_PPO_CANARY_EVAL_TICKS
  fi
  if [ "${V3_PPO_COMPILE:-}" = "1" ]; then
    CANARY_ARGS+=(--compile)
  elif [ "${V3_PPO_COMPILE:-}" = "0" ]; then
    CANARY_ARGS+=(--no-compile)
  fi
  if [ "${V3_PPO_FAST_LEARNER_OPS:-1}" = "0" ]; then
    CANARY_ARGS+=(--no-fast-learner-ops)
  fi
  if [ -n "${V3_PPO_MAX_WALL_SECONDS:-}" ]; then
    CANARY_ARGS+=(--max-wall-seconds "$V3_PPO_MAX_WALL_SECONDS")
  fi
  exec nice -n 15 python -m research.v3_ppo.ruler \
    --output-dir "$COLAB_CLI_ROOT/output" \
    --device "$SNAKE_DQN_DEVICE" \
    "${CANARY_ARGS[@]}"
elif [ "$MODE" = "ruler" ]; then
  RULER_ARGS=(--input-dir "$COLAB_INPUT_DIR" --ledger "$LEDGER_FILE")
  if [ -n "${V3_PPO_RULER_ENVS:-}" ]; then
    RULER_ARGS+=(--envs "$V3_PPO_RULER_ENVS")
  fi
  if [ -n "${V3_PPO_RULER_NETS:-}" ]; then
    RULER_ARGS+=(--nets "$V3_PPO_RULER_NETS")
  fi
  if [ -n "${V3_PPO_RULER_LEARNERS:-}" ]; then
    RULER_ARGS+=(--learners "$V3_PPO_RULER_LEARNERS")
  fi
  if [ -n "${V3_PPO_ARENA_RADIUS:-}" ]; then
    RULER_ARGS+=(--arena-radius "$V3_PPO_ARENA_RADIUS")
  fi
  if [ -n "${V3_PPO_NUM_SNAKES:-}" ]; then
    RULER_ARGS+=(--num-snakes "$V3_PPO_NUM_SNAKES")
  fi
  if [ -n "${V3_PPO_RULER_ROLLOUT_LEN:-}" ]; then
    RULER_ARGS+=(--rollout-len "$V3_PPO_RULER_ROLLOUT_LEN")
  fi
  if [ -n "${V3_PPO_RULER_WARMUP_UPDATES:-}" ]; then
    RULER_ARGS+=(--warmup-updates "$V3_PPO_RULER_WARMUP_UPDATES")
  fi
  if [ -n "${V3_PPO_RULER_TIMED_UPDATES:-}" ]; then
    RULER_ARGS+=(--timed-updates "$V3_PPO_RULER_TIMED_UPDATES")
  fi
  if [ -n "${V3_PPO_BURNIN_TICKS:-}" ]; then
    RULER_ARGS+=(--burnin-ticks "$V3_PPO_BURNIN_TICKS")
  fi
  if [ "${V3_PPO_COMPILE:-}" = "1" ]; then
    RULER_ARGS+=(--compile)
  elif [ "${V3_PPO_COMPILE:-}" = "0" ]; then
    RULER_ARGS+=(--no-compile)
  fi
  if [ "${V3_PPO_FAST_LEARNER_OPS:-1}" = "0" ]; then
    RULER_ARGS+=(--no-fast-learner-ops)
  fi
  if [ "${V3_PPO_AMP:-}" = "0" ]; then
    RULER_ARGS+=(--no-amp)
  elif [ "${V3_PPO_AMP:-}" = "1" ]; then
    RULER_ARGS+=(--amp)
  fi
  if [ "${V3_PPO_CHANNELS_LAST:-}" = "0" ]; then
    RULER_ARGS+=(--no-channels-last)
  elif [ "${V3_PPO_CHANNELS_LAST:-}" = "1" ]; then
    RULER_ARGS+=(--channels-last)
  fi
  if [ "${V3_PPO_INCLUDE_FP32:-0}" = "1" ]; then
    RULER_ARGS+=(--include-fp32)
  fi
  if [ -n "${V3_PPO_MAX_WALL_SECONDS:-}" ]; then
    RULER_ARGS+=(--max-wall-seconds "$V3_PPO_MAX_WALL_SECONDS")
  fi
  exec nice -n 15 python -m research.v3_ppo.ruler \
    --output-dir "$COLAB_CLI_ROOT/output" \
    --device "$SNAKE_DQN_DEVICE" \
    "${RULER_ARGS[@]}"
elif [ "$MODE" = "train" ]; then
  TRAIN_ARGS=(
    --input-dir "$COLAB_INPUT_DIR"
    --ledger "$LEDGER_FILE"
    --work-dir "$COLAB_CLI_ROOT/work/v3_ppo"
  )
  if [ -n "${V3_PPO_CONFIG_JSON:-}" ]; then
    TRAIN_ARGS+=(--config-json "$V3_PPO_CONFIG_JSON")
  fi
  if [ "${V3_PPO_ALLOW_RECIPE_CHANGE:-0}" = "1" ]; then
    TRAIN_ARGS+=(--allow-recipe-change)
  fi
  if [ "${V3_PPO_COMPILE:-}" = "1" ]; then
    TRAIN_ARGS+=(--compile)
  elif [ "${V3_PPO_COMPILE:-}" = "0" ]; then
    TRAIN_ARGS+=(--no-compile)
  fi
  if [ "${V3_PPO_FAST_LEARNER_OPS:-1}" = "0" ]; then
    TRAIN_ARGS+=(--no-fast-learner-ops)
  fi
  if [ "${V3_PPO_AMP:-}" = "0" ]; then
    TRAIN_ARGS+=(--no-amp)
  elif [ "${V3_PPO_AMP:-}" = "1" ]; then
    TRAIN_ARGS+=(--amp)
  fi
  if [ "${V3_PPO_CHANNELS_LAST:-}" = "0" ]; then
    TRAIN_ARGS+=(--no-channels-last)
  elif [ "${V3_PPO_CHANNELS_LAST:-}" = "1" ]; then
    TRAIN_ARGS+=(--channels-last)
  fi
  if [ -n "${V3_PPO_MAX_SESSION_EXPORT_BYTES:-}" ]; then
    TRAIN_ARGS+=(--max-session-export-bytes "$V3_PPO_MAX_SESSION_EXPORT_BYTES")
  fi
  if [ -n "${V3_PPO_MAX_WALL_SECONDS:-}" ]; then
    TRAIN_ARGS+=(--max-wall-seconds "$V3_PPO_MAX_WALL_SECONDS")
  fi
  exec nice -n 15 python -m research.v3_ppo.ppo \
    --output-dir "$COLAB_CLI_ROOT/output" \
    --device "$SNAKE_DQN_DEVICE" \
    "${TRAIN_ARGS[@]}"
elif [ "$MODE" = "eval" ]; then
  EVAL_ARGS=(
    --input-dir "$COLAB_INPUT_DIR"
    --ledger "$LEDGER_FILE"
  )
  if [ -n "${V3_PPO_EVAL_MODE:-}" ]; then
    EVAL_ARGS+=(--mode "$V3_PPO_EVAL_MODE")
  fi
  if [ -n "${V3_PPO_EVAL_NUM_ENVS:-}" ]; then
    EVAL_ARGS+=(--num-envs "$V3_PPO_EVAL_NUM_ENVS")
  fi
  if [ -n "${V3_PPO_EVAL_BURNIN_TICKS:-}" ]; then
    EVAL_ARGS+=(--burnin-ticks "$V3_PPO_EVAL_BURNIN_TICKS")
  fi
  if [ -n "${V3_PPO_EVAL_WINDOW_TICKS:-}" ]; then
    EVAL_ARGS+=(--window-ticks "$V3_PPO_EVAL_WINDOW_TICKS")
  fi
  if [ -n "${V3_PPO_EVAL_MASS_BIN_TICKS:-}" ]; then
    EVAL_ARGS+=(--mass-bin-ticks "$V3_PPO_EVAL_MASS_BIN_TICKS")
  fi
  if [ -n "${V3_PPO_EVAL_LEARNER_SLOTS:-}" ]; then
    EVAL_ARGS+=(--learner-slots "$V3_PPO_EVAL_LEARNER_SLOTS")
  fi
  if [ -n "${V3_PPO_EVAL_OPPONENT_POLICY:-}" ]; then
    EVAL_ARGS+=(--opponent-policy "$V3_PPO_EVAL_OPPONENT_POLICY")
  fi
  if [ -n "${V3_PPO_ANCHOR_POOL:-}" ]; then
    EVAL_ARGS+=(--anchor-pool "$V3_PPO_ANCHOR_POOL")
  fi
  if [ -n "${V3_PPO_ANCHOR_SEED_BANK:-}" ]; then
    EVAL_ARGS+=(--anchor-seed-bank "$V3_PPO_ANCHOR_SEED_BANK")
  fi
  if [ -n "${V3_PPO_ANCHOR_SCRIPTED:-}" ]; then
    EVAL_ARGS+=(--anchor-scripted "$V3_PPO_ANCHOR_SCRIPTED")
  fi
  if [ -n "${V3_PPO_ANCHOR_TEMPERATURES:-}" ]; then
    EVAL_ARGS+=(--anchor-temperatures "$V3_PPO_ANCHOR_TEMPERATURES")
  fi
  if [ -n "${V3_PPO_ANCHOR_REFERENCE_TEMPERATURE:-}" ]; then
    EVAL_ARGS+=(--anchor-reference-temperature "$V3_PPO_ANCHOR_REFERENCE_TEMPERATURE")
  fi
  if [ -n "${V3_PPO_ANCHOR_HEADLINE_METRIC:-}" ]; then
    EVAL_ARGS+=(--anchor-headline-metric "$V3_PPO_ANCHOR_HEADLINE_METRIC")
  fi
  if [ "${V3_PPO_ANCHOR_TELEMETRY:-0}" = "1" ]; then
    EVAL_ARGS+=(--anchor-telemetry)
  fi
  if [ -n "${V3_PPO_EVAL_MODE_OPTIONS_JSON:-}" ]; then
    EVAL_ARGS+=(--mode-options-json "$V3_PPO_EVAL_MODE_OPTIONS_JSON")
  fi
  if [ -n "${V3_PPO_EVAL_WORLD_AGE_BINS:-}" ]; then
    EVAL_ARGS+=(--num-world-age-bins "$V3_PPO_EVAL_WORLD_AGE_BINS")
  fi
  if [ -n "${V3_PPO_EVAL_SEED:-}" ]; then
    EVAL_ARGS+=(--seed "$V3_PPO_EVAL_SEED")
  fi
  if [ -n "${V3_PPO_EVAL_ARENA_RADIUS:-}" ]; then
    EVAL_ARGS+=(--arena-radius "$V3_PPO_EVAL_ARENA_RADIUS")
  fi
  if [ -n "${V3_PPO_EVAL_NUM_SNAKES:-}" ]; then
    EVAL_ARGS+=(--num-snakes "$V3_PPO_EVAL_NUM_SNAKES")
  fi
  if [ "${V3_PPO_EVAL_GREEDY:-0}" = "1" ]; then
    EVAL_ARGS+=(--greedy)
  fi
  if [ "${V3_PPO_EVAL_SEQUENTIAL_PAIRS:-0}" = "1" ]; then
    EVAL_ARGS+=(--sequential-pairs)
  fi
  if [ -n "${V3_PPO_EVAL_MAX_PAIRS_PER_BATCH:-}" ]; then
    EVAL_ARGS+=(--max-pairs-per-batch "$V3_PPO_EVAL_MAX_PAIRS_PER_BATCH")
  fi
  if [ "${V3_PPO_COMPILE:-}" = "1" ]; then
    EVAL_ARGS+=(--compile)
  elif [ "${V3_PPO_COMPILE:-}" = "0" ]; then
    EVAL_ARGS+=(--no-compile)
  fi
  if [ "${V3_PPO_FAST_LEARNER_OPS:-1}" = "0" ]; then
    EVAL_ARGS+=(--no-fast-learner-ops)
  fi
  if [ "${V3_PPO_AMP:-}" = "0" ]; then
    EVAL_ARGS+=(--no-amp)
  elif [ "${V3_PPO_AMP:-}" = "1" ]; then
    EVAL_ARGS+=(--amp)
  fi
  if [ "${V3_PPO_CHANNELS_LAST:-}" = "0" ]; then
    EVAL_ARGS+=(--no-channels-last)
  elif [ "${V3_PPO_CHANNELS_LAST:-}" = "1" ]; then
    EVAL_ARGS+=(--channels-last)
  fi
  if [ -n "${V3_PPO_MAX_WALL_SECONDS:-}" ]; then
    EVAL_ARGS+=(--max-wall-seconds "$V3_PPO_MAX_WALL_SECONDS")
  fi
  exec nice -n 15 python -m research.v3_ppo.arena_eval \
    --output-dir "$COLAB_CLI_ROOT/output" \
    --device "$SNAKE_DQN_DEVICE" \
    "${EVAL_ARGS[@]}"
else
  echo "Unsupported V3_PPO_MODE: $MODE" >&2
  exit 2
fi
