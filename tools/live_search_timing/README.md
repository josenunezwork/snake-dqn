# Live Search Timing (`exact-stop-l1-os`)

Measures the per-tick controller decision wall time of `exact-stop-l1-os` (`exact-stop-l1` + `open-stop-h32-nb` on unchecked ticks + length-scaled exact horizon `H = min(max(300, L), 1200)` for `L >= 800`) on Apple Silicon CPU (`W=1`, single process, single thread), calling `research.watch_replay.engine_l1_os.run_arm` unchanged by import.

## Usage

```bash
nice -n 15 env \
  SNAKE_DQN_DEVICE=cpu \
  SNAKE_CKPT_DIR="$(pwd)/saved_snakes" \
  OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 \
  NUMBA_NUM_THREADS=1 \
  ./venv/bin/python tools/live_search_timing/measure_l1_os_live.py \
  --out-dir /path/to/output \
  --namespace live-l1os-timing-20261109-v1 \
  --worlds 4 \
  --horizon 6000 \
  --wall-budget-seconds 3300
```

## Outputs (written to `--out-dir`, never into git)

- `seed_audit.json`: seed disjointness audit receipt for the measurement namespace.
- `per_tick.jsonl.gz`: compressed per-hero-decision-tick timings (`decision_ns`, `policy_ns`, `search_ns`, `exact_search_ran`, `search_kind`, `hero_length`, `exact_horizon`, `search_horizon`, `branches_evaluated`, `branch_frames`).
- `cprofile_long_hero.json`: `cProfile` top-15 cumulative and self (`tottime`) table over a long-hero (`L >= 800`) stretch.
- `summary.json`: aggregated percentile tables, threshold exceedance fractions, per-world wall times, and machine load averages.
