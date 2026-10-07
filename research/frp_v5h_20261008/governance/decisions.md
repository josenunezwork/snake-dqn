# FRP-v5-H governance decision log

Owner: the research loop owner, under the user's standing authority (2026-10-07, "make this ai
very good very fast"). Each entry is dated; later entries never rewrite earlier ones.

## 2026-10-07 -- before any code (README O1-O5)

* **O1 seeds.** 8 seeds per arm (30-37) for resolution; clause (4) maps to ">= 6 of 8" (README
  "8-seed mapping", matched operating characteristics); "k = 0" is seed 30.
* **O2 platform for training.** The Mac: fidelity F1'-F7 + hazard, then 16 runs one at a time on
  the 3 shared slots (thermal guard, AC + lid polled, caffeinate, never on battery; other agents'
  slot locks respected). No RunPod spend in the build / training task.
* **O3 Phase R platform.** The Mac (3 shards x 1 slot) unless the per-step >= 4x rule holds at
  launch on cheap pods, stock waits, setup and seeding included; pods need an addendum (a fork of
  FRP-v4's `pods/` runner), a review, and the user's upload approval of the H5@60000 / C@60000
  checkpoints. Hard stop $10 of balance drop for FRP-v5-H Phase R pods; the project cap
  (`research/runpod_fanout/fanout_policy.json`, 77.47) and FRP-v4's lanes ($22) still bind.
* **O4 namespaces.** Fresh `apex-frp-v5h-*` domains; FRP-v4's banks, streams (R4 and B4/),
  domains and written exclusion file, LH-1 frp3, the frp3 census / strict / serving lanes and the
  E0 probe's domains are excluded explicitly, on top of FRP-v4's generic preflight.
* **O5 E0** runs alongside (separate pre-registration, branch `train-smarter-e0`).
* **G3 carried over (assumption).** LH-1 and survival band v2 are applied downstream with the
  frp3-s12 incumbent; their calibration is assumed to carry over (not re-calibrated).
* **Strict on pods** (only after a GO-H) needs a fresh Mac<->RunPod identity check; FRP-v4's G1
  does not cover this study.
