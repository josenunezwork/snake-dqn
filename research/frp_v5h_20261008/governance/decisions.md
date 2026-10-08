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

## 2026-10-07 -- after the independent review (before ratification)

* Review GO-with-fixes; both should-fix items resolved as errata in the README addendum (8-seed
  binomial numbers; gamma is validated on weights-only resumes, so the H5 rebase is required).
  The mapping ">= 6 of 8" is unchanged.
* Nits fixed: actor-count check, FRP-v4 smoke banks, guard re-read after the slot wait, clamp
  split by sign, post-start error message, stale step-0 metadata recorded. Disclosed: 7 processes
  per run, Phase R between-unit guard on the Mac, KILL-H with failed controls is qualified.
* **A2 (owner, before ratification).** The first namespace preflight failed closed on one seed
  (seed 35 eval index 30 = 290125039, a v5 web-serving smoke seed). Seed 35's bank skips that raw
  index; the rerun writes `namespaces-r2`; the first report is preserved, never read.
* **A3 (owner, before any training run).** Merged main 68c0efe (perf-sim, byte-identical speed-up)
  per the coordinator's owner update; fidelity reruns in `fidelity-r2` at the new ratified
  commit; the first pass at a050e91 (all PASS except the never-started hazard) is preserved.

## 2026-10-07 -- after training (16/16 ok at 9bb2e11), before any Phase R episode

* **P1 (user approval in chat, 2026-10-07).** Phase R on RunPod cheap CPU pods with the trained
  H5@60000 / C@60000 checkpoints uploaded to the private volume `9ybxzl88ve` (EU-RO-1), lane cap
  $10 (balance-delta hard stop). Pre-registered as `governance/P1_phase_r_pods_addendum.md` on
  branch `frp-v5h-phaser-rp` before any pod code: tier 1 on 96 one-world-group shards at a pin
  commit `P` whose decision code is byte-identical to `9bb2e11` (ratified by the owner), a
  blinded Mac <-> pod identity check first, the >= 4x rule recorded at launch, the Mac fallback
  otherwise.

## 2026-10-07 -- Phase R pods: errata E3-E5, the failed wave, Phase R moves to the Mac

* **E3 (user, option A).** Project cap $100, V5H lane $60 with a $40 balance-drop stop, >= 4x
  waived, pod lifetimes sized to measured speed (the first identity pod was ~3x slower per slot
  than the Mac and timed out). P' = `4423a01`.
* **E4 (owner; the user agreed to the speed test).** ~10x host-to-host speed variance on one CPU
  model: a sizing floor of 0.052 s/fw and a setup speed probe that refuses hosts > 3x slower. P''
  = `0db78ba`; identity PASS (54/54).
* **Incident: the 10 GB network volume filled** (per-shard checkpoint snapshots); every started
  shard failed on its first write. The wave was stopped with deletion, the lane closed, ~$1.7-2.0
  spent in the lane. Quarantined outputs are kept and never read.
* **E5 (user): FRP-v5-H Phase R on the Mac.** Pod attempt 2 is skipped; all 96 shards are
  completed on the Mac via the addendum's Mac-completion path at P''' (`shard-K.recovery-1`, <= 3
  shared slots, guard), then the study's merge.

## 2026-10-08 -- Phase R on the Mac at P''' (`f479123`): merged decision KILL_H

* **E5 clarification (recorded after the run; no effect on any record).** E5 said the Mac shards
  run "without `--deadline-utc`". The study's `evaluate run` refuses a real run without one
  (`effective_deadline`; the refused starts wrote nothing). Every shard ran with
  `--deadline-utc 2026-10-21T07:00:00+00:00`, the study's own time-box end, which is the cap it
  applies anyway. No shard came near it.
* All 96 tier-1 shards completed on their first Mac attempt (`shard-K.recovery-1`, 2-3 shared
  slots, guard ok throughout), 2026-10-07 23:28 to 2026-10-08 09:06 UTC. The 4th slot was not
  used for Phase R. The merge at P''' (`phaseR/merged-v1/summary.json`): tier 1 complete, no
  duplicates or plan mismatches, per-world platform PASS (all Mac), prefix identity 54/54.
* **Decision: KILL_H.** H5 - C contrast at H5000 -41.5 (Welch one-sided 90% UB -24.8 < +25), at
  MI10 -41.3 (UB -4.5 < +40). H5 pooled H5000 -26.6 (lb90 -40.5); 1 of 8 seeds positive. Closed
  at this dose and propagation rate.
