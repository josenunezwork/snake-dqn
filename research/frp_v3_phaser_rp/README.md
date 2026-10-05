# FRP-v3 Phase R on RunPod serverless (adapter; the decision code is frp-v3's, unchanged)

Owner decision 2026-10-05: **train on the Mac, run the Phase R evaluation on RunPod
serverless** (runpod-5x-rule, applied per step: Phase R is embarrassingly parallel; the strict
gate and serving qualification stay on the Mac). This package is the bridge between frp-v3's
Phase R (`research/frp_v3_20261005/evaluate.py`, ratified at `41a1608`) and the fan-out runner
(`research/runpod_fanout`, local main `ba12fb3`, already an ancestor of `41a1608`: the merge of
main into this branch was a no-op).

Nothing here changes how a record is produced or how the decision is computed:

* **Decision files byte-identical.** `research/frp_v3_20261005/` (README with the pinned
  decision-rule block, `analysis.py`, `evaluate.py` plan/digest logic, `spec.py` constants, ...),
  `src/`, `research/apex_safety_20260926/` and `configs/` have the same git object ids as
  `41a1608`; `tests/test_frp_v3_phaser_rp.py` proves it with git hashes (HEAD and the working
  tree) and `jobs.code_identity` re-checks it for the job commit at export and at intake.
* **Episode = frp-v3 unit.** One runner episode is one frp-v3 `evaluate.Unit` (one hero, one
  seed, one mix, <= 8 worlds; nested H10000 with the exact H5000 prefix, or a direct-H5000 prefix
  control). The worker (`unit_episode.py`) recomputes the unit from frp-v3's plan, refuses any
  difference, and calls frp-v3's own `evaluate.run_unit` (SIMD, v8 lambda 8 on both arms,
  rowwise vector61, the frame observer with the H5000 prefix) with the shard's thread env and
  checks; each entry gets the shard body's `{hero_sha256, unit_wall_seconds}`.
* **Records byte-identical.** The intake writes every entry with frp-v3's
  `common.write_new_json` under frp-v3's record name: equal to a Mac shard's file of the same
  unit up to timing keys (any key containing `seconds`). Proven on the Mac (`cli proof`, below).
* **Decision by frp-v3's unchanged merge.** The intake writes frp-v3's Phase R shard layout
  (`shard-rp/intent.json` + `records/`) and runs `evaluate merge`; `merged/summary.json` is
  frp-v3's.

## World units (per-world platform rule)

The episode key is `<arm>-<mix>-<first world of the unit>`. Every hero's unit of one (seed, mix,
8-world batch) has the same first world, and the prefix controls of a (seed, mix) use the bank's
first world (= batch 0's), so the runner's world unit (`wrapper | mix | world_seed`) carries
**every arm and control of those worlds to ONE worker** (one CPU model): the paired deltas never
cross CPU models; different worlds may. Tier 1 = 138 episodes (120 nested units + 18 controls,
978 frp-v3 records) in 60 world units; tiers 1+2 = 201 episodes (1461 records), same 60 units.
Short controls go first inside a world unit (they free their slots for the long units).

## Speed (runpod-5x-rule) and cost, projected before training

`cli projection --tiers 1` (offline; `--account` reads the balance). Mac baseline = frp-v3's own
3-shard split (1 slot each, tier 1 first) with FRP-v2 Phase 2's measured unit walls on this Mac
(nested 8-world H10000 units 255.5 s, controls 17.6 s) -> **2.87 h for tier 1** (FRP-v2 measured
2.85 h). Cloud = the runner's serverless planner with the wrapper's `seconds_model` (a nested
unit ~19 min on a cpu3c worker, 4.5x the Mac per slot: SIMD v8 H10000 measured 4.1x on EPYC 7352,
1.7x on EPYC 9254):

| size | tier 1 run wall | end to end | speed-up | expected (list) | ledger worst |
|---|---|---|---|---|---|
| 10 x 32 vCPU cpu3c (one wave, 9 jobs, 160 slots) | 21.9 min | 23 min seeded / 31 min unseeded | **7.5x / 5.6x** | ~$4.2 | $14.7 (45-min wall) |
| 10 x 32 vCPU cpu5c+cpu3c | refused: hourly cap $15 (16.8 with margin) and $15 budget | | | | |
| 10 x 16 vCPU (two waves) | 41.2 min | | < 5x: refused | | |

Tiers 1+2 on 10 x 32 cpu3c: two waves, 41.2 min, ~6x seeded, ~$7.9 at list: too close to the $10
real-spend stop; run tier 1 only (the decision tier) unless the owner raises the cap.
`plan` / `run` recompute this from the real job and refuse below 5x unless `--force-below-5x`.

## Money safety

* Ledger: `--budget` caps the run's worst-case reservation (workers x rate x margin to the hard
  end); the account balance floor ($5) and project cap ($50) apply as for every runner run.
* **Real-spend hard stop** (`--spend-cap-usd`, default and required $10 in `cli run`): every
  60 s the account balance is read; once it has fallen by the cap since the run started (or is
  unreadable 5 times in a row) the run aborts: jobs cancelled, queue purged, endpoint scaled to
  0 and deleted, receipt written. The watchdog still deletes everything at the deadline + grace
  if the runner dies.
* Uploads: only allow-listed checkpoints (by sha256). The FRP-v3 heroes are pinned by
  `cli pin` after training (approved: the 5 M@60000 checkpoints; `--tiers 1,2` adds the 5
  M@30000 ones, which need the user's approval first).

## Owner runbook (after `train_driver status` shows all five runs ok)

```
cd /Users/josenunez/.codex/worktrees/frp-v3-phaser-rp/snake-dqn
P=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
R=/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/phaseR
J=$R/runpod/frp3-phaser-t1.job.json
# 1. pin the trained heroes on the upload allow-list (refuses unless every run is ok and
#    verify_run passes again); --commit commits exactly checkpoint_allowlist.json
$P -m research.frp_v3_phaser_rp.cli pin --tiers 1
$P -m research.frp_v3_phaser_rp.cli pin --tiers 1 --commit
# 2. the loop owner ratifies THIS commit for Phase R (frp-v3's own ratify; same package bytes
#    as 41a1608, see code identity); nobody self-ratifies
$P -m research.frp_v3_20261005.ratify write --by "research loop owner" --exploration-filter route \
   --ack effective_exploration --ack optimizer_scale --ack guard_stop_rule --ack scripted_opponents \
   --note "Phase R on RunPod serverless (owner decision 2026-10-05); adapter commit"
$P -m research.frp_v3_20261005.ratify check
# 3. seed the commit (+ the pinned checkpoints) on the volume rpf-sls-eu-ro-1 (dry run first)
$P -m research.runpod_fanout.serverless seed --commit HEAD
$P -m research.runpod_fanout.serverless seed --commit HEAD --budget <budget_needed> --confirm
# 4. export the tier-1 job (clean HEAD, ratified, namespace report, heroes resolved + allow-listed)
mkdir -p $R/runpod
$P -m research.frp_v3_phaser_rp.cli export --tiers 1 --job-id frp3-phaser-t1 --out $J
# 5. plan: runner dry run (read-only API) + the 5x rule; prints the run command
$P -m research.frp_v3_phaser_rp.cli plan $J --budget 15 --workers 10 --vcpu-per-worker 32 \
   --flavor cpu3c --max-wall-minutes 45
# 6. run (spends money; the plan's command), then intake and the frp-v3 merge
$P -m research.frp_v3_phaser_rp.cli run $J --budget 15 --spend-cap-usd 10 --workers 10 \
   --vcpu-per-worker 32 --flavor cpu3c --max-wall-minutes 45 --confirm
$P -m research.frp_v3_phaser_rp.cli intake --job $J --runs $R/runpod/frp3-phaser-t1/sls-<stamp> \
   --out $R/rp-v1
# 7. nothing left billing
$P -m research.frp_v3_phaser_rp.cli verify-cleanup --job-id frp3-phaser-t1 \
   --run-dir $R/runpod/frp3-phaser-t1/sls-<stamp>
```

A run stopped by its deadline or the spend cap continues with `run ... --resume-from <run dir>`
(only incomplete world units run; the 5x rule is recomputed for them); `intake --runs` takes
every run dir of the job (one complete copy per world unit is used; disagreeing copies refuse).
The decision is `$R/rp-v1/merged/summary.json` (`decision`, `analysis.candidate_selection`);
`$R/rp-v1/intake.json` and `shard-rp/intent.json` (`runpod`) carry the platform per world unit
and per frp-v3 world, the runs' receipts (balance delta, spend cap), the code identity and the
ratification. The README's "Compute and safety" section says Mac only; the platform change is the
owner's decision of 2026-10-05 and is recorded in every intent; the decision rule is untouched.

## Byte-identity proof on the Mac (`cli proof`)

`cli proof --ref-smoke <frp-v3 evaluate smoke shard dir>... --out DIR` and
`cli proof --ref-real <reference dir> --out DIR` play the reference's units through the
runner's local backend (git archive of HEAD, `episode.py` subprocess with the runner's numerics
env, one shared slot of pool 3, waiting for it), unpack with the intake and compare file by
file with the reference (frp-v3's own CLI for smoke units; `_run_shard_body`'s per-unit path for
real incumbent units, which exist before training). Results (2026-10-05, Mac, commit
`62d9d18`; `/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/phaseR-rp-build/`):

* `smoke-proof-f300-v2/proof.json`: 15 smoke units (H600 nested with the H300 prefix + direct
  H300 controls; incumbent, M3@60000 and M3@30000 cells with FRP-v2's M@60000 seed 0 as the
  smoke candidate; frozen, mixed and scripted mixes; seeds 10 and 11) against frp-v3's own
  `evaluate run --smoke-frames 300` shards 0-2 of 6 (`smoke-ref-f300/`): **24/24 records equal
  up to timing keys**, the reference bytes reproduced exactly after transplanting the timing
  values.
* `real-proof-v2/proof.json`: the real tier-1 units `incumbent|s10|frozen|0` (8 worlds, nested
  H10000 with the exact H5000 prefix, champion_a5 + v8(8)) and `control|incumbent|s10|frozen`
  (direct H5000) against `real-ref-v1` (frp-v3 41a1608's per-unit shard path): **9/9 records
  equal up to timing keys**, bytes reproduced after the transplant.
* The only differing keys were wall timings: `unit_wall_seconds` and the veto's own
  `veto_diagnostics.*seconds*` counters (the runner's `deterministic_bytes` rule drops them).
* `tests/test_frp_v3_phaser_rp.py::test_real_tiny_units_through_the_handler...`
  (`FRP_V3_RP_REAL=1`): the same through the serverless handler in-process (git archive on a
  fake volume, `clean_env` + the runner's numerics env, `PYTHONHASHSEED=0`).
