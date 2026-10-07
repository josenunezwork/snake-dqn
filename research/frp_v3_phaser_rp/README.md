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

`cli projection --tiers 1 --seed-minutes 3.4` (offline; `--account` reads the balance). Mac
baseline = frp-v3's own 3-shard split (1 slot each, tier 1 first) with FRP-v2 Phase 2's measured
unit walls on this Mac (nested 8-world H10000 units 255.5 s, controls 17.6 s) -> **2.87 h for
tier 1** (FRP-v2 measured 2.85 h). Cloud = END TO END, as the rule says (seeding counts):

* seeding: the job commit's measured seed wall (its `serverless seed` receipt; 3.4 min for the
  last re-seeds), else an 8-min estimate;
* the planner's run wall: one cold start + the jobs of whole world units, unit seconds from
  the wrapper's `seconds_model` x `episode_time_factor` (a nested unit ~19.4 min on cpu3c,
  4.5x the Mac per slot; measured SIMD v8 H10000: EPYC 7352 median 146 s/world = 4.1x, EPYC
  9254 1.7x);
* a second cold start (the runner fills only after its probe job came back), the 60 s billing
  settle + teardown (2 min), the intake (1 min);
* the one-wave tail: a one-wave run lasts as long as its SLOWEST job, i.e. its slowest unit,
  while the planner gives every unit the model time. Tail factor 1.29 on the compute part
  (EPYC 7352 H10000 episodes p90/median 189/146 s, n=47; the same units on this Mac
  max/mean 1.28).

**The 5x rule is gated on the tail-aware ("p90") end-to-end figure**; the median-unit figure
is printed beside it. Tier 1, measured 3.4-min seeding:

| size | run wall (planner) | end to end median / p90 | speed-up median / p90 | expected (list) | ledger worst |
|---|---|---|---|---|---|
| 10 x 32 vCPU cpu3c (one wave, 9 jobs, 160 slots) | 21.9 min | 30.8 / 36.4 min | 5.6x / **4.7x: REFUSED** | ~$4.2 | $14.7 (45-min wall) |
| same, with the 8-min seeding estimate | 21.9 min | 35.4 / 41.0 min | 4.9x / 4.2x | | |
| 10 x 32 vCPU cpu5c+cpu3c | refused: hourly cap $15 (16.8 with margin) and $15 budget | | | | |
| 10 x 16 vCPU (two waves) | 41.2 min | | < 5x, max wall | | |

So Phase R tier 1 on RunPod is **below the 5x rule on the gated figure** (about 4.7x; the
earlier ~9-10x and 7.5x figures counted neither seeding, the second cold start, teardown nor
the one-wave tail). `plan` / `run` therefore exit 2 unless `--force-below-5x`, which is the
owner's/user's decision: `run` then also requires `--force-note "<the user's decision, with its
date>"`; the flag and the note are recorded in the run sidecar `<run dir>.frp-run.json` and
copied into `intake.json` (`run_overrides`), and `intake` prints them. The
alternatives: run Phase R on the Mac (frp-v3's own `evaluate` shards, ~2.9 h on 3 slots), or
allow cpu5c workers (EPYC 9254 ran 2.5x faster per world than EPYC 7352 in v8longh) by raising
`max_endpoint_hourly_usd` to >= 17; the planner models every worker at cpu3c speed, so that
would not change the projection, only the realized wall. Tiers 1+2: two waves, 41.2 min of
run alone; tier 1 only (the decision tier).

## Money safety

* **One real-spend cap for all of FRP-v3 Phase R on RunPod** (`--spend-cap-usd`, default $10,
  every run of every job id under `<PHASE_R_ROOT>/runpod`): `run` counts what earlier runs
  spent (per run max(balance delta, ledger upper bound) from its receipt; a run dir without a
  receipt refuses) and hands the runner the rest. A resume therefore never gets a fresh $10.
* **How the runner stops**: once max(reserved-rate accrual, balance drop) reaches the remaining
  cap it aborts (jobs cancelled, queue purged, endpoint scaled to 0 and deleted, receipt
  written). The reserved-rate accrual (every worker of the endpoint since its create + 3 min
  lookahead, at serverless_policy.json's reserved rate: $14.4/hr for 10 x 32 cpu3c) is checked
  every loop and does not lag; the account balance (read every 60 s) lags serverless billing by
  about an hour (the policy's own evidence), so inside a run it is the accrual that trips. The
  $10 therefore buys at most 36.7 endpoint minutes at 10 x 32 cpu3c (the endpoint horizon
  below; the tail-aware run needs 32.0) and holds **at the reserved rates**: if RunPod bills more than reserved (unverified at
  32 vCPU), real spend is up to $10 x billed/reserved, and it shows only later (the balance
  guard, the receipt's price check).
* **A tripped spend stop or price check blocks further runs** (`run` refuses until the owner
  re-prices serverless_policy.json and passes `--spend-stop-reviewed NOTE`); only a deadline
  stop is resumed as is. Raising the cap is an owner/user decision (pass a larger
  `--spend-cap-usd`).
* `plan` / `run` refuse when the remaining cap cannot cover the tail-aware endpoint life.
* **Partial capacity**: `run` passes the fewest running workers the plan needs (9 of 10 for
  tier 1: one wave of 9 jobs, inside the cap); five minutes after the probe, if fewer workers run while jobs
  wait queued, or the open units no longer fit the remaining wall, the run aborts instead of
  queueing to its deadline. An endpoint created with fewer workers than that aborts at once.
* **The cap does not depend on the runner staying healthy.** A capped run gives each endpoint a
  horizon (`rpf_until_epoch`, which also bounds its executionTimeout and every job timeout):
  the time its reserved-rate accrual, plus what the run's other endpoints can accrue, comes
  within 5 min of the remaining cap (the accrual's +60 s, the 3-min lookahead, and 60 s for the
  watchdog's grace and poll). The watchdog deletes an endpoint 120 s past its horizon whether the
  runner is alive, hung (stuck in an API call) or dead, so the cap holds without the runner;
  the runner's own accrual stop trips first (1 min after the horizon). The runner also checks
  the API-free accrual between its API calls and before every job submission, so one slow loop
  iteration cannot carry it past the cap. A delete that RunPod itself is slow to apply can add
  roughly a minute at the reserved rate (~$0.25 at $14.4/hr).
* `plan` / `run` pass the runner the fewest running workers (min_workers) for which the plan
  fits the run wall AND its tail-aware endpoint life fits what the cap buys (the accrual counts
  every worker of the endpoint, running or not): 9 of 10 for tier 1.
* **Seeding is outside the $10 Phase R cap.** `serverless seed` runs on a pod capped by its own
  `--budget` (its dry run prints budget_needed; well under $1). Total real spend for Phase R on
  RunPod is therefore at most $10 (at the reserved rates) plus the seeding pod.
* Ledger: `--budget` caps the run's worst-case reservation (workers x rate x margin to the hard
  end, $14.7 at 45 min): a separate, larger bound at the reserved rate. The ledger's
  `spent_usd` under-records real serverless cost (live billing exceeded its upper bounds);
  `plan` shows the balance and the sum of the receipts' balance deltas beside it: the binding
  headroom is min(balance - $5 floor, $50 project cap - ledger).
* Time box: `plan` / `run` refuse a run that could end after the FRP-v3 time box
  (now + run wall + watchdog grace > 2026-10-12T07:00Z), as Mac shards cap their deadline.
* Uploads: only allow-listed checkpoints (by sha256); `serverless seed` uploads every one. The
  FRP-v3 heroes are pinned by `cli pin` after training: the 5 M@60000 checkpoints (approved);
  `--tiers 1,2` adds the 5 M@30000 ones and REQUIRES `--tier2-approval "<user chat date +
  quote>"`, recorded as the entries' `approved` (they are not approved today). `pin` refuses
  unless every run trained at the ratified commit 41a1608, is ok, and verify_run passes again.

## Owner runbook (after `train_driver status` shows all five runs ok)

```
cd /Users/josenunez/.codex/worktrees/frp-v3-phaser-rp/snake-dqn
P=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
R=/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/phaseR
J=$R/runpod/frp3-phaser-t1.job.json
# 1. pin the trained heroes on the upload allow-list (refuses unless every run is ok at
#    41a1608 and verify_run passes again); --commit commits exactly checkpoint_allowlist.json
$P -m research.frp_v3_phaser_rp.cli pin --tiers 1
$P -m research.frp_v3_phaser_rp.cli pin --tiers 1 --commit
# 2. the loop owner ratifies THIS commit for Phase R (frp-v3's own ratify; nobody self-ratifies)
$P -m research.frp_v3_20261005.ratify write --by "research loop owner" --exploration-filter route \
   --ack effective_exploration --ack optimizer_scale --ack guard_stop_rule --ack scripted_opponents \
   --note "Phase R on RunPod serverless (owner decision 2026-10-05). Adapter commit: its frp-v3 \
package, src/, configs/ and apex_safety trees are byte-identical to 41a1608 (training and \
decision code unchanged), so this ratification does not reopen fidelity F1-F6 or the hazard check."
$P -m research.frp_v3_20261005.ratify check
# 3. seed the commit (+ the pinned checkpoints) on the volume rpf-sls-eu-ro-1 (dry run first)
$P -m research.runpod_fanout.serverless seed --commit HEAD
$P -m research.runpod_fanout.serverless seed --commit HEAD --budget <budget_needed> --confirm
# 4. export the tier-1 job (clean HEAD, ratified, namespace report, heroes resolved + allow-listed)
mkdir -p $R/runpod
$P -m research.frp_v3_phaser_rp.cli export --tiers 1 --job-id frp3-phaser-t1 --out $J
# 5. plan: runner dry run (read-only API), the 5x rule (median and p90; gated on p90), money
$P -m research.frp_v3_phaser_rp.cli plan $J --budget 15 --workers 10 --vcpu-per-worker 32 \
   --flavor cpu3c --max-wall-minutes 45
#    exit 2 "projected speed-up 4.7x (p90...)": DECISION (owner/user): Mac, or add --force-below-5x
# 6. run (spends money), then intake EVERY run dir of the job and the frp-v3 merge
$P -m research.frp_v3_phaser_rp.cli run $J --budget 15 --spend-cap-usd 10 --workers 10 \
   --vcpu-per-worker 32 --flavor cpu3c --max-wall-minutes 45 \
   [--force-below-5x --force-note "<the user's decision, with its date>"] --confirm
$P -m research.frp_v3_phaser_rp.cli intake --job $J --all-runs --out $R/rp-v1
# 7. nothing left billing (every run dir of the job by default)
$P -m research.frp_v3_phaser_rp.cli verify-cleanup --job-id frp3-phaser-t1
```

A run stopped by its DEADLINE continues with `run ... --resume-from <every earlier run dir of
the job>` (a fresh run of a job that has runs is refused; only incomplete world units run; the
5x rule and the remaining cap are recomputed). A run stopped by the spend cap or the price
check does not resume as is (see Money safety). `intake --all-runs` takes every run dir of the
job (an explicit `--runs` list must be all of them) (no choosing among runs after seeing outcomes; other Phase R jobs are listed in
`intake.json`); one complete copy per world unit is used, disagreeing copies refuse, and a
world unit missing only tier-2 records still gives its tier-1 records. The intake refuses
unless the decision code it runs (the merge imports it from this checkout) is 41a1608's: the
pinned files as imported, frp-v3's package hashes, a clean checkout and `code_identity(HEAD)`.
The decision is `$R/rp-v1/merged/summary.json` (`decision`, `analysis.candidate_selection`);
`$R/rp-v1/intake.json` and `shard-rp/intent.json` (`runpod`) carry the platform per world unit
and per frp-v3 world, the runs' receipts, the code identity of the job commit and of the intake
checkout, the ratification, `prefix_identity` (clause 5 across CPU models: check `pass`; a
failure only turns a GO into PARTIAL) and `early_looks` (below). The README's "Compute and
safety" section says Mac only; the platform change is the owner's decision of 2026-10-05 and
is recorded in every intent; the decision rule is untouched.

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
  equal up to timing keys**, bytes reproduced after the transplant. The reference was written by
  `ref_units.py` (committed byte-identical to the driver that ran, sha256 `aa90e9c6...`, pinned
  by a test): `PYTHONDONTWRITEBYTECODE=1 $P research/frp_v3_phaser_rp/ref_units.py
  /Users/josenunez/.codex/worktrees/frp-v3/snake-dqn <out> 'incumbent|s10|frozen|0'
  'control|incumbent|s10|frozen'` (imports the READ-ONLY 41a1608 worktree, one shared slot).
* **Early look (disclose in the Phase R report):** that proof played the incumbent on the 8
  real seed-10 frozen evaluation worlds of batch 0 (+ the control) before Phase R. No candidate
  existed or was played, and the plan and the rule are digest-pinned, so the look is
  non-adaptive; every intake records it (`early_looks`).
* The only differing keys were wall timings: `unit_wall_seconds` and the veto's own
  `veto_diagnostics.*seconds*` counters (the runner's `deterministic_bytes` rule drops them).
* `tests/test_frp_v3_phaser_rp.py::test_real_tiny_units_through_the_handler...`
  (`FRP_V3_RP_REAL=1`): the same through the serverless handler in-process (git archive on a
  fake volume, `clean_env` + the runner's numerics env, `PYTHONHASHSEED=0`).
