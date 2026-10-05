# FRP-v3: arm-M fine-tune with a training roster that mirrors the three eval mixes (Tier-1, non-authoritative)

Source: owner decision 2026-10-05, taken after FRP-v2 Phase 2 returned GO_L for arm M@60000
(`training_bet_frp_v2` in the campaign ledger): "Stage 1 = FRP-v3: same recipe (arm M) but training
opponents include scripted anchors (greedy_food, random_safe) mirroring the eval mixes; 5 fresh seeds
(10-14); fresh namespaces; replication-style Phase 2 on fresh worlds; then a strict sequential gate on
a single pre-declared checkpoint, then serving qualification."
Authority: tier-1 screen. Nothing here can promote; a GO-R buys a strict gate on one pre-declared
checkpoint, never a champion change. This README is the protocol, the pre-registration and the
operator's guide; it was committed **before any v3 code** (the commit order is recorded in the study
hand-off and in `git log`; the decision-rule block below is sha256-pinned in `spec.py` and by a test).

## Question

FRP-v2's arm M (death-length cap 8, H10000 episodes, v8 in the loop, ratified route filter) gave Phase 2
GO_L: H5000 +41.3 (HK one-sided 90% lower bound +26.3), all 5 seeds positive, by mix frozen +60 /
mixed +46 / scripted +17, scripted survival -0.057 (which blocked the plain GO-H5000 survival guard),
H10000 +34.5 (LB90 +4.5), big-body hazard ratio 1.06. Its training opponents were the frozen pool
only (`research/frp_v2_20261004/protocol.md`), so a scripted-mix lag was expected. Does the same recipe,
trained against a roster that is drawn from the same three mixes it is evaluated on, give a gain that
holds in all three mixes (scripted mean and scripted survival included) on fresh worlds and fresh seeds?

## The one change against FRP-v2 arm M

Only the training opponent roster. Everything else is arm M of FRP-v2, byte for byte where it is a file
(`configs/arm_M3.yaml` has the same parsed content as `frp_v2_20261004/configs/arm_M.yaml`; a test pins it):

* **Parent / step 0.** The FRP-v2 step-0 checkpoint, read in place and never rewritten:
  `frp-v2-20261004/step0/champion_a5_head025.pth`, sha256
  `37e70b1b100bfdb520fa28d1443777f2db0f493a7272033b0dbf0f5ef076809c` (champion_a5 with
  `value_stream.2` / `advantage_stream.2` x0.25; Q exactly `Q_champion / 4`), re-verified against its
  manifest before every use. The same step-0 checkpoint for every seed.
* **Reward (rewards.version 1).** A5's June reward, unfloored (`death_floor: false`), death
  `-12 x (1 + 3 min(L/150, cap))` with **cap 8** (-300 raw / -75 scaled at L >= 1200), food 1.5,
  survival 0.04, boost 3.0 per burned segment, non-death clamp [-12, 5], kill_max 5, all x0.25
  (paired with the 0.25 head rescale).
* **World / episodes.** The gate world of FRP-v2 (`src/training/gate_world.py`): full board, food x1.0,
  6 snakes, mechanics v2, pinned profile digest `d396d3ed...`; opponents respawn, the hero has
  `auto_respawn = False` and its death ends the episode; **H10000 episodes with non-terminal
  truncation** (tail rows bootstrap); only the hero pushes transitions.
* **v8 in the loop.** Hero on v8 (lambda 8); epsilon-random actions routed through v8 with the **route**
  exploration filter (the filter FRP-v2's loop owner ratified; v3 pre-declares it, `safety` is not
  available to v3).
* **Learner.** LR 1e-4, batch 256, n 3, gamma 0.99, PER alpha 0.6 / beta 0.4 -> 1, buffer 200k, warm-up
  10k, hard target update every 2500, Huber, grad clip 10, `--max-replay-ratio 16`, 0.25 head/reward
  rescale, fresh Adam, weights-only resume of step 0.
* **Actors.** 5 actors, Ape-X epsilon `0.1^(1 + i/4)` = 0.1, 0.056, 0.032, 0.018, 0.01; boost and
  danger exploration 0.
* **Dose and checkpoints.** 60,000 updates per run; checkpoints pre-declared at **30,000 and 60,000
  updates** (primary: 60,000). `u0` (the loaded weights, verified bit-identical to step 0 after every
  run) is saved as an integrity mark only; it is not evaluated.

## The new training roster (the only thing that differs)

`GateWorldSpec(roster_mode="mix_sampled")` (opt-in; default `"frozen"` reproduces FRP-v2 exactly;
`src/training/gate_roster.py`):

* **Per episode, per actor, a mix is sampled with equal probability** from `frozen`, `scripted`, `mixed`:
  `floor(3 u / 2^32)` of the uint32 SHA-256 prefix of `"<train domain>|<purpose>|mix|<episode index>"`
  (the `dev_screen.uint32_seed` recipe; independent of the world-seed stream and of any RNG the game
  seeds; iid across episodes, so the realised shares fluctuate around 1/3; every actor has its own
  deterministic sequence).
* **The opponent roster of that episode is the strict balanced roster construction**:
  `src/evaluation/strict_promotion.materialize_rosters` with the checkpoint pool `dev_screen.POOL`
  (champion, best_apex_fs, stage1_fs, pre_fs), the canonical scripted anchors `greedy_food` and
  `random_safe`, and the mixed slot rules of `research/apex_safety_20260926/dev_screen.py`
  (odd slots: any checkpoint member; even slots: `random_safe`), 5 opponent slots. Hence **frozen**:
  slot s of the n-th frozen episode of the actor is `pool[(n + s - 1) % 4]`; **scripted**: five
  `greedy_food`; **mixed**: slots 1, 3, 5 are checkpoint members phased `(n, n+1, n+2) % 4`, slots 2, 4
  are `random_safe`. `n` is the actor's own per-mix episode counter, so the rotation inside each mix is
  exactly balanced (period 4); the table is built once per actor from `materialize_rosters` rows and
  verified periodic.
* Checkpoint opponents are attached as in the eval harness (`tournament_eval._attach_agent`, never
  vetoed); scripted opponents replace the roster snake in place through the same `_attach_agent` path
  (anchor action stream seeded `world_seed * 1000 + slot`, exactly as the evaluation does) and
  **push no transitions**: they are `ScriptedSnake` objects without any learning hook, and only the
  hero's transitions become replay rows.
* World seeds: `apex-frp-v3-train-v1/seed<k>/actor<i>` (SHA-prefix stream, skipping every excluded seed).

## Seeds, namespaces, checkpoints

* **Training seeds 10-14** (the single parent is the declared unit, as in FRP-v2; unit of analysis =
  training seed). Run seed `2026100500 + k` (2026100510 ... 2026100514), disjoint from FRP-v2's
  2026100500-04. Arm M only, no arm C, one run at a time: seeds 10, 11, 12, 13, 14.
* **Fresh SHA-prefix domains** (`uint32(sha256("<domain>|<purpose>|<i>"))`): `apex-frp-v3-train-v1`,
  `apex-frp-v3-hazard-v1`, `apex-frp-v3-fidelity-v1`, `apex-frp-v3-eval-v1`, `apex-frp-v3-smoke-v1`.
  `namespaces.py` (the FRP-v2 preflight pattern) requires the five domains to be registered in the
  campaign ledger (the coordinator's `frp_v3` entry, else `training_bet_frp_v3`; the loop owner runs
  `--register-campaign`), checks every
  evaluation bank fail-closed against every earlier bank (the v8 death census `disjointness`, the v8
  strict package exclusions, every `*DOMAIN*` / `*_ID` literal under `research/` in this checkout and on
  every local branch, the not-yet-merged studies' domains, every seed integer in every artifact JSON,
  seeds 0..999, **FRP-v2's evaluation banks and training/hazard/fidelity streams recomputed analytically
  and FRP-v2's written training-exclusion file**, LH-1's calibration domains) and the banks against each
  other, and writes the v3 training exclusion file; training streams skip it.
* Evaluation banks: `apex-frp-v3-eval-v1/seed<k>` (32 worlds each, k = 10..14), `fidelity/f1` (4 worlds),
  `fidelity/f4` (3 worlds).

## Stage gates, in order

0. **Registration and ratification (before any episode).** Campaign registration of the five domains
   (owner: `namespaces --register-campaign`), then the loop owner's ratification of the clean commit
   (`ratify write ...`: filter `route` plus four acknowledgements). Every fidelity check, training run
   and shard refuses without it, from a dirty checkout, or after the time box. Nobody self-ratifies.
1. **Fidelity (~1 h).** F1-F5 as in FRP-v2 adapted to the mixed-roster world, a new F6, and the hazard
   acceptance check; every check's latest attempt must pass before training starts.
   * **F1** step-0 SIMD records == champion + v8(8) (4 worlds x 3 mixes).
   * **F2** 0-update round trip identical (online and target), eval-loader Q identical.
   * **F3** reward parity on >= 1000 live hero transitions of the training world (mixed roster,
     epsilon 0.1, v8 + route) including >= 1 live hero death; replay rows equal the recomputed n-step
     returns; death formula probed in situ with cap 8.
   * **F4** epsilon = 0 actor v8 decisions equal the eval harness's on 3 fresh worlds **in each of the
     three mixes** (500-frame prefix, forced mix + the strict roster row of that world index).
   * **F5** lifecycle **including scripted opponents**: forced hero deaths terminal with no n-step row
     across a death, with and without v8, in each mix; opponents (checkpoint and scripted) respawn;
     a forced-dead hero never respawns; truncation non-terminal.
   * **F6 (new)** scripted-opponent frequency and no-push: (a) the mix sampler's shares are within 4
     binomial sigma of 1/3 over 3000 draws per actor; (b) the roster for every mix and per-mix index
     equals `dev_screen._design_rows`' strict row for that world index; (c) the mean number of scripted
     opponent slots per episode (expected 7/3: 0, 5, 2 per mix) is within 4 sigma over the same draws;
     (d) real episodes in each mix have `ScriptedSnake`s exactly in the expected slots, those snakes have
     no transition hook, the actor sends exactly the hero's rows (row count and action sequence equal the
     hero's transition log), and the actor's per-mix counters match.
   * **hazard** (as before): `apex_train --learning-off`, the exact training actors, 300k frames;
     PASS iff hero hazard <= 0.15 deaths per 1k hero frames; reported: hazard and mix shares by mix,
     L >= 400 share, effective exploration per actor, training wall-time projection (the 2 h cap).
   Any check failing twice for non-guard reasons (one mechanical recovery) is a **KILL-v3 (no science)**.
   A check's PASS counts only for the code that trains: its intent must record the ratified commit and
   the ratification file (a ratification binds one clean commit, so any later commit, even a docs one
   that is re-ratified, needs F1-F6 and the hazard check rerun before training starts).
2. **Training (~3-3.5 h).** 5 runs (seeds 10-14, `train_driver run-all`). A run passes iff exit cause
   `learner_update_budget`, every mark saved and hashing to its sidecar, u0 identical to step 0, replay
   ratio <= 16, **and the mixed roster was realised**: every mix played; the finished episodes' mix
   shares within 5 binomial sigma of 1/3; exactly 5 opponent slots per episode with 0 / 5 / 2 of them
   scripted in a frozen / scripted / mixed episode (so scripted opponents are provably in the worlds,
   at the expected 7/15 slot share); the mean scripted slots per episode within 5 sigma of 7/3. Hero-frame
   shares are reported, not gated (they depend on how long each mix's episodes survive). Attempt rule
   as in FRP-v2 (a guard stop reruns fresh; at most one other failure per run).
3. **Phase R (replication-style, fresh worlds, SIMD).** Described next. 3 shards x 1 slot, merge.

## Phase R design

* **Engine.** `run_simd_eval(vector61=True, hero_safety_veto="v8", lambda 8.0, vector61_forward="rowwise")`
  on the promotion-v2-watch-rect world, for **both** the incumbent and every candidate (the engine FRP-v2
  Phase 1/2 used; SIMD v7/v8 H5000 parity 24/24 against live). Opponents are the strict balanced
  rosters of `dev_screen._design_rows` (frozen / scripted / mixed, checkpoint opponents unvetoed).
* **Heroes.** The incumbent champion_a5 + v8(8); candidates: each seed k's **M3@60000** (primary) and
  **M3@30000** (descriptive), each + v8(8). ("M3" = arm M of the third study.)
* **Worlds.** Seed k's own 32 fresh worlds per mix (`apex-frp-v3-eval-v1/seed<k>`; each world is played
  in all three mixes): 96 paired episodes per seed per candidate cell. The incumbent plays all 480
  (world, mix) episodes **once**; a candidate plays only its own seed's. Seeds' effects are therefore
  independent (no shared-world noise).
* **Nested H10000 with the exact H5000 prefix.** Every episode runs 10,000 frames; H5000 metrics are read
  from the exact prefix by the FRP-v2 frame observer feeding an `EvaluationMetricsAccumulator(5000)`.
  **Prefix controls** replay a direct H5000 episode of the first world of each mix for the incumbent
  (seed 10), M3@60000 (every seed's own first world) and M3@30000 (seed 10); every metric of every
  control must equal the nested episode's prefix block.
* **Tiers.** Tier 1 = incumbent + M3@60000 and their controls (960 episodes + 18 controls); tier 2 = the
  descriptive M3@30000 cell (480 episodes + 3 controls). Shards run tier 1 first. The decision uses tier
  1 only; tier 2 is reported when complete.
* **Estimators (as FRP-v2 Phase 2).** Per seed and mix, the paired delta `candidate - incumbent` per
  world; per-seed effect = mix-stratified mean of per-mix means (variance `(1/9) sum_m s_m^2 / n_m`);
  seeds pooled with DerSimonian-Laird + Hartung-Knapp (`screen_stats.random_effects_pool`,
  `hksj_floor`); one-sided 90% bounds = the ends of the two-sided 80% interval. "Pooled delta" is the
  pooled `mu`; per-mix mean deltas and per-mix survival deltas are means over all 5 seeds x 32 worlds.
* **Reported, not decided on:** per-mix and pooled H5000 and H10000 results, survival by mix, paired SDs,
  the descriptive @30000 cell and the 30k -> 60k change, the **big-body hazard ratio** (Mantel-Haenszel
  person-time rate ratio of hero deaths candidate / incumbent at mass >= 300, as LH-1's adopted C3: strata
  seed x mix x world x mass band {300-500, 500-1000, 1000-1500, 1500+} x window {frames 1-5000, 5001-10000},
  mass at risk = the mass at the start of the frame, Greenland-Robins 95% CI; also at mass >= 500),
  each training run's exploration, per-mix training exposure and hazard.

## PRE-REGISTERED DECISION RULE

<!-- DECISION-RULE-BEGIN -->
GO-R iff ALL:
(1) pooled H5000 delta >= +25 with HK one-sided 90% lower bound > 0;
(2) scripted mix H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
(3) frozen and mixed survival delta >= -0.03;
(4) >= 4 of 5 seeds with positive pooled H5000 delta;
(5) H5000-prefix identity controls all pass and pooled H10000 MI10 delta point >= +20.
KILL-v3 iff pooled H5000 delta < +10 (then fall back to the v2 candidates for the gate decision, owner's call).
Otherwise PARTIAL (report which clauses failed; owner decides).
Candidate selection for the strict gate (pre-declared): the seed whose M3@60000 has the highest one-sided 90% lower bound of its own pooled-world H5000 effect in Phase R (ties -> lowest seed index).
<!-- DECISION-RULE-END -->

Operational definitions (fixed here, before any code; they do not change the rule):

* All deltas are `candidate - incumbent` of the M3@60000 cell against champion_a5 + v8(8), paired by
  (seed, mix, world); H5000 deltas are read from the nested episodes' exact prefix blocks, H10000
  (`MI10`) from the full records. "Survival delta" is the mean paired difference of
  `survival_fraction` at H5000 over all 5 x 32 worlds of that mix. "Scripted mix H5000 mean delta" is the
  mean paired H5000 mass-integral delta over the 160 scripted (world, mix) episodes.
* "Positive pooled H5000 delta" of a seed means that seed's mix-stratified effect is strictly > 0;
  clause (4) counts them. Clause (1)'s "pooled" is the HK pooled `mu` over the 5 seed effects, its bound
  the one-sided 90% HK lower bound; clause (5)'s "pooled MI10 delta point" is the same pooling of the
  H10000 mass-integral effects (point estimate only).
* The decision is computed only from a complete tier 1 with a valid analysis (plan digest equal on
  every shard, every record present once, every hero hash equal on all shards). Otherwise the status is
  `INCOMPLETE` / `INVALID_ANALYSIS`, which are not scientific outcomes. If a prefix control fails,
  clause (5) fails and the status follows the rule literally; the summary then carries a
  `status_qualifier` saying the H5000 numbers rest on an unverified prefix and the owner decides.
* The candidate selection is computed and reported whatever the status (it is meaningful only for a
  GO-R, and it may not be re-opened after the results are seen): per seed, the lower end of the
  two-sided 80% Welch-Satterthwaite interval of its mix-stratified H5000 effect over its 96 worlds
  (`screen_stats.stratified_mean_of_means`, confidence 0.80).
* KILL-v3 in this study means: do not take an FRP-v3 candidate to the strict gate; the owner then decides
  the gate question on the FRP-v2 candidates. It does not close any other line.

## Compute and safety

Mac only, no RunPod, no GPU. Training and the hazard check hold the 3 shared slot locks (pool 3, 6
threads) for the child's lifetime and run 7 single-thread processes (5 actors, the learner and the
replay-buffer process, which is mostly idle); fidelity checks and each evaluation shard hold 1 slot at
<= 2 threads. AC power, lid open (`ioreg`) and pmset thermal state are read fail-closed before every
start and polled every 15 s during training and the hazard check (power or lid failing stops the child
at once through its stop file; thermal not-ok for > 5 min does the same; the attempt is
`guard_stopped`, rerun fresh, not a failure); shards check before every unit (4-5 min each), fidelity
checks before they start. Training runs under `caffeinate`; wrap fidelity checks and shards in
`caffeinate -dimsu` yourself (the runbook below does). All outputs are create-only under
`/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/`; FRP-v2's artifacts are read-only
inputs. Time estimates (FRP-v2 measured: arm M training 41 min per run, nested H10000 about 32 slot-seconds
per episode): fidelity ~1 h, training 5 x 35-45 min, Phase R tier 1 ~3 h on 3 shards, tier 2 another ~1.4 h.
Time box (operational, not a verdict): no ratification, check, run or shard starts after 2026-10-12T07:00Z
(end of 2026-10-11, America/Los_Angeles); the study is then INCOMPLETE and the owner decides.

## Disclosed properties

* The training distribution is a mixture, not the eval distribution: the roster has the eval mixes'
  structure, the worlds are fresh training worlds, hero frames per mix are not equal (episode lengths
  differ by mix); per-mix exposure and hazard are reported per run.
* Everything FRP-v2 disclosed carries over (head/reward x0.25 under Adam changes the optimizer's view; the
  route filter's effective exploration is well below nominal and is measured per actor and per run; the
  length input saturates at 150).
* The incumbent is champion_a5 + v8(8) on the same engine; FRP-v2's M@60000 is not re-evaluated here.
* A GO-R licenses a strict sequential gate on one pre-declared checkpoint and serving qualification
  afterwards. A tier-1 screen cannot promote.

---

# Operator's runbook (added after the build; the pre-registration above is unchanged)

Run everything from the worktree `/Users/josenunez/.codex/worktrees/frp-v3/snake-dqn` (branch `frp-v3`,
clean checkout: a ratification binds to the HEAD commit, so commit nothing after it is written) with
`P=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python` and
`SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`. AC power, lid open. Never kill by pid pattern.

**Loop-owner steps (nobody else runs these):**

1. `$P -m research.frp_v3_20261005.namespaces --register-campaign` -- adds the `namespaces` key (the
   five domains) to the ledger's FRP-v3 entry: the coordinator's own `frp_v3` entry if the ledger has
   one (it does: status BUILDING), else `training_bet_frp_v3` (created); only that key is added,
   formatting kept, atomic. Note that the `frp_v3` entry also says "Phase R: RunPod serverless"; this
   package has no RunPod adapter (Mac only) -- decide the platform before the shards start.
2. `$P -m research.frp_v3_20261005.ratify write --by "research loop owner" --exploration-filter route
   --ack effective_exploration --ack optimizer_scale --ack guard_stop_rule --ack scripted_opponents`
   for the final commit (`ratify show` prints the texts, `ratify check` verifies). **Commit nothing after
   it**: a later commit needs a new ratification and a rerun of every fidelity check.

**Ordered commands (each is create-only under `snake-dqn-artifacts/frp-v3-20261005/`):**

```
# 0. disjointness preflight (needs step 1; ~5 min, 1 slot)
$P -m research.frp_v3_20261005.namespaces
# 1. fidelity (needs step 2; ~1 h in total; caffeinate keeps the Mac awake)
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f2
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f6
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f4
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f5
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f3
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity f1
caffeinate -dimsu $P -m research.frp_v3_20261005.fidelity hazard   # 3 slots, ~12 min
$P -m research.frp_v3_20261005.fidelity verdict       # exit 0 iff every check passed
# 2. training: seeds 10-14, one run at a time, 3 slots each (~3.5 h; reruns guard stops itself)
$P -m research.frp_v3_20261005.train_driver run-all
$P -m research.frp_v3_20261005.train_driver status
# 3. Phase R: three shards in parallel (1 slot each), then merge
R=/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/phaseR/run-v1
for K in 0 1 2; do   # (three tmux sessions)
  caffeinate -dimsu $P -m research.frp_v3_20261005.evaluate run --shard $K --out $R/shard-$K \
      --deadline-utc <ISO with offset, +5 h>
done
$P -m research.frp_v3_20261005.evaluate merge --shard-dirs $R/shard-0 $R/shard-1 $R/shard-2 --out $R/merged
```

A failed fidelity check or run gets one mechanical retry (`... fidelity <check> --recovery`,
`train_driver run --seed K --recovery`); a guard stop needs no flag (rerun the same command). An
interrupted shard continues with `evaluate run ... --resume`. `evaluate plan` prints the plan (201 units,
1461 episodes: tier 1 = 960 + 18 controls, tier 2 = 480 + 3 controls) and its digest. Shards run tier 1
first: stopping them after tier 1 completes still lets `merge` decide (tier 2 is then reported as
incomplete). There is no stop file and nothing is ever killed: the soft stop is `--deadline-utc` (each
shard stops cleanly before a unit it could not finish). Tier 1 costs about 2.9 h on 3 shards (FRP-v2
Phase 2 measured 2.85 h for the same unit mix), tier 2 about 1.4 h more: start with a deadline of about
+3.3 h for a tier-1-only run (the shard summaries say `tier1_complete`), or +5 h for both tiers; a
shard stopped by its deadline continues with `--resume` and a fresh deadline. The decision, the
candidate selection and every number are in
`$R/merged/summary.json` (`decision`, `analysis.candidate_selection`, `analysis.cells`,
`training_exploration`, `prefix_identity`).

**Reading the result.** `decision.status` is `GO_R`, `KILL_V3` or `PARTIAL` (with `failed_clauses`), or
`INCOMPLETE` / `INVALID_ANALYSIS` (not scientific outcomes); `decision.clauses` carries every clause's
numbers; `decision.status_qualifier` is set when a prefix control failed. After GO-R the next step is
the strict sequential gate on `analysis.candidate_selection` (not decided here).

# Implementation notes

* Commit order (all local, none pushed): the README with the decision rule (`7a64ad3`, before any code);
  the opt-in `src/` seam (`eb415d6`: `GateWorldSpec.roster_mode`, `src/training/gate_roster.py`,
  per-mix stats in `ApexActor` / `apex_train`); this package and its tests; then this runbook.
* Default behavior is unchanged: `roster_mode` defaults to `frozen`, the default spec JSON does not even
  carry the key, default gate stats have no `mix` block, and FRP-v2's tests pass unmodified.
* Differences from FRP-v2's package: one arm and no extension; marks 0 / 30000 / 60000; step 0 is
  FRP-v2's file verified in place (`step0.py`, no rescale); `route` is the only filter; F3-F5 run on the
  mixed-roster world (F4 and F5 per mix, F5's opponent respawn exercised on every slot, scripted slots
  included, through the engine's own death path); new F6; Phase R replaces Phase 1/2 (per-seed own
  worlds, nested H10000, tiers, MH big-body hazard at mass >= 300 and >= 500); the namespace preflight
  also excludes FRP-v2's banks, streams, smoke banks and written exclusion file; `--register-campaign`
  creates the ledger entry.
* Tests: `tests/test_frp_v3_gate_roster.py` (src seams), `tests/test_frp_v3.py` (package),
  `tests/test_frp_v3_governance.py` (governance). Opt-in tiny real episodes: `FRP_TINY_ROLLOUT=1`.
* Build verification (scratch outputs, a fake ratification, not evidence for the study): tiny real
  episodes in each mix (`FRP_TINY_ROLLOUT=1`: `ScriptedSnake` in exactly the strict slots, rows equal the
  hero's, nested H60 prefix == direct H30 in all three mixes); fidelity F2, F4 (all 9 world x mix cells,
  actor v8 decisions identical to the eval harness), F5, F6 passed, F1 on 1 world per mix and a relaxed
  F3 passed; a real `apex_train` run (1 actor, 30 updates, marks 0 / 15 / 30) saved its marks with u0
  identical to step 0, played all three mixes and kept the replay ratio under 16; an `evaluate` smoke
  (20 frames, 30 units, 48 records, prefix identity 12 / 12) merged to `SMOKE_NO_DECISION`; the
  namespace preflight on a scratch copy of the ledger (after `--register-campaign` on the copy) found
  all 7 banks disjoint from 472 exclusion sets (585,895 seeds, FRP-v2 and LH-1 included) in 261 s.

# Review round 1 (after the build; the decision rule is untouched, its sha256 pin still holds)

* **Fidelity PASS bound to the ratified commit.** `fidelity_problems` now also requires every passing
  check's intent to carry the ratified commit and the ratification file's sha256; `train_driver`
  preflight (its only caller) refuses otherwise. `evaluate merge` requires every shard's intent to carry
  the same git commit, ratification file, ratified commit (equal to the git commit), package hashes and
  the pinned decision-rule hash; otherwise `decision.status` is `INVALID_ANALYSIS` (no analysis is
  computed from mixed code), and `evaluate run --resume` refuses when the checkout's commit, package
  hashes or ratification differ from the shard's intent. The summary also records the training runs'
  commits (`training_exploration.train_commits`).
* **Run-level roster gate** (see Stage gates, 2): realised episode shares, exact slot accounting and the
  scripted-slot mean, from the counters of the worlds the actors built; the per-episode slot counts
  (0 / 5 / 2) are tied to the real strict roster plan by F6 (sampler check and real episodes) and by a
  test.
* **Operational definitions fixed at review** (they do not change the rule): clause (5)'s "prefix
  controls" are the decision heroes' (incumbent and M3@60000, tier 1) so that a tier-1-only merge and a
  full merge give the same decision; the descriptive M3@30000 control is reported as
  `prefix_identity_descriptive` (with a `descriptive_qualifier` if it fails) and cannot change the
  status. The survival floors compare `delta >= -0.03 - 1e-9` (a delta exactly at -0.03 can land a few
  ulps below the decimal). `analysis.metric` raises instead of reading a record without a prefix block at
  H10000 as an H5000 metric.
* F5's opponent-respawn pass condition gives an opponent that died in the last 5 frames (natural deaths
  are frequent in the scripted mix) its respawn window instead of judging its state at the end; a
  snake dead beyond the window still fails. The fidelity CLI refuses without a ratification with a
  one-line message instead of a traceback.
