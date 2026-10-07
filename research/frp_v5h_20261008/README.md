# FRP-v5-H: credit-horizon bundle (gamma 0.995, Q-head x2, target 1000) vs a dose-matched control -- pre-registration (Tier-1, non-authoritative)

**Status:** pre-registration. This README is committed **before any FRP-v5-H code** on branch
`frp-v5h` (git log shows the order). Its decision-rule block is copied unchanged from the memo
and will be sha256-pinned in `spec.py` and by a test. Nothing has been trained and no money has
been spent for this study when this file is committed.

**Source.** `docs/research/train_smarter_memo_2026-10-07.md`, revision 2, branch `train-smarter`,
commit `2637a217ca86b3a67ccef064c0ae416a2e7e553f`, file sha256
`1461672e2a203f61b07777da3231034292fbad410ea093c7744637b00fdb5e3e`. Its §3.1 (mechanism) and §6
(design and decision rule) are copied below; the §6 rule block is copied **verbatim** between the
markers. The memo says the rule becomes binding when copied unchanged into a study README and
committed before any code for that study; this is that commit.

**Authority.** Tier-1 screen. Nothing here can promote. A GO-H buys LH-1, then a strict sequential
gate on one pre-declared checkpoint, then Mac serving qualification; never a champion change by
itself. A GO-H_RECIPE makes the bundle the default recipe of the next round (re-screened there);
it buys no gate.

**Incumbent I.** Served frp3-s12 (`saved_snakes/frp3_m3_s12_u60000_20261005.pth`, sha256
`eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723`) + v8 (lambda 8), released
2026-10-06 (main `1cec648`). I does not change for this study, whatever FRP-v4 does (memo S5).

**Owner.** The research loop owner, under the user's standing authority (2026-10-07: "make this
ai very good very fast"). Owner decisions are recorded in the next section and, at
ratification, in the ratification record.

## Owner decisions (2026-10-07, before any code)

* **O1 -- 8 seeds per arm (resolution).** Seeds **30-37** for both arms (the memo's 5 seeds,
  30-34, cannot resolve a +20 H5000 contrast; memo §6 "Effective thresholds" names 8 seeds per arm
  as the owner's option at ratification). Everything the memo states per seed applies to each of
  the 8; the two places where the rule's text names the seed count are mapped in "8-seed
  mapping" below, fixed here before any code or data.
* **O2 -- training on the Mac** (FRP-v3's Mac-native path): fidelity checks and all 16 training
  runs on the Mac, one run at a time on the 3 shared CPU slots (2 threads each; 5 actors +
  learner + buffer process at 1 thread), thermal guard, AC power and lid open polled, a run
  stopped by the guard is `guard_stopped` and reruns fresh (not a failure). Long runs pause or
  stop safely on battery; nothing starts on battery.
* **O3 -- Phase R platform.** RunPod cheap pods **only if** the per-step >= 4x rule holds at
  launch, stock waits, setup and seeding included (projected pod wall <= 1/4 of the Mac's
  projected Phase R wall); otherwise the Mac (3 shards x 1 slot). The pod adapter (a fork of
  FRP-v4's `pods/` runner) is not part of this package; using pods needs an addendum, a review
  and the user's upload approval first (memo §6 "Uploads needing user approval"). **Hard stop
  for FRP-v5-H Phase R on pods: $10** of account-balance drop (the project cap in
  `research/runpod_fanout/fanout_policy.json`, `project_cap_usd` 77.47, and FRP-v4's lanes, $22,
  still bind). No RunPod spend happens in the build / training task.
* **O4 -- namespaces.** Fresh `apex-frp-v5h-*` domains, checked fail-closed against every earlier
  bank, explicitly including FRP-v4's (`apex-frp-v4-{train,hazard,fidelity,eval,smoke}-v1`, its
  B4 subdomain, its banks, streams and written exclusion file if present), LH-1's frp3 screen, the
  frp3 census, strict and serving lanes, and the E0 probe's `apex-train-smarter-e0-v1`.
* **O5 -- E0 runs alongside** (Tier-0 sight premise probe, separate pre-registration on branch
  `train-smarter-e0`); its result does not touch this rule.

## Memo §3.1 -- mechanism (copied unchanged in substance)

Three changes, declared as one bundle; attribution is to the bundle.

| Change | Effect |
|---|---|
| gamma 0.99 -> 0.995 | The horizon grows from about 100 to about 200 frames. Discount on a death 120 frames ahead: 0.30 -> 0.55. At 300 frames: 0.05 -> 0.22. |
| Value and advantage output layers x2 at step 0 (FRP-v2's head-rescale trick) | Removes most of the value-scale transient. The per-frame reward is about 0.085 after the 0.25 scale, so V moves from about 8.5 toward about 17. Greedy argmax and v8 are unchanged, because v8 range-normalises Q. |
| Target period 2500 -> 1000 | 60 syncs instead of 24 in a 60k dose. Credit moves about 180 frames instead of about 72. |

* gamma comes from the config in the weights-only resume path (`apex_train.py` -> actors and
  learner). `rebase_checkpoint.py SRC DST gamma=0.995` only satisfies the contract checks (its
  docstring is corrected in this package: memo N8).
* Tests: a runtime check that the actors' n-step accumulators and the learner both use 0.995; a
  learner-path clamp test against `q_value_clip` 100; the fraction of clamped targets is logged at
  30k and 60k.

## Memo §6 -- design (copied unchanged; seeds per O1)

* **Step 0.** frp3-s12 (`eec144bf…3723`): value and advantage output layers (weights and biases)
  x 2, and the contract gamma set to 0.995 via `rebase_checkpoint.py`. Fresh Adam; weights-only
  resume.
  * F1': frp3-s12 + v8 SIMD records on the fidelity worlds show identical actions and outcomes,
    because v8 is scale-free and the argmax is unchanged.
  * F2: a 0-update round trip is identical.
* **Arms.**

  | Arm | Config | Role |
  |---|---|---|
  | H5 | `arm_R4.yaml` with `gamma`/`apex.gamma` 0.995 and `target_update_frequency`/`apex.target_update_freq` 1000; nothing else changes | decision arm |
  | C | `arm_R4.yaml` unchanged, from frp3-s12 unscaled | in-study dose-matched control |

  Shared recipe: n 3, LR 1e-4, batch 256, PER, replay cap 16, 5 Ape-X actors, gate world
  `mix_sampled`, v8 + route filter, H10000 training episodes, 60,000 updates (marks 30k
  descriptive, 60k primary).
* **Seeds.** 30-37 for both arms (O1; the memo listed 30-34).
  * H5 run seed: `2026100830 + k`. C run seed: `2026100860 + k` (k = seed - 30, so H5
    2026100830 ... 2026100837 and C 2026100860 ... 2026100867).
  * Same training-world stream per seed (`apex-frp-v5h-train-v1/seed<s>/actor<i>`), shared by the
    two arms.
  * Trained interleaved on the Mac (H5 then C per seed).
* **Incumbent I.** frp3-s12 + v8, sha-pinned at ratification.
* **Evaluation.**
  * Each seed plays its own 32 fresh worlds x 3 mixes, nested H10000 with exact H5000 prefix
    controls.
  * Cells H5@60k, C@60k and I play every (world, mix) of every seed. The champion + v8 reference
    plays seed 30's 96 episodes ("k = 0" in the memo).
  * Estimators: H5 vs I as FRP-v3/v4 (DerSimonian-Laird + Hartung-Knapp over seeds).
  * **Contrasts H5 - C are two-sample**: the 8 H5 seed effects vs the 8 C seed effects (each vs I
    on its own worlds), with a Welch t interval. Pairing by seed is reported descriptively only.

## PRE-REGISTERED DECISION RULE (memo §6, copied verbatim; the memo's DRAFT label is lifted by this commit)

<!-- DECISION-RULE-BEGIN -->
Status precedence: INCOMPLETE / INVALID_ANALYSIS > GO-H > GO-H_RECIPE > KILL-H > PARTIAL.
Cell H5@60000 vs incumbent I (+ v8(8)), paired by (seed, mix, world):
GO-H iff ALL:
 (1) pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0;
 (2) scripted H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
 (3) frozen and mixed survival delta >= -0.03;
 (4) >= 4 of 5 seeds with positive H5000 effect;
 (5) all H5000-prefix identity controls pass AND pooled MI10 delta point >= +20;
 (6) cumulative guard vs the champion + v8 reference (k = 0's 96 episodes):
     H5 - champion pooled H5000 delta point > 0 AND scripted survival delta point >= -0.05;
 (7) gate feasibility: N_max (FRP-v4 section 5 formula, SD* and MDE* from this cell) <= 600/mix;
 (8) attribution: the H5 - C contrast points are >= 0 at H5000 AND > 0 at MI10.
Candidate: the H5 seed with the highest one-sided 90% WS lower bound of its own H5000 effect vs I
  (ties -> lowest seed).
GO-H_RECIPE iff not GO-H AND: H5 - C contrast points MI10 >= +20 AND H5000 >= 0, AND H5's
  clauses (2), (3), (5-controls) and (6) hold. The bundle becomes the default recipe of the next
  round (which is re-screened); no gate for this study.
KILL-H iff the Welch one-sided 90% UPPER bounds of the H5 - C contrast are < +25 at H5000 AND
  < +40 at MI10: closed AT THIS DOSE AND PROPAGATION RATE (60k updates, target 1000, n 3);
  a larger-n or longer-dose bundle needs new evidence (e.g. SIMD actors making 120k cheap).
PARTIAL otherwise (list failed clauses). Default: no gate; report; the owner decides.
INCOMPLETE / INVALID_ANALYSIS as in FRP-v3 (not scientific outcomes).
<!-- DECISION-RULE-END -->

### 8-seed mapping (O1; fixed before any code; the only adaptations of the rule's text)

* **Clause (4)** "`>= 4 of 5 seeds with positive H5000 effect`" reads, with 8 seeds,
  **`>= 6 of 8`**. Choice: the count whose operating characteristics match the 5-seed clause
  best. With p = P(one seed positive): at p = 0.5 (null) P(>= 4/5) = 0.19 vs P(>= 6/8) = 0.14
  (P(>= 7/8) = 0.035); at p = 0.73 (a true +20 effect with per-seed SD 32) P(>= 4/5) = 0.47 vs
  P(>= 6/8) = 0.48 (P(>= 7/8) = 0.20). ">= 6 of 8" keeps the clause's power and is slightly
  stricter under the null.
* **"k = 0"** (clauses (6) and the champion reference) is **seed 30**.
* Everything else applies as written, with 8 seeds wherever the rule pools or counts seeds: the
  HK pool in (1) and (5) has k = 8 (df 7); (7)'s `SD*` pools 8 x 32 = 256 worlds per mix; the
  Welch contrasts compare 8 vs 8 seed effects.

## Operational definitions (fixed here, before any code; they do not change the rule)

All deltas are `cell - incumbent`, paired by (seed, mix, world), the incumbent being frp3-s12 +
v8(8). "H5000" numbers are read from the nested H10000 episodes' exact H5000 prefix blocks,
"MI10" from the full nested records. A seed's effect (for any cell) = the mix-stratified mean of
its three per-mix mean paired deltas over its own 96 (world, mix) episodes, with variance
`(1/9) sum_m s_m^2 / n_m` (FRP-v3's `analysis.py`). Seeds are pooled with DerSimonian-Laird +
Hartung-Knapp (`screen_stats.random_effects_pool`); "one-sided 90% lower / upper bound" = the
ends of the two-sided 80% interval.

* **(1)** "pooled H5000 delta point" = HK pooled `mu` over the 8 seed effects of H5@60000 vs I;
  its bound = the one-sided 90% HK lower bound.
* **(2)** "scripted H5000 mean delta" = mean paired H5000 mass-integral delta of H5@60000 vs I
  over its 256 scripted (world, mix) episodes; "scripted survival delta" = mean paired H5000
  `survival_fraction` delta over the same 256. Survival floors compare with a `1e-9` slack.
* **(3)** the same survival delta over the 256 frozen and the 256 mixed episodes.
* **(4)** a seed's "positive H5000 effect" = its H5@60000 mix-stratified effect is strictly > 0;
  the clause needs `>= 6 of 8` (8-seed mapping).
* **(5)** "all H5000-prefix identity controls" = the direct-H5000 controls: the incumbent (seed
  30's first world of each mix), H5@60000 and C@60000 (every seed's own first world of each mix)
  and the champion reference (seed 30's first world of each mix); every metric of a control must
  equal its nested partner's prefix block. "Pooled MI10 delta point" = the HK pooled `mu` of the
  8 H5@60000 H10000 mass-integral seed effects.
* **(6)** On seed 30's 32 worlds x 3 mixes the champion reference (champion_a5, sha256
  `43d4e2c5...`, + v8(8)) plays every (world, mix) once. "H5 - champion pooled H5000 delta point"
  = the mix-stratified mean of per-mix mean paired deltas `H5@60000(seed 30) - champion` over
  those 96 episodes; "scripted survival delta point" = the mean paired H5000 survival delta over
  its 32 scripted episodes (floor -0.05, same slack).
* **(7)** FRP-v4 section 5's formula: `SD*` = the maximum over mixes of the sample SD of
  H5@60000's paired per-world H5000 deltas vs I, pooled over all 8 seeds (256 worlds per mix);
  `MDE*` = `max(clause (1)'s one-sided 90% HK lower bound, 0.6 x clause (1)'s pooled point)`;
  `n_fixed` = `research/frp3_strict_20261005/preregistration.py::n_fixed`; `N_max = ceil(1.02 x
  n_fixed)`; `MDE* <= 0` means infeasible. (7) passes iff `N_max <= 600` per mix (no top-up
  route in this study).
* **(8) and the contrasts.** For each seed, `e_H(s)` = H5@60000's effect vs I and `e_C(s)` =
  C@60000's effect vs I, both on seed s's own 96 episodes (H5000 or MI10). "H5 - C contrast point"
  = `mean_s e_H(s) - mean_s e_C(s)` (8 vs 8). Its Welch interval: SE = `sqrt(var(e_H)/8 +
  var(e_C)/8)` (sample variances over seeds), Welch-Satterthwaite df, two-sided 80% t interval;
  "Welch one-sided 90% upper bound" = its upper end. A paired-by-seed contrast is reported, never
  decided on.
* **GO-H_RECIPE** uses: contrast points (MI10 >= +20 and H5000 >= 0) and H5@60000's clauses (2),
  (3), (6) and the control part of (5) ("all H5000-prefix identity controls pass"; not its MI10
  point).
* **KILL-H** uses the Welch one-sided 90% upper bounds of the H5 - C contrasts (< +25 at H5000 and
  < +40 at MI10).
* **Status order.** `INCOMPLETE` / `INVALID_ANALYSIS` (FRP-v3's rules: complete tier 1, one plan
  digest, every record once, one commit and ratification across shards; plus: all 16 training runs
  completed `ok`) first; then `GO_H` (1-8), `GO_H_RECIPE`, `KILL_H`, else `PARTIAL` with the failed
  clauses listed.
* **Candidate selection** (computed whatever the status, meaningful only for GO-H, never
  reopened): per H5 seed, the lower end of the two-sided 80% Welch-Satterthwaite interval of its
  H5@60000 mix-stratified H5000 effect vs I over its own 96 worlds; ties -> lowest seed.
* **Reported, not decided on:** the 30k marks (if tier 2 runs), the paired-by-seed contrasts, MH
  big-body hazard ratios (mass >= 300 / >= 1000, by window), early (frames < 5000) self deaths,
  boost fraction and growth, per-mix paired SDs, each run's TD-target clamp fraction at 30k and
  60k, the runtime gamma / target-period record of every run, effective exploration and per-mix
  exposure.

### Effective thresholds (disclosed; derived from the rule, not part of it)

FRP-v3's per-seed H5000 effect SD is about 32 and the memo's 5-seed MI10 contrast SE about 29.
With 8 seeds: HK SE for H5 vs I about 11.3 (df 7, `t_0.90` 1.415); two-sample contrast SE about
16 at H5000 and about 23 at MI10 (Welch df about 14, `t_0.90` 1.345).

| Outcome | Needs about |
|---|---|
| GO-H, clause (1) | an H5 vs I point >= +20 (the LB > 0 route needs only >= +16) |
| GO-H, clause (7), cap 600, `SD*` about 311 | `MDE*` >= about 44 -> an H5 vs I point >= about +60 (LB route) |
| GO-H_RECIPE | an MI10 contrast point >= +20; under a true +40 MI10 effect P about 0.8 |
| KILL-H | an H5000 contrast point < about +3.5 **and** an MI10 contrast point < about +9 |

KILL-H and GO-H_RECIPE stay disjoint in practice (KILL needs an MI10 point below about +9, RECIPE
at least +20), and the status order settles any overlap. Under a true null P(KILL-H) is about
0.4-0.45; under a true +20 H5000 contrast it is about 0.1.

## Concrete parameters (pre-declared)

* **Package** `research/frp_v5h_20261008/`, a fork of `research/frp_v4_20261007/` (minus its
  `pods/` runner; Mac-native like FRP-v3); study id `frp-v5h-20261008`; outputs create-only under
  `snake-dqn-artifacts/frp-v5h-20261008/`.
* **Step 0.**
  * H5: `step0.py` writes (create-only) frp3-s12 with `value_stream.2` and `advantage_stream.2`
    (weights and biases, online and target) x 2.0 -- a power of two, so Q is exactly 2 x frp3-s12's
    on every input and every argmax is unchanged -- and the contract gamma rebased to 0.995 in
    every contract location (`rebase_checkpoint.set_in_apex_config`); the source's optimizer state
    is dropped (weights-only resume, fresh Adam, target = online). Verified before writing:
    non-head tensors unchanged, head tensors = 2 x source, `torch.equal(Q_new, 2 x Q_old)` on a
    fixed probe set (batched and row-wise), identical argmax, the eval loader reproduces it.
  * C: frp3-s12 read in place, sha-verified (FRP-v4's step 0).
* **Arm configs.** `configs/arm_C.yaml` = FRP-v4's `arm_R4.yaml`, parsed content unchanged (a
  test pins it); `configs/arm_H5.yaml` = the same with `training.gamma`, `apex.gamma` 0.995 and
  `training.target_update_frequency`, `apex.target_update_freq` 1000 and nothing else (a test pins
  the parsed difference to exactly these four keys).
* **Training.** `apex_train.py` weights-only from the arm's step 0, `--max-replay-ratio 16`,
  `--max-learner-updates 60000`, marks 0 / 30000 / 60000 saved create-only (u0 = the step-0
  weights, F2 in situ). Order: (H5, 30), (C, 30), (H5, 31), (C, 31), ... (C, 37). Each run's
  post-checks add to FRP-v4's: the run summary's learner gamma / n-step / target period and
  every actor's gamma / n-step equal the arm's (0.995 / 3 / 1000 for H5, 0.99 / 3 / 2500 for C),
  and the TD-target clamp fraction is recorded at 30k and 60k (descriptive).
* **Fidelity** (all on the Mac, before any training run): F1' (H5 step 0 + v8(8) SIMD H5000
  records equal frp3-s12 + v8(8) records, 4 worlds x 3 mixes: identical actions and outcomes);
  F2 (0-update round trip identical, both arms' step 0); F3-F6 and the hazard check as FRP-v4 (on
  the v5h domains, arm C's config); **F7** (horizon contract: a short real `apex_train` run of
  each arm's config, learning on, records the expected learner and actor gamma / n-step / target
  period and a clamp record).
* **Phase R** (engine as FRP-v3/v4: SIMD, rowwise vector61, v8(8) on every hero, strict balanced
  rosters, nested H10000 with exact H5000 prefixes, LH-1's H10000 digest `c882e07f...5b15`):
  * tier 1 (decision): I on all 8 x 32 x 3 = 768 (world, mix) episodes; H5@60000 and C@60000 of
    seed s on seed s's own 96 (768 each); champion reference on seed 30's 96; direct-H5000
    controls (I seed 30, H5@60000 and C@60000 every seed, champion seed 30: 54) -- 2400 nested + 54;
  * tier 2 (descriptive, optional): H5@30000 and C@30000 on every seed's own 96;
  * the decision uses tier 1 only.
* **Time box** (operational): no ratification, check, run or shard starts after
  `2026-10-21T07:00:00+00:00`; the study is then INCOMPLETE and the owner decides.

## Governance and compute safety

* Ratification by the research loop owner of one clean commit, with acknowledgements
  (`effective_exploration`, `optimizer_scale`, `guard_stop_rule`, `scripted_opponents`,
  `second_round`, `horizon_bundle`, `mac_platform`). Every fidelity check and training run
  records the ratified commit; a check's PASS counts only for the code that trains.
* LH-1, survival band v2 and the strict template are applied downstream as in FRP-v4 (its G3 and
  G4 notes carry over: calibration assumed to carry over to the frp3-s12 incumbent; the strict
  template's cap amendment is needed before a strict gate at cap 600). Strict on pods needs a
  fresh Mac<->RunPod identity check (FRP-v4's G1 covered FRP-v4 only).
* Mac compute: never on battery; AC power and lid (`ioreg AppleClamshellState`) and pmset thermal
  state read fail-closed before every start and polled every 15 s during training (a failing
  guard stops the child cooperatively -> `guard_stopped`, rerun fresh); shared slot locks (pool 3)
  so at most 3 slots are busy across all agents; caffeinate; outputs create-only; never kill by
  PID pattern (each run lives in its own named tmux session).
* Attempt rule (FRP-v3's): guard-stopped attempts rerun fresh into `recovery-N` with the same seeds
  and streams; at most one attempt per run may fail for another reason (`--recovery`); a second
  such failure is a KILL of that run (no science; the study is INCOMPLETE).

## Disclosed properties

* Everything FRP-v3/v4 disclosed carries over (heads/rewards x0.25 under Adam, measured effective
  exploration below nominal, the training roster is a mixture, the length input saturates at 150).
* The x2 head rescale overstates the death term's share of Q near death at step 0; training
  corrects it (the 30k mark is descriptive). gamma 0.995 with the same 0.25 reward scale moves V
  toward about 17 (well inside the +-100 clip; the clamp fraction is reported).
* H5 and C differ in gamma, the target period and the step-0 head scale; attribution is to the
  bundle (memo §3.1), never to one component.
* KILL-H is scoped "at this dose and propagation rate" (60k updates, target 1000, n 3).

---

# Addendum after the build and the independent adversarial review (2026-10-07; before ratification; the decision rule block and its sha256 pin are unchanged)

Review verdict: GO-with-fixes (0 blockers, 2 should-fix, 9 nits). Resolutions:

* **Erratum, 8-seed mapping numbers (should-fix).** At p = 0.73 the correct binomial values are
  P(>= 4/5) = 0.59, P(>= 6/8) = 0.63, P(>= 7/8) = 0.32 (the text above printed 0.47 / 0.48 /
  0.20). The null values (0.19 / 0.14 / 0.035) were right. ">= 6 of 8" remains the closest match
  in both cases; the mapping itself is unchanged and was fixed before any data.
* **Erratum, gamma on resume (should-fix).** `ApexLearner.load_state_dict` validates the
  checkpoint contract, gamma included, on weights-only resumes too, so the H5 step 0's gamma
  rebase to 0.995 is *required* (a 0.99 config would abort against it, and frp3-s12 is refused
  under the H5 config). `rebase_checkpoint.py`'s docstring and `step0.py` say so; a test pins it.
* **Clamp record.** `td_target_clamp` is a running total since the learner was built (marks 30k
  and 60k are cumulative; difference them for the 30k-60k window) and is split by sign. With heads
  x2 the mass-priced death tail can put some near-death targets of big snakes on the -100 clamp
  early in H5's training; the clamp pulls toward the true value (benign) and is reported, never
  decided on. The "+-650" max |Q| in the step-0 manifest comes from off-distribution probe
  states, not game states.
* **Runtime contract checks** now also require exactly the expected actor rows (0..4 for
  training, 0 for F7). FRP-v4's smoke banks (`apex-frp-v4-smoke-v1`, `R/seed20`, `R/seed21`)
  are excluded explicitly. The compute guard is re-read after the slot wait, before a child
  starts. `run-all` reports post-start exceptions as such.
* **Disclosed (no change).** A training run is 7 single-thread processes (5 actors + learner +
  buffer) on the 3 two-thread slots, as in FRP-v3/v4. Phase R on the Mac checks the guard between
  units (a nested 8-world H10000 unit is ~20 min), so an AC loss mid-unit is caught at the next
  unit. A KILL-H issued with a failed prefix control carries the PREFIX_CONTROLS_FAILED
  qualifier and rests on unverified H5000 prefixes. The H5 step 0 keeps frp3-s12's
  `apex_recipe.gamma` (0.99) and `*.target_update_freq` (2500) metadata, which nothing reads
  (recorded in its manifest).

# Operator runbook (Mac; no RunPod in this package)

```
W=<the run worktree at the ratified commit>; cd $W
P=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python; M=research.frp_v5h_20261008
export SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$P -m $M.namespaces --register-campaign        # owner, seconds
$P -m $M.namespaces                            # ~5 min, 1 slot, AC + lid
$P -m $M.step0 write                           # H5 step 0 (create-only)
$P -m $M.ratify write --by "research loop owner" --exploration-filter route \
   --ack effective_exploration --ack optimizer_scale --ack guard_stop_rule \
   --ack scripted_opponents --ack second_round --ack horizon_bundle --ack mac_platform
# one tmux session, caffeinate: fidelity (all checks, waits for slots/guard), then the 16 runs
caffeinate -dimsu $P -m $M.fidelity all && caffeinate -dimsu $P -m $M.train_driver run-all
$P -m $M.train_driver status ; $P -m $M.fidelity verdict
```
Commit nothing in the run worktree after ratification (every check and run binds to that commit).

## Amendment A2 (2026-10-07, before ratification and before any episode): one eval-bank collision

The first fail-closed namespace preflight (`frp-v5h-20261008/namespaces/`, preserved and never
read) reported one overlap: raw index 30 of seed 35's eval bank (`apex-frp-v5h-eval-v1|seed35|30`
= 290125039) equals a seed of the v5 web-serving smoke `watch` lane (also in the FRP-v2/v3/v4
exclusion files). Every other bank was disjoint. Fix (outcome-blind; nothing had been played):
an eval bank skips pre-declared colliding raw indices (`spec.EVAL_BANK_SKIPPED_INDICES = {35:
(30,)}`), so seed 35's bank is raw indices 0-29 and 31-32; all other banks are unchanged. The
preflight reruns into `namespaces-r2` (`spec.NAMESPACE_DIR`). The Phase R plan digest changes
accordingly (pinned by a test).

## Amendment A3 (2026-10-07, before any training run): merge of main's perf-sim speed-up

Owner update: local main `68c0efe` merged perf-sim (byte-identical 2.1-2.4x faster live-sim
geometry; 80/80 identical episodes including the gate-world actor). It is merged into `frp-v5h`
before any training run so both arms train on the faster actors (shared code: the H5 - C
comparison is unaffected). Because every check and run binds to the ratified commit, the first
fidelity pass (at `a050e91`: F1', F2, F3, F3h5, F4, F5, F6, F7 all PASS; the hazard check never
started) is preserved in `fidelity/` and never read; the whole fidelity stage reruns at the new
ratified commit in `fidelity-r2` (`spec.FIDELITY_ROOT`). Namespaces (`namespaces-r2`) and the H5
step 0 are code-independent and stay. The training wall-time projection comes from the rerun
hazard check.
