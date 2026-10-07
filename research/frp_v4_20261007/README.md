# FRP-v4: second fine-tune round from frp3-s12 (arm R4) plus a descriptive big-body arm (B4) -- pre-registration (Tier-1, non-authoritative)

**Status:** pre-registration. This README is committed **before any FRP-v4 code** on branch
`frp-v4` (git log shows the order). Its decision-rule block is sha256-pinned in `spec.py` and by
a test. Nothing has been trained, no RunPod pod exists and no money has been spent for this
study when this file is committed.

**Source.** The decision memo `docs/research/next_lever_memo_2026-10-06.md`, revision 2,
branch `next-lever`, commit `2be75bb1492668532b3a244b2e55dc21e4770fc8`, file sha256
`683bf1ec46048f1ac80b6e0d9b547931c77a41fd255f0724f4627d44b598d6eb`. Its §4 (design), §5 (gate
sizing) and §6 (decision rule) are copied **unchanged** below (§6's rule block verbatim between
the markers). The memo says the rule becomes binding when copied unchanged into the study's
pre-registration and committed before any code; this is that commit.

**Authority.** Tier-1 screen. Nothing here can promote. A GO-R buys LH-1, then a strict
sequential gate on one pre-declared checkpoint, then Mac serving qualification; never a champion
change by itself. B4 is measurement-only and is never a candidate in this study.

**Incumbent.** Served frp3-s12 (`saved_snakes/frp3_m3_s12_u60000_20261005.pth`, sha256
`eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723`) + v8 (lambda 8), released
2026-10-06 (main `1cec648`).

## User decisions (2026-10-06, in chat; recorded here verbatim in substance)

* **FRP-v4 approved with both arms.** R4 = the decision arm: the FRP-v3 recipe unchanged, warm
  start frp3-s12, +60k updates, seeds 20-24. B4 = measurement-only, never a candidate:
  death-length cap 10 with a clipped-target test, H20000 training episodes.
* **Top-up.** The user tops up RunPod credit by >= $10. **B4 must not launch until the account
  balance is >= $36** (read with `rp.py account`; the runner refuses B4 pods below it).
* **G1.** The user accepts FRP-v3's 18/18 Mac<->RunPod identity record in place of a fresh
  identity pre-check for this study's strict gate (the Mac is off AC power). Serving
  qualification still waits for the Mac.
* **Compute.** The Mac is off AC: no Mac compute except unit tests and smokes of seconds. All
  real compute on RunPod: cheap CPU pods first (cpu3c / cpu5c, 32 vCPU), stock polled about every
  30 min; serverless only as a fallback for parallel steps after about 2 h without stock.
* **Owner (research loop) decides G3, G4, G5** -- recorded under "Governance" below.

## Memo §4 -- design details (copied unchanged)

* **Step 0:** `saved_snakes/frp3_m3_s12_u60000_20261005.pth` (sha256 `eec144bf…3723`), read in
  place.
  * F1: step-0 SIMD records equal frp3-s12 + v8 records generated on the same pod.
  * F2: a 0-update round trip is identical.
  * No head rescale; fresh Adam; weights-only.
* **Arms:**
  * `R4` = `configs/arm_M3.yaml` unchanged (test-pinned).
  * `B4` (conditional) = `death_length_cap: 10` + `GateWorldSpec.horizon = 20000`.
  * B4 tests: the **clamped** n-step death target stays inside ±100 at L ∈ {1200, 1500, 3000};
    no opponent reaches capacity 10400 in a 20000-frame smoke.
  * Evaluation stays nested H10000 on the pinned LH-1 profile `c882e07f…`.
* **Seeds and dose:**
  * seeds 20–24; run seed `2026100620 + k`;
  * 60,000 updates; marks 30,000 (descriptive) and 60,000 (primary).
* **Namespaces:**
  * fresh `apex-frp-v4-{train,hazard,fidelity,eval,smoke}-v1`, registered in the campaign
    ledger first;
  * checked fail-closed against every earlier bank, including FRP-v3's banks and streams, LH-1
    frp3, the frp3 strict and serving lanes, and `apex-frp3-census-v1` **and
    `apex-frp3-census-smoke-v1`**.
* **Phase R:**
  * incumbent frp3-s12 + v8 on every (world, mix);
  * each candidate cell on its own seed's 32 worlds × 3 mixes, nested H10000, with exact H5000
    prefix controls;
  * champion + v8 reference on seed 20's 96 (world, mix) episodes, for clause (6);
  * tier 1 = incumbent + R4@60k + reference; tier 2 = R4@30k, and the B4 cells if run;
  * estimators as FRP-v3 (DerSimonian–Laird + Hartung–Knapp over seeds).
* **Reported, not decided on:**
  * MH big-body hazard ratios (mass ≥ 300 / ≥ 1000), by window;
  * early (frames < 5000) self-death count and band hazards;
  * boost fraction and growth;
  * paired SDs per mix;
  * 30k→60k change;
  * the B4 contrasts.

## Memo §5 -- gate sizing for the feasibility clause (copied unchanged)

**Formula:**

`N_max = 1.02 × preregistration.n_fixed(sd = SD*, mde = MDE*)`

The frp3 strict design used `sd_max` = 311 (scripted) to get n_fixed 269 and N_max 275 at
MDE 65.

* **SD\*** = the maximum over mixes of R4@60k's paired per-world H5000 SD, pooled over all 5 seeds
  (160 worlds per mix).
* **MDE\*** = max(HK one-sided 90% lower bound, 0.6 × pooled point). The 0.6 shrink is for the
  winner's curse: seed 12 went +99 in Phase R → ~+70 at strict → +50 in the census.
* **Cap in force: 600 per mix.** At about $0.002 per H5000 pod episode, 3600 episodes ≈ $7.5, which
  fits the balance after R-only Phase R and LH-1.
  * A top-up approved **before Phase R** may raise the cap: 1300 per mix for a top-up of at least
    $15. The cap is recorded in the pre-registration.
  * A top-up decided after the result is seen cannot change the cap for this candidate.
* **What this implies at SD\* ≈ 311:**
  * cap 600 → MDE ≈ 44 → a pooled point of about +66 (lower bound route, HK SE ≈ 14.5) to
    +73 (0.6× route);
  * cap 1300 → MDE ≈ 30 → about +50.
* The template's `N_MAX_CAP = 300` and its 45,000 s compute cap must be raised by amendment G4
  **before Phase R**.

## PRE-REGISTERED DECISION RULE (memo §6, copied unchanged; the memo's DRAFT label is lifted by this commit)



<!-- DECISION-RULE-BEGIN -->
Cell R4@60000 vs frp3-s12 + v8(8), paired by (seed, mix, world):
GO-R iff ALL:
 (1) pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0;
 (2) scripted H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
 (3) frozen and mixed survival delta >= -0.03;
 (4) >= 4 of 5 seeds with positive H5000 effect;
 (5) all H5000-prefix identity controls pass AND pooled MI10 delta point >= +20;
 (6) cumulative guard vs the champion + v8 reference (seed 20's 96 episodes):
     R4 - champion pooled H5000 delta point > 0 AND scripted survival delta point >= -0.05;
 (7) gate feasibility: N_max (section 5, SD* and MDE* as defined) <= the cap in force
     (600/mix, or 1300/mix if a >= $15 top-up was approved before Phase R).
Candidate: the R4 seed whose @60000 cell has the highest one-sided 90% lower bound of its own H5000
effect (ties -> lowest seed).
GO-R_UNGATEABLE iff (1)-(6) pass and (7) fails: no strict gate for this candidate; R4@60000 of the
candidate seed becomes the warm start of the next round; the next lever is O4 (or FRP-v5 if B4 shows
an MI10 gain); the owner confirms.
KILL-v4 iff the HK one-sided 90% UPPER bound of R4's pooled H5000 delta < +20 (saturation shown at
the level that matters): next lever = O4 (70-D) on frp3-s12, conditional on the step-0 length-aware
re-analysis supporting its premise; otherwise the owner decides.
PARTIAL otherwise (list failed clauses). Default action: no gate; report; the owner picks between
a 5-seed replication of R4 (fresh worlds) and O4.
INCOMPLETE / INVALID_ANALYSIS as in FRP-v3 (not scientific outcomes).
B4 (if run): descriptive only (MI10 delta, MH big-body hazard ratio, early self deaths); never a
candidate in this study.
<!-- DECISION-RULE-END -->

**Downstream:**
1. A GO-R candidate goes to LH-1 against frp3-s12 + v8. The LH-1 rules are as ratified on
   2026-10-05, with note G3.
2. Then the strict sequential gate (band v2 `pooled_ni_continue` option 1, N_max ≤ the cap in
   force, RunPod pods; G1).
3. Then Mac serving qualification (G2).
4. Then a checkpoint-swap release. Rollback is `SNAKE_SERVE_CHECKPOINT=frp3-s12`, or the
   champion.

## Operational definitions (fixed here, before any code; they do not change the rule)

All deltas are `candidate - incumbent`, the incumbent being frp3-s12 + v8(8), paired by
(seed, mix, world); "H5000" numbers are read from the nested H10000 episodes' exact H5000 prefix
blocks, "MI10" from the full nested records. Estimators are FRP-v3's (`analysis.py`): per seed the
mix-stratified mean of per-mix mean deltas with variance `(1/9) sum_m s_m^2 / n_m`; seeds pooled
with DerSimonian-Laird + Hartung-Knapp (`screen_stats.random_effects_pool`); "one-sided 90%
lower / upper bound" = the ends of the two-sided 80% HK interval.

* **(1)** "pooled H5000 delta point" = HK pooled `mu` over the 5 seed effects of R4@60000; its
  bound = the one-sided 90% HK lower bound.
* **(2)** "scripted H5000 mean delta" = mean paired H5000 mass-integral delta over the 160
  scripted (world, mix) episodes; "scripted survival delta" = mean paired H5000
  `survival_fraction` delta over the same 160. Survival floors compare with a `1e-9` slack (a delta
  exactly at the decimal floor passes).
* **(3)** the same survival delta over the 160 frozen and the 160 mixed episodes.
* **(4)** a seed's "positive H5000 effect" = its mix-stratified effect is strictly > 0.
* **(5)** "all H5000-prefix identity controls" = the direct-H5000 controls of the decision
  heroes: the incumbent (seed 20's first world of each mix), R4@60000 (every seed's own first
  world of each mix) and the champion reference (seed 20's first world of each mix); every metric
  of a control must equal its nested partner's prefix block. "Pooled MI10 delta point" = the HK
  pooled `mu` of the H10000 mass-integral seed effects. A failed control fails (5); the summary
  then carries a `status_qualifier`.
* **(6)** On seed 20's 32 worlds x 3 mixes (96 episodes) the champion reference (champion_a5,
  sha256 `43d4e2c5...`, + v8(8)) plays every (world, mix) once. "R4 - champion pooled H5000 delta
  point" = the mix-stratified mean of per-mix mean paired deltas `R4@60000(seed 20) - champion`
  over those 96 episodes; "scripted survival delta point" = the mean paired H5000 survival delta
  over its 32 scripted episodes (floor -0.05 with the same 1e-9 slack).
* **(7)** `SD*` = the maximum over mixes of the sample SD of R4@60000's paired per-world H5000
  deltas vs the incumbent, pooled over all 5 seeds (160 worlds per mix). `MDE*` =
  `max(clause (1)'s one-sided 90% HK lower bound, 0.6 x clause (1)'s pooled point)`.
  `n_fixed` = `research/frp3_strict_20261005/preregistration.py::n_fixed` (smallest n with
  `n >= ((t_{1-0.05/3, n-1} + t_{0.90, n-1}) * SD* / MDE*)^2`); `N_max = ceil(1.02 x n_fixed)`
  (worlds are integers; the frp3 strict design rounds the same way). `MDE* <= 0` means infeasible
  (clause (7) fails). (7) passes iff `N_max <=` the cap in force.
* **Cap in force (G4): 600 worlds per mix.** It becomes 1300 per mix only if a create-only cap
  record (`governance record-cap --cap 1300 --approval "<user's chat approval of a top-up of at
  least $15, with its date>"`) exists **and** its `created_utc` precedes the `created_utc` of
  every Phase R shard intent. The user's 2026-10-06 approval is a top-up of >= $10, so the cap in
  force is 600 unless such a record is written before Phase R. A record written later is ignored
  (and reported).
* **KILL-v4** uses the one-sided 90% HK **upper** bound of (1)'s pooled H5000 delta (< +20).
* **Status order.** `INCOMPLETE` / `INVALID_ANALYSIS` (not scientific outcomes; FRP-v3's rules:
  complete tier 1, one plan digest, every record once, one commit and ratification across shards)
  are decided first; then `GO_R` (all of 1-7), `GO_R_UNGATEABLE` (1-6 pass, 7 fails), `KILL_V4`
  (upper bound < +20), else `PARTIAL` with the failed clauses listed. (1) needs a point >= +20
  and KILL needs an upper bound < +20, so GO and KILL cannot both hold.
* **Candidate selection** (computed and reported whatever the status, meaningful only for a GO-R
  or GO-R_UNGATEABLE, never reopened): per seed, the lower end of the two-sided 80%
  Welch-Satterthwaite interval of its R4@60000 mix-stratified H5000 effect over its own 96
  worlds (`screen_stats.stratified_mean_of_means`, confidence 0.80); ties -> lowest seed.
* **B4** (if run) is reported only: MI10 delta, MH big-body hazard ratios (mass >= 300 and >=
  1000, by window), early (frames < 5000) self-death counts and band hazards, survival. It never
  enters any clause and is never a candidate in this study.

### Effective thresholds (disclosed; derived from the rule, not part of it)

With FRP-v3's Hartung-Knapp SE of about 14.5 (k = 5 seeds, df 4, `t_{0.90,4}` = 1.533):

| What | Needs (approximately) |
|---|---|
| clause (1) | observed pooled point >= max(+20, 1.533 x SE) ~ **+22** |
| clause (7), cap 600, `SD*` ~ 311 | `MDE*` >= ~44 -> pooled point >= ~**+66** (lower-bound route at SE 14.5) or >= ~**+73** (0.6 x point route) |
| clause (7), cap 1300 (only with the >= $15 record) | `MDE*` >= ~30 -> pooled point >= ~**+50** |
| KILL-v4 | upper bound < +20 -> pooled point < ~**-2** at SE 14.5 |

So a GO-R that is also gateable at cap 600 needs roughly +66..+73; a smaller real gain lands in
GO-R_UNGATEABLE or PARTIAL. The memo's priors: P(GO-R) ~ 0.3, P(gateable GO-R) ~ 0.05 (cap 600),
P(promotion) <= 0.1. The value of this round is mostly informational (saturation of the recipe).

## Concrete parameters (pre-declared)

* **Package** `research/frp_v4_20261007/`, a fork of `research/frp_v3_20261005/` (FRP-v3 code
  ratified at `41a1608`); study id `frp-v4-20261007`; outputs create-only under
  `snake-dqn-artifacts/frp-v4-20261007/` (on the pods: the private network volume, mirrored to
  the same absolute path; pulled to the Mac).
* **Step 0** = frp3-s12 (sha256 `eec144bf...3723`), read in place and sha-verified before every
  use (on a pod: from the volume's content-addressed copy); contract 61/512/6, n 3, gamma 0.99;
  no rescale (it already carries FRP-v2's 0.25 head / reward scale); weights-only resume, fresh
  Adam, target = online. F1: step-0 + v8(8) SIMD H5000 records equal frp3-s12 + v8(8) records
  loaded through the evaluation path, generated on the same pod (4 worlds x 3 mixes). F2: the
  0-update round trip is identical. F3-F6 and the hazard check as FRP-v3, on the v4 domains,
  starting from frp3-s12.
* **Arm R4** = `configs/arm_R4.yaml`, whose parsed content equals FRP-v3's `arm_M3.yaml` (a test
  pins it): death-length cap 8, rewards x0.25, LR 1e-4, batch 256, n 3, gamma 0.99, PER, target
  2500, 5 Ape-X actors 0.1 ... 0.01, `--max-replay-ratio 16`; gate world with `roster_mode
  mix_sampled`, v8(8) + `route` exploration filter, H10000 training episodes (non-terminal
  truncation), hero-only transitions. Marks 0 / 30,000 / 60,000 updates (primary 60,000).
  Training seeds 20-24; run seed `2026100620 + k` for seed `20 + k` (2026100620 ... 2026100624);
  training worlds `apex-frp-v4-train-v1/seed<s>/actor<i>`.
* **Arm B4** (conditional on funding: balance >= $36 at launch) = `configs/arm_B4.yaml` = R4's
  config with `rewards.death_length_cap: 10` only, plus `GateWorldSpec.horizon = 20000`. Seeds
  20-24, run seed `2026100650 + k` for seed `20 + k`, worlds `apex-frp-v4-train-v1/B4/seed<s>/
  actor<i>`. Tests: the clamped n-step death target stays inside +-100 at L in {1200, 1500, 3000}
  (worst-case preceding rewards) and the scaled death penalty is at most 93 in magnitude; a
  fidelity check `b4cap` (on a pod) plays one H20000 gate-world episode per mix with the B4
  actor (learning off) and passes iff no snake reaches the world's capacity 10400 (the gate world
  raises when one does). B4 Phase R cell: B4@60000 on every seed's own 96 (world, mix) episodes
  (480 nested H10000) plus 3 controls on seed 20 -- **tier 3**, descriptive.
* **Namespaces.** Fresh SHA-prefix domains `apex-frp-v4-train-v1`, `apex-frp-v4-hazard-v1`,
  `apex-frp-v4-fidelity-v1`, `apex-frp-v4-eval-v1`, `apex-frp-v4-smoke-v1`, registered in the
  campaign ledger (entry `frp_v4` if present, else `training_bet_frp_v4`) before the preflight.
  The preflight checks the banks fail-closed against FRP-v3's pattern (every `*DOMAIN*` / `*_ID`
  literal on every local branch, the saved seeds of every artifact root, seeds 0..999, ...) plus:
  FRP-v2's and **FRP-v3's** evaluation banks, training / hazard / fidelity streams and smoke banks
  recomputed analytically and FRP-v3's written training-exclusion file; LH-1's calibration
  domains and the LH-1 frp3 run's saved seeds; the frp3 strict lanes (`apex-frp3-strict-dev-v1`,
  `apex-frp3-strict-final-v1`, template recipe, first 2000) and the frp3 serving lanes; the frp3
  death census `apex-frp3-census-v1` **and `apex-frp3-census-smoke-v1`**.
* **Phase R** (engine as FRP-v3: SIMD, rowwise vector61, v8(8) on every hero, strict balanced
  rosters, nested H10000 with exact H5000 prefixes, promotion-v2-watch-rect profile with only
  `scored_horizon = 10000` -- LH-1's pinned H10000 digest `c882e07f...5b15`, checked by every
  shard -- and the H5000 digest `d396d3ed...` for the direct controls):
  * tier 1 (decision): incumbent on all 5 x 32 x 3 = 480 (world, mix) episodes; R4@60000 of seed
    k on seed k's own 96; champion reference on seed 20's 96; direct-H5000 controls (incumbent
    seed 20, R4@60000 every seed, champion reference seed 20; 21 controls) -- 1056 nested + 21;
  * tier 2 (descriptive): R4@30000 on every seed's own 96 (480) + 3 controls on seed 20;
  * tier 3 (descriptive, only if B4 ran): B4@60000, 480 + 3 controls;
  * **per-world platform rule:** shards are made of world groups -- every hero's episodes and the
    controls of one (seed, mix, 8-world batch) are in the same shard, and a shard runs on one pod,
    so no paired delta crosses CPU models (tier 3 may run on a later pod; its pairing with the
    tier-1 incumbent records is then disclosed with both CPU models);
  * the decision uses tier 1 only; tiers 2 and 3 are reported when complete.
* **Reported, not decided on:** as memo §4 (MH big-body hazard ratios at mass >= 300 / >= 1000 by
  window, early self deaths and band hazards, boost fraction and growth, paired SDs per mix, the
  30k -> 60k change, the B4 contrasts), plus each run's effective exploration and per-mix
  exposure.
* **Time box** (operational, not a verdict): no ratification, check, run or shard starts after
  `2026-10-17T07:00:00+00:00`; the study is then INCOMPLETE and the owner decides.

## Governance (G1-G5)

* **G1 -- identity pre-check (user decision, 2026-10-06).** FRP-v3's 18/18 Mac<->RunPod H5000
  prefix-identity record (FRP-v3 Phase R, 2026-10-05) is accepted in place of a fresh Mac<->RunPod
  identity pre-check for this study's strict gate, because the Mac is off AC power. It is
  recorded as an owner decision in `governance/decisions.md` and in every strict-gate intent this
  study writes. It covers the platform-identity condition only; every other condition of the
  strict-on-RunPod amendment (platform named in the pre-registration, per-world worker rule) still
  applies. Serving qualification stays on the Mac (G2).
* **G2 -- serving qualification.** On the Mac only, when it is back on AC power; a release waits
  for it. No exception is requested.
* **G3 -- calibration note (owner).** LH-1 (rules ratified 2026-10-05) and survival band v2
  (`pooled_ni_continue` option 1, ratified at `band-v2` `865ee9e`) are applied downstream with
  frp3-s12 + v8(8) as the incumbent. Their operating characteristics were calibrated
  champion-vs-champion (LH-1) and on pre-FRP-v3 pools (band v2); they are **assumed to carry
  over** to the frp3-s12 incumbent and are not re-calibrated. Every downstream report discloses
  this. (`governance/decisions.md`.)
* **G4 -- strict-template cap amendment (owner).** Cap in force pre-registered here: **600
  worlds per mix** (1300 only through the cap record above). The strict template's `N_MAX_CAP =
  300` and its 45,000 s final compute cap are below it; the amendment
  (`governance/G4_strict_cap_amendment.md`, drafted now) raises them **for this study's strict
  gate only** to the cap in force and a final compute cap of `45,000 x cap / 300` s (90,000 s at
  600). It must be ratified before that gate starts; it cannot change the cap after Phase R.
* **G5 -- budget and hard stops (owner).**
  * R4 lane: a **$14 hard stop** on the account balance drop from the study baseline (the
    balance read at the first study pod launch) up to the Phase R decision. It covers seeding,
    fidelity, R4 training and Phase R tiers 1-2.
  * B4 lane: its own **$8 cap** (B4 training pods, the `b4cap` check, tier 3), counted from the
    reserved worst cases and the per-pod billed estimates of B4 pods; B4 pods launch only when
    the balance is >= $36.
  * Every pod is created with a hard runtime cap (agent deadline, pod self-delete at its horizon,
    a detached local watchdog, and the runner's delete at task end). Before a pod is created, the
    lane's spent plus every live pod's worst case (rate x horizon x 1.02 + 1 min) must fit the
    lane cap; a balance drop past a lane cap deletes that lane's pods and refuses new ones.
  * Expected spend to the Phase R decision: R4 ~$9-13; with B4 +~$5-7. Strict gate at cap 600 ~$7.5
    after that (separate approval).

## Platform: RunPod only (cheap pods first)

* **Pods.** cpu3c, then cpu5c, 32 vCPU preferred (16 vCPU accepted for training's fifth run and
  for Phase R), secure cloud, in **EU-RO-1** (the data center of the private network volume
  `rpf-sls-eu-ro-1`, which holds the commit archive, the allow-listed checkpoints, the runtime
  venv and every output). Stock is polled about every 30 min; after 4 polls (~2 h) without stock
  the Phase R shards may fall back to serverless workers on the same volume (same task, same
  outputs); training needs pods (long-lived learner) and pauses instead.
* **Uploads (sha256-pinned only):** the git archive of the ratified commit; the allow-listed
  checkpoints already approved and already on the volume (frp3-s12 `eec144bf`, champion
  `43d4e2c5` and the three opponent-pool checkpoints), through the existing seeder; and three
  study-governance JSON files (the ratification, the namespace report and the training exclusion
  seed list; no weights, no secrets). Trained FRP-v4 checkpoints never leave RunPod except as
  downloads to the Mac.
* **Numerics env** on every task: `MKL_CBWR=COMPATIBLE`, `ATEN_CPU_CAPABILITY=avx2`,
  `PYTHONHASHSEED=0` (FRP-v3's validated x86 settings).
* **Compute guard on pods.** The Mac's AC / lid / thermal guard is replaced by the pod guard: a
  task is guard-stopped (rerun fresh, not a failure) when the pod's soft deadline passes or the
  runner raises the pod stop flag (balance stop). The attempt rule is otherwise FRP-v3's (one
  mechanical recovery; a second non-guard failure is a KILL, no science).
* **Training wall cap on pods: 6 h per run** (cloud cores are ~3.6x slower than an M5 Pro core;
  FRP-v3 ran 35-45 min per run on the Mac). The hazard check's projection is flagged above 5 h.
* **Mac steps** (seconds each): campaign registration, ratification, plan / dry runs, merge and
  analysis of pulled records, unit tests. The namespace preflight (~4-5 min of reading git
  branches and artifacts; it must run where those are) runs on the Mac only on AC power or with
  the user's explicit approval to run it on battery, recorded in its report.

## Disclosed properties

* Everything FRP-v3 disclosed carries over (heads/rewards x0.25 under Adam; the route filter's
  effective exploration is measured and well below nominal; the training roster is a mixture;
  the length input saturates at 150).
* A second round from frp3-s12 compounds any drift of the first; clause (6) guards the
  cumulative change against the champion on 96 episodes (a coarse guard, by design).
* G1 and G3 are assumptions recorded as owner decisions, not measurements.
* The memo's step-0 length-aware census re-analysis is the premise check of the O4 fallback after
  a KILL-v4; it is not part of this package and not needed for the Phase R decision.

---

# Addendum after the build and the adversarial review (operational; the decision rule is unchanged, its sha256 pin still holds)

* **Serverless fallback dropped** (owner decision at review: a serverless worker could not finish
  a Phase R shard inside the R4 headroom). Cheap pods only; when `podrun poll` finds no stock after
  4 polls (~2 h) it exits 7 and the study pauses and reports. Training and fidelity never used
  serverless.
* **Phase R pods are 32 vCPU only** (15 shards on 16 slots; a 16-vCPU pod would need two waves).
* **Shard recovery (pre-registered).** An interrupted shard is rerun *whole* at the same commit into
  `shard-K.recovery-N` (`podrun launch phaser-i --attempt N+1`, only the pod's shards without a
  complete attempt). `evaluate merge --run-root <phaseR/run-v1>` takes, per shard, the **first
  complete attempt** (latest shard summary complete and every planned record present; outcomes are
  never read) and discards incomplete attempts whole, so a world group never mixes pods.
* **Guard stops on pods.** The agent writes `<study>/pods/<pod>/GUARD_STOP.json` before a stop-flag
  stop or a hard-deadline kill; an attempt without `result.json` whose pod has that marker is
  `guard_stopped` (rerun fresh), and a driver PID counts as alive only on the pod that wrote it.
* **G4 cap decision.** The owner records the cap in force with `evaluate record-cap-decision --cap
  600 --by "research loop owner"` (1300 needs `--approval` quoting the user's >= $15 top-up) on the
  Mac **before the first Phase R pod**; Phase R pods refuse to launch without it, and clause (7)
  uses it only if it precedes the first Phase R pod launch (lane ledger) and every Phase R intent
  (else 600). This replaces the "cap record" wording above; the cap values are unchanged.
* **Money.** B4's $36 balance floor is checked once, at the first B4 launch; afterwards the $8 lane
  cap governs. A balance rise above baseline + $1 (a top-up) locks launches until `podrun
  rebaseline --confirm --note "<top-up>"`. Lane reservations are worst cases (rate x (max runtime
  + 6 min) x 1.02), so within a lane pods are **serialised** when their reservations do not fit
  the cap: Phase R tier 1+2 runs 2 pods at a time under the $14 R4 cap (~3 h wall instead of
  ~1.5 h); B4's Phase R pods (1.5 h max runtime each) run as their reservations fit $8. The
  per-lane balance attribution subtracts the other lane's live reservation, so one lane's
  untracked overspend can hide behind the other's unspent reservation; the combined $22 check
  still catches it.
* The README's main text above predates the review: where it mentions 16-vCPU Phase R pods or
  a serverless fallback for Phase R, this addendum overrides it.
* **Namespace preflight** stays a Mac step (it reads every local branch and every artifact root;
  nothing about it can run on a pod without uploading those). It refuses on battery unless the
  user approves `--battery-approval`; otherwise it waits for AC.
* **Not built:** the memo's step-0 length-aware census re-analysis (input = the census windows on
  the Mac, not on the allow-list); it is the O4 premise check after a KILL-v4, not part of this
  decision.

# Operator runbook (RunPod; every money step is a dry run until `--confirm` and needs the user's yes)

```
W=/Users/josenunez/.codex/worktrees/frp-v4/snake-dqn; cd $W
P=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
R="$P -m research.frp_v4_20261007.pods.podrun"
C=$(git rev-parse HEAD)          # the ratified commit (commit nothing after step 2)
# 0. read-only
python3 ~/.claude/skills/runpod/scripts/rp.py account
# 1. owner: campaign registration (seconds), namespace preflight (Mac, ~5 min: AC or user approval)
$P -m research.frp_v4_20261007.namespaces --register-campaign
$P -m research.frp_v4_20261007.namespaces [--battery-approval "<user, date>"]
# 2. owner: ratification of HEAD; G4 cap decision (before any Phase R pod)
$P -m research.frp_v4_20261007.ratify write --by "research loop owner" --exploration-filter route \
   --ack effective_exploration --ack optimizer_scale --ack guard_stop_rule \
   --ack scripted_opponents --ack second_round --ack runpod_platform
$P -m research.frp_v4_20261007.evaluate record-cap-decision --cap 600 --by "research loop owner"
# 3. lanes baseline FIRST (seeding is R4-lane spend), then read-only plan (prints the 5 shas)
$R baseline --confirm --note "study start"
$R plan fidelity --commit $C --probe
# 4. seed the commit on the volume (cpu 2-4 vCPU seeder pod, < $0.10; FRP-v4's 5 checkpoints only)
$P -m research.runpod_fanout.serverless seed --commit $C --only-ckpts <the 5 shas plan printed>
$P -m research.runpod_fanout.serverless seed --commit $C --only-ckpts ... --budget <budget_needed> --confirm
# 5. each stage: poll (launches when stocked) with --confirm
$R poll fidelity --commit $C --every 1800 --max-polls 4 --confirm
$R poll train-r4-a --commit $C --confirm ; $R poll train-r4-b --commit $C --confirm
$R poll phaser-0 --commit $C --confirm ; $R poll phaser-1 ... ; phaser-2 ; phaser-3   # 2 at a time
$P -m research.frp_v4_20261007.evaluate merge --run-root <artifacts>/frp-v4-20261007/phaseR/run-v1 \
   --out <artifacts>/frp-v4-20261007/phaseR/merged-v1
# B4 (only after the top-up; balance >= $36 at the first B4 launch; own $8 cap)
$R poll fidelity-b4 --commit $C --confirm ; train-b4-a ; train-b4-b ; phaser-b4-0..3 (one at a time)
# always: $R status ; $R reconcile ; $R cleanup --confirm (deletes only rpf-frp4- pods)
# if launches lock as a "top-up" with no top-up made: RunPod's balance can trail billing; wait
#   ~10 min and re-check before `$R rebaseline --confirm --note ...`.
```
