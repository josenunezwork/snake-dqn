# Next lever after the frp3-s12 release — decision memo (2026-10-06, revised after review)

**Status:** decision memo and pre-registration *draft*. Nothing has been trained and no RunPod
money has been spent. The rule in §6 becomes binding only when it is copied, unchanged, into the
study's pre-registration README and committed before any code for that study. Revision 2
incorporates the independent adversarial review (§9) and the user's platform rule of 2026-10-06
(§0).

**Incumbent:** served frp3-s12 (`eec144bf…`) + v8 (λ=8), released 2026-10-06 (main `1cec648`).

**Inputs:**
* the paired H10000 death census of today (`docs/research/death_census_frp3_2026-10-06.md`, branch
  `census-frp3`, merged here);
* FRP-v2 Phase 1/2, FRP-v3 Phase R, LH-1, and the frp3 strict and serving records (campaign
  ledger: `training_bet_frp_v2`, `frp_v3`, `long_horizon_endpoint`);
* the v8 census, vision-vs-prediction, oracle-rescue STOP;
* memo A (`snake-dqn-artifacts/decision_memo_training_bet_and_LH1_2026-10-04.json`, design 2).

## 0. Platform rule (user, 2026-10-06)

The Mac is going off AC power, so **there is no further Mac compute**. All compute for the
recommended option is planned on RunPod:

* **Cheap CPU pods first,** with stock polled about every 30 min.
* **Serverless only if cheap pods stay unavailable.**

The ≥ 4× per-step rule assumed a Mac baseline, so it no longer decides the platform. Mac-hour
figures are kept only as effort references.

Read-only checks on 2026-10-06:
* balance $26.95–26.96;
* cpu3c 32 vCPU / 64 GB in EU-RO-1 at $0.96/h ($0.03 per vCPU-hour); cpu5c $1.12/h;
* cloud cores are about 3.6× slower than an M5 Pro core (measured earlier).

Two governance steps still name the Mac:
1. the strict-on-RunPod identity pre-check;
2. serving qualification.

§7 lists the decisions they need.

## 1. What the census says

All numbers are Tier-1, 48 worlds × 3 mixes, paired; t CIs are not clustered by world.

| Finding | Number |
|---|---|
| frp3 beats the champion on mass, **not on survival to 5000** | MI5 +49.8 [+12.6, +87.1]; MI10 +86.2 [+17, +155]; alive@5000 0.653 vs 0.653; alive@10000 0.243 vs 0.201 |
| The gain is **growth efficiency** | boost fraction 0.079 → 0.018; mass burned while alive 131 → 30; net growth per 1000 alive frames +22%; survivor late growth 0.123 → 0.163 per frame |
| Non-self deaths mostly removed | enemy_body 21 → 9; head-on 2 → 0; wall 3 → 0 |
| What is left: **self deaths** | 100 of 109 deaths (92%); median self-death length 1068.5; hazard 0.21 per 1000 frames at mass 1000–1500 |
| **Early self deaths rose** (found in review) | self deaths in frames 0–5000: 31 → 44; none at L ≥ 1200 (0/44 frp3, 0/31 champion); self hazard per 1000 frames at mass <300: 0.024 vs 0.009, at 300–500: 0.087 vs 0.059 |
| The veto is passive at every death | 109/109 deaths in v8 `no_spacious`; 1/100 self deaths had a rescuing alternative at the fatal frame |
| Headroom (H10000) is self deaths | MI10 +268 (hold) to +426 (grow) if all self deaths were removed; enemy_body +19..+44 |
| Survivors do not plateau | median mass 985 at frame 5000, 1797 at 10000 |

**What we cannot claim yet.** The PNR / opponent-closure splits ("73/79 escaped at the PNR, 40%
closed by opponents, 44 threshold cases") are an artifact of the 160-cell `need` cap and are **not
used** in this memo (review S6). A length-aware re-analysis is step 0 of §7.

**Summary:**
* FRP-v3 already harvested growth (boost discipline) and most of the enemy/collision lever.
* The H10000 loss is big-body self death. Rescue layers cannot reach it (oracle-rescue STOP).
* The H5000 primary is moved by different deaths: small- and mid-body self deaths before frame
  5000, which actually rose under frp3.
* Any next step must say **which horizon it targets**.

## 2. Options compared

### O1. FRP-v4: a second fine-tune round warm-started from frp3-s12 — **recommended, R-only by default**

**Arm R4 — the decision arm, H5000 primary.**
* **Recipe.** The FRP-v3 arm-M3 recipe, unchanged, continued from frp3-s12:
  * step 0 = frp3-s12, already at the 0.25 head/reward scale, so no rescale;
  * `mix_sampled` roster;
  * v8 + route filter in the loop;
  * LR 1e-4;
  * +60k updates;
  * 5 fresh seeds.
* **Question it answers.** Is the recipe saturated after one round? Does more of it reduce the
  early/mid self deaths and add H5000 mass?
* **Evidence:**
  * FRP-v2 arm M was still rising at 60k: +11.2 per 10k updates, LB90 +7.7. That slope was
    measured from the champion start, so it is weak evidence for a second round from frp3
    (review N5).
  * FRP-v3's 30k→60k change was never measured.

**Arm B4 — descriptive, MI10 / big-body; runs only if a top-up is approved before launch.**
* **Changes against R4:**
  * death-length cap 8 → **10**, so the scaled death penalty is at most −93, inside the ±100 TD
    clip (review B1);
  * training episode horizon 10000 → 20000, set in `GateWorldSpec`, with an opponent-capacity test
    (`gate_world.py:367`).
* **Effect.** The penalty now saturates at L = 1500 instead of 1200. 38% of frp3 self deaths are
  at L ≥ 1200.
* **Not eligible for promotion in this study.** It cannot move the H5000 primary (0/44 early
  self deaths at L ≥ 1200). Its MI10 and big-body hazard results route a possible FRP-v5 to a
  long-horizon gate (template v3 mode L, approved but unbuilt).

**Expected outcome (honest priors):**

| Arm | H5000 vs frp3 | MI10 |
|---|---|---|
| R4 | +0..+30 | +10..+60 |
| B4 | 0..+15 | +20..+90 |

* With 5 seeds and an HK SE of about 14.5 (taken from FRP-v3), GO-R needs an **observed** pooled
  effect of about +22 or more.
* A strict gate needs an observed pooled effect of about **+65–73 under the 600 cap** or
  **about +50 under the 1300 cap** (see §5).
* P(GO-R) ≈ 0.3. P(gateable GO-R) ≈ 0.05 (cap 600) to 0.1 (cap 1300). **P(promotion) ≤ 0.1.**
* The value is mostly **informational**: whether the recipe is saturated (R4), and what an
  MI10/big-body lever does (B4). Both are cheap.

**Cost** (cheap pods, cpu3c $0.03/vCPU-h, 3.6× per-core slowdown):

| Step | Detail | Cost |
|---|---|---|
| Length-aware census re-analysis | offline, saved windows | ≈ $0.3 |
| Fidelity F1–F6 + hazard | 1 × 32-vCPU pod, ~3–4 h; F1/F4 references regenerated on the pod | $3–4 |
| Training R4 | 5 runs, 4 per 32-vCPU pod, ~2–2.5 h | ≈ $3.5–4 |
| Training B4 | 5 runs, only with top-up | +$3.5–4 |
| Phase R, tier 1 | incumbent + R4 on 5 × 32 worlds × 3 mixes, plus a champion + v8 reference on seed 20's 96 episodes; ≈ 1060 nested H10000 episodes ≈ 85 vCPU-h | ≈ $3–3.5 |
| Phase R, B4 cell | 480 more episodes | +$1.5 |
| Pod overheads | setup and transfer, ~$0.25 per pod | ≈ $1 |
| LH-1 | ~24 vCPU-h | ≈ $1 |

* R-only to the Phase R decision: **≈ $11–13**.
* With B4: **≈ $17–19**.
* Plus LH-1 ≈ $1.
* Strict gate: about $0.002 per H5000 episode, so 600 worlds/mix (3600 episodes) ≈ $7.5.
* **R-only total ≈ $20–22**, inside the $26.95 balance with about $5 of slack.
* With B4 the total is ≈ $26–28, so **B4 requires a top-up of at least $10, approved before
  launch.**
* Serving qualification: about 0.5 h on the **Mac**; it waits for AC (§7, G2).

**Risk:**
* Detectability, as above.
* The strict template's hard caps (`N_MAX_CAP = 300`, final compute cap 45,000 s) are below
  the budget cap. A pre-registered **template amendment** is required before Phase R (G4).
* Cumulative survival drift across rounds: frp3's scripted survival LB vs the champion was
  already −0.060. Clause (6) adds a champion-reference guard.

**Governance path:**
1. Pre-registration README (§4–§6).
2. Amendments G1–G5 (§7).
3. Campaign registration and disjointness.
4. Fidelity on a pod.
5. Training on pods.
6. Phase R on pods.
7. LH-1 on a pod against frp3-s12 + v8, with the G3 note.
8. Strict sequential gate (band v2; RunPod under the amendment + G1; N_max ≤ the cap in force).
9. Mac serving qualification (G2).
10. Checkpoint-swap release; the veto stays v8.

### O2. v8x cross-speed-mode re-rank fix

* **Evidence:** oracle-rescue `open_entry` estimated about +6 pooled in the champion era.
* **Weaker now:**
  * boost-fatal-choice self deaths fell 13 → 7;
  * frp3 boosts 77% less.
* **Expected gain:** about +3, undetectable.
* **Cost:** it is a veto change, so the served veto must be requalified.
* **Verdict:** do not run it, and do not bundle it into the checkpoint-swap gate. No code exists.

### O3. H10000 / long-horizon focus (template v3, mode L)

* This is a gate endpoint, not a lever.
* **Power from the census:** Δ/SD = 49.8/228 ≈ 0.22 at H5000 vs 86.2/424 ≈ 0.20 at H10000. An
  H10000 world costs about 1.5× an H5000 world. MI10 as the primary buys no power.
* **Verdict:**
  * keep H5000 primary and LH-1 as the screen;
  * MI10 and big-body hazard are pre-registered secondaries;
  * build mode L only if B4 (or a later big-body lever) shows an MI10-only gain.

### O4. Representation widening 61 → 70-D (memo A)

* **What:** uncapped component area, tail exposure, size; zero-column warm start.
* **Premise:** consistent with the census. Deaths happen at length ~1000 while the inputs and
  v8's `need` saturate at 160.
* **Unproven:** the decisive trap evidence is cap-confounded (S6). vision-vs-prediction rated
  capped inputs a minor cause.
* **Memo A's estimate:** H5000 +5..+18, MI10 +25..+60, P(promotion) ≈ 5%.
* **Cost:** about 35–40 h Mac-equivalent, about $15–25 on pods, plus 3–4 dev-days.
* **Verdict:** the fallback after a KILL-v4. The step-0 length-aware re-analysis tells whether its
  premise holds.

### O5. Distil the veto into the policy

* **Evidence against:**
  * v8 overrides 1.9 per 1000 decisions under frp3;
  * it is passive at 109/109 deaths;
  * aliasing (2026-10-03 feasibility analysis);
  * it is on the campaign do-not list.
* **Expected gain:** about 0.
* **Verdict:** rejected.

### O6. Opponent-pool variants (frp3-s12 self-play, harder scripted opponents)

* **Evidence against:**
  * enemy_body deaths: 9/144 episodes, MI10 headroom +19..+44;
  * the gate's frozen mix is the old pool, so training against frp3-s12 shifts away from what is
    evaluated;
  * FRP-v3's ~+24 point gain over FRP-v2 (different seeds and worlds) came with mirroring the
    gate roster.
* **Verdict:** not now.

### Ranking

| Option | H5000 vs frp3 | MI10 | RunPod $ to decision | P(promote) | Main risk |
|---|---|---|---|---|---|
| **O1 FRP-v4 (R4; B4 with top-up)** | 0..+30 | +10..+90 | ≈ $11–13 (+$6 for B4) | ≤ 0.1 | detectability, budget |
| O4 70-D | +5..+18 | +25..+60 | ≈ $15–25 | ≈ 0.05 | build, cap-confounded premise |
| O2 v8x | ≈ +3 | small | ≈ $2 | ≈ 0 | veto requalification |
| O3 H10000 endpoint | 0 (endpoint) | — | 0 (build) | — | no power gain |
| O5 distil | ≈ 0 | ≈ 0 | ≈ $1 | ≈ 0 | aliasing |
| O6 self-play / harder scripted | ≤ +5 | ≤ +44 headroom | ≈ $10 | low | eval-pool shift |

## 3. Recommendation

**Run FRP-v4 arm R4.** Add arm B4 only if a top-up of at least $10 is approved before launch.

Why R4 first:
* It is the cheapest informative step on the lever that has worked twice: +41, then +65, with a
  strict pass of +60..+91 per mix.
* It settles the saturation question.
* If it is KILLed, the path goes to O4, with the step-0 re-analysis as its premise check.

Promotion this round is unlikely (≤ 0.1), and the memo states that up front.

## 4. Design details (to copy into the pre-registration)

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

## 5. Gate sizing for the feasibility clause (fixed before Phase R)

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

## 6. Pre-registered decision rule (DRAFT, R4 is the only decision arm)

```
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
```

**Downstream:**
1. A GO-R candidate goes to LH-1 against frp3-s12 + v8. The LH-1 rules are as ratified on
   2026-10-05, with note G3.
2. Then the strict sequential gate (band v2 `pooled_ni_continue` option 1, N_max ≤ the cap in
   force, RunPod pods; G1).
3. Then Mac serving qualification (G2).
4. Then a checkpoint-swap release. Rollback is `SNAKE_SERVE_CHECKPOINT=frp3-s12`, or the
   champion.

## 7. Build and launch plan (not started; needs user approval of plan, uploads and spend)

**Decisions needed before launch** (user or loop owner, recorded in the pre-registration):

* **G1 — identity pre-check.** The strict-on-RunPod pre-check requires a Mac↔RunPod replay. Choose
  one:
  * wait for the Mac on AC (minutes of compute);
  * accept FRP-v3's 18/18 Mac↔RunPod prefix identity, plus a pod↔serverless identity check, as
    the platform evidence.
* **G2 — serving qualification.** It stays on the Mac by governance, so release waits for the
  Mac on AC unless an exception is ratified.
* **G3 — calibration note.** LH-1 (calibrated champion-vs-champion) and band v2 (pre-FRP pools)
  will be applied with frp3-s12 as the incumbent. Record a note or amendment that their operating
  characteristics are assumed to carry over.
* **G4 — template amendment.** Raise `N_MAX_CAP` (300) and the final compute cap to the §5 cap in
  force for this study only.
* **G5 — budget.**
  * R-only (≈ $20–22 in total) or R4 + B4 (needs a top-up of at least $10).
  * The strict cap: 600, or 1300 with a top-up of at least $15.
  * Balance-delta hard stops: $14 to the Phase R decision (R-only) or $20 (with B4).

**Steps:**

1. **Branch.** Create `frp-v4` from `frp-v3-phaser-rp` (the FRP-v3 package plus its RunPod Phase R
   adapter; FRP code is not on main). Merge `main`. Commit the pre-registration README (§4–§6, G1–G5
   outcomes) **before** any v4 code.
2. **Package.** Copy `research/frp_v3_20261005/` to `research/frp_v4_20261007/`:
   * `spec.py`:
     * step 0 = frp3-s12;
     * `ARMS = ("R4",)`, plus `"B4"` if funded;
     * seeds 20–24;
     * new domains;
     * incumbent = frp3-s12 + v8;
     * champion reference cell;
   * configs for the arms;
   * F1 against frp3-s12 + v8;
   * B4 clip and capacity tests;
   * namespaces as in §4;
   * analysis clauses (1)–(7) with §5 sizing;
   * ported tests; run the full suite single-process with the real exit code on a pod or when the
     Mac is back on AC.
3. **Pod backend** (code only). The v3 adapter targets serverless. Add a pod runner:
   * bootstrap clones the pinned `frp-v4` commit and builds the venv;
   * it verifies checkpoint sha256s from the private volume (uploads allow-listed by sha256:
     frp3-s12, the four pool checkpoints, champion);
   * per-pod job lists; create-only outputs on the volume;
   * balance-delta hard stop; every pod deleted at job end (`runpod-pods` skill: dry run first,
     `--confirm` only after approval).
4. **Review.** Independent adversarial review of the package and README, then fixes, then
   re-review, then commit, then owner ratification. Commit nothing after ratification.
5. **Run (RunPod only):**

   ```
   # read-only first
   python3 ~/.claude/skills/runpod/scripts/rp.py account
   python3 ~/.claude/skills/runpod/scripts/rp.py price-cpu --vcpu 32        # cpu3c / cpu5c
   # stock poll: every ~30 min, dry-run then (approved) --confirm one cpu3c 32-vCPU pod in EU-RO-1
   # (the volume's DC); after 4 failed polls (~2 h) fall back to serverless (frp-v3-phaser-rp
   # adapter, 10 x 32 vCPU) for the parallel steps (Phase R, LH-1); training needs pods
   # (long-lived learner) -- if pods never come back, pause and report instead of forcing serverless.
   # pod A: step-0 length-aware re-analysis of death-census-frp3-20261006 windows (~$0.3)
   # namespaces: register campaign entry frp_v4, run the disjointness preflight
   # pod A: fidelity f2 f6 f4 f5 f3 f1 hazard + verdict (exit 0 required; ~3-4 h)
   # pods A-B: train_driver R4 seeds 20-24 (4 + 1 runs; ~2-2.5 h)   [+ B4 on pods C-D if funded]
   # pods A-C: Phase R tier 1 shards (incumbent + R4@60k + champion reference; ~1 h), merge, decide
   # hard stop: delete all pods and stop if balance drops by > $14 (R-only) before the decision
   ```
6. **Close.** Write the result doc and campaign entry `frp_v4`. On GO-R: LH-1 (pod) → strict (pods,
   G1/G4) → serving (Mac, G2).

**Time to a Phase R decision:**
* about 1.5 dev-days of build and review, including the pod backend;
* then about 7–8 h of RunPod wall time plus stock waits;
* then about 1 h of analysis.

**Money:** ≈ $11–13 (R-only) to the decision; ≈ $20–22 through strict. **Mac compute: none.**

## 8. What changed in revision 2

* B4 cap 16 → 10, to stay inside the TD clip. B4 is now descriptive and conditional.
* R4 is the only decision arm, so there is no Bonferroni correction.
* The decision rule has a winner's-curse-aware MDE, the correct SD base, a budget cap fixed
  before Phase R, a KILL on an upper bound, a default PARTIAL action, and a cumulative champion
  guard.
* PNR/closure claims were withdrawn.
* Amendments G1–G5 were added.
* P(promotion) was revised to ≤ 0.1.
* Budget re-derived for cheap pods: R-only ≈ $20–22 vs the $26.95 balance.
* The median self-death length is corrected to 1068.5.
* The census smoke domain is added to the exclusions.
* The H10000 cost ratio is corrected to 1.5×.
* The FRP-v2-slope and Phase R hazard-ratio evidence are qualified.

## 9. Adversarial review (independent, read-only, 2026-10-06)

**Verdict on revision 1: NO-GO as drafted; GO-with-fixes after B1–B4.**

* 24 numbers were spot-checked; 23 matched. The miss was the median self-death length, 1087 vs
  1068.5.
* The reviewer judged O1 still the cheapest informative step. They advised running R before
  committing to B, plus a length-aware re-analysis.

**Blockers:**

| ID | Finding | Resolution |
|---|---|---|
| B1 | Cap 16 exceeds the ±100 TD clip | cap 10 + clamped-target test |
| B2 | B cannot move H5000 (0/44 early self deaths at L ≥ 1200; early self deaths rose 31 → 44) | B4 is descriptive / MI10 only; R4 decides; early deaths reported |
| B3 | Strict cap above the template's `N_MAX_CAP` 300 | amendment G4, before Phase R |
| B4 | Budget had no slack; Mac still needed; top-up after seeing the effect | R-only default ≈ $20–22; cap fixed pre-Phase R; G1/G2/G5 |

**Should-fix (all addressed in §4–§7):**

| ID | Finding |
|---|---|
| S1 | Wrong SD base for N_max |
| S2 | The effective threshold is about +22–31, not +20; P(promote) was optimistic |
| S3 | KILL rested on point estimates; PARTIAL had no default action |
| S4 | Winner's curse |
| S5 | Hazard-ratio evidence overstated |
| S6 | PNR/closure splits are a 160-cap artifact (withdrawn; step-0 re-analysis) |
| S7 | Cumulative survival drift (champion reference guard) |
| S8 | Champion-calibrated screens (G3) |
| S9 | Census CIs not clustered (caveat added to the census doc) |

**Nits:** N1–N5 fixed.

**Second review:** not run. The fixes are documented here for the pre-registration review in §7,
step 4.
