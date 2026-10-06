# Next lever after the frp3-s12 release — decision memo (2026-10-06)

**Status:** decision memo and pre-registration *draft*. Nothing has been trained and no RunPod
money has been spent. The decision rule in §6 becomes binding only when it is copied, unchanged, into the
study's pre-registration README and committed before any code for that study.
**Incumbent:** served frp3-s12 (`eec144bf…`) + v8 (λ=8), released 2026-10-06 (main `1cec648`).
**Inputs:** the paired H10000 death census of today (`docs/research/death_census_frp3_2026-10-06.md`,
branch `census-frp3`, merged here); FRP-v2 Phase 1/2, FRP-v3 Phase R, LH-1 and the strict and
serving records (campaign ledger entries `training_bet_frp_v2`, `frp_v3`, `long_horizon_endpoint`);
the v8 census, vision-vs-prediction, the oracle-rescue STOP and memo A
(`snake-dqn-artifacts/decision_memo_training_bet_and_LH1_2026-10-04.json`, design 2).

## 1. What the census says

| Finding | Number | Source |
|---|---|---|
| frp3 beats the champion on mass but **not on survival to 5000** | MI5 +49.8 [+12.6, +87.1]; MI10 +86.2 [+17, +155]; alive@5000 0.653 vs 0.653; alive@10000 0.243 vs 0.201 | census, 144 paired episodes |
| The gain is **growth efficiency** | boost fraction 0.079 → 0.018; mass burned while alive 131 → 30; net growth per 1000 alive frames +22%; survivor late growth 0.123 → 0.163 per frame | census |
| Non-self deaths were mostly removed | enemy_body 21 → 9, head-on 2 → 0, wall 3 → 0 | census |
| **What is left: big-body self-enclosure** | 100 of 109 deaths are self deaths (92%); median length at death 1087; hazard 0.21 per 1000 frames at mass 1000–1500, vs 0.04 under 300 | census |
| The veto is passive at every death | 109/109 deaths are in v8 `no_spacious`; median streak 32 decisions; 1/100 self deaths had a rescuing alternative at the fatal frame | census (agrees with oracle-rescue STOP) |
| The trap closes after the hero's last open move | 73/79 exact count-only walks show the taken move still escaped at the PNR; 29/73 closed by opponents, 44 "threshold" cases (area exactly at the 160-capped `need`) | census closure check |
| Remaining headroom is self deaths | MI10 +268 (hold) to +426 (grow) if all self deaths were removed; enemy_body only +19 to +44 | census headroom |
| Survivors do not plateau | median mass 985 at 5000, 1797 at 10000, still growing linearly | census |

**Summary.** FRP-v3 already took the growth lever (boost discipline) and most of the
enemy/collision lever. The only large target left is the **big-body self-death hazard**, a
policy-level problem that serving-time rescue cannot reach (oracle-rescue STOP; v9 NOT_ADVANCED).
That rules out any next step that does not change big-body behaviour.

## 2. Options compared

**Platform rule (user, 2026-10-06):** the Mac is going off AC power, so **no further Mac compute**.
All compute for the recommended option is planned on RunPod: cheap CPU pods first, with stock polled
about every 30 min; serverless only if cheap pods stay unavailable. The ≥ 4× per-step rule assumed a
Mac baseline. With the Mac unavailable it no longer decides the platform; the Mac-hour figures below
are kept only to compare effort. Balance $26.95–26.96 (read-only checks 2026-10-06). Read-only
price check: cpu3c 32 vCPU / 64 GB in EU-RO-1 at $0.96/h ($0.03 per vCPU-hour); cpu5c $1.12/h.
Cloud cores are about 3.6× slower than an M5 Pro core (measured).
"Gain" means the H5000 mass integral against **frp3-s12 + v8** (the new incumbent) unless marked
MI10.

### O1. FRP-v4: a second fine-tune round warm-started from frp3-s12 (two arms) — **recommended**

* **What.** Reuse the FRP-v3 machinery (branch `frp-v3` / `frp-v3-phaser-rp`; it is **not on main**)
  with frp3-s12 as step 0 (already at the 0.25 head/reward scale, so no rescale). The roster is
  `mix_sampled` (it mirrors the gate mixes), v8 + route filter in the loop, LR 1e-4, 60k more
  updates per run, 5 fresh seeds.
  * **Arm R ("dose"):** the identical recipe, continued.
  * **Arm B ("big-body"):** the same plus two config-only changes aimed at the census's failure
    mode: death-length cap 8 → 16, and training episode horizon 10000 → 20000.
    * **Cap.** At cap 8 the death penalty stops growing at length 1200. The median self-death
      length is now 1087; 38% of self deaths are at L >= 1200 and 55% at L >= 1000, so the
      reward under-prices exactly the deaths the metric is losing.
    * **Horizon.** H20000 gives the ~24% of episodes alive at 10000 another up-to-10000 frames at
      mass 1500+, where frp3 has only 83k frames in the census.
* **Evidence for a gain.**
  * FRP-v2 arm M had **not saturated at 60k**: Phase 1 slope +11.2 per 10k updates, LB90 +7.7.
  * FRP-v3 never measured its 30k→60k change (tier 2 skipped).
  * FRP-v3 Phase R showed training lowers the big-body hazard (MH ratio 0.81 [0.71, 0.93] at
    mass ≥ 300). LH-1 for seed 12 alone was flat (0.97 [0.74, 1.27]), and the census agrees
    (1000–1500 band 0.211 vs 0.266; 300–500 worse).
* **Expected gain** (stated as priors, not promises):
  * R: H5000 +10 to +35, MI10 +20 to +60.
  * B: H5000 +10 to +30, MI10 +40 to +90. If B cuts the big-body hazard by a further 20%, it
    recovers about 20% of the +268..+426 MI10 headroom.
  * P(at least one arm reaches GO-R) ≈ 0.45. P(strict pass on the first gate | GO-R) ≈ 0.5,
    driven by detectability (see the risk below).
* **Cost.**
  * Build: about 1 dev-day (fork the v3 package, new spec, step 0 = frp3-s12, arm B config,
    tests).
  * All on cheap RunPod CPU pods (cpu3c, $0.03/vCPU-h); estimates use the 3.6× per-core slowdown.
  * Fidelity: about 1.5 h on the Mac, so about 3–4 h on one 32-vCPU pod; **~$3–4**.
    * F1/F4 compare SIMD/live records against the frp3-s12 + v8 reference. On a pod, that
      reference must be regenerated on the pod itself (same platform), not taken from Mac
      artifacts.
  * Training: 10 runs. On the Mac a run takes 30–40 min (FRP-v3 measured 1769–1849 s) using
    ~7 threads.
    * On pods: one run per 8-vCPU share, so 4 runs on each of three 32-vCPU pods in parallel.
    * About 2–2.5 h wall; ~3 pods × $0.96 × 2.5 h ≈ **~$7**.
  * Phase R: about 1440 nested H10000 episodes plus controls (incumbent + R@60k + B@60k on
    5 × 32 worlds × 3 mixes).
    * About 40 Mac-slot-s per episode × 3.6 ≈ 58 cloud slot-hours ≈ 115 vCPU-h.
    * Four 32-vCPU pods: about 1 h wall plus setup; **~$4–5**.
    * For reference, FRP-v3 Phase R on serverless (about 980 episodes) cost about $1.7–3.7.
  * LH-1: 12,024 Mac slot-s × 3.6 ≈ 24 vCPU-h; one pod, about 45–60 min; **~$1**.
  * Strict: see risk; **≤ ~$11** under the §5 cap.
  * Serving qualification: about 0.5 h. Governance says it stays on the Mac (the real serving
    platform), so **it waits for the Mac to be back on AC**, or needs an explicit governance
    decision.
  * Pod overheads: image/venv setup and transfer, about 10–15 min per pod (~$0.25 each). The
    uploads are the frp3-s12 + pool checkpoints and code, private volume only, allow-listed by
    sha256; they need user approval of this plan.
* **Risk.**
  * **Detectability.** A second-round gain of +20–35 against frp3 is below the last strict MDE of
    65 at N_max 275. The census paired H5000 SD is 228, and between-checkpoint SDs are 187–277.
  * The sequential gate needs N_max ≈ 275 × (65 / MDE)² per mix: about 1300 for MDE 30, about
    1860 for MDE 25. It must run on RunPod under the strict-on-RunPod amendment.
    * The amendment's Mac↔RunPod byte-identity pre-check needs the Mac for a few minutes of
      replay. With the Mac off, it waits for AC, or needs a governance decision (e.g. accept
      FRP-v3's 18/18 Mac↔RunPod prefix identity as the platform evidence).
  * Strict cost on cheap pods:
    * One H5000 strict episode costs about 33 Mac-slot-s × 3.6 ≈ 2 min of cloud slot time,
      about $0.002.
    * 900 worlds/mix × 3 mixes × 2 arms = 5400 episodes, about $11.
    * 1300/mix comes to about $16.
  * Budget, total $26.95:
    * Phase-R decision (fidelity + training + Phase R + overheads): about $15–17.
    * LH-1: about $1.
    * Strict: at most about $9–11 left.
    * So the feasibility cap in §5 is **N_max ≤ 900 per mix**, or a balance top-up decided at
      GO-R.
  * The frp3 gate skipped RunPod because the runner's worst-case reservation exceeded the
    balance. Pods bill by the hour, not by reservation, so the strict runner needs a pod backend
    or a reservation equal to the §5 cap. Early stopping usually ends the run well before
    N_max.
  * The decision rule (§6) therefore has a **gate-feasibility clause**: only a GO-R whose
    measured effect and SD put N_max within budget goes to a gate.
  * Arm B changes two knobs. It is a package: the attribution between them is not identified,
    and promotion does not need it. R is the control for "more of the same".
* **Governance path.** Pre-registration README (this rule) → disjointness and campaign
  registration → fidelity F1–F6 + hazard (RunPod pod) → train 5 seeds × 2 arms (RunPod pods) →
  Phase R (RunPod pods, Tier-1) → LH-1 screen of the selected candidate vs frp3-s12+v8 (RunPod
  pod) → strict sequential gate, survival band v2 (RunPod under the amendment; the identity
  pre-check needs the Mac or a governance decision) → Mac web serving qualification (waits for
  the Mac) → checkpoint-swap release (veto stays v8).

### O2. v8x cross-speed-mode re-rank fix

* **Evidence:** oracle-rescue `open_entry`, 9/180 decisive deaths, pooled about +6 (champion
  era). The census cuts its reach further: boost-fatal-choice self deaths fell from 13 to 7
  (champion → frp3), and frp3 boosts 77% less.
* **Expected gain:** about +3 to +6, below any detectable effect.
* **Cost:** about 1 day build, plus a veto change. That means requalifying the served veto,
  which muddles a checkpoint-swap gate.
* **Verdict:** do not run it alone and do not bundle it into the FRP-v4 gate (that would confound
  attribution and add a serving-veto change). Revisit only together with a future veto revision.
  No code exists on any branch.

### O3. H10000 / long-horizon focus (template v3 nested-horizon strict, mode L)

* It is not a policy lever. It is a gate endpoint.
* **Power check from the census:** Δ/SD is 49.8/228 = 0.22 at H5000 and 86.2/424 = 0.20 at
  H10000, and an H10000 world costs about 2× an H5000 world. Making MI10 primary buys no power
  per CPU-hour.
* **Verdict:** keep H5000 primary. Keep LH-1 as the mandatory long-horizon screen. Report MI10
  and the big-body hazard ratio as pre-registered secondaries in FRP-v4 Phase R. Template v3 is
  approved but unbuilt, and does not need to be built for this lever.

### O4. Representation widening 61 → 70-D (memo A, "big-body sight")

* **What:** 9 features — log size, uncapped log component area per action, tail-exposure
  escape per action, tail position — zero-column warm start, a dose-matched 61-D control,
  600k frames.
* **For:**
  * The census strengthens the premise. Deaths happen at length ~1000 while the free-space
    features and v8's `need` saturate at 160.
  * 44/73 exact traps are threshold cases at that cap.
* **Against:**
  * vision-vs-prediction rated capped inputs a minor cause (~75% confidence).
  * The trap closes after the last open move in 73/79 cases, so it is prediction, not
    perception.
  * Memo A's own estimate is H5000 +5..+18, MI10 +25..+60, P(promotion) ≈ 5%.
  * Cost: about 35–40 h Mac-equivalent (now RunPod pods only, roughly $15–25) plus 3–4 dev-days.
* **Verdict:** this is the fallback if FRP-v4 shows training is saturated (the KILL branch of §6).
  It is also the right home for any future length-aware v8 `need`.

### O5. Distil the veto into the policy

* **Evidence against:**
  * v8 changes 1.9 per 1000 decisions under frp3 (2.7 under the champion).
  * It is passive (`no_spacious`) at 109/109 deaths.
  * The 2026-10-03 feasibility analysis found aliasing (v8 sees information the 61-D input
    lacks) and a best case of about 0.
  * The campaign do-not list says "distil v8".
* **Expected gain:** about 0.
* **Verdict:** rejected.

### O6. Opponent-pool variants (frp3-s12 self-play, harder scripted opponents)

* **Evidence against:**
  * enemy_body deaths are 9/144 episodes, worth MI10 headroom +19..+44.
  * The gate's frozen mix still uses the old four-checkpoint pool, so training against frp3-s12
    would move the training distribution away from what is evaluated.
  * FRP-v3's ~+24 point gain over FRP-v2 (different seeds and worlds, so not a paired contrast) came with **mirroring** the gate roster.
  * The 40% of enclosures closed by opponents are already experienced under the mirrored roster.
* **Verdict:** not now. Revisit if the gate pool is ever refreshed.

### Ranking

| Option | Expected H5000 gain vs frp3 | MI10 | Mac h | RunPod $ | P(promote) | Risk |
|---|---|---|---|---|---|---|
| **O1 FRP-v4 (R + B)** | +10..+35 | +20..+90 | (0 Mac; ~14–17 Mac-equivalent) | ~$15–17 to Phase R decision; ≤ ~$11 strict | ~0.2 | detectability; budget |
| O4 70-D | +5..+18 | +25..+60 | ~35–40 + 3–4 dev-days | 0 | ~0.05 | build + fidelity |
| O2 v8x | +3..+6 | small | ~8 | 0 | ~0 (undetectable) | veto requalification |
| O3 H10000 endpoint | 0 (endpoint) | — | build ~1 day | 0 | — | no power gain |
| O5 distil | ~0 | ~0 | ~4 | 0 | ~0 | aliasing |
| O6 self-play / harder scripted | ≤ +5 | ≤ +44 headroom | ~14 | ~$5 | low | eval-pool shift |

## 3. Recommendation

**Run FRP-v4 (O1), arms R and B.** It is the only option that:

* acts on the census's 92% failure mode with the lever that has worked twice (+41, then +65,
  with strict +60..+91 per mix);
* costs one dev-day of build;
* answers the open saturation question as a by-product (R vs frp3, and the 30k → 60k curves).

If it is KILLed, the next lever is O4 (70-D), with the dose result as its control baseline.

## 4. Design details (to copy into the pre-registration)

* **Step 0:** `saved_snakes/frp3_m3_s12_u60000_20261005.pth` (sha256 `eec144bf…3723`), read in
  place.
  * F1 must show the step-0 SIMD records equal served frp3-s12 + v8 records.
  * F2 must show a 0-update round trip is identical.
  * No head rescale: the checkpoint is already at Q_champion-scale / 4 lineage. Fresh Adam,
    weights-only.
* **Arms:**
  * `R4` = `configs/arm_M3.yaml` unchanged.
  * `B4` = `arm_M3.yaml` with `death_length_cap: 16` and actor `horizon: 20000`. The training
    profile digest is new and pinned at build; evaluation stays nested H10000 on the pinned LH-1
    profile `c882e07f…`.
* **Seeds and dose:**
  * Seeds 20–24, run seeds `2026100620 + k`. Order R4/B4 interleaved per seed.
  * 60,000 updates per run; marks 30,000 (descriptive) and 60,000 (primary).
* **Namespaces:** fresh `apex-frp-v4-{train,hazard,fidelity,eval,smoke}-v1`, registered in the
  campaign ledger before any world. They are checked fail-closed against every earlier bank,
  including FRP-v3's banks and streams, LH-1 frp3, the frp3 strict and serving lanes, and today's
  census domain `apex-frp3-census-v1`.
* **Phase R:**
  * Incumbent frp3-s12 + v8 plays every (world, mix) once.
  * Each candidate cell plays its own seed's 32 fresh worlds × 3 mixes, nested H10000 with exact
    H5000 prefix controls.
  * Tier 1 = incumbent + R4@60k + B4@60k. Tier 2 = the @30k cells.
  * Estimators as FRP-v3 (DerSimonian–Laird + Hartung–Knapp over seeds, one-sided 90% bounds).
* **Reported, not decided on:**
  * MH big-body hazard ratio at mass ≥ 300 and ≥ 1000, by window.
  * Boost fraction, growth per alive frame, cause shares, paired SDs per mix.
  * 30k→60k change.

## 5. Gate sizing used by the feasibility clause

`N_max(MDE) = 275 × (65 / MDE)² × (SD_measured / 228)²` per mix (the frp3 strict design scaled by
the effect and by Phase R's measured paired SD of the selected cell).

* Feasible = N_max ≤ 900 per mix: 5400 H5000 strict episodes, about $11 on cheap cpu3c pods at
  about $0.002 per episode. That is what is left of the $26.95 balance after the
  Phase-R-decision stage (about $15–17) and LH-1 (about $1). A balance top-up decided at GO-R
  may raise the cap; the rule records the cap in force at GO-R.
* For the MDE, use 0.8 × the selected cell's shrunk effect: the pooled HK mean, not the selected
  seed's own estimate.

## 6. Pre-registered decision rule (DRAFT)

```
Per arm A in {R4, B4} (cell A@60000 vs frp3-s12 + v8(8), paired by (seed, mix, world)):
GO-R(A) iff ALL:
 (1) pooled H5000 delta >= +20 with HK one-sided 95% lower bound > 0
     (95%, not 90%: two arms, Bonferroni);
 (2) scripted H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
 (3) frozen and mixed survival delta >= -0.03;
 (4) >= 4 of 5 seeds with positive pooled H5000 delta;
 (5) all H5000-prefix identity controls pass AND pooled MI10 delta point >= +20;
 (6) gate feasibility: N_max(0.8 x pooled delta, measured SD) <= 900 per mix (section 5;
     the cap in force at GO-R, 900 unless the balance is topped up first).
Arm choice if both GO-R: the higher pooled H5000 HK lower bound (tie -> R4, the simpler change).
Candidate: within the chosen arm, the seed whose @60000 cell has the highest one-sided 90% lower
bound of its own H5000 effect (ties -> lowest seed).
GO-R_UNGATEABLE(A) iff (1)-(5) pass and (6) fails: no strict gate; report it; the owner decides
(e.g. pool a second seed or wait for a bigger lever).
KILL-v4 iff BOTH arms have pooled H5000 delta < +8 AND pooled MI10 delta < +15:
 training on this recipe has saturated -> next lever = memo A (70-D) with R4 as the dose control.
Otherwise PARTIAL (list failed clauses; owner decides).
INCOMPLETE / INVALID_ANALYSIS as in FRP-v3 (not scientific outcomes).
Descriptive only: big-body MH hazard ratio (mass >= 1000) per arm; B4 vs R4 contrast.
```

**Downstream (unchanged governance):**

1. A GO-R candidate goes to the LH-1 screen against frp3-s12+v8. The LH-1 rules are frozen as
   ratified on 2026-10-05: C1 H5000 prefix UB < 0 BLOCK; C3 binding at mass ≥ 300.
2. Then the strict sequential gate, sized by §5, with survival band v2 (`pooled_ni_continue`
   option 1). The platform is pre-registered as RunPod cheap pods. The identity pre-check needs
   the Mac on AC, or a recorded governance decision.
3. Then Mac serving qualification, when the Mac is back on AC.
4. Release is a checkpoint swap (`SNAKE_SERVE_CHECKPOINT` registry entry plus the strict pin);
   rollback is `SNAKE_SERVE_CHECKPOINT=frp3-s12`.

## 7. Build and launch plan (not started)

1. **Branch.** Create `frp-v4` from `frp-v3-phaser-rp`, which carries the FRP-v3 package plus the
   RunPod Phase R adapter. Merge `main` (served registry, band v2, census) and resolve conflicts.
   Commit the pre-registration README (§4 + §6) **before** any v4 code.
2. **Package.** Copy `research/frp_v3_20261005/` to `research/frp_v4_20261007/`, then:
   * `spec.py`:
     * step 0 = frp3-s12 (sha `eec144bf…`), no rescale;
     * `ARMS = ("R4", "B4")` with per-arm cap and horizon;
     * `SEEDS = (20, …, 24)`;
     * new domains;
     * incumbent = frp3-s12 + v8;
     * tiers as in §4.
   * `configs/arm_R4.yaml` (equal to `arm_M3.yaml`, test-pinned) and `configs/arm_B4.yaml`.
   * F1 compares against frp3-s12 + v8. Add a test that B4's death formula is
     `-12 × (1 + 3 min(L/150, 16))` in situ.
   * `namespaces.py`: add FRP-v3's training-exclusion file, the frp3 strict/serving/LH-1 roots and
     `apex-frp3-census-v1`.
   * The analysis gains clauses (1)–(6) and the Bonferroni bound.
   * Port and adapt `tests/test_frp_v3*.py`. Run the full suite single-process
     (`./venv/bin/python -m pytest -q -p no:xdist`, real exit code).
3. **Review.** Independent adversarial review of the package. Fix, re-review, commit, then owner
   ratification (`ratify write …`). Commit nothing after ratification.
4. **Build a pod backend** (code only, no Mac compute).
   * The FRP-v3 RunPod adapter (`frp-v3-phaser-rp`) targets serverless. Add a pod runner: a
     bootstrap script that clones the pinned `frp-v4` commit, builds the venv from
     `requirements.txt` and verifies checkpoint sha256s from the private volume.
   * Each pod gets a per-pod job list: fidelity / train seeds / Phase R shards / LH-1.
   * Results are written create-only to the volume.
   * There is a hard stop by balance delta, and every pod is deleted at job end
     (`runpod-pods` skill: dry run by default, `--confirm` only after the user approves).
5. **Run on RunPod only** (user rule 2026-10-06), after the user approves the plan, the uploads
   and the spend:

   ```
   # 0. read-only: balance and cheap-pod stock
   python3 ~/.claude/skills/runpod/scripts/rp.py account
   python3 ~/.claude/skills/runpod/scripts/rp.py price-cpu --vcpu 32      # cpu3c/cpu5c
   # 1. stock poll: every ~30 min try (dry run, then --confirm) a cpu3c 32-vCPU pod in the
   #    volume's DC (EU-RO-1); after 4 polls (~2 h) without cheap stock, fall back to the
   #    existing serverless setup (sls-batch / frp-v3-phaser-rp adapter, 10 x 32 vCPU).
   # 2. namespaces: register the campaign entry, then run the disjointness preflight
   #    (light, can run on the first pod).
   # 3. pod A: fidelity f2 f6 f4 f5 f3 f1 hazard + verdict (exit 0 required, ~3-4 h, ~$3-4).
   # 4. pods A-C: train_driver, 4 runs per 32-vCPU pod (10 runs, ~2-2.5 h, ~$7).
   # 5. pods A-D: Phase R shards (tier 1 first, ~1 h, ~$4-5), merge, decision.
   # hard stop: abort and delete all pods if the balance falls below $26.95 - $17 = $9.95
   #            before the Phase-R decision.
   ```
5. **Close.** Merge Phase R and record the decision. Write the result doc and campaign entry
   `frp_v4`. If GO-R, continue with LH-1 → strict → serving per §6.

**Time to a Phase R decision:** about 1–1.5 dev-days of build and review (the pod backend
included), then about 7–8 h of RunPod wall (fidelity 3–4 h, training 2–2.5 h, Phase R about 1 h,
plus stock waits), plus about 1 h of analysis. **Money:** about $15–17 to the Phase R decision,
about $1 for LH-1 and at most about $11 for strict, about $26–28 in total. That is at or just
above the $26.95 balance, so the §5 cap or a top-up decides strict. **Mac compute: none.**

## 8. Adversarial review

See §9, appended after the independent review.
