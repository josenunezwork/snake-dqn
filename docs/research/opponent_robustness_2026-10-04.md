# Opponent robustness: does v8 keep its edge when the opponents also run v8? (2026-10-04)

**Tier-1, non-authoritative probe.** There is no decision rule and this is not gate evidence. All intervals are 90% two-sided t-intervals over paired worlds.

## Answer

- **Both vetoes keep a huge lead over the bare champion.** Pooled over the frozen and mixed mixes (the ones with checkpoint opponents to wrap), the mass-integral gaps are:
  - with opponents as rostered: V8 − CH = +262 [221, 302] and V7 − CH = +253 [216, 290];
  - with opponents running v8: V8 − CH = +218 [177, 259] and V7 − CH = +199 [160, 238].

  The bare champion dies in every episode in both configurations, with a survival fraction of about 0.27.
- **Smarter opponents cost both vetoed heroes some mass, and v7 more than v8.** Pooled over frozen and mixed, the per-arm change (opponents running v8 minus opponents as rostered) is:

  | arm | mass_integral change | survival change |
  |---|---|---|
  | V8 | −43 [−95, +9] | −0.06 [−0.15, +0.03] |
  | V7 | −53 [−108, +3] | −0.09 [−0.19, +0.00] |
  | CH | +1 [−16, +19] | +0.01 [−0.06, +0.07] |

  The loss is concentrated in the **frozen** mix, where all 5 opponents are wrapped:
  - V7 loses −119 [−191, −48] mass and −0.21 survival (both significant);
  - V8 loses −50 [−119, +19] (not significant).
- **Kills collapse in frozen once opponents run v8:** V8 drops from 3.1 to 0.2 kills per episode and V7 from 3.1 to 0.2. Opponents that avoid the hero's body stop feeding it corpses.
- **The V8 − V7 gap does not shrink; if anything it grows** (all within noise):

  | V8 − V7 mass_integral | opponents as rostered | opponents run v8 |
  |---|---|---|
  | frozen + mixed pooled | +9 [−28, +46] | +19 [−24, +63] |
  | frozen | −2.5 [−48, +43] | +67 [−6, +140] |
  | mixed | +21 [−39, +81] | −29 [−80, +22] |

  The difference-in-differences of V8 − V7, pooled over frozen and mixed, is +10 [−53, +73]:
  - frozen +70 [−26, +165];
  - mixed −50 [−138, +39].

  This 20-world-per-mix probe cannot resolve a V8 − V7 difference of the size the earlier v8 screen found (+20 at 60 worlds per mix).
- **The V8 − CH and V7 − CH gaps narrow by about 44–54 mass.** The difference-in-differences pooled over frozen and mixed is:
  - V8 − CH: −44 [−101, +13];
  - V7 − CH: −54 [−110, +2].

  The narrowing comes from the vetoed heroes losing mass, not from the champion gaining any.

**Bottom line:**
- v8's edge over the bare champion survives smarter opponents almost intact: about 83% of the gap remains (+218 vs +262).
- v8 holds up at least as well as v7, and in the all-checkpoint frozen mix clearly better: −50 vs −119 mass.
- Nothing here suggests v8's advantage depends on weak opponents.

## Design

- **Wrappers** (`research/kill_robust_20261003/opp_robust.py`):
  - `opp-robust-base-v1`: opponents as rostered;
  - `opp-robust-oppv8-v1`: every checkpoint opponent (an `AISnake`) also runs `free-space-veto/v8-space-and-head(lambda=8)` on its own greedy Q-values. The vetoes are installed on the live roster objects before frame 1 and persist across respawns. Scripted opponents are untouched.
- **Hero arms** (identical in both configurations):
  - `CH`: the bare champion. In the second configuration it carries a pass-through hook that returns the greedy action unchanged.
  - `V7`: the champion with v7 (lambda 4), using the v8 screen's arm-A installer.
  - `V8`: the champion with v8 (lambda 8), using the v8 screen's arm-B installer.
- **Setup:** live engine, H5000, `promotion-v2-watch-rect`, strict balanced rosters. Worlds come from the fresh domain `opponent-robustness-20261003-v1`, disjoint from all earlier seed banks (`research/kill_robust_20261003/jobs/seed_disjointness.json`).
- **World counts:**
  - opponents as rostered: 20 worlds × 3 mixes;
  - opponents running v8: 20 worlds × frozen and mixed, plus 4 scripted worlds as a control.
- **Roster composition:** in the frozen mix all 5 opponents are checkpoints; in the mixed mix 3 of 5 are; in the scripted mix none are.
- **Opponent veto activity:** the opponents' v8 vetoes fired on about 1.1% of their decisions (for example, 6,127 vetoes in 500,000 frozen decisions in the V8 arm).
- **Not run: a denser-arena configuration.** Arena size and `num_snakes: 6` are pinned by the deployment config sha256 and the promotion-v2 profile digest that the fan-out executor verifies, and the roster width is fixed at 5. Changing either would mean altering a pinned profile.

## Results (mean per episode)

| config | arm | frozen mass / survival / kills | mixed mass / survival / kills | scripted mass / survival / kills |
|---|---|---|---|---|
| as rostered | CH | 48.0 / 0.29 / 0.6 | 35.3 / 0.24 / 0.9 | 61.5 / 0.29 / 3.8 |
| as rostered | V7 | 284.6 / 0.80 / 3.1 | 303.9 / 0.83 / 5.5 | 322.9 / 0.79 / 21.4 |
| as rostered | V8 | 282.0 / 0.78 / 3.1 | 324.6 / 0.87 / 5.8 | 283.5 / 0.74 / 19.8 |
| opponents run v8 | CH | 25.8 / 0.22 / 0.1 | 60.4 / 0.33 / 1.1 | (control, n = 4) |
| opponents run v8 | V7 | 165.4 / 0.58 / 0.2 | 318.1 / 0.85 / 4.0 | (control) |
| opponents run v8 | V8 | 232.3 / 0.72 / 0.2 | 289.2 / 0.81 / 3.6 | (control) |

With opponents as rostered, pooled over all 3 mixes:
- V8 − V7 = −7 [−35, +21];
- V8 − CH = +249 [211, 286].

In the scripted mix, V8 − V7 = −39 [−82, +3].

## Scripted control and cross-platform comparability

**Platforms:**
- **Runs.** The study combines two runs, merged with `runner.py merge` under the per-world rule: 312 records, 104 units, `superseded_divergent` empty.
  1. An old pod run (`runpod-20261003T231559Z`): 111 records, all with opponents as rostered (frozen, plus 17 of the 20 scripted worlds). It ran on EPYC 9355 pods with no numerics environment variables, and stopped at its wall cap.
  2. A serverless resume (`sls-resume-20261004`): 201 records. It ran on EPYC 7352, 7402P and 9254 with `MKL_CBWR=COMPATIBLE`, `ATEN_CPU_CAPABILITY=avx2` and 2 threads.
- **Within-config pairs are same-platform.** Each unit (wrapper × mix × world) ran all its arms on one platform, so V8 − V7, V8 − CH and V7 − CH within one configuration never mix platforms.
- **Between-config pairs are mostly cross-platform.** The two configurations of a world are different units. Pairs that cross platforms:
  - frozen: 20 of 20;
  - mixed: 10 of 20;
  - scripted control: 4 of 4.

  The difference-in-differences and the per-arm changes for those worlds compare the old no-environment EPYC 9355 pods with the serverless CBWR workers.

**Evidence that these comparisons are sound:**
1. **Scripted control: 12 of 12 records identical** across the two configurations (mass_integral, kills, deaths, survival, max_mass), and all 12 pairs are cross-platform (EPYC 9355 without env vs serverless with CBWR). Wrapping cannot touch scripted opponents, so this shows:
   - the opponent hook does not leak into play;
   - the hero network plus the v7/v8 vetoes reproduce bit-for-bit across these platforms over 5,000 frames.
2. **Mixed-mix split.** The mixed difference-in-differences splits into 10 cross-platform and 10 same-platform worlds:

   | | cross-platform | same-platform |
   |---|---|---|
   | V8 − V7 | −75 [−224, 73] | −24 [−145, 96] |
   | V7 − CH | −38 [−194, 118] | +17 [−110, 142] |
   | V8 − CH | −113 [−201, −26] | −8 [−180, 165] |

   The V8 − V7 and V7 − CH intervals overlap heavily. For V8 − CH, the cross-platform subset is significantly negative while the same-platform subset is not; with 10 worlds each the gap is noise-dominated and does not prove a platform effect. So the split neither confirms nor rules one out.
3. **Earlier checks.** The runner's e2e test reproduced 9 of 9 Mac episodes identically on an EPYC pod. Experiment C's K vs V8 control was identical on 12 of 12 worlds on the pods.

**Remaining caveat.** The scripted control exercises only the hero's network. The frozen and mixed cross-platform pairs also run opponent networks under different numerics. Bit-equality there is inferred, not observed. A divergence would turn those pairs into near-independent worlds, which inflates variance rather than biasing the means.

## Run, provenance and spend

- **Job:** `kr-robust-d`, repo commit `9a41a6b`, 312 episodes.
- **Analysis:** `analyze robust --job research/kill_robust_20261003/jobs/kr-robust-d.json --require-complete`, giving 104 of 104 units, 0 missing and 0 incomplete.
- **Location:** merged records and the summary are in `snake-dqn-artifacts/runpod-fanout/kr-robust-d/merged-20261004/`. `robust_summary.json` has sha256 `0029d385…a5fe`. Analyzing the two run dirs and analyzing the merged tree give identical results.
- **Spend:**
  - pod run: $0.390 account balance delta (runner estimate $0.126);
  - serverless resume: ledger upper bound $1.05 (runner estimate $0.78).

  The serverless window's account-wide balance delta was $5.43, which includes other activity on the account in that window. Final billing settles through the ledger.
- **Cleanup:** no kr-robust-d pods or endpoints remain.
