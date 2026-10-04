# V8 reference bank: variance, skew and paired-delta structure for sizing sequential gates (Tier-1, 2026-10-04)

**Status: Tier-1, non-authoritative planning data.**
- This is not a gate, a screen decision or promotion evidence.
- **These are RunPod x86 records.** They are fine for planning; strict gates still run on
  one declared platform.

**Purpose.** Measure, on fresh worlds, the per-mix distribution of the released v8 hero's
H5000 mass integral and of paired v8 − v7 deltas: mean, SD, skew, kurtosis, ties and
cross-mix correlation. These numbers size future sequential strict gates
(`src/evaluation/sequential_gate.py`) and feed the amendment's pre-registered resampling
skew check.

**Headline:**
1. **Paired-delta SDs match the template's planning value.** The v8 − v7 SDs are 124
   (frozen), 141 (scripted) and 97 (mixed), in line with the SD of 140 assumed by the
   sequential template.
2. **Most worlds are exact ties.** v8 and v7 play identically on 56–63% of worlds.
3. **Mixes are uncorrelated.** Cross-mix correlation is about 0 (|r| ≤ 0.11).
4. **The skew check passes in all three mixes** at N_max = 243.
5. **N_max = 243 resolves an MDE of about 19–27 mass** (5–8% of v8's mean) at 80% power.
6. **The observed v8-over-v7 effect would need 82 / 553 / 216 worlds per mix.** A one-sided,
   rescue-only lever with the same mean would need 4–9 times fewer.

## Design

| Item | Value |
|---|---|
| Wrapper | `apex-veto-v8-refbank-v1` (SIMD engine, `vector61_forward="rowwise"`) |
| Arms | **B** = released v8, `free-space-veto/v8-space-and-head(lambda=8)`, reference lambda 4. **A** = v7, `v7-space-preference(lambda=4)`. Both use champion A5 as the hero. |
| Pairing | B and A play the same world: same seed, roster and mix. |
| Profile | `promotion-v2-watch-rect`, the pinned H5000 profile, unchanged |
| Worlds | 150 per mix on the fresh domain `apex-v8-reference-bank-20261003`, namespace `worlds`. Mixes share world seeds; strict balanced rosters. |
| Episodes | 900 = 150 × 3 mixes × 2 arms |
| Preflight | `research/v8_refbank_longh_20261003/preflight.py` found the domain disjoint from 84,267 earlier seeds. Those cover the v8 strict, screen, census and dev banks, the v9 dev and screen banks, growth ceiling, the serving banks and every earlier domain prefix. |
| Job | `v8refbank-a`, repo commit `5a62d3b`, built by `research/v8_refbank_longh_20261003/make_jobs.py` |

## Provenance and integrity

**Sources:**
- The old pod-runner run `v8refbank-a/runpod-20261004T002652Z` (139 records). It stopped at
  its wall cap. It enters through its resume base
  `rp-bank-long-jobs-v3/base-v8refbank-a-runpod-20261004T002652Z`: 138 records in 69
  complete world units.
- The serverless remainder `v8refbank-a-r1/sls-run1` (762 records, exit 0, no leftover
  endpoints).
- Both sit under `/Users/josenunez/Projects/ml/snake-dqn-artifacts/runpod-fanout/`.

**Checks passed:**
- **Intake** (`research.runpod_fanout.intake`, against the original job's `job.json`):
  exact coverage, 900/900 records and 450/450 world units. Every unit comes whole from one
  directory and one platform. The intake passed on the sources and again on the merged tree.
- **Merge:** `runner.py merge` produced `rp-bank-long-results/v8refbank-a-merged`, 900
  records, under the per-world platform rule.
- **Analysis:** `analyze refbank rp-bank-long-results/v8refbank-a-merged --job <base>/job.json`
  at commit `7634bc0` wrote `rp-bank-long-results/v8refbank-a-analysis-7634bc0/`. The output
  has `refbank_stats.json` and `deltas_<mix>.json`, the saved v8 − v7 deltas in world order.

**Platform composition.** Each world unit, both arms, ran on one platform. Different worlds
ran on different CPUs.

| Mix | EPYC 7352 (serverless, `MKL_CBWR=COMPATIBLE`) | EPYC 9254 (serverless) | EPYC 7713 (old pod runner, `MKL_CBWR` unset) |
|---|---:|---:|---:|
| frozen | 69 | 12 | 69 |
| scripted | 130 | 20 | 0 |
| mixed | 129 | 21 | 0 |

- **Paired deltas are always within one platform.**
- **Cross-mix statistics pair worlds across platforms.** Those are the cross-mix correlation
  and the pooled covariance. The shares of cross-platform pairs are frozen|mixed 91/150,
  frozen|scripted 90/150 and scripted|mixed 35/150.
- **Platform effects are not expected but were not tested here.** The SIMD engine was
  bit-identical across the Mac and an x86 pod in the runner's e2e test and in earlier x86
  checks. This job ran no cross-platform duplicates.

## Results

### Per-arm mass integral (H5000)

| Arm | Mix | n | Mean | SD | Skew | Excess kurtosis | p10 / median / p90 |
|---|---|---:|---:|---:|---:|---:|---|
| v8 (B) | frozen | 150 | 326.6 | 141.4 | −1.10 | −0.20 | 81 / 387 / 454 |
| v8 (B) | scripted | 150 | 330.2 | 173.2 | −0.68 | −1.02 | 46 / 417 / 504 |
| v8 (B) | mixed | 150 | 361.4 | 117.3 | −1.47 | +1.04 | 145 / 409 / 455 |
| v7 (A) | frozen | 150 | 285.7 | 152.6 | −0.61 | −1.16 | 36 / 364 / 441 |
| v7 (A) | scripted | 150 | 312.2 | 183.0 | −0.55 | −1.22 | 13 / 399 / 506 |
| v7 (A) | mixed | 150 | 341.6 | 133.0 | −1.16 | −0.02 | 111 / 401 / 454 |

- **The arm distributions are left-skewed and bimodal-ish:** survivors cluster near 400–500,
  and early deaths sit near 0.
- **v8's means match earlier v8 data.** Frozen / scripted / mixed are 327 / 330 / 361 here,
  against 312 / 351 / 350 in the v8 death census and 337 / 356 / 369 descriptively in the v8
  strict run.

### Paired v8 − v7 deltas (mass integral)

| Mix | Mean | SD | 95% CI (normal) | Skew | Excess kurtosis | Ties (delta = 0) | Non-tied n / mean / SD | Gains n / mean | Losses n / mean |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| frozen | **+40.9** | 123.6 | [21.2, 60.7] | +1.41 | 3.50 | 84 (**56.0%**) | 66 / +93.0 / 173.5 | 48 / +158.9 | 18 / −82.5 |
| scripted | **+18.0** | 141.2 | [−4.6, 40.6] | +0.47 | 5.11 | 91 (**60.7%**) | 59 / +45.7 / 223.5 | 38 / +162.7 | 21 / −166.2 |
| mixed | **+19.8** | 97.2 | [4.2, 35.3] | +1.16 | 5.32 | 95 (**63.3%**) | 55 / +53.9 / 155.5 | 37 / +125.2 | 18 / −92.6 |

**Pooled:** the equal-weight mean is +26.2. Its SE is 5.59 with the cross-mix covariance and
5.75 assuming independent mixes.

- **Ties are exact.** On 56–63% of worlds the two vetoes never choose differently, so the
  whole episode is identical. Every non-zero delta comes from the remaining 37–44%.
  - Deltas there are large and two-sided: the non-tied SD is 155–224.
  - The tails are heavy: excess kurtosis is 3.5–5.3.
- **Pairing reduces variance 2.8–3.3×** compared with unpaired arms. The arm correlation is
  r = 0.65 / 0.69 / 0.71.
- **Survival-fraction deltas:** +0.070 (frozen), +0.041 (scripted) and +0.035 (mixed).
  v8 also has fewer deaths overall (survival table below).

### Cross-mix correlation (worlds share seeds; rosters differ by mix)

| Pair | v8 mass r (Spearman) | v7 mass r (Spearman) | Delta r (Spearman) |
|---|---|---|---|
| frozen–mixed | 0.004 (−0.049) | 0.045 (0.043) | −0.005 (−0.025) |
| frozen–scripted | −0.046 (−0.082) | 0.035 (0.037) | 0.001 (0.000) |
| scripted–mixed | 0.049 (0.027) | 0.108 (0.096) | −0.085 (0.010) |

- **A shared world seed creates no common factor once the roster changes.** For planning,
  the three mixes behave as independent samples.
- **Pooling across mixes gains essentially no covariance correction:** SE 5.59 vs 5.75.
- The Bonferroni-across-mixes design of the sequential gate loses nothing to dependence
  here.

### Survival (H5000)

| Arm | Mix | Survived | Survival fraction mean (SD) | Death causes | Death frame p10 / median / p90 |
|---|---|---:|---|---|---|
| v8 | frozen | 96 / 150 (64%) | 0.850 (0.255) | self 44, enemy_body 7, wall 3 | 1,128 / 2,853 / 4,617 |
| v8 | scripted | 76 / 150 (51%) | 0.789 (0.290) | self 64, enemy_body 8, head_on 1, wall 1 | 897 / 3,128 / 4,534 |
| v8 | mixed | 108 / 150 (72%) | 0.906 (0.189) | self 35, enemy_body 7 | 1,898 / 3,489 / 4,666 |
| v7 | frozen | 70 / 150 (47%) | 0.780 (0.283) | self 60, head_on 9, enemy_body 7, wall 4 | 1,086 / 2,942 / 4,596 |
| v7 | scripted | 71 / 150 (47%) | 0.748 (0.329) | self 59, head_on 10, enemy_body 9, wall 1 | 276 / 2,825 / 4,527 |
| v7 | mixed | 98 / 150 (65%) | 0.871 (0.222) | self 43, enemy_body 6, head_on 3 | 1,429 / 3,094 / 4,658 |

- **Pooled survival is 62.2% for v8 and 53.1% for v7.** The v8 census found 61.7%.
- **v8 nearly eliminates head-on deaths:** 1 against v7's 22. That is the "head" component
  of v8.

## Implied N_max and MDE for future sequential strict gates

**Plan:** `sequential_gate_plan` defaults.
- Looks at 0.25 / 0.5 / 0.75 / 1 of N_max per mix.
- Lan-DeMets O'Brien-Fleming spending.
- Family alpha 0.05, Bonferroni across 3 mixes, so one-sided 0.0167 per mix.
- Power is per mix, z approximation.
- The drift θ comes from Monte Carlo of the plan's own boundaries and is computed per N_max.
  At power 0.8, θ = 2.991, a 1.4% inflation over fixed-N; at 0.9, θ = 3.431. It is almost
  constant from N 61 to 300.

N_max is worlds per mix; each of the 2-of-3 mixes needs its own power.

### (a) Two-sided, bank-like deltas: a lever that, like v8 vs v7, helps some worlds and hurts others

**MDE at a given N_max** (power 0.8, in mass, with % of v8's mean):

| N_max per mix | frozen (SD 124) | scripted (SD 141) | mixed (SD 97) |
|---:|---|---|---|
| 61 | 47.3 (14.5%) | 54.1 (16.4%) | 37.2 (10.3%) |
| 122 | 33.5 (10.3%) | 38.2 (11.6%) | 26.3 (7.3%) |
| 150 | 30.2 (9.2%) | 34.5 (10.4%) | 23.7 (6.6%) |
| **243** | **23.7 (7.3%)** | **27.1 (8.2%)** | **18.6 (5.2%)** |
| 300 | 21.3 (6.5%) | 24.4 (7.4%) | 16.8 (4.6%) |

At power 0.9, multiply the MDE by 1.147.

**N_max needed for an MDE given as a % of v8's mean** (power 0.8 / 0.9):

| MDE | frozen | scripted | mixed |
|---|---|---|---|
| 3% | 1,424 / 1,873 | 1,819 / 2,393 | 719 / 946 |
| 5% | 513 / 675 | 655 / 862 | 259 / 341 |
| 10% | 129 / 169 | 164 / 216 | 65 / 86 |

**At the observed v8 − v7 effect** (+40.9 / +18.0 / +19.8), power 0.8 needs N_max of
**82 (frozen), 553 (scripted) and 216 (mixed)**.
- At N_max 243, a v8-sized lever would be powered in frozen and mixed, which is enough for 2
  of 3 mixes.
- Scripted would be underpowered.

**Bootstrap check (skew and ties included):** resample the observed deltas, centre them,
and shift to the normal-theory MDE at N_max 243. Power is **0.822 / 0.805 / 0.817**, against
the nominal 0.80. The z approximation is therefore not optimistic for these distributions.

### (b) One-sided, rescue-only deltas: a lever that only rescues, never hurts

Model: the lever changes nothing on most worlds (delta 0) and gains X on a fraction r of
them. Then N_max = θ²·[(1 + cv_g²)/r − 1]. Gains are taken as the observed v8 − v7 positive
deltas: mean 159 / 163 / 125 with CV 0.92 / 0.98 / 0.99.

| Rescue rate r | Mean delta (frozen / scripted / mixed) | N_max at power 0.8 (frozen / scripted / mixed) | N_max at power 0.9 |
|---:|---|---|---|
| 2% | 3.2 / 3.3 / 2.5 | 820 / 872 / 878 | 1,079 / 1,147 / 1,155 |
| 5% | 7.9 / 8.1 / 6.3 | 323 / 344 / 346 | 425 / 452 / 455 |
| 10% | 15.9 / 16.3 / 12.5 | 157 / 168 / 169 | 207 / 220 / 222 |
| 20% | 31.8 / 32.5 / 25.0 | 74 / 80 / 80 | 98 / 105 / 105 |
| v8's own gain rate (32% / 25% / 25%) | 50.8 / 41.2 / 30.9 | **43 / 61 / 63** | 57 / 80 / 83 |

How this differs from the bank-like case:
- **The losses drive the bank's N_max.** v8's gains without its losses (the "positive part")
  need 43 / 61 / 63 worlds. The full two-sided deltas need 82 / 553 / 216. The two-sided
  churn costs about 2× in frozen, 9× in scripted and 3.4× in mixed.
- **A rescue-only lever is far cheaper at the same mean.** Its CV is about 2.2–2.6, against
  3.0–7.9 for the bank deltas.
- **Small rescue rates are expensive.** A lever that rescues 5% of worlds, with gains like
  v8's, needs about 320–350 worlds per mix. That is more than the template's 243. At 10% it
  needs about 160–170.
- **Rescue-only deltas are strongly right-skewed (skew 2.3–3.0)** with many exact zeros.
  Under right skew the efficacy test is conservative: see the skew check below and the
  amendment's gamma experiments, where skew +2.83 lowered the crossing rate.
- **The scripted noninferiority conjunct is trivially satisfied** when no world loses.
- **Use a two-sided-style SD unless the lever is provably rescue-only.** "Rescue-only" must
  be a property of the intervention: for example, it acts only in states where v8 would
  otherwise die. If it merely looks one-sided on a screen, that does not count.

## Resampling skew check (the amendment's pre-registered check)

Run with `skew_probe.part_resample` on each mix's saved deltas:
- N_max 243, looks 61 / 122 / 183 / 243.
- δ_NI = 0.03 × v8 scripted mean = **9.91**.
- 100,000 replications.
- Limits: efficacy any-look ≤ 0.020 (target 0.0167); NI any-look ≤ 0.06.

| Mix | Sample skew | Efficacy any-look | Efficacy look 1 | Efficacy fixed-N | NI any-look | NI fixed-N | Passes |
|---|---:|---:|---:|---:|---:|---:|---|
| frozen | +1.40 | 0.0104 | 0.0000 | 0.0112 | 0.0381 | 0.0416 | **yes** |
| scripted | +0.47 | 0.0140 | 0.0000 | 0.0146 | 0.0458 | 0.0470 | **yes** |
| mixed | +1.14 | 0.0112 | 0.0000 | 0.0119 | 0.0400 | 0.0428 | **yes** |

- **The sequential gate keeps its type-I error on v8-like delta distributions.** The rates
  are below target because the deltas are right-skewed with many ties. The fixed-N gate
  behaves the same way.
- These saved deltas (`deltas_<mix>.json`) can serve as the "saved paired deltas" input
  for a future study's pre-registered check. That holds only if the study's lever is
  v8-like; its own screen deltas remain the required input.

## Planning summary

- **Use paired SD of about 125 / 140 / 100 (frozen / scripted / mixed)** for two-sided
  levers. Plan with the scripted SD of 140, as the template does.
- **N_max 243 per mix resolves about 19–27 mass** (5–8% of v8's mean) at 80% power.
- **For a v8-sized two-sided effect, scripted is the binding mix.** It would need about 550
  worlds; frozen needs about 80 and mixed about 220.
- **A truly rescue-only lever needs about 160–170 worlds per mix at a 10% rescue rate** and
  about 75–80 at 20%.
- **Treat the mixes as independent:** cross-mix r is about 0.
- **Expect 56–63% exact ties** between two closely related vetoes. A screen can flag a
  candidate that never diverges from the incumbent before spending any gate worlds.

## Cost

| Run | Records | Runner estimate | Ledger | Account balance delta in the run window |
|---|---:|---:|---:|---:|
| Old pod runner (stopped at its wall cap) | 139 | $0.32 | $0.32 | $1.20 (account-wide; other jobs overlapped) |
| Serverless remainder `sls-run1` | 762 | **$1.76** | $2.32 (upper bound; not yet billing-settled) | **$5.94** |

- **The real serverless cost was about 3.4× the runner's estimate** by balance delta. The
  long-horizon job's serverless remainder showed the same pattern ($3.12 billed vs $0.49
  estimated).
- **Future serverless budgets should come from billing**, or from the balance delta of a
  run with no concurrent jobs, not from the runner's per-episode estimate.

## Reproduce

```
cd <worktree rp-bank-long>
A=/Users/josenunez/Projects/ml/snake-dqn-artifacts/runpod-fanout
BASE=$A/rp-bank-long-jobs-v3/base-v8refbank-a-runpod-20261004T002652Z
SLS=$A/v8refbank-a-r1/sls-run1
R=$A/rp-bank-long-results
PY=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
$PY -m research.runpod_fanout.intake $BASE/job.json $BASE $SLS --wrapper apex-veto-v8-refbank-v1
$PY research/runpod_fanout/runner.py merge $BASE $SLS --out $R/v8refbank-a-merged
$PY -m research.runpod_fanout.intake $BASE/job.json $R/v8refbank-a-merged --wrapper apex-veto-v8-refbank-v1
$PY -m research.v8_refbank_longh_20261003.analyze refbank $R/v8refbank-a-merged --job $BASE/job.json \
    --out $R/v8refbank-a-analysis-7634bc0
```

Saved outputs:
- intake reports: `$R/v8refbank-a-intake-sources.json` and `$R/v8refbank-a-intake-merged.json`
- merge report: `$R/v8refbank-a-merge.json`
- statistics: `$R/v8refbank-a-analysis-7634bc0/refbank_stats.json` (sections
  `sequential_planning`, `rescue_only_planning` and `skew_resample_check`)
