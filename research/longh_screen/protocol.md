# LH-1 long-horizon screen and shared calibration: pre-registration (2026-10-04)

Tier 1, **non-authoritative** ("screen (non-authoritative)"). Nothing here can promote. Source:
the 2026-10-04 decision memo, section B (final; approved by the research loop owner under the
user's standing delegation). Governance text: the draft amendment
[governance_amendment_long_horizon_screen_2026-10-04.md](../../docs/research/governance_amendment_long_horizon_screen_2026-10-04.md),
which makes LH-1 mandatory only after it is ratified, and only prospectively.

Code: `research/longh_screen/` (`lh1.py` CLI; `jobs.py` design; `episode.py` play;
`recorder.py` capture seams; `decide.py` C1-C3; `calibrate.py` kill rules; `preflight.py`
world disjointness; `backtest.py` growth-ceiling back-test). Statistics:
`src/evaluation/screen_stats.py` (`stratified_mean_of_means`, `mh_rate_ratio`,
`cluster_bootstrap_rate_ratio`). Tests: `tests/test_longh_screen.py`,
`tests/test_screen_stats.py`.

## 1. What LH-1 asks

Is a candidate a clear loser over a long horizon or once its body is big, against the
released incumbent, before anyone spends a strict run on it? The growth-ceiling study found
the natural failure of intake levers: greedier play that looks fine at H5000 but dies more at
mass >= 500. The existing H5000 check passes both of its food-seeking arms (T, G).

## 2. Fixed design

| Item | Value |
|---|---|
| Profile | `promotion-v2-watch-rect` with `scored_horizon = 10000`; `observation_progress_horizon` and world `max_frames` stay 5000. Digest `c882e07fb7179c01feed5380aeae228113975442bb10ab8840bc58a0011f5b15` (new: no strict or screen package pins it; equal to the RunPod v8 long-horizon bank's derived profile). H5000 controls use the pinned `d396d3ed...0e8b`. |
| Engine | SIMD, `run_simd_eval(vector61=True, vector61_forward="rowwise")` (bit-exact batch-1 forwards). |
| Platform | This Mac only, one declared platform: every episode carries a `platform` stamp and the analysis refuses a run whose episodes show more than one `platform_id`. |
| Worlds | 48 fresh paired worlds per mix (frozen, scripted, mixed), one seed list shared by the three mixes, strict balanced rosters (`dev_screen._design_rows`). Seeds: `dev_screen.screen_seeds(48, "apex-lh1-screen-<id>-v1", "worlds")`. |
| Disjointness | `preflight.py`, fail closed: the v8 strict package's exclusion set, the v8 reference-bank preflight's newer domains and its two RunPod banks, every `*DOMAIN*` literal under `research/` on every local branch, every other LH-1 domain, and every world seed saved under any artifact root (except `ongoing-research-20260913`, whose banks are the challenger namespaces and strict pilot already in the first set). Any overlap or unreadable artifact file refuses the job. |
| Arms | Incumbent `I` = champion A5 (`43d4e2c5...ac93`) + v8 space-and-head veto, lambda 8, diagnostic reference v7 lambda 4 (as the v8 screen and the RunPod banks ran it; the reference never changes an action). Candidates: 1-3 per intent (`--candidate LABEL=SPEC.json`), sharing the incumbent arm. |
| Candidate spec | `{"kind": "vector61", "description", "checkpoint_sha256", "checkpoint_path", "veto": null or {"variant", "lambda", "reference_lambda"}}` -- any vector61 checkpoint (for example an FRP-v2 checkpoint) behind any veto `run_simd_eval` resolves (v8x once the engine resolves it); or `{"kind": "growth", "growth_arm": "T"|"G"|"N"|"H", "description"}` (the growth-ceiling study's arm, behind v8 lambda 8). Checkpoints are sha256-verified at job creation and copied into each shard before any episode. |
| Nested horizon | Every main episode runs H10000; an accumulator tee (`recorder.prefix_tee`) yields its exact H5000 record from the same episode. |
| Trajectory | Every 50 frames, `runpod-fanout-trajectory/v2` shape, through the `frame_observer` seam; plus the exact hazard table (frames at risk and the death per mass band x window). |
| Prefix controls | 3 worlds per mix per arm also run at H5000; each H5000 record must equal the H5000 prefix of its H10000 run: the accumulator record, the hero veto probe and diagnostics at frame 5000 (timing stripped), the hazard table, the death frame and the trajectory samples. |
| Episodes | 1 candidate: 288 H10000 + 18 H5000 = 306 (3 candidates: 576 + 36). |
| Compute | <= 3 shards = 3 shared CPU slots (pool 3: slot 3 first) x 2 threads, `research/compute/thermal_guard.py` before every episode, AC power and an open lid checked before start and polled every 15 s during the run (fail closed; mid-episode pauses), write-once episode files, about 45-50 min wall for one candidate, $0. No RunPod. |

## 3. Decision rules (pre-registered; `decide.lh1_decision`)

All effects are candidate minus incumbent, paired per world; C1/C2 strata are the mixes.

- **C1, the H5000 check on the prefixes.** `stratified_mean_of_means` of paired
  `mass_integral@H5000` with a two-sided 90% Welch CI. Pooled upper bound < 0: **BLOCK**. Any
  mix's upper bound < 0: **REASON_REQUIRED**. Valid only if every prefix control matched;
  otherwise C1 is `SEPARATE_CHECK_REQUIRED` and the separate 16-world H5000 check of
  `governance_tiers_2026-09-26.md` runs as today (outcome INCOMPLETE until it has).
- **C2, the long-horizon outcome.** The same estimator on paired `mass_integral@H10000`
  (90% Welch CI, one-sided alpha 0.05). Pooled upper bound < 0: **BLOCK**. Any mix's upper
  bound < 0: **REASON_REQUIRED**.
- **C3, big-body hazard.** Mantel-Haenszel all-cause death-rate ratio (candidate over
  incumbent), counting only frames at risk with hero mass >= 500. Strata: world x mass band
  (500-1k, 1k-1.5k, >= 1.5k) x window (frames <= 5000, > 5000). A stratum only one arm reaches
  drops out. Greenland-Robins 95% CI (one-sided 0.025).
  - Lower bound > 1 and C2's pooled point estimate <= 0: **BLOCK**.
  - Lower bound > 1 and C2's pooled point estimate > 0: **REASON_REQUIRED** (C3 is
    conditional on C2: the memo's fix for the judges' metric-misalignment objection).
  - Not estimable (no events in one arm's usable strata): **REASON_REQUIRED**.
  - A world-cluster bootstrap (2000 resamples, seed 20261004) is reported; it never decides.
- **Outcome.** BLOCK if any rule blocks; else INCOMPLETE (separate H5000 check pending, or
  missing episodes); else REASON_REQUIRED if any rule flags; else CLEAR.

Mandatory outputs (reported, never deciding): survival curve to 10k per arm; late-window
(frames 5001-10000) paired mean-mass delta with CI and the **front-loading flag** (H5000
delta > 0 but late-window upper bound < 0); hazard by mass band and window per arm; death
causes; max mass; food, burn and net growth per 1000 alive frames by window; exact-tie
fractions; and **the candidate's paired SDs at H5000 and H10000** per mix (with stratified
SEs at n = 16-249), the development-only variance input strict sizing requires.

**Big-body signature (escalation, not a decision).** More than 90% exact ties at H5000 and a
C2 point estimate >= +50: the unchanged strict gate cannot see this lever; escalate to
template v3 instead of running strict as is.

Back-test on saved data (`backtest.py`, growth-ceiling run-v1, 20 worlds per mix, H5000 only):
the existing H5000 check clears T (-36.3, 90% CI [-80.0, +7.4], scripted flag), G and N. C3
world-stratified at mass >= 500 (the Tier-0 probe behind the memo): T 2.13 [1.12, 4.07], G
3.28 [1.71, 6.29], N 1.34 [0.75, 2.38]. With LH-1's own strata (world x band x window): T 1.97
[1.03, 3.76], G 3.10 [1.59, 6.03], N 1.34 [0.75, 2.38]. Same verdicts: T and G blocked, N not.

## 4. Error rates and power (memo B; to be re-read with the calibration's measured SDs)

- A truly equivalent candidate is blocked by C2 or C3 at most 7.5% of the time (union bound).
  A candidate that plays identical games cannot be blocked. LH-1 runs on fresh worlds before
  strict, so it can only lower the strict pass rate; it cannot inflate strict's alpha.
- C2 pooled SE about 144/sqrt(N) at a paired SD of 230-260: at N = 48, a deficit of about 52
  (13% of v8's MI10) is blocked with 80% power (about 79 if the arms are uncorrelated).
- C3: about 70 informative deaths per arm at N = 48; power to block 34% at a true ratio of
  1.3, 80% at 1.6, >= 99% at 2.1.

## 5. In operation

- A run that exceeds 2 h wall (the shard cap), needs more than 3 slots, or appears to need
  RunPod stops and is resized.
- Review after 6 screened candidates or on 2026-12-01, whichever is first: if LH-1 never
  blocked or flagged a candidate that C1 cleared, it is demoted to optional/descriptive.
- One mechanical-defect recovery per run (a tooling failure, not a result), as the strict
  packages allow; the recovered run keeps its world list.

## 6. Shared calibration (run before LH-1 is ratified; `calibrate.py`)

Purpose: measure what LH-1 and template v3 need (paired H10000 SDs, informative deaths,
prefix identity, live parity and cost) and check LH-1 on two known controls. No candidate, no
promotion claim. Job: `research/longh_screen/calibration_v1.json` (+ `.intent.json`); output
`/Users/josenunez/Projects/ml/snake-dqn-artifacts/lh1-calibration-20261004/run-v1`
(write-once).

| Item | Value |
|---|---|
| Worlds | 32 per mix, domain `apex-lh1-calibration-v1`, nested H10000 (LH-1's design otherwise). |
| Arms | `I` (v8, the incumbent), `V7` (champion + v7 lambda 4, the previous incumbent), `T` (growth-ceiling arm T behind v8 lambda 8, run through `growth.growth_capture` exactly as that study ran it). |
| Contrasts | `negative_control` = `I` vs `V7`: the real v8 promotion LH-1 must not block (memo: "v7 comes out CLEAR"). `positive_control` = `T` vs `I`: the front-loading lever LH-1 exists to stop (memo: "T is BLOCKed"). |
| Prefix identity | 24 H5000 SIMD episodes: `I` on the first 8 worlds per mix. |
| Live parity | 12 live-engine H10000 episodes: `I` on the first 4 worlds per mix (the screens' `tournament_eval.rollout` + live v8 hook). Each must equal its SIMD record (minus SIMD-only keys; veto diagnostics timing-stripped) and its live H5000 prefix must equal the SIMD prefix. |
| Episodes | 288 SIMD H10000 + 24 SIMD H5000 + 12 live H10000 = 324; about 50 min on 3 slots. |

Kill rules (all evaluated by `calibrate.calibration_report`; gate-1's on the v8-v7 contrast):

| Rule | Trigger | Action |
|---|---|---|
| K1 prefix identity | any H5000 control differs from its nested prefix, or any live prefix differs from the SIMD prefix | drop the nested design: no template v3; LH-1 keeps the separate H5000 check (G5) |
| K2 variance | stratified paired SD10 implies SE > 27 at n = 63 | mode L dead |
| K3 parity | live vs SIMD H10000 records not 12/12 identical | mode S dead (with K2 also: abandon template v3) |
| K4 live cost | live H10000 / H5000-prefix wall ratio > 2.2 (sum over the 12 episodes; the H5000 time is read at frame 5000 of the same episode) | mode L dead |
| K5 redundancy | per-world corr(D5, D10) >= 0.9 in all three mixes and D10/D5 in [1, 3] everywhere | no template v3; keep only the nested Tier-1 check |
| K6 model miss | D10 mean or SD outside +-40% of gate-1's model (means 93/20/38, SDs 268/251/213) in >= 2 mixes | re-run gate-1's OC with the measured inputs before freezing M10 and alpha; stop if P(PASS given benign, D10 = D5 = MDE) < 0.75 |
| G1 negative control | any of C1/C2/C3 not CLEAR on `I` vs `V7` (a C1 that needs the separate check is judged by G5) | LH-1 miscalibrated: redesign or drop |
| G2 positive control | `T` vs `I` blocked by neither C2 nor C3 | demote LH-1 to descriptive-only |
| G3 paired SD10 | above 400 in >= 2 mixes, in either contrast | drop C2; keep C3 and the descriptives |
| G4 informative deaths | fewer than 40 per arm (usable strata, mass >= 500) in either contrast | recompute at mass >= 300; switch C3 there if both contrasts reach 40 per arm, else drop C3 |
| G5 prefix control | as K1 | keep the separate H5000 check (not a kill) |

If G1 and G2 do not fire, the amendment freezes LH-1 at N = 48 worlds per mix (the measured
paired SDs and the C2 deficit blocked with 80% power at 48 are reported in `freeze`), and M10
= 40 for template v3 unless K6 fires. Template v3 is built only if K1/K5 do not fire and at
least one of modes S (no K3) and L (no K2, no K4) survives.

## 7. Clarifications of the memo's wording (made before any data)

1. "v7(lambda 4) negative control must come out CLEAR" is read as the v8-vs-v7 contrast with
   v8 as the candidate: the comparison LH-1 would have faced at v8's promotion, which must not
   be blocked. (v7 as a candidate against v8 is a known loser and would be blocked by
   design.)
2. The 24 prefix-identity episodes are the incumbent's first 8 worlds per mix (gate-1 Stage 0
   b); LH-1 screens use 3 worlds per mix per arm (gate-2).
3. C3 "not estimable" (zero events in one arm's usable strata) is REASON_REQUIRED, never a
   silent CLEAR.
4. G3 and G4 fire if they fire in either contrast; the v8-v7 contrast is veto-level, T-v8 is
   policy-level, and LH-1 will screen both kinds.
5. The memo's T/G/N figures (2.13 / 3.28 / 1.34) are world-stratified at mass >= 500 with the
   bands collapsed (the Tier-0 probe); LH-1's world x band x window strata give 1.97 / 3.10 /
   1.34 on the same records, with the same verdicts. Tests pin both.

## 8. Commands

Real runs: from a clean commit that contains the job and intent files, AC power, lid open,
`caffeinate`, one tmux session per shard (`lh1.py run --job JOB --shard k`, k = 1..3), then
`lh1.py analyze --job JOB` (create-only `summary.json` for the calibration, `receipt.json` for
a screen). A screen of one FRP-v2 checkpoint, for example, declares this candidate file
(`--candidate C1=frp_c60k.json`) and runs into
`snake-dqn-artifacts/lh1-screen-<screen-id>/run-v1`:

```json
{"kind": "vector61",
 "description": "FRP-v2 arm C, seed 3, 60k updates, + v8 (lambda 8)",
 "checkpoint_sha256": "<sha256 of the .pth>",
 "checkpoint_path": "/abs/path/to/checkpoint.pth",
 "veto": {"variant": "v8", "lambda": 8.0, "reference_lambda": 4.0}}
```
