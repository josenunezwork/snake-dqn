# Governance amendment: the LH-1 long-horizon screen, 2026-10-04

Status: **DRAFT, proposed amendment** to the Tier-1 rules of
[governance_tiers_2026-09-26.md](governance_tiers_2026-09-26.md) (the cheap H5000 check and the
Tier-2 prerequisites). It is layer 1 of section B of the 2026-10-04 decision memo (final). It is
**not in force** until the research loop owner ratifies it under the user's standing delegation,
as with the paired-band precedent
([governance_amendment_paired_bands_2026-10-03.md](governance_amendment_paired_bands_2026-10-03.md)),
and ratification waits for the shared calibration (section 6) not to kill LH-1.

Pre-registration and code: [research/longh_screen/protocol.md](../../research/longh_screen/protocol.md),
`research/longh_screen/`, `src/evaluation/screen_stats.py` (`mh_rate_ratio`).

## Scope and effective date

- **Prospective only.** The rule binds only studies whose intent (Tier-1 `intent.json` or
  Tier-2 pre-registration) is registered **after** the ratification date recorded below.
  The template and governance version are fixed at registration.
- **Never retroactive.** Nothing below is recomputed, replaced or relabelled under this rule:
  - the v7 and v8 STRICT_PASS receipts (`apex-veto-v7-strict-20261002`,
    `apex-veto-v8-strict-20261003`);
  - the released Watch hero, champion + v8 (lambda 8);
  - the 0/192 tally;
  - the v1/v2 sequential plan hashes and their golden tests;
  - any study in flight at ratification, which finishes under its registered template.
- H10000 and H20000 numbers for the released v8 are **descriptive only** (no gate, no label).
- No strict code changes. `sequential_gate.py`, the v1/v2 templates, the H5000 profile,
  caps and alpha are untouched. Template v3 (nested-horizon strict, memo B layer 2) is a
  separate, later amendment.

## The rule

1. **LH-1 is a mandatory Tier-1 screen before any Tier-2 (strict) run** of a candidate whose
   intent is registered after ratification. It is run as pre-registered in `protocol.md`:
   profile `promotion-v2-watch-rect` at `scored_horizon` 10000 (digest
   `c882e07f...5b15`), Mac SIMD, one declared platform, 48 fresh paired worlds per mix,
   candidate vs champion + v8 (lambda 8), prefix controls on 3 worlds per mix per arm.
2. **Decision rules.** Label "screen (non-authoritative)"; outcome CLEAR, REASON_REQUIRED,
   BLOCK (or INCOMPLETE while a required check is missing).
   - **C1** (H5000 prefix): `stratified_mean_of_means`, 90% CI. Upper bound < 0: BLOCK; a mix
     upper bound < 0: REASON_REQUIRED.
   - **C2** (paired `mass_integral@H10000`, stratified, 90% Welch CI): pooled upper bound < 0:
     BLOCK; any single mix's upper bound < 0: REASON_REQUIRED.
   - **C3** (Mantel-Haenszel all-cause death-rate ratio at mass >= 500, strata world x mass
     band x before/after frame 5000, Greenland-Robins 95% CI): lower bound > 1 BLOCKs only
     when C2's pooled point estimate is <= 0; otherwise REASON_REQUIRED.
   - A BLOCK stops or sends the candidate back to redesign. REASON_REQUIRED needs a written
     reason in the strict intent before the candidate proceeds.
   - **The rule set is the one the calibration adopted** (section "Shared calibration"):
     G3 may make C2 descriptive (reported, never blocking or flagging; its pooled point still
     gates C3) and G4 may move C3 to mass >= 300 or make it descriptive. The adopted set is
     frozen here at ratification; every screen's job carries it, sourced from the
     calibration summary by sha256.
3. **LH-1 stands in for the cheap H5000 check.** When every prefix control matched, C1 on the
   H5000 prefixes of LH-1's 48 worlds per mix satisfies the "cheap H5000 check against Apex"
   rule (it uses the same estimator, trigger and >= 16 worlds per mix). When a prefix control
   does not match, the separate 16-world H5000 check runs as today.
4. **Binding into strict.** A strict pre-registration records the LH-1 receipt's sha256 and
   outcome in its intent's `screen_binding`, and sizes `N_max` from LH-1's paired H5000 SD
   (the development-only variance the feasibility rule requires). The strict template does
   not change.
5. **Value judgement, stated.** H5000 `mass_integral` remains the official objective and the
   only promotion endpoint. LH-1 can stop a candidate that is better at H5000 but clearly
   worse at H10000 (C2), or that dies clearly more once big while not gaining long-horizon
   mass (C3). That is intended. C3 alone never blocks a candidate whose H10000 mass gain point
   estimate is positive; it then asks for a written reason (the resolution of the judges'
   objection that a hazard ratio is not the governed metric).
6. **What it is not.** LH-1 cannot promote anything and opens no promotion path for levers
   that act only above mass 1000 (they tie at H5000). A candidate with the big-body signature
   (> 90% exact ties at H5000 and a C2 point estimate >= +50) is escalated to template v3,
   not run through strict as is.

## Error rates

- **Size.** A truly equivalent candidate is blocked by the new long-horizon conjuncts C2/C3
  at most 7.5% of the time (union bound; lower in practice, since C3 blocks only when C2's
  point estimate is <= 0). With C1, LH-1 as a whole blocks at most 12.5% by the union bound
  (lower in practice, as D5 and D10 are correlated); C1 is the existing H5000 check (5%),
  which LH-1 replaces. Identical play cannot be blocked.
- LH-1 runs on fresh worlds before strict and can only lower the strict pass rate; strict's
  familywise alpha of 0.05 is unchanged.
- **Resolution at N = 48** (projections, to be restated from the calibration's measured
  paired SDs and usable deaths): C2 blocks a deficit of about 51 with 80% power at a paired
  SD10 of about 245 (veto-level), about 80 at 200 / 450 / 450 (policy-level). C3 *detects*
  (95% lower bound > 1) a true rate ratio of 1.6 with power about 0.71-0.80 at mass >= 500
  (about 58 usable incumbent deaths) or 0.83-0.90 at mass >= 300 (about 77); it *blocks*
  only when C2's pooled point estimate is <= 0, and otherwise asks for a written reason.

## Compute and operation

- Mac only, $0: <= 3 shared slots x 2 threads (pool 3), the thermal guard before every
  episode, AC power and an open lid polled fail-closed, write-once outputs under
  `/Users/josenunez/Projects/ml/snake-dqn-artifacts/`, fresh world namespaces checked by the
  disjointness preflight. About 45-50 min per candidate; it replaces the 96-episode H5000
  check, so it adds about 30-40 min.
- A run over 2 h wall, needing more than 3 slots, or appearing to need RunPod stops and is
  resized. RunPod is not used.
- **Review / sunset.** After 6 screened candidates or on 2026-12-01, whichever comes first: if
  LH-1 never blocked or flagged a candidate that C1 cleared, it is demoted to optional,
  descriptive reporting by a further amendment.

## Shared calibration (prerequisite for ratification)

Run once, before ratification, as pre-registered in `protocol.md` section 6: 32 worlds per mix
nested H10000; arms v8 (incumbent), v7 (lambda 4) and growth-ceiling T; 30 H5000
prefix-identity (v8 on 8 worlds per mix, v7 and T on 1) and 12 live H10000 parity
episodes; 330 episodes, about 55-60 min on 3 slots.

- **LH-1 adjustments first.** These read measurements only. Measured paired SD10 > 400 in
  >= 2 mixes makes C2 descriptive, with its pooled point still gating C3 (G3). Fewer than 40
  informative deaths per arm moves C3 to mass >= 300 if both contrasts reach 40 there, and
  otherwise makes C3 descriptive (G4). A prefix mismatch keeps the separate H5000 check (G5).
- **LH-1 requirements, on the adjusted LH-1.** The v8-vs-v7 contrast (the real v8
  promotion) comes out CLEAR on every rule that still decides (G1). T vs v8 is BLOCKed by a
  C2 or C3 that still decides (G2). If G1 fails, LH-1 is KILLED (redesign or drop). If G2
  fails, LH-1 is DEMOTED to descriptive-only; that is always the case when G3 and G4 leave
  neither C2 nor C3 binding. In both cases this amendment is withdrawn.
- **Projected before any data** (protocol section 6). G3 has about even odds of firing,
  from T's policy-level SDs. G4 is likely at mass >= 500 and unlikely at >= 300. K6 fires
  about 75% of the time even if gate-1's model is right. G1 has about a 3-4% false-kill rate.
- **Frozen values.** N = 48 worlds per mix and the adopted rule set, frozen at ratification
  with the measured paired SDs, C2 resolution and informative deaths recorded here. M10 = 40
  for template v3 stands unless K6 fires; then M10 and alpha stay PENDING until gate-1's OC
  is re-run with the measured inputs (stop if P(PASS | benign, D10 = D5 = MDE) < 0.75).
- **Template v3 inputs.** K1-K6 decide whether layer 2 is built and in which mode (S: SIMD
  strict at H10000 needs 12/12 live parity and an extension of the SIMD-strict amendment;
  L: live, needs K2 and K4 not to fire). They do not affect LH-1.

Measured values (from `lh1-calibration-20261004/run-v1/summary.json`, commit a777944):
adopted rule set: **C2 descriptive** (G3 fired: positive-control paired SD at H10000 above 400 in
frozen and mixed), **C3 binding at mass >= 300** (bands 300-500 / 500-1000 / 1000-1500 / 1500+),
C1 from the H5000 prefix; paired SD at H5000 (negative control v7 / positive control T) frozen
123 / 223, mixed 105 / 197, scripted 175 / 235; at H10000 frozen 258 / 449, mixed 265 / 435,
scripted 298 / 329; C2 deficit blocked with 80% power at N = 48: 57 (v7) / 85 (T) (descriptive
only); informative deaths per arm 58 (v7) / 40 (T); prefix identity 30/30; live parity 12/12;
live H10000 cost over prefix ratio 1.81 (median 1.66); G1 (v7 CLEAR) holds; G2 (T BLOCKed, by C3:
death-rate ratio CI [1.22, 2.45]) holds; K6 note: OC re-run NOT_REQUIRED for LH-1 (template v3
stop rule stays pending its own OC with the measured inputs).

## Ratification

- Calibration summary sha256: 9dd39a32c0b3abdba74e0f52a73a54f7d63e1d396632f5be1eb2023398333564
- Ratified by: research loop owner, under the user's standing delegation
  ("u make final decision", 2026-10-04); calibration verdict: LH-1 ADOPTABLE, template v3 BUILD.
- Ratification date (effective date; studies registered after it are bound): 2026-10-05
- Scope reminder: prospective only. The adopted rule set (C2 descriptive, C3 binding at mass >= 300)
  supersedes the registered text where they differ; nothing earlier is re-opened.
