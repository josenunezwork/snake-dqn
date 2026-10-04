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

- A truly equivalent candidate is blocked at most 7.5% of the time (union bound over C2 and
  C3; lower in practice since they correlate). Identical play cannot be blocked.
- LH-1 runs on fresh worlds before strict and can only lower the strict pass rate; strict's
  familywise alpha of 0.05 is unchanged.
- Resolution at N = 48 (memo B, to be restated with the calibration's measured SDs): C2 blocks
  a deficit of about 52 (13% of v8's MI10) with 80% power; C3 blocks a true rate ratio of 1.6
  with about 80% power.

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
nested H10000; arms v8 (incumbent), v7 (lambda 4) and growth-ceiling T; 24 H5000
prefix-identity and 12 live H10000 parity episodes; about 50 min on 3 slots.

- **LH-1 requirements.** The v8-vs-v7 contrast (the real v8 promotion) comes out CLEAR on
  C1-C3; T vs v8 is BLOCKed by C2 or C3. Otherwise LH-1 is redesigned or dropped (G1), or
  demoted to descriptive-only (G2), and this amendment is withdrawn.
- **LH-1 adjustments.** Measured paired SD10 > 400 in >= 2 mixes drops C2 (G3); fewer than
  40 informative deaths per arm moves C3 to mass >= 300 or drops it (G4); a prefix mismatch
  keeps the separate H5000 check (G5).
- **Frozen values.** N = 48 worlds per mix, frozen at ratification with the measured paired
  SDs and C2 resolution recorded here. M10 = 40 for template v3 stands unless K6 fires.
- **Template v3 inputs.** K1-K6 decide whether layer 2 is built and in which mode (S: SIMD
  strict at H10000 needs 12/12 live parity and an extension of the SIMD-strict amendment;
  L: live, needs K2 and K4 not to fire). They do not affect LH-1.

Measured values (filled in from `lh1-calibration-20261004/run-v1/summary.json` at
ratification): paired SD at H5000 / H10000 per mix ______; C2 deficit blocked with 80% power
at N = 48 ______; informative deaths per arm ______; prefix identity ___/24; live parity
___/12; live cost ratio ______.

## Ratification

- Calibration summary sha256: ______
- Ratified by: ______ (research loop owner, under the user's standing delegation)
- Ratification date (effective date; studies registered after it are bound): ______
