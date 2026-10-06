# FRP-v4 governance decisions (G1-G5)

Recorded 2026-10-06, after the pre-registration README (`ae77ece`) and before any FRP-v4 code.
The README's "Governance" section is the binding text; this file is the decision log.

## G1 -- strict-gate identity pre-check (USER decision, 2026-10-06)

- Decision: accepted.
- By: the user, in chat, 2026-10-06 ("G1: the user ACCEPTS FRP-v3's 18/18 Mac<->RunPod identity
  record in place of a fresh identity pre-check for this study's strict gate (the Mac is off AC)").
- What it replaces: condition 3 of the strict-on-RunPod amendment (2026-10-05; a sample of the
  candidate's own worlds replayed on the Mac and on RunPod, byte-identical). Evidence used instead:
  FRP-v3 Phase R's 18/18 H5000 prefix identity (2026-10-05) and the earlier Mac<->RunPod episode
  identity records (runpod-xcheck 28/28, runner e2e 9/9, serverless e2e 9/9).
- Scope: this study's strict gate only. Conditions 1 (platform named in the pre-registration),
  2 (per-world worker) and 4 (serving qualification on the Mac) still apply.
- Every strict-gate intent of this study must quote this entry.

## G2 -- serving qualification

- On the Mac only, when it is back on AC power. A release waits for it. No exception requested.

## G3 -- calibration note (OWNER decision, research loop, 2026-10-06)

- Decision: LH-1 (rules ratified 2026-10-05) and survival band v2 (`pooled_ni_continue` option 1,
  ratified at `band-v2` `865ee9e`) apply downstream of a GO-R with **frp3-s12 + v8(8) as the
  incumbent**.
- Assumption (disclosed, not measured): their operating characteristics -- LH-1 calibrated
  champion-vs-champion, band v2 calibrated on pre-FRP-v3 pools (FRP-v2 phases, v8 strict, v8
  reference bank) -- carry over to the frp3-s12 incumbent. They are not re-calibrated.
- Every LH-1 / strict report of this study states this assumption.

## G4 -- strict-template cap amendment (OWNER decision, 2026-10-06)

- Cap in force for this study: **600 worlds per mix**, pre-registered in the README before Phase R.
- 1300 per mix only through a create-only cap record written before the first Phase R shard with
  the user's approval of a top-up of at least $15 (the 2026-10-06 approval is >= $10, so 600).
- The template change itself is drafted in `G4_strict_cap_amendment.md`; it is ratified before the
  strict gate starts and cannot change the cap.

## G5 -- budget and hard stops (OWNER decision, 2026-10-06)

- R4 lane: $14 hard stop on the balance drop from the study baseline (balance at the first study
  pod launch) up to the Phase R decision (seeding, fidelity, R4 training, Phase R tiers 1-2).
- B4 lane: own cap $8 (B4 training pods, the `b4cap` fidelity check, Phase R tier 3); B4 pods
  launch only when the balance is >= $36 (the user's top-up has landed).
- Enforced by `research/frp_v4_20261007/pods` (per-lane worst-case reservations before every pod
  create, per-pod hard runtime caps, balance-delta stop, detached watchdog, pod self-delete).
- Account balance when this was written: $26.95 (read-only `rp.py account`, 2026-10-06), i.e.
  the top-up had not landed yet: **B4 cannot launch at this balance.**
