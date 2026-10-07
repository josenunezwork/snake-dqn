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

## G6 -- fidelity commit-equivalence (OWNER decision, research loop, 2026-10-07)

- **Status: SUPERSEDED by G8 (2026-10-07) and unused.** The code and tests are kept for the
  record; `fidelity_problems` no longer consults the certificate and train stages no longer
  upload it. The text below is the original decision.
- Decision: adopted, prospective and mechanically checked. Full text:
  `fidelity_commit_equivalence.md` (this directory).
- Why: fixes to the pod-runner infrastructure landed partway through the fidelity stage, so the
  fidelity results span several commits (f1, f3-f6 and b4cap at `d2c3dcc7`; f2 at `cc91be22`; the
  hazard recovery runs at the next ratified commit). `fidelity_problems` used to require every
  ok check at the ratified commit.
- Rule (summary): a result from commit X counts at the ratified commit Y only when all of the
  following hold. X is an ancestor of Y on `frp-v4`. `git diff --name-only X Y` touches only
  `research/frp_v4_20261007/pods/`, `tests/`, `docs/`, `research/frp_v4_20261007/fidelity.py`
  and `research/frp_v4_20261007/governance/*.md`. Every unit reachable from the check entry
  points has byte-identical source (AST, sha256 per unit). X's ratification equals Y's except for
  the commit, the creation time and the package hashes of allowed paths. Nothing else is
  relaxed.
- Enforced by `pods/fidelity_equivalence.py`, called from `fidelity.fidelity_problems`, which
  `train_driver.preflight` calls (fail closed). It uses a create-only certificate,
  `<ARTIFACT_ROOT>/governance/fidelity_equivalence/<Y>.json`. The certificate is written on the
  Mac after Y is ratified, uploaded with every train stage, and re-verified on the pod.

## G7 -- pod sizing (operational, research loop, 2026-10-07)

- Change: stages take the smallest of 8 / 16 / 32 vCPU whose slot pool starts all their
  independent tasks at once (one wave) and accept the larger ones; training is one seed per pod
  (`train-r4-s20` .. `train-b4-s24`); Phase R runs aligned blocks of 4 / 8 / 16 shards
  (`phaser[-b4]-<lo>-<hi>`, or the meta stage `phaser` / `phaser-b4` that picks the next free
  block for the stocked size). The old `train-*-a/-b` and `phaser[-b4]-<i>` names are refused
  (none was ever launched). Ledger claims keep one pod per seed / shard at a time and one pod
  per shard attempt, ever.
- Why: 32 vCPU is rarely stocked in EU-RO-1 (the volume's DC); 8 vCPU is.
- Unchanged: every task argv, runtime, deadline, output path, attempt and recovery rule, the
  per-world single-CPU-model rule, lane caps (R4 $14, B4 $8, B4 floor $36), per-pod worst-case
  reservations. Under `pods/`, `tests/`, `docs/` and this file only (G6-allowed paths).
- This overrides the README addendum line "Phase R pods are 32 vCPU only", the platform line's
  "32 vCPU preferred" and the runbook's stage names. Details:
  `docs/research/frp_v4_pod_sizing_2026-10-07.md`.
- Cutover: the old-code `poll fidelity --commit e113fbd ... --confirm` (tmux `frp4-fidelity`)
  must be stopped (`tmux kill-session -t frp4-fidelity`) before any new-code launch: old code
  ignores the claims.
- A second data center (second network volume) is assessed there and NOT adopted: every
  remaining stage reads study state on the EU-RO-1 volume; mirroring it would change the
  pre-registered upload list (owner/user decision).

## G8 -- fidelity infrastructure restart (OWNER decision, research loop, 2026-10-07)

- Decision: the whole fidelity stage restarts from scratch at ONE commit in a fresh results root,
  `<study>/fidelity-r2/`: f1-f6, hazard, b4cap and both verdicts rerun there as first attempts.
  Full text: `G8_fidelity_infrastructure_restart.md` (this directory).
- Decided after observing only infrastructure failures: both hazard attempts (`d2c3dcc7`, and
  `recovery-1` at `5a12ac30`) died at import with `ModuleNotFoundError: tensorboard`; no
  fidelity measurement of hazard was ever produced.
- Every earlier fidelity result and attempt stays preserved untouched under `<study>/fidelity/`
  and the pod quarantines (never relabelled, never deleted) and is never read by a gate.
- Training and Phase R preflight read ONLY `fidelity-r2/`; a result counts only at the ratified
  commit and ratification. G6 is superseded (unused; code kept).
- Recorded in its own commit before the implementing code commit, which needs a new
  ratification. Unchanged: check definitions, banks, thresholds, attempt rule, training configs,
  lanes / caps (G5), pod sizing (G7).

## G9 -- G6 commit-equivalence reinstated, scoped to `fidelity-r2` (OWNER decision, research loop, 2026-10-07)

- Decision: the G6 rule (`fidelity_commit_equivalence.md`) applies again, unchanged, but only to
  results inside the G8 root `<study>/fidelity-r2/`. Full text:
  `G9_commit_equivalence_reinstated_fidelity_r2.md` (this directory).
- Why: the G8 rerun spans two commits: f1-f6 ok at `d1b35ee9`; hazard's first attempt failed
  there (actor heartbeat stale, no measurement) and its one mechanical recovery passed at
  `be895ae8` (pod-runtime fixes under `pods/` and `tests/` only); verdict PASS at `be895ae8`.
  The pre-G6 rule refuses training on that.
- The old root `<study>/fidelity/`, the pod quarantines and the earlier certificates stay
  preserved and unused. Replaced by this entry: G8 item 4 ("G6 superseded and unused") and the
  second sentence of G8 item 3 (pre-G6 rule: a result counts only at the ratified commit); G8's
  other items, including "preflight reads ONLY `fidelity-r2/`", stand. Nothing else is relaxed (checks, thresholds, attempt rule, verdict, step 0,
  exclusions, filter, roster mode, KILL rule, configs, lanes / caps, pod sizing).
- Recorded in its own commit before the implementing code commit, which must itself satisfy G6
  relative to `d1b35ee9` and `be895ae8` and needs a new ratification plus a certificate
  (`pods.fidelity_equivalence write`, after b4cap is pulled).
