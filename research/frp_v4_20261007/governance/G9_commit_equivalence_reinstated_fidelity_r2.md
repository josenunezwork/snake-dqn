# G9 -- G6 commit-equivalence reinstated, scoped to `fidelity-r2`

Decided by the research loop owner (with the user's standing decision authority) on 2026-10-07,
before any FRP-v4 training. The decision is recorded here before the code change that implements
it (separate, earlier commit). It is prospective: it governs how `train_driver` reads fidelity
results from now on.

## What was observed

The G8 rerun in the fresh root `<study>/fidelity-r2/` again spans two commits, for the same
infrastructure reason G6 was written for:

| Check | Commit | Ratification | Outcome |
| --- | --- | --- | --- |
| f1, f2, f3, f4, f5, f6 | `d1b35ee9` | `d1b35ee9`'s | all ok |
| hazard (first attempt) | `d1b35ee9` | `d1b35ee9`'s | failed: `ApexRuntimeFailure: actor 0 heartbeat stale for 51.25s` (no measurement) |
| hazard `recovery-1` (the one mechanical recovery) | `be895ae8` | `be895ae8`'s | ok |
| `verdict` (R4) | `be895ae8` | -- | PASS |
| b4cap, `verdict --arm B4` | `be895ae8` | `be895ae8`'s | running when this was decided |

`git diff --name-only d1b35ee be895ae` touches only `research/frp_v4_20261007/pods/` and
`tests/` (the pod runtime copy and the spawn-latency setup probe, `be895ae`). Under G8 (pre-G6
rule) training's preflight refuses: f1-f6 ran at `d1b35ee9`, not the ratified commit, and under
another ratification file. A third full rerun at one commit would measure the same code again.

## Decision

1. **G6 (`fidelity_commit_equivalence.md`) is reinstated unchanged**: the rule, the allowed
   paths, the reachable-code analysis, the ratification comparison, the create-only certificate
   `<ARTIFACT_ROOT>/governance/fidelity_equivalence/<Y>.json`, its upload with every train stage
   and its fail-closed re-verification on the Mac and on the pod.
2. **Scope: results inside the G8 root `<study>/fidelity-r2/` only.** A certificate record, and
   an acceptance by `fidelity_problems`, exists only for a result whose file lies in
   `fidelity-r2/<check>/` of a snapshot read from `fidelity-r2/`. The certificate names that root
   and verification refuses a certificate for any other root.
3. **The old root stays unused.** `<study>/fidelity/`, the pod quarantines and the earlier
   certificates (`e113fbd1....json`, `5a12ac30....json`, written for results in the old root)
   are preserved untouched and never read by a gate. G8 items 1, 2 and 5 and the first
   sentence of item 3 (training and Phase R preflight read only `fidelity-r2/`) stand. Replaced
   by this decision: G8 item 4 ("G6 superseded and unused") and the second sentence of G8
   item 3 (a result counts only at the ratified commit and ratification, the pre-G6 rule); a
   `fidelity-r2` result now also counts through a verified G6 certificate record.
4. **The implementing commit must itself satisfy G6** relative to both `d1b35ee9` and
   `be895ae8` (diff limited to the allowed paths; changes to `fidelity.py` only in units no
   check reaches), so the results above can be certified at it.
5. Unchanged: every check's definition, banks, seeds, worlds, thresholds and attempt rule
   (including the one mechanical recovery, already used by hazard); the verdict
   (`PASS` = every check's latest attempt ok); step 0, exclusions, exploration filter and roster
   mode matching; the KILL rule; training configs and argv; lanes, caps and per-pod reservations
   (G5); pod sizing (G7).

## Why this is not result-shopping

No result is relabelled, rerun selectively or reread from the old root. Every result that counts
was produced in the G8 root as a first attempt (hazard's as its one recovery), and the G6
mechanism proves, per result, that no code a check executes changed between its commit and the
ratified one. The trigger is again infrastructural: pod-runtime fixes landing between the checks.

## Implementation (next commit; needs a new ratification and a certificate)

- `fidelity.fidelity_problems` consults `pods.fidelity_equivalence.verify_rows` again (the
  pre-G8 code), which refuses any row outside `spec.FIDELITY_ROOT` (`fidelity-r2`).
- `pods/stages.governance_files` again uploads the certificate with every train stage, and a
  train launch is blocked without it.
- `pods/fidelity_equivalence` builds the certificate from `spec.FIDELITY_ROOT` only, records the
  root (`fidelity_run`) and refuses rows outside it.
- Owner steps after the commit: ratify it, seed it to the volume, run
  `fidelity_equivalence show` then `write` (after b4cap and `verdict --arm B4` are pulled, since
  the certificate is create-only and must cover b4cap for the B4 arm).
