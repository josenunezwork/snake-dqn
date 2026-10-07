# G8 -- fidelity infrastructure restart (fresh results root)

Decided by the research loop owner (with the user's standing decision authority) on 2026-10-07,
**after observing only infrastructure failures**: no fidelity measurement of the hazard check
was ever produced. The decision is recorded here before the code change that implements it
(separate, earlier commit).

## What was observed

| Attempt | Commit | Where it is preserved (Mac) | Outcome |
| --- | --- | --- | --- |
| hazard, attempt 1 | `d2c3dcc7` | `pods/rpf-frp4-fidelity-d2c3dcc7--run-20261007T002522Z-1/quarantine/fidelity/hazard/` (and the copy pulled by `rpf-frp4-fidelity-cc91be22--run-20261007T011449Z-1`) | `apex_train` child died at import: `ModuleNotFoundError: No module named 'tensorboard'` (the shared runtime has no TensorBoard; the overlay did not exist yet) |
| hazard, `recovery-1` | `5a12ac30` | `pods/rpf-frp4-fidelity-5a12ac30--run-20261007T041440Z-1/quarantine/fidelity/hazard/recovery-1/` | died after ~30 s with the same `ModuleNotFoundError`: `supervise.child_env()` sets `PYTHONPATH` to the repo only, dropping the pod overlay the task agent had put on `PYTHONPATH` |

Neither hazard attempt completed an episode or produced a hazard rate (`completed` false, no
`run_summary.json` gate-world data). Both are import errors of the training child, i.e.
infrastructure, not measurements.

The other fidelity results (all `pass`), preserved untouched under `<study>/fidelity/`:
f1, f3, f4, f5, f6 and b4cap at `d2c3dcc7`, f2 at `cc91be22`. Earlier copies of some of them sit
in pod quarantines (`rpf-frp4-fidelity-cc91be22--...`, `rpf-frp4-fidelity-b4-cc91be22--...`).

## Decision

1. **The whole fidelity stage restarts from scratch at ONE commit in a fresh results root,
   `<study>/fidelity-r2/`.** Every check -- f1, f2, f3, f4, f5, f6, hazard, b4cap -- and both
   verdicts (`verdict`, `verdict --arm B4`) run there as **first attempts** (the attempt rule,
   including the one mechanical recovery per check, applies afresh inside `fidelity-r2/`).
2. **Nothing earlier is reused.** The old root `<study>/fidelity/` and every pod quarantine copy
   stay preserved exactly as they are: never relabelled, moved, edited or deleted, and never
   read by any gate. Why they are not used:
   - the hazard check never produced a measurement (both attempts are infrastructure failures,
     see above), so the R4 / B4 fidelity verdicts could never be PASS from that root;
   - the remaining passes span three commits (`d2c3dcc7`, `cc91be22`, and the hazard rerun's),
     which is exactly what G6 had to paper over; a single-commit rerun removes the need.
3. **Training and Phase R preflight read ONLY `fidelity-r2/`.** A fidelity result counts only
   when its intent records the ratified commit and ratification (the pre-G6 rule).
4. **G6 (fidelity commit-equivalence) is superseded and unused.** Its code
   (`pods/fidelity_equivalence.py`) and tests are kept for the record, but `fidelity_problems`
   no longer consults it and train stages no longer upload its certificate.
5. Unchanged: every check's definition, banks, seeds, worlds, thresholds and attempt rule; the
   training configs and argv; lanes, caps and per-pod reservations (G5); pod sizing (G7).

## Why this is not result-shopping

The trigger is purely infrastructural (an import error before the first frame, twice). Every
previously passing check is rerun and must pass again; no check result, threshold or rule is
changed, and the old root is never consulted. The rerun costs money (one more fidelity pod and
one more fidelity-b4 pod), which is accepted under the existing R4 / B4 lane caps.

## Implementation (next commit; needs a new ratification)

- `spec.FIDELITY_ROOT` becomes `ARTIFACT_ROOT / "fidelity-r2"` (single pre-registered
  constant); the stage task lists, attempt selection, verdicts, train preflight and pulls all
  derive from it.
- The pod runtime fix: every Python process launched with the runtime interpreter sees the
  overlay regardless of `PYTHONPATH` (a pod-local venv wrapper at the Mac venv path whose
  site-packages lists the shared runtime first, then the overlay), and the pod setup probe
  launches children through `supervise.child_env()` exactly as hazard / training do.
