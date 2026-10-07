# Amendment draft G4: strict-template N_max and final compute caps for the FRP-v4 strict gate

- Status: DRAFT. Timing: the cap NUMBER is decided before Phase R (README value 600; the owner's
  `evaluate record-cap-decision` file must precede the first Phase R pod and every Phase R intent);
  this TEMPLATE change is ratified later, before the strict gate starts, and cannot change the cap.
- Decision: pending
- Option: n/a
- Changes, if any: for the FRP-v4 strict gate only (one candidate: the GO-R candidate of FRP-v4
  Phase R), `research/sequential_strict_template/sequential_runner.py`'s `N_MAX_CAP` (300) is
  replaced by the cap in force C (600 worlds per mix; 1300 only with the pre-Phase-R cap record),
  and `DEFAULT_CAPS["final"]` (45,000 s) by `45,000 x C / 300` s (90,000 s at C = 600). The
  study's strict package passes both through its own constants (`n_max_cap=`, its caps dict);
  the template defaults are unchanged for every other study.

## Why

The memo's §5 sizing (`N_max = ceil(1.02 n_fixed(SD*, MDE*))`) can exceed 300 at the effects a
second round can plausibly show; FRP-v4's clause (7) is judged against the cap in force, so the
template must accept that N_max. Compute scales linearly with N_max, hence the final cap.

## Conditions

- Valid only if FRP-v4 Phase R returned GO_R with clause (7) passing at the cap in force.
- The strict gate runs on RunPod pods (G1: FRP-v3's identity record accepted; per-world worker
  rule; platform named in the README) and stays under its own budget approval (~$7.5 at 600).
- Survival band v2 option 1 and the G3 note apply.
- Not retroactive; no other study is affected.
