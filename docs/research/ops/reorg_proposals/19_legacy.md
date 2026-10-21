# Reorg proposal 19: legacy research packages

Source: [docs/research/catalog/legacy_packages.md](../../catalog/legacy_packages.md). These are
proposals only; nothing was moved. Any move inside `research/` breaks the code-hash
manifests of ratified studies (`research/t34_*`, `t33_*`, `t35_*`, `phase0_*`), which pin
most of these paths. So every move below is blocked until no ratified study still pins the
path, or until the manifests are deliberately re-bound.

## P1 (top). Write down the missing veto-chain and M7 verdicts (docs only, safe now)

Add one dated record, `docs/research/apex_veto_chain_results_2026-10.md`, with one row per
study: v2 strict and serving, v3/v4/v5/v6/v7/v8 screens, the v7/v8 lambda sweeps, v5/v7/v8
strict and serving, plus M7 A/B, ensemble and planner. Each row gives the verdict string and
the artifact path under `snake-dqn-artifacts/`. Today these verdicts exist only as comments in
`web/backend/safety_veto_serving.py` or are not on `main` at all. Then link the record from
`docs/research/INDEX.md` and `research/INDEX.md`, using the "Verdict" column that is empty for
these rows.

## P2. Name the shared libraries in research/INDEX.md (docs only)

Add a "shared library" tag in `research/INDEX.md` for `apex_safety_20260926` (dev-screen
harness, 106 importers), `apex_veto_serving_20261001` (serving harness),
`b8_death_census_20261014` (36 importers, including T34), `compute` (thermal guard),
`sequential_strict_template`, `sequential_phase_r`, `perf_sim_20261007`,
`frp3_checkpoint_serving_20261005` and the loose file `fixed_search.py`. Readers should not
take them for closed studies.

## P3. Later, after T34 closes: promote the shared libraries out of dated packages

Candidate targets:
- `research/_lib/veto_harness` for `apex_safety`, the dev-screen harness.
- `research/_lib/serving_harness` for `apex_veto_serving`.
- `research/_lib/census` for `b8_death_census`.
- `research/_lib/compute` for `compute`.
- `research/_lib/gates` for `sequential_strict_template`, `sequential_phase_r` and `fixed_search.py`.

Leave thin re-export shims at the old paths so pinned imports keep resolving. This needs
new registrations for any study that is still live. Do not do it while T34 is active.

## P4. Later, after T34 closes and is re-bound: archive the dead packages

Every code package in this scope is hash-pinned by at least one T34-era manifest (4 to 52
path hits). Only `perf_quiet_20261013`, which holds results and no code, had no hit. So nothing
here can move while those registrations are live. These have zero importers outside their
own tests:
`actor_perf_20261017`, `perf_compile_20261013`, `gate_calibration_20260926`,
`paired_band_validation_20261003`, `perf_quiet_20261013`, `perf_podbench_20261013`,
`perf_eval_20261013`, `m7_governor_20261014`, `simd_parity_v7v8_h5000_20261003`,
`apex_veto_v3_screen_20261001`, `apex_veto_v4_screen_20261001` and
`apex_veto_v8_screen_20261002`. Proposed target: `research/_archive/<name>/`, together with
their tests. Before moving, re-run the pin grep over **all** registration JSONs, not only
T34, and check the seed-audit JSONs (`docs/research/t4f_seed_audit*`, `t6_seed_audit*`). Those
audits reference these study namespaces for seed disjointness. Keep namespace strings
unchanged.

## P5. Until then: mark dead packages frozen

All P4 packages, plus `perf_multiseed`, `perf_profile`, `perf_ram`, `ensemble`, `planner_feasibility`,
`death_census_v8`, `serving_time_search` and the three `task_aligned_*` packages are pinned.
Mark them "frozen (hash-pinned)" in `research/INDEX.md` rather than moving them.
