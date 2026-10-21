# Legacy research packages catalog (scope 19)

Read-only catalog of the pre-T34 `research/*` packages, compiled 2026-10-20 from the files
on `main`. Scope: `apex_veto_*`, `apex_safety_*`, `frp3_*`, `perf_*`, `actor_perf_*`,
`task_aligned_*`, `sequential_*`, and every other `research/*` entry that does not start with
`t`, `redesign`, `q0q1`, `s1_`, `colab_`, `runpod_` or `phase0`. Nothing in `research/` was
changed. The FRP-v2/v4/v5 packages are not on `main`; [docs/research/INDEX.md](../INDEX.md)
records them on their own branches.

## How the columns were filled

- **Entrypoints**: the `.py` files in the package that contain `__main__`.
- **Verdict / where recorded**: taken from a repo file, which is cited. "Not on main" means no
  verdict string for that study was found in `docs/`, `web/` or the package. Status labels
  come from [research/INDEX.md](../../../research/INDEX.md).
- **Live imports**: real `from research.<pkg>` / `import research.<pkg>` statements in
  `src/ tests/ research/ web/ scripts/ verification/`, excluding the package itself. Mentions
  in comments or docstrings are listed apart ("doc refs").
- **Pinned**: the package path appears in a hash manifest or registration JSON under
  `research/t34_*`, `t33_*`, `t35_*` or `phase0_*` (count of path hits). A pinned file must not
  change bytes or move, or a ratified study's code-hash check fails. This applies whether the
  code is still imported or not.
- **Class**: *shared lib* = imported by T-era or later code; *reference* = a closed study
  that later studies import or that a serving receipt in `web/backend` binds to;
  *dead* = no importers outside its own tests.

## Apex free-space veto chain (Sep 26 to Oct 3)

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [apex_safety_20260926](../../../research/apex_safety_20260926/) | Tier-1 dev screen harness for the serving-time free-space veto | `dev_screen.py` | HISTORICAL. The harness was reused by every later veto screen | 106 files: all veto screens/strict/serving, `trap_horizon`, `t34_*`, many T-studies, tests | 38 | **shared lib** (core harness) |
| [apex_veto_strict_20260927](../../../research/apex_veto_strict_20260927/) | v2 veto Tier-2 strict challenge | `strict_run.py`, `strict_audit.py` | STRICT_PASS run-v3 ([web/backend/safety_veto_serving.py](../../../web/backend/safety_veto_serving.py) l.121) | `apex_safety`, `apex_veto_serving`, 6 tests | 18 | reference |
| [apex_veto_serving_20261001](../../../research/apex_veto_serving_20261001/) | v2 veto web serving qualification; serving harness | `serving_run.py`, `serving_audit.py` | SERVING_PASS (research/INDEX.md) | 21 files: v5/v7/v8/frp3 serving, `t12`, `t13`, `t13b`, `t15`, `t34_pathb`, `t34_shadow`, tests | 23 | **shared lib** (serving harness) |
| [apex_veto_v3_screen_20261001](../../../research/apex_veto_v3_screen_20261001/) | v3 tail-aware vs v2 screen | `screen.py` | Not on main | 2 tests. Doc ref in `src/evaluation/safety_veto_v4.py` | 4 | dead (pinned) |
| [apex_veto_v4_screen_20261001](../../../research/apex_veto_v4_screen_20261001/) | v4 look-ahead vs v2 screen | `screen.py` | Not on main | `trap_horizon_20261001`, 2 tests | 4 | dead (pinned) |
| [apex_veto_v5_screen_20261001](../../../research/apex_veto_v5_screen_20261001/) | v5 boost-aware vs v2 screen | `screen.py` | RECOMMEND_STRICT_GATE is the entry condition in the v5 strict protocol | v6/v7 screens, `trap_horizon`, 3 tests | 4 | reference |
| [apex_veto_v5_strict_20261001](../../../research/apex_veto_v5_strict_20261001/) | v5 vs v2 Tier-2 strict | `strict_run.py`, `strict_audit.py` | STRICT_PASS, released 2026-10-02 (`safety_veto_serving.py` l.137) | v5 serving, `trap_horizon`, 7 tests | 12 | reference |
| [apex_veto_v5_serving_20261001](../../../research/apex_veto_v5_serving_20261001/) | v5 serving qualification | `serving_run.py`, `serving_audit.py` | SERVING_PASS (`safety_veto_serving.py` l.137) | v7 serving, 4 tests | 16 | reference |
| [apex_veto_v6_screen_20261002](../../../research/apex_veto_v6_screen_20261002/) | v6 head-and-fallback vs v5 screen | `screen.py` | Not on main | v7 sweep/screen, 3 tests | 4 | reference (code reused by v7) |
| [apex_veto_v7_lambda_sweep_20261002](../../../research/apex_veto_v7_lambda_sweep_20261002/) | Dev sweep to choose the v7 lambda | `sweep.py` | λ=4 chosen (named in the v7 strict protocol title) | v7 screen, v8 sweep/screen, 1 test | 4 | reference |
| [apex_veto_v7_screen_20261002](../../../research/apex_veto_v7_screen_20261002/) | v7 vs v5 screen | `screen.py` | RECOMMEND_STRICT_GATE (v7 strict protocol, Status line) | v8 sweep, 4 tests | 4 | reference |
| [apex_veto_v7_strict_20261002](../../../research/apex_veto_v7_strict_20261002/) | v7 vs v5 Tier-2 strict | `strict_run.py`, `strict_audit.py` | STRICT_PASS, released 2026-10-03 (`safety_veto_serving.py` l.138) | v7 serving, 5 tests | 12 | reference |
| [apex_veto_v7_serving_20261002](../../../research/apex_veto_v7_serving_20261002/) | v7 serving qualification | `serving_run.py`, `serving_audit.py` | SERVING_PASS (`safety_veto_serving.py` l.138) | v8 serving, 3 tests. Doc ref in `web/backend/safety_veto_serving.py` | 16 | reference |
| [apex_veto_v8_lambda_sweep_20261002](../../../research/apex_veto_v8_lambda_sweep_20261002/) | v8 lambda sweep + 3-slot calibration | `sweep.py` | λ=8 chosen (v8 screen protocol title) | v8 screen, 2 tests | 4 | reference |
| [apex_veto_v8_screen_20261002](../../../research/apex_veto_v8_screen_20261002/) | v8 vs v7 screen | `screen.py` | Not on main as a string. The v8 strict study followed it | 2 tests | 4 | dead (pinned) |
| [apex_veto_v8_strict_20261003](../../../research/apex_veto_v8_strict_20261003/) | v8 vs v7 group-sequential strict; first production use of the sequential template | `preregistration.py`, `dry_run.py` | STRICT_PASS (STOP_PASS) run-v1, released 2026-10-03 (`safety_veto_serving.py` l.140, l.192) | v8 serving, `frp3_strict`, `tests/seed_artifact_fixtures.py`, 2 tests | 16 | reference |
| [apex_veto_v8_serving_20261003](../../../research/apex_veto_v8_serving_20261003/) | v8 serving qualification | `serving_run.py`, `serving_audit.py` | SERVING_PASS (`safety_veto_serving.py` l.140) | `death_census_v8`, `frp3_checkpoint_serving`, fixtures, 3 tests | 16 | reference |
| [death_census_v8_20261003](../../../research/death_census_v8_20261003/) | Death census of champion + v8 | `census.py`, `closure_check.py`, `length_aware.py`, `post_analysis.py` | 61.7% survive; opponent-closed enclosures ([death_census_v8_2026-10-03.md](../death_census_v8_2026-10-03.md)) | 1 test | 20 | dead (pinned) |
| [serving_time_search_20261003](../../../research/serving_time_search_20261003/) | Micro-benchmarks for serving-time search primitives | `bench.py` | Feasibility memo [serving_time_search_feasibility_2026-10-03.md](../serving_time_search_feasibility_2026-10-03.md) | 1 test | 12 | dead (pinned) |
| [simd_parity_h5000_20261001](../../../research/simd_parity_h5000_20261001/) | SIMD vector61 parity vs saved live records | `aa_check.py` | HISTORICAL; parity reported in [simd_vector61_plan_2026-09-26.md](../simd_vector61_plan_2026-09-26.md) | v5 screen, v7v8 parity, 1 test | 4 | reference |
| [simd_parity_v7v8_h5000_20261003](../../../research/simd_parity_v7v8_h5000_20261003/) | Same parity check with the v7/v8 veto | `h5000_check.py` | HISTORICAL. Verdict not on main | 1 test | 4 | dead (pinned) |

## Gate statistics and governance tooling

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [gate_calibration_20260926](../../../research/gate_calibration_20260926/) | Tier-0 calibration from 144 saved H5000 records | `analyze.py` | Descriptive, unaudited (README) | none (1 test by path) | 4 | dead (pinned) |
| [sequential_gate_validation_20261002](../../../research/sequential_gate_validation_20261002/) | Monte Carlo validation of the group-sequential strict gate | `simulate.py`, `skew_probe.py` | Ratified by [governance_amendment_sequential_gates_2026-10-02.md](../governance_amendment_sequential_gates_2026-10-02.md) | v8 strict, `frp3_strict`, `survival_band_v2`. Doc ref in `src/evaluation/sequential_gate.py` | 8 | reference |
| [paired_band_validation_20261003](../../../research/paired_band_validation_20261003/) | Resampling validation of paired survival bands | `simulate.py` | Ratified by [governance_amendment_paired_bands_2026-10-03.md](../governance_amendment_paired_bands_2026-10-03.md) | none (doc refs from `sequential_strict_template`, `survival_band_v2`) | 4 | dead (pinned) |
| [survival_band_v2_20261006](../../../research/survival_band_v2_20261006/) | Calibration pools for survival band v2 | `extract.py`, `simulate.py` | Ratified by [governance_amendment_survival_band_v2_2026-10-06.md](../governance_amendment_survival_band_v2_2026-10-06.md) | none by import statement. `t34_round0` and the template refer to it by path | 10 | reference |
| [sequential_strict_template](../../../research/sequential_strict_template/) | Strict runner template v1/v2/v2-pooled/v3 (`v3` = RunPod remote) | `sequential_runner.py`, `sequential_audit.py`, `remote_worker.py`, `strict_sls_handler.py` | HISTORICAL. Used by v8 strict and FRP-v3 strict | v8 strict, `frp3_strict`, `survival_band_v2`, 7 tests | 28 | **shared lib** (Tier-2 runner) |
| [sequential_phase_r](../../../research/sequential_phase_r/) | Opt-in sequential Phase R (OBF + HK) rule code and simulations | `simulate.py`, `oc_table.py`, `audit.py`, `variance_pool.py` | Design [sequential_phase_r_design_2026-10-07.md](../sequential_phase_r_design_2026-10-07.md). INDEX status **unclear** | `redesign_m3`, `m3c`, `m4`, `t7_phase_r`, 3 tests | 32 | **shared lib** (Phase R rules) |
| [fixed_search.py](../../../research/fixed_search.py) (loose file) | Dependency-free fixed-string search for freshness audits | n/a (library) | n/a | `t3_rollout_labels`, `t4_expert_iteration`, 1 test. `t34_exit_b8` refers to it by path | 8 | **shared lib** |
| [compute](../../../research/compute/) | Third CPU slot setup and thermal guard | `slot_setup.py` | Policy [compute_policy_2026-10-02.md](../compute_policy_2026-10-02.md) | 12 files: `apex_safety`, v8 sweep/screen, `death_census_v8`, `phase0_search`, `redesign_m2`, `t34_pathb`, tests | 12 | **shared lib** (thermal guard) |

## FRP-v3 (on main)

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [frp3_strict_20261005](../../../research/frp3_strict_20261005/) | FRP-v3 s12 + v8 vs champion + v8 Tier-2 strict | `preregistration.py`, `preflight.py` | STRICT_PASS at look 2 ([frp3_strict_result_2026-10-06.md](../frp3_strict_result_2026-10-06.md)) | 1 test (doc refs from `perf_sim`, `survival_band_v2`) | 16 | reference |
| [frp3_checkpoint_serving_20261005](../../../research/frp3_checkpoint_serving_20261005/) | Serving qualification for the frp3-s12 checkpoint swap | `serving_run.py`, `serving_audit.py`, `fill_strict_pin.py` | SERVING_PASS, released ([frp3_serving_result_and_release_2026-10-06.md](../frp3_serving_result_and_release_2026-10-06.md)) | `t12_b8_serving`, `t15_mixed_roster`, 2 tests. Doc ref in `web/backend/served_checkpoint.py` | 20 | **shared lib** (served-checkpoint lane) |

## Performance tooling

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [perf_sim_20261007](../../../research/perf_sim_20261007/) | Profiling, byte-identity and throughput tooling for the perf-sim branch | `episode_harness.py`, `ab_bench.py`, `compare_identity.py`, `pod_bench.py`, `actor_harness.py`, `analyze_profile.py`, `with_slots.py` | Byte-identical speed-up merged ([perf_plan_2026-10-07.md](../perf_plan_2026-10-07.md)) | `redesign_scope`, `t34_pathb`, 1 test | 32 | **shared lib** |
| [perf_actor_20261013](../../../research/perf_actor_20261013/) | Training-actor throughput benchmark | `bench_actor.py` | HISTORICAL; `results/` | `t24_v8_bodymap`, 1 test | 8 | reference |
| [perf_learner_20261013](../../../research/perf_learner_20261013/) | Learner-update throughput benchmark | `bench_learner.py` | HISTORICAL; `results/` | `perf_profile`, `t18_h100pod`, 2 tests | 8 | reference |
| [perf_eval_20261013](../../../research/perf_eval_20261013/) | Evaluation-speed switches for dev probes and Phase R | `eval_speed.py` | HISTORICAL; `results/` | 1 test (doc refs from `redesign_m2`, `m4`) | 8 | dead (pinned) |
| [perf_multiseed_20261013](../../../research/perf_multiseed_20261013/) | Stacked multi-seed learner prototype | `bench_multiseed.py`, `mutation_check.py` | **NO-GO** for integration ([DESIGN.md](../../../research/perf_multiseed_20261013/DESIGN.md)) | 1 test | 16 | dead (pinned) |
| [perf_opp_20261013](../../../research/perf_opp_20261013/) | Opponent-forward census, timing, parity | `bench_opp.py` | HISTORICAL; `results/` | none. Doc ref in `src/simd_env/vector61_merged.py`, which names it as the parity check to run | 8 | reference (parity tool named in src) |
| [perf_podbench_20261013](../../../research/perf_podbench_20261013/) | Short CUDA benchmark session on one RunPod pod | `pod_bench.py` | HISTORICAL | `perf_learner`, 2 tests | 8 | dead (pinned) |
| [perf_profile_20261013](../../../research/perf_profile_20261013/) | train_m3c profile component breakdown | `analyze_profiles.py`, `bench_hero_h2d.py`, `bench_learner_sync.py`, `summarize_overhead.py`, `telemetry_split.py` | HISTORICAL; `results/` | `perf_actor`, 1 test | 32 | dead (pinned) |
| [perf_quiet_20261013](../../../research/perf_quiet_20261013/) | Quiet-Mac benchmark results (no code) | none | RESULT-RECORDED, no verdict ([RESULTS.md](../../../research/perf_quiet_20261013/RESULTS.md)) | none (doc ref from `redesign_m3c`) | 0 | dead (data only) |
| [perf_ram_20261013](../../../research/perf_ram_20261013/) | Per-run RAM of the train_m3c trainer | `bench_ram.py` | HISTORICAL; `results/` | none (doc refs from `redesign_m3c`, `tests/test_obs_pack.py`) | 8 | dead (pinned) |
| [perf_compile_20261013](../../../research/perf_compile_20261013/) | Deliberate-break checks for compile parity tests | none (`run_bench.sh`) | HISTORICAL | none | 8 | dead (pinned) |
| [actor_perf_20261017](../../../research/actor_perf_20261017/) | Fixed-state actor kernel CPU profile | `bench_kernels.py`, `extract_smoke03.py` | HISTORICAL; `verification.txt`, `mac_cpu_kernels.json` | none | 8 | dead (pinned) |

## B8 / M7 diagnostics (Oct 14)

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [b8_death_census_20261014](../../../research/b8_death_census_20261014/) | Death census of the B8 no-veto student vs scripted opponents | `census.py` | Cited in [panel_mac_answers_2026-10-14.md](../panel_mac_answers_2026-10-14.md) | **36 files**: M7 probes, `phase0_search`, `t1`-`t10`, `t33`, `t34_exit_b8`, `t34_pathb`, `t34_shadow`, `t35` | 52 | **shared lib** (most-imported here) |
| [m7_feature_auc_20261014](../../../research/m7_feature_auc_20261014/) | M7 study A: do long-horizon escape features predict death | `collect.py`, `analyze.py` | Not on main | `t1_fuse_probe`, 1 test | 16 | reference |
| [m7_governor_20261014](../../../research/m7_governor_20261014/) | M7 study B: would capping growth close the scripted gap | `governor.py` | Not on main | 1 test | 8 | dead (pinned) |
| [ensemble_20261014](../../../research/ensemble_20261014/) | Ensemble policy dev probes | `ensemble_probe.py`, `analyze.py`, `calib_report.py`, `summarize.py` | Not on main | 1 test | 24 | dead (pinned) |
| [planner_feasibility_20261014](../../../research/planner_feasibility_20261014/) | Learned-value lookahead planner feasibility for B8 | `planner.py`, `shadow.py` | Not on main | 1 test | 12 | dead (pinned) |

## Task-aligned CZ continuation (Sep 24)

| Package | Purpose | Entrypoints | Verdict (where recorded) | Live imports | Pinned | Class |
|---|---|---|---|---|---|---|
| [task_aligned_20260924](../../../research/task_aligned_20260924/) | Task-aligned CZ continuation package (adapter, runner, qualification) | none with `__main__`. `runner.py --intent` is the documented interface (contracts-operations.md) | Static review clear, never admitted ([review-notes.md](../../../research/task_aligned_20260924/review-notes.md)). Bridge decisions in `docs/research/task_aligned_bridge_*` | its 2 sibling packages only | 32 | dead (pinned) |
| [task_aligned_continuation_20260924](../../../research/task_aligned_continuation_20260924/) | One fresh-data continuation of checkpoint 6102 | none with `__main__` | HISTORICAL. [6102 strict prereg](../task_aligned_strict_challenge_preregistration_2026-09-26.md) is a draft that was never admitted | none | 28 | dead (pinned) |
| [task_aligned_preview_20260924](../../../research/task_aligned_preview_20260924/) | First-lineage preview during second-lineage training | none with `__main__` | HISTORICAL | none | 12 | dead (pinned) |

## Takeaways

1. **Eight packages here are libraries that T-era code still imports.** They are
   `apex_safety_20260926`, `apex_veto_serving_20261001`, `b8_death_census_20261014`,
   `compute`, `sequential_strict_template`, `sequential_phase_r`, `perf_sim_20261007` and
   `fixed_search.py`, plus `frp3_checkpoint_serving_20261005` for the serving lanes. Their
   dated names hide that role.
2. **No `src/` or `web/` module imports any of these packages.** The only links from product
   code are comments or docstrings: `src/evaluation/safety_veto_v4.py`,
   `src/evaluation/sequential_gate.py`, `src/simd_env/vector61_merged.py`,
   `web/backend/safety_veto_serving.py` and `web/backend/served_checkpoint.py`.
3. **Every code package here is hash-pinned by T34-era manifests**, so dead does not mean safe to
   move. Only `perf_quiet_20261013`, which holds results and no code, had no hit.
4. **Screen verdicts for v3, v4, v6 and v8, and the M7 study results, are not written down on
   `main`.** Only the releases (v2/v5/v7/v8 STRICT_PASS + SERVING_PASS) are recorded, and only
   in comments in `web/backend/safety_veto_serving.py`.
