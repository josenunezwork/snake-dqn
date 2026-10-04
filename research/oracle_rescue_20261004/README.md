# Stage 0 oracle-rescue ceiling probe: champion + released v8 veto (2026-10-04)

**Tier-0 development diagnostic.** It is not a screen and not gate evidence. It builds no
candidate and changes no default, champion, served veto or profile. It answers one question
before anyone builds a sparse rescue layer (a "v9-style" override of v8 in its passive
`no_spacious` regime):

> If an oracle that sees the true future could replace v8's action **once** (then up to three
> more times after later deaths) around each census death, how much H5000 mass integral could
> it gain at most? That is the ceiling `G_oracle` for any sparse rescue layer.

Inputs are the v8 death census (`research/death_census_v8_20261003/census.py`,
`docs/research/death_census_v8_2026-10-03.md`): 180 episodes, 69 hero deaths, namespace
`apex-veto-v8-census-v1`, artifacts
`/Users/josenunez/Projects/ml/snake-dqn-artifacts/death-census-v8-20261003/run-v1` (read only).
Every census death happened while v8 was in `no_spacious`.

**Amendment A1 (2026-10-04, before `plan` and before any population run).** The decision
rule of the pre-registration commit (3565b5c) was amended after an independent review of the
harness and of the 2-death smoke. The numeric thresholds are unchanged; three definitions
were corrected and one guard was added (section 6, reasons in 6b, the superseded block
verbatim in 6a). The protocol also changed in four places that do not touch the rule text:
placebo branches run to H5000, recursion anchors and stop conditions, F3 runs first, and
capped episodes can be retried (sections 2-4).

## 1. Engine and fork method

- Released Watch configuration, exactly as the census: SIMD
  `run_simd_eval(vector61=True, hero_safety_veto="v8", hero_safety_veto_lambda=8.0,
  vector61_forward="rowwise")`, profile `promotion-v2-watch-rect` (digest checked), H5000,
  the strict balanced rosters of the census worlds, the same checkpoint bytes (sha256
  checked), `research/apex_safety_20260926/deployment.yaml` (sha256 checked),
  `SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, torch 2 intra-op / 1 inter-op
  threads. Each world runs alone (E = 1).
- **Override hook.** A class-level wrapper of `Vector61SimdPolicy._apply_veto` (the census
  capture point, `census.py:522`) runs the original first, records v8's decision (reason from
  the live hook's counter deltas, base and final action, masked Q row, mask, v2 counts) and,
  only at a requested decision frame, replaces the hero's final action by the forced one. The
  forced action must be masked-legal at that decision (else the run aborts). Nothing else is
  changed: v8's hook state is counters only, so later decisions are v8's own.
- **Primary method: same-seed replay.** `run_simd_eval` from frame 0 with the override at
  `(frame, action)`. It is deterministic and bit-exact (rowwise forward, per-env RNG).
- **Production method: joint deepcopy fork, used only because it matches replay.** The base
  (null) replay deep-copies the whole joint world at the end of iteration `b - 2` for every
  branch frame `b`: the `BatchSim` (with its per-env RNGs), the shared `Vector61Runtime`
  (carry, trend memory), the hero policy with its live v8 hook and every opponent policy.
  Torch networks are shared through the deepcopy memo (they are read-only). No closures or
  global RNG are involved on this engine (the live-`GameState` closure pitfall of
  `docs/research/serving_time_search_feasibility_2026-10-03.md` does not arise; the SIMD
  engine never touches the global `random`). A fork re-runs exactly the per-frame body of
  `run_simd_eval`'s profiled loop: `step_with_policy(prepare -> dispatch)`, then
  `observe_step`, then the capacity check. The fidelity gate below proves fork == replay on
  sampled branches inside every episode; a mismatch makes the run INVALID.

## 2. Fidelity gate (hard; any failure makes the run INVALID)

- **F1 null replay.** For each of the 82 population episodes, the base replay reproduces the
  census exactly over its replayed span: per-frame hero alive flag and mass equal the census
  trajectory arrays, the per-decision v8 reason codes equal the census decision series, and
  for each of the 69 deaths the death frame, the cause and the mass integral (to 1e-9) equal
  the census record.
- **F2 keep-v8 identity.** At every branch point a fork that forces v8's own final action is
  bit-identical to the base over the whole branch window: stop frame and reason, death frame
  and **death cause**, per-frame hero alive, mass, head cell and a per-frame world digest
  (frame, alive, lengths, heads, directions, boost counters, segment counts, food cells of
  every snake), identical decision series, and the same integer mass integral over the
  window.
- **F3 fork == replay (runs first).** In every episode one alternative branch, chosen by
  `sha256("oracle-rescue-f3|<population>|<mix>|<seed>")` modulo the number of level-1
  alternative branches, is forked and then replayed from frame 0 **before any other branch
  runs**. Its per-frame trajectory, per-frame world digests, decision series, outcome
  (including the death cause) and a final full-state digest (all `BatchSim` arrays, food, env
  RNG state, runtime carry, v8 hook counters) must equal the fork's.
- **F4 recursion re-run identity.** Before a recursive rescue, the selected path is re-run
  from its fork snapshot to take the new snapshots; that re-run must reproduce the path's
  stored trajectory exactly.
- **Fail-closed run state.** A failure writes the create-only `<root>/INVALID.json`. Every
  shard checks it before each episode and each branch point and stops (exit 3); `run`,
  `--resume` and `--retry-incomplete` refuse while it exists or while any written episode
  result has a failed fidelity check; `merge` decides INVALID.

## 3. Population and branch points

Frame indexing: the hero's decision at decision frame `f` (`BatchSim.frame` at the decision)
is made in loop iteration `t = f - 1`; trajectories are indexed by `t`.

- **Fatal population: the 69 census deaths.** `d` = loop index of the fatal frame, `F = d + 1`
  the fatal decision frame. The **streak** is the maximal run of consecutive `no_spacious`
  decisions ending at the fatal decision; `s` = its first decision frame.
- **Placebo population: the 13 non-fatal `no_spacious` runs** of the census (maximal runs
  that do not end at a fatal decision; 13 runs in 13 episodes, 3 of which die later). The run
  is `[s, e]` (decision frames). Placebo runs get the same point grid as deaths, pre-entry
  points included, so placebo harm is measured for pre-entry and in-run overrides alike.
- **Branch points** (decision frames `b`):
  - pre-entry: `b = s - Delta`, `Delta in {128, 64, 32, 16, 8, 4}` (skipped when `b < 2`);
  - in-streak: `b = s + 4j`, `j >= 0`, `b <= F` (placebo: `b <= e`). `j = 0` is `Delta = 0`.
- **Branches.** At each point: every masked-legal alternative action (the exact advisory mask
  with the live empty-mask fallback, i.e. the mask v8 itself used), excluding v8's own final
  action; plus the keep-v8 branch (F2 only, not an alternative).
- **Scopes.** `in_streak` = in-streak points; `pre_entry` = pre-entry points;
  `delta_le_32` = pre-entry points with `Delta <= 32` plus the streak start (`Delta = 0`);
  `all` = every point; and one scope per single `Delta` and per in-streak offset (level 1).

## 4. Branch protocol

- A branch forces its action at `b`, then plays champion + v8 against the **true** opponents
  (the census rosters; this is what makes it an oracle).
- **Phase 1 window.** Fatal: `W = min(d + 300, 4999)`. Placebo: `W = min(e - 1 + 300, 4999)`.
- **Avoid** = alive after the original fatal frame (`alive_post[d]`). **Re-death within 300**
  = avoided but died at a loop index in `(d, d + 300]`. **Rescued** = alive at `W` (placebo:
  "survived its window").
- **Every alternative runs to H5000 (loop index 4999) or death, in both populations (A1).**
  Every fatal and placebo branch's H5000 mass integral is therefore exact (dead frames count
  0; the hero is terminal), and placebo harm is an exact H5000 delta against the census
  original, not a window-truncated one.
- **Recursion.** For each recursive scope (`all`, `in_streak`, `pre_entry`, `delta_le_32`)
  the best-by-mass selected path, if it dies again before H5000, is rescued again around its
  new death `d2` with the same scope's points, up to **3 recursive rescues after the first**
  (at most 4 interventions per episode; G at 1, 2, 3 and 4 interventions is reported). Greedy:
  only the selected path is recursed, so the recursive oracle is a lower bound on the true
  multi-intervention oracle.
  - **Anchor.** The new streak start `s2` is read from the path's **full** decision lineage
    (its parents' decisions before its own fork frame, then its own), so a streak that began
    before the last override is anchored at its true start and the in-streak grid
    `s2 + 4j` matches the level-1 definition. Only points after the path's last override
    are eligible (earlier points would rewrite an earlier intervention); the step records
    how many in-scope points that excluded.
  - **Stop: death not in `no_spacious`.** If the path's fatal decision is not `no_spacious`
    (for example a `kept` head-on death), it has no streak to anchor on and that scope's
    recursion stops there with `stopped = "death_not_in_no_spacious"` (the gain so far is
    kept). All 69 census deaths and every natural continuation death seen in development were
    `no_spacious`; non-`no_spacious` deaths were seen only as immediate deaths of forced
    alternatives, which best-by-mass never selects.
  - **Errors.** An unexpected exception inside one scope's recursion (anything but a
    fidelity, safety or INVALID stop) is recorded, stops that scope with
    `stopped = "error"`, and flags the episode incomplete (section 6). It never crashes the
    shard.
- **CPU caps** (safety valves; deterministic results otherwise): 300 process-CPU seconds per
  branch and 7,200 per episode. A capped branch is censored at its last frame (mass-integral
  lower bound; rescued only if it reached `W`); an episode that hits its cap is flagged
  incomplete.
- **Retry of incomplete episodes.** After a shard finished, `run --retry-incomplete` re-runs
  only its episodes whose latest attempt is flagged incomplete or has CPU-capped branches, as
  `episodes/<key>.attempt-<n>.json`, with CPU caps that may only be raised (recorded in
  `intent-retry-<n>.json`). Results are deterministic, so a retry with a higher cap is the
  result a higher-cap first run would have produced. `merge` uses each episode's latest
  attempt, and any failed fidelity check in any attempt makes the run INVALID.

## 5. Outputs (`merged/summary.json`)

- `G` per scope and selection rule, pooled over all 180 census episodes (survivors and
  unrescued deaths contribute 0) and per mix (60 each), with 95% bootstrap CIs.
  - **best-by-mass** (the oracle): per episode `max(0, max_branch MI - MI_original)`, level 1
    and recursive, and the recursive gain at 1, 2, 3 and 4 interventions (`best_rec_d1..d4`;
    `d3` is the "three interventions in total" reading of the design).
  - **highest-Q survivor**: at the first point (chronological) of the scope that has at least
    one rescued alternative, the rescued alternative with the highest masked Q (ties: lowest
    action index); 0 if none. Level 1. Reported signed (`hq_first`) and floored at 0
    (`hq_first_floored`). `chaos inflation = G_best_L1 - G_hq_first_floored` (both floored).
    The last-point variant is reported too.
  - Every pooled CI also reports the non-zero world count, a BCa upper bound and a seed-level
    t upper bound next to the pre-registered percentile bound (the gains are zero-inflated
    and skewed).
- Per-world gain distribution: quantiles, SD over 180 episodes and per mix; the per-mix gate
  MDE of section 6 with a world-bootstrap CI of `G[m] / MDE_gate[m]`; and the pre-A1 pooled
  `MDE_probe` (no gate noise) as a sensitivity.
- Random-alternative rescue rate, avoid rate, re-death-within-300 rate and **mean signed
  gain** per `Delta` and per in-streak offset (the chaos baseline): mean over episodes of the
  per-point means. The near/far gradient `Gamma` of section 6 with its cluster bootstrap.
- Re-death within 300 frames: hero-level `R300` per scope (section 6), and the pre-A1
  branch-level share of all death-avoiding alternatives that re-die (a chaos diagnostic).
- Placebo harm (13 runs, exact H5000 deltas): death-in-window and death-before-H5000 rates
  and mass delta for a random alternative, the highest-Q alternative and each feature's
  argmax, per point label.
- Per-branch features at every level-1 point, per action: masked Q and its rank (second-best
  flag), v2 one-step count (and `need`), v7 tail-aware post-move area (v7 cap), v9 **soft**
  forecast area at `k = 4, 8, 16` (`OpponentForecastVeto`'s area model, vendored verbatim
  from branch `veto-v9`, see `vendored_safety_veto_v9.py`), v6 head-risk and waived flags,
  and **door slack** (definition below). For each feature: AUC (rescued vs not, all
  masked-legal actions at a point including v8's own, pooled pairs within points), top-1 pick
  rate against chance, and one-shot rule gain at the streak start / harm at the placebo run
  start.
- **Door slack** (the design names it without a definition; this is the definition used).
  For action `a`: post-move body by v5's exact move model; exits = free cells (not on any
  live snake's decision-time body, in bounds) lying in a static component (all decision-time
  bodies walls) of at least v2's `need` cells. The hero floods from its post-move head at one
  cell per frame (head at frame 1), through cells not on other snakes' bodies, its own
  post-move body released by steps (v3's `own_body_release`, slack 1), to depth 64. Each
  exit `c` reached at frame `T(c)` closes at `close(c)` = v9's hard block map at `k = 16`
  (opponent head arrival with v6's head-on race rule; 17 when no opponent arrives).
  `door_slack(a) = max_c min(close(c), 17) - T(c)`, or `-65` when no exit is reached
  (higher = the hero reaches an opening with frames to spare).
- `decision.json` carries the outcome, every check, the inputs, and non-binding annotations:
  the pre-A1 pooled MDE, the branch-level re-death share, G by intervention depth, the
  highest-Q-survivor G and chaos inflation for `in_streak` and `delta_le_32`, and the outcome
  the superseded pre-A1 rule would have given.

## 6. Pre-registered decision rule (amended by A1 before any run; do not edit)

<!-- DECISION-RULE-BEGIN -->
Amendment A1 (2026-10-04, written before `plan` and before any population run). Thresholds
are unchanged from the pre-registration commit 3565b5c; the R300 and MDE definitions were
corrected, a chaos guard was added to GO-B, and INCOMPLETE now covers both populations.

Quantities (fatal population; denominators are all 180 census episodes unless stated):

- `G_in_streak`, `G_delta_le_32`: pooled mean recursive best-by-mass gain in scope
  `in_streak` / `delta_le_32` (level 1 plus at most 3 recursive rescues after it).
- `G_in_streak[m]`: the same mean over the 60 episodes of mix `m`.
- `upper95(X)`: the 97.5th percentile of the cluster bootstrap of `X` (B = 10000, numpy
  `default_rng(20261004)`, the 60 world seeds resampled with replacement, each seed carrying
  its three mix episodes); `lower95(X)` is the 2.5th percentile of the same bootstrap.
- `MDE_gate[m] = (c_final + z_0.80) * sqrt(SD_probe[m]^2 + SD_strict[m]^2) / sqrt(249)`, with
  `c_final` the final efficacy boundary of `sequential_gate_plan(249)` (2.1734),
  `z_0.80 = 0.841621`, `SD_probe[m]` the sample SD (ddof 1) of the 60 per-episode
  `in_streak` recursive gains of mix `m` (zeros included), and `SD_strict[m]` the paired SD
  per world of the v8 strict gate (v7 -> v8, receipt 29b1f7f6): frozen 136.4, mixed 124.1,
  scripted 165.0.
- `R300` (hero level): over the fatal episodes whose `in_streak` level-1 best-by-mass
  alternative gains mass over the original and is alive after the original fatal frame, the
  fraction whose selected alternative dies at a loop index in `(d, d + 300]`. Undefined when
  no episode qualifies.
- `Gamma` (near/far chaos gradient): over the fatal episodes that have a `Delta = 128` point,
  the mean of `mean_L(best_L) - best_128`, where `best_L` is the level-1 best-by-mass gain
  (floored at 0) at the single point with label `L`, and `L` ranges over
  `Delta in {32, 16, 8, 4, 0}` (each term is the best of one point's alternatives).
  `lower95(Gamma)` uses the cluster bootstrap above over those episodes' world seeds.

Outcome, evaluated in this order (the first that holds):

1. `INVALID` if any fidelity check (F1-F4) fails in any attempt or the census inputs fail
   provenance checks.
2. `INCOMPLETE` if a population episode is missing, the final attempt of any population
   episode (fatal or placebo) is flagged incomplete (its episode CPU cap or a recursion
   error), or more than 1% of level-1 branches (both populations) were CPU-capped.
3. `GO-A` if `G_in_streak >= +20` AND `G_in_streak[m] >= 2 * MDE_gate[m]` in at least 2 of
   the 3 mixes AND `R300 < 0.50` (undefined `R300` fails this clause).
4. `GO-B` if `G_delta_le_32 >= +50` AND `lower95(Gamma) > 0` (no qualifying episode fails
   this clause).
5. `STOP` if (`upper95(G_in_streak) < +10` AND `upper95(G_delta_le_32) < +25`) OR
   `R300 >= 0.50`. A hero-level `R300 >= 0.50` gives STOP even when the gain clauses of
   GO-A hold: rescues that mostly die again within 300 frames are delays, not rescues.
6. Otherwise `RERUN`: rerun the census protocol on a fresh local namespace (~180 worlds),
   rerun this probe on it, and decide again with this rule.
<!-- DECISION-RULE-END -->

### 6a. The superseded pre-registration (commit 3565b5c, verbatim, not binding)

```text
Quantities (fatal population; denominators are all 180 census episodes):

- `G_in_streak`, `G_delta_le_32`: pooled mean recursive best-by-mass gain in scope
  `in_streak` / `delta_le_32` (level 1 plus at most 3 recursive rescues).
- `upper95(X)`: the 97.5th percentile of the cluster bootstrap of `X` (B = 10000, numpy
  `default_rng(20261004)`, the 60 world seeds resampled with replacement, each seed carrying
  its three mix episodes).
- `MDE_probe = (c_final + z_0.80) * SD / sqrt(249)` with `c_final` the final efficacy
  boundary of `sequential_gate_plan(249)` (2.1734), `z_0.80 = 0.841621`, and `SD` the sample
  SD (ddof 1) of the 180 per-episode `in_streak` recursive gains (zeros included).
- `R300`: in scope `in_streak` at level 1, over the fatal episodes with at least one
  alternative branch that avoids the original death, the mean of the per-episode fraction of
  those avoiding branches that die within 300 frames after the original death frame.
  Undefined when no episode qualifies.

Outcome, evaluated in this order (the first that holds):

1. `INVALID` if any fidelity check (F1-F4) fails or the census inputs fail provenance checks.
2. `INCOMPLETE` if a population episode is missing, any fatal episode hit its episode CPU cap,
   or more than 1% of level-1 branches were CPU-capped.
3. `GO-A` if `G_in_streak >= +20` AND `G_in_streak >= 2 * MDE_probe` AND `R300 < 0.50`
   (undefined `R300` fails this clause).
4. `GO-B` if `G_delta_le_32 >= +50`.
5. `STOP` if (`upper95(G_in_streak) < +10` AND `upper95(G_delta_le_32) < +25`) OR
   `R300 >= 0.50`.
6. Otherwise `RERUN`: rerun the census protocol on a fresh local namespace (~180 worlds),
   rerun this probe on it, and decide again with this rule.
```

`decision.json` reports the outcome this superseded rule would give
(`annotations.original_rule_outcome_not_binding`).

### 6b. Why A1 (review of the harness and the 2-death smoke; no population data seen)

- **R300 measured the wrong population.** The design asks whether "<50% of rescued heroes die
  again within 300 frames". The pre-A1 metric averaged, per episode, the re-death share over
  *all* death-avoiding alternatives (mostly random perturbations past the point of no
  return, many delaying death by a frame or two). It is always at least the hero-level rate
  and sat at 1.0 in both smoke deaths; it would have made GO-A practically unreachable and
  STOP near-certain whatever the oracle's own rescues did. A1 measures the oracle-selected
  rescue (hero level). The branch-level share stays as a chaos diagnostic.
- **The MDE clause was nearly vacuous and pooled.** The strict gate it stands in for is per
  mix (2 of 3 mixes must cross, one-sided alpha/3 each). An SD taken from the oracle's own
  non-negative gains scales with the gains, so `G >= 2 * MDE_probe` reduced to
  `mean/SD >= 0.38`, a breadth condition with no allowance for the paired noise a real
  layer's strict gate faces (124-165 per world in the v8 strict run). A1 asks for twice the
  per-mix gate MDE including that noise, in 2 of 3 mixes, so GO-A means "a layer capturing
  half the ceiling would still be detectable by the strict gate".
- **GO-B had no chaos guard.** The population is selected on deaths, every alternative is
  credited to H5000, and best-of-many-draws selection rewards pure sensitivity to initial
  conditions (in the early smoke death the random-alternative mean gain was about the same
  at `Delta = 128` as at `Delta <= 32`). A1 requires the near-death points to beat the far
  point draw for draw (`lower95(Gamma) > 0`), so GO-B cannot fire on chaos alone. When it
  fails, the outcome falls through to STOP or RERUN.
- **INCOMPLETE** now covers placebo episodes and recursion errors, and refers to each
  episode's final attempt (retries, section 4).

## 7. Compute and safety

- Local Mac only, $0. One process per shard, each holding one shared CPU slot lock (pool 3:
  slot 3, then 1, then 2) at
  `/Users/josenunez/Projects/ml/snake-dqn-artifacts/pqn-followup-20260909`, 2 torch threads.
  At most 3 shards. A shard also holds `<root>/.shard-<k>.lock` (non-blocking `flock`) for its
  whole life, so a second process for the same shard (a mistaken resume while the first
  still runs) is refused.
- AC power (`pmset -g batt`) and lid open (`ioreg -r -k AppleClamshellState` = `No`) are
  checked at launch (refusal) and polled every 15 s by a monitor thread; the simulation
  pauses inside the frame loop while either is false and stops the shard (exit 4, resume
  later) after one pause longer than `--max-pause-seconds` (default 3600).
- Thermal: `research/compute/thermal_guard.py` reads `pmset -g therm` (thermal and
  performance warning levels, CPU speed and scheduler limits; fails closed) **before every
  episode and before every branch point** (level 1 and recursion; seconds to about a minute
  apart). A not-ok reading backs off 60 s up to 5 times, then stops the shard (exit 4,
  resume later). The guard's episode-slowdown detector is fed per-episode normalized wall
  time, but with about 27 episodes per shard and its 12-episode baseline plus 8-episode
  window it can at most cause a late pause and can never stop a run: **the active thermal
  protection is the pmset part.**
- Output root `/Users/josenunez/Projects/ml/snake-dqn-artifacts/oracle-rescue-20261004/run-v1`.
  All outputs are create-only; per-episode results are written atomically (`link` of a
  finished temp file), so a stopped or killed shard resumes with `--resume` and skips finished
  episodes. Exit codes: 0 done, 2 refused, 3 INVALID, 4 stopped for safety.
- `plan` refuses a dirty tree (real runs); `run` refuses unless HEAD is the plan's commit and
  the tree is clean. `merge` refuses until every shard wrote `summary.json`, no episode is
  missing and no episode is flagged incomplete (or the run is INVALID); `merge --partial`
  writes `merged-partial-<n>/` instead and never `merged/`.

## 8. Non-claims

- The oracle reads the true opponents' future. It is a ceiling, not a design: no realistic
  layer reaches it, and chaotic divergence inflates it (the highest-Q-survivor rule, the
  per-`Delta` random-alternative rates and the near/far gradient bound that inflation).
- One census namespace, 69 deaths: rates and gains are rough. CIs are bootstrap CIs over 60
  world seeds.
- Door slack and the v9 forecast features are cheap decision-time models (static opponent
  bodies, pessimistic opponent heads); their AUCs describe those models only.

## 9. Files, tests and the smokes (added after the pre-registration commit)

- `probe.py` (CLI: `plan`, `run`, `merge`), `engine.py` (hook, replay, fork, digests),
  `features.py`, `analysis.py` (selection rules, statistics, the decision, and the
  superseded rule for transparency), `vendored_safety_veto_v9.py` (byte-identical to
  `veto-v9:src/evaluation/safety_veto_v9.py`, git blob
  `88d9e438af83851ca136c782560c754ce021e572`; its v2-v8 imports are identical on `main`).
  `plan.json` records the decision-rule text and its sha256; `run` refuses if the README
  rule block changed after the plan.
- `tests/test_oracle_rescue_probe.py`: unit tests with every episode runner fatal (including
  the shard loop driven by stub runners: sentinel, resume refusal, safety stop, retry, shard
  lock, merge refusal), plus one opt-in tiny-world integration test
  (`SNAKE_ORACLE_TINY_ROLLOUT=1`) that checks F1-F4 and fork == replay on real (tiny)
  episodes.
- **Smoke 1** (pre-A1 code 754d4d2, scratch root, one slot, two deaths, full protocol, no
  caps): `fatal-frozen-3540219289` (death 4896, streak 73, 25 points, 74 alternatives) and
  `fatal-scripted-304421070` (death 207, streak 3, 7 points, 30 alternatives). F1-F4 passed
  in both; 118,264 simulated frames in 449 s (3.8 ms per frame), peak RSS 0.49 GB.
- **Smoke 2** (A1 code 5ba6898, scratch root, one slot, full protocol, no caps): the same two
  deaths plus `placebo-frozen-1864666428-s4171`. F1-F4 passed in all three. Both deaths'
  level-1 branches (frames, actions, stops, deaths, causes, MIs) and recursion chains are
  identical to smoke 1; the recursion steps now record the true streak start (for example
  `s2 = 4827` for the `delta_le_32` re-death at 4904, where the old log would have censored
  it at the 4809 override). The placebo's 24 alternatives all ran to frame 4999 or death (4
  died, exact deltas), with F3 forked and replayed first. 148,153 simulated frames in 550 s
  (3.7 ms per frame), peak RSS 0.53 GB; `merge --smoke` gave INCOMPLETE (79 episodes not
  run), as expected. Smoke numbers are not evidence.

## 10. Compute estimate

From the smoke speed (3.8 ms per simulated frame, **one shard running alone**) and the plan's
888 fatal and 108 placebo points (about 3.5 alternatives per point):

- Fatal level 1 (base, F3 and keep-v8 forks, alternatives): about 1.1 / 1.7 / 2.6 / 3.8 /
  6.9 slot-hours if 5 / 15 / 30 / 50 / 100% of alternatives are rescued (each rescued branch
  runs to H5000; an independent rebuild from the census gave the same numbers).
- Recursion: roughly 0.3-0.8 slot-hours at realistic rescue rates, more at very high ones.
- Placebo alternatives to H5000 (A1): about 0.75 slot-hours (most placebo branches survive).

Late deaths (the majority) rescue few alternatives (3 of 74 in smoke 1) and early deaths many
(25 of 30), so **about 3-4.5 slot-hours is expected**, i.e. **about 1-1.5 h wall on 3 slots**;
the bound for 100% rescue plus recursion is **about 8-9 slot-hours (about 3 h wall)**. Three
concurrent shards on 6 P-cores and 12 E-cores may run slower than the single-shard smoke.
The shard assignment balances an a-priori frame proxy, so shards can finish up to ~30 min
apart.

## 11. Commands (local Mac, $0; zsh-safe, no command held in a variable)

```bash
cd /Users/josenunez/.codex/worktrees/oracle-rescue/snake-dqn
PY=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
R=/Users/josenunez/Projects/ml/snake-dqn-artifacts/oracle-rescue-20261004

# 0. Tests (single process; the tiny integration test is opt-in)
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SNAKE_DQN_DEVICE=cpu \
  $PY -m pytest -q -p no:cacheprovider tests/test_oracle_rescue_probe.py
env SNAKE_ORACLE_TINY_ROLLOUT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SNAKE_DQN_DEVICE=cpu \
  $PY -m pytest -q -p no:cacheprovider tests/test_oracle_rescue_probe.py -k tiny

# 1. Plan (clean tree at the commit the shards will run from; reads the census only)
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py plan

# 2. Three shards, one tmux session each (AC power, lid open; each takes one slot lock)
for k in 1 2 3; do
  tmux new-session -d -s oracle-rescue-$k "cd $PWD && caffeinate -dimsu env SNAKE_DQN_DEVICE=cpu \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY research/oracle_rescue_20261004/probe.py run --shard $k \
>> $R/run-v1-shard$k.console.log 2>&1; echo exit=\$? >> $R/run-v1-shard$k.console.log"
done
sleep 20; ls $R/run-v1/shard-*/intent.json; grep -H exit= $R/run-v1-shard*.console.log
#    all three intent.json must exist; an early exit=2 means a refusal (e.g. no free slot)

# 3. Progress
tail -F $R/run-v1/shard-1/events.jsonl $R/run-v1/shard-2/events.jsonl \
  $R/run-v1/shard-3/events.jsonl
grep -H exit= $R/run-v1-shard*.console.log
#    exit=0 done; exit=3 the run is INVALID (every shard stops; nothing to resume);
#    exit=4 stopped for safety (AC, lid, thermal): resume that shard with step 4

# 4. Resume one shard K after exit=4 or a crash (same tmux form, appending to its log)
K=1
tmux new-session -d -s oracle-rescue-$K-r1 "cd $PWD && caffeinate -dimsu env \
SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY \
research/oracle_rescue_20261004/probe.py run --shard $K --resume \
>> $R/run-v1-shard$K.console.log 2>&1; echo exit=\$? >> $R/run-v1-shard$K.console.log"

# 5. Only if merge refuses because episodes are incomplete (episode cap, recursion error), or
#    the shard's episodes report CPU-capped branches: retry them with higher caps
#    (deterministic; the result equals a higher-cap first run). Set K to the shard first.
tmux new-session -d -s oracle-rescue-$K-retry1 "cd $PWD && caffeinate -dimsu env \
SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY \
research/oracle_rescue_20261004/probe.py run --shard $K --retry-incomplete \
--episode-cpu-seconds 21600 --branch-cpu-seconds 900 \
>> $R/run-v1-shard$K.console.log 2>&1; echo exit=\$? >> $R/run-v1-shard$K.console.log"

# 6. Merge and decide (refuses until every shard wrote summary.json and nothing is missing
#    or incomplete, unless the run is INVALID)
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py merge
cat $R/run-v1/merged/decision.json
```

Smoke (the commands that were run, with a scratch root `S`):

```bash
S=<scratch dir>
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py plan --root $S --smoke --shards 1
caffeinate -dimsu env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py run --root $S --shard 1 --smoke \
  --only fatal-scripted-304421070,fatal-frozen-3540219289,placebo-frozen-1864666428-s4171
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py merge --root $S --smoke
```
