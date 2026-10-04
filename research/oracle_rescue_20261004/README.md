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

**Amendment A2 (2026-10-04, still before `plan` and before any population run).** Approved by
the research loop owner after a statistics review found a dead zone between GO-A and STOP
(nearly every plausible outcome was RERUN, and a rerun could not change that). Thresholds are
unchanged again. A2 adds a STOP clause that mirrors GO-A's detectability, a binding in-streak
chaos guard to GO-A, a STOP clause for an in-streak ceiling that is chaos, draw-for-draw
(matched-k) near/far comparisons, and a bootstrap fix for unequal clusters (section 6; the
reasons and the bar the rule now implies are in 6b; the A1 rule is kept verbatim in 6c). It
also adds a descriptive scope `open_entry` (one extra branch point per death at its last open
moment, sections 3-5) that the decision rule does not read, and three protocol notes:
`merge` refuses while an episode still needs a retry, recursion errors need a code fix and a
new plan, and R300 windows are censored at the horizon. **A2 was revised the same day, after
a review of the A2 code and still before `plan`** (6b, the items marked revision): the rule
is terminal (at most one RERUN; stage 2 pools both census namespaces and is final),
`Gamma_in` compares the first three in-streak points (offsets 0, 4, 8) instead of all of
them, clause 5d needs GO-B to be closed too, and an `open_entry` point that does not
reproduce is excluded and reported instead of invalidating the run. The first A2 text is in
commit 2fd4685 (code 0f7a6b3); no plan or population run used it.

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
- **F2 keep-v8 identity.** At every branch point (and at each reproduced `open_entry` point
  that is not also a level-1 point, A2) a fork that forces v8's own final action is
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
- **Open-entry anchors (A2, descriptive; not part of F1).** Each frozen `open_entry` point
  (section 3) carries a decision record (the hero's base and final action, mask, length,
  v2 counts, masked Q). For 45 of the 61 points it is the census death-window record
  itself; the other 16 lie before the census window and come from the diagnostic's
  same-seed re-captures, which equal the census window bit for bit on all 1,920 decisions
  both recorded (Q included) and match the census decision series (`changed`, `boost`) at
  the point. `plan` checks every point against the census (read only: the decision series
  for all 61, the full record for the 45 in-window points, and that each point's
  `in_census_window` flag agrees with the window) and refuses on any mismatch. At run time
  the base replay records the decision at that frame; if it differs from the frozen record,
  that death's `open_entry` point is **excluded and reported** (`open_entry.not_reproduced`
  in the summary, `open_entry_not_reproduced` in the merge), never branched from. That is
  not a fidelity failure: F1 already checks the census replay (trajectories, decision
  series, deaths) for every binding quantity, and the decision rule never reads
  `open_entry` (the A2 code review moved this out of F1 so that a slip in a descriptive
  input cannot void the binding run).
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
- **Descriptive scope `open_entry` (A2; not read by the decision rule, reported separately).**
  One extra point per death at its **last open moment**: the last decision at which some
  masked-legal move still reached open space, i.e. a v7-style tail-aware post-move area at
  v8's own area cap (`max(1, min(max(32, 2 L), 4096, open cells))`). It was determined for 61
  of the 69 deaths by a read-only diagnostic over the census death windows (and longer
  same-seed re-captures of 16 deaths); the other 8 are censored (no open move within the
  captured decisions). The points are frozen, with their decision records and the
  diagnostic's areas, in `open_entry_points.json` (sha256 pinned in `probe.py` and recorded
  in `plan.json`; built by `build_open_entry.py`). Each death is classed once, at freezing:
  - **decisive** (9): the hero chose a region smaller than 1.5 times its length (its
    census fatal length, as in the diagnostic) while another masked-legal move reached open
    space;
  - **control** (46): the hero's own move already reached open space;
  - **other** (6): the hero's move did not reach open space but its region was at least 1.5
    times its length.
  An `open_entry` point is never part of `all`, `pre_entry`, `in_streak`, `delta_le_32`, a
  single-label scope, Gamma, the CPU-capped share or the features, so every quantity of the
  decision rule is unchanged by it. When its frame coincides with a level-1 point, that
  point's branches are reused (identical by construction). A point whose replayed decision
  does not reproduce its frozen record is excluded and reported (section 2).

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
    shard. **A recursion error needs a code fix and a new plan (A2 note):** the probe is
    deterministic, so `--retry-incomplete` would reproduce the error (it skips episodes whose
    only problem is a recursion error), and a fixed commit cannot run under the old plan
    (`run` refuses unless HEAD is the plan's commit). Fix the code, commit, write a new plan
    under a new root and run every shard again; `merge` names such episodes when it refuses.
- **Open entry (A2, descriptive).** At a death's `open_entry` point `b` the base replay also
  snapshots the world and records the decision (checked against the frozen record; a point that
  does not reproduce is excluded, section 2). After the recursion, every masked-legal
  alternative at `b` (excluding v8's own final action) is branched once from that snapshot, with
  no recursion, and plays on against the true opponents to H5000 or death like every other
  alternative; a keep-v8 fork at `b` is checked for F2 identity. Rescued = alive at
  `W = min(d + 300, 4999)`. Open-entry branches have their own CPU accounting: the 300-second
  branch cap applies, the episode cap is checked before each branch but never sets the
  episode's binding incomplete flag, and open-entry caps make the episode eligible for
  `--retry-incomplete` (`merge` refuses until they are retried; see below). A keep-v8 F2
  mismatch at an `open_entry` point is a binding F2 failure (INVALID): it tests the same fork
  machinery as every other branch.
- **R300 horizon censoring.** `W = min(d + 300, 4999)`: for a death at `d > 4699` the
  re-death window is cut at the horizon, so an alternative alive at 4999 counts as rescued
  and not re-dying even if it would have died before `d + 300` in a longer episode. The
  same censoring applies to every rescue rate (including `open_entry`).
- **CPU caps** (safety valves; deterministic results otherwise): 300 process-CPU seconds per
  branch and 7,200 per episode. A capped branch is censored at its last frame (mass-integral
  lower bound; rescued only if it reached `W`); an episode that hits its cap is flagged
  incomplete.
- **Retry of incomplete episodes.** After a shard finished, `run --retry-incomplete` re-runs
  only its episodes whose latest attempt is flagged incomplete or has CPU-capped branches, as
  `episodes/<key>.attempt-<n>.json`, with CPU caps that may only be raised (recorded in
  `intent-retry-<n>.json`). Results are deterministic, so a retry with a higher cap is the
  result a higher-cap first run would have produced. `merge` uses each episode's latest
  attempt, and any failed fidelity check in any attempt makes the run INVALID. **A2:**
  without `--partial`, `merge` refuses while any latest attempt still needs a retry (episode
  cap, or CPU-capped level-1, recursion or open-entry branches) or more than 1% of level-1
  branches are CPU-capped, and prints each such episode's capped-branch counts. Because a
  single capped branch anywhere makes its episode need a retry, **a binding `merged/` has
  zero CPU-capped branches after retries**, and outcome 2's "more than 1% capped" clause can
  only matter for a `--partial` merge (a change from A1, where up to 1% capped level-1
  branches could be decided on; retries are deterministic and a capped branch is rare at
  300 CPU seconds for at most 5,000 frames).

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
  MDE of section 6 with the pre-registered world-bootstrap CI of `Ratio[m] = G[m] /
  MDE_gate[m]` (binding since A2: STOP clause 5c); and the pre-A1 pooled `MDE_probe` (no gate
  noise) as a sensitivity.
- Random-alternative rescue rate, avoid rate, re-death-within-300 rate and **mean signed
  gain** per `Delta` and per in-streak offset (the chaos baseline): mean over episodes of the
  per-point means, with the mean number of alternatives per label. The matched-k near/far
  gradients `Gamma` (GO-B) and `Gamma_in` (GO-A, first three in-streak points) of section 6
  with their cluster bootstraps, the mean number of alternatives per compared label and the
  mean `k`; non-binding annotations: the unmatched A1 `Gamma`, and `Gamma_in` over every
  in-streak point (the first A2 text) and at the streak start alone.
- **`open_entry` (A2, descriptive, never read by the decision rule).** Per class (decisive
  9, control 46, other 6): the rescue rate (alive at `W = min(d + 300, 4999)`) of the
  forced **open** alternatives (frozen area at the cap), of all alternatives, and whether
  any alternative was rescued; the mean signed mass gain (`MI - MI_original`) of the open
  alternatives and of all alternatives, and the best-by-mass gain (floored); the
  decisive-minus-control gap of each with a stratified bootstrap 95% CI (deaths resampled
  within each class, B = 10000, `default_rng(20261007)`). For the 9 decisive deaths, each
  open alternative's speed mode (normal 0-2, boost 3-5) against the hero's own move, its
  outcome and gain, and the rescue rate of other-mode versus same-mode open moves (v8's v7
  re-rank never switches speed mode). Also: how often the probe's live v7 area at `b`
  agrees with the frozen diagnostic area, shared points, CPU caps, and the points excluded
  because their replayed decision did not reproduce (`not_reproduced`, with the mismatches).
  The merged fidelity table counts the `open_entry` keep-v8 forks checked for F2.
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
- `decision.json` carries the outcome, the stage (1, or 2 from `pool`), every check, the
  terminal resolution at stage 2, the inputs, and non-binding annotations:
  the pre-A1 pooled MDE, the branch-level re-death share, G by intervention depth, the
  highest-Q-survivor G and chaos inflation for `in_streak` and `delta_le_32`, and the
  outcomes the superseded pre-A1 and A1 rules would have given. The stage-2 `pool` command
  writes `<stage-2 root>/merged-stage2/{summary,decision}.json` (the binding stage-2
  decision); the stage-2 namespace's own `merge` is marked non-binding.

## 6. Pre-registered decision rule (amended by A1 and A2 before any run; do not edit)

<!-- DECISION-RULE-BEGIN -->
Amendment A2 (2026-10-04, written before `plan` and before any population run, and revised
the same day after a review of the A2 code, still before `plan`; it amends Amendment A1,
which section 6c keeps verbatim). Thresholds are unchanged from the pre-registration commit
3565b5c and from A1. A2 adds a STOP clause that mirrors GO-A's detectability (5c), a binding
in-streak chaos guard to GO-A, a STOP clause for an in-streak ceiling that is chaos while
GO-B is closed (5d), draw-for-draw near/far comparisons, divides every cluster bootstrap
draw by the number of episodes it drew, and makes the rule terminal: at most one RERUN,
after which a pooled stage-2 decision is final.

The descriptive `open_entry` scope (section 3) enters no quantity and no clause of this
rule. It can only stop the run fail-closed: the keep-v8 fork at an `open_entry` point that
is not also a level-1 point is part of F2 (outcome 1), and CPU-capped `open_entry` branches
must be retried before `merge` writes `merged/` (section 4). An `open_entry` point whose
replayed decision differs from its frozen record is excluded from that scope and reported;
it is not a fidelity failure.

Stages. Stage 1 is the census namespace `apex-veto-v8-census-v1` (180 episodes, 60 per
mix). Stage 2 exists only after a stage-1 RERUN (outcome 6): the census protocol is rerun
once on a fresh local namespace (~180 worlds), this probe is rerun on it, and every quantity
below is recomputed over both namespaces pooled (about 360 census episodes, 120 per mix):
each (namespace, world seed) is one cluster of the cluster bootstrap, the `Ratio[m]`
bootstrap resamples the episodes of mix `m` of both namespaces, `SD_probe[m]` is taken over
those episodes, and `SD_strict[m]`, `c_final` and `sqrt(249)` are unchanged. Outcomes 1 and
2 cover both namespaces' runs. The stage-2 outcome is final.

Quantities (fatal population; denominators are all census episodes of the stage, 180 at
stage 1, unless stated):

- `G_in_streak`, `G_delta_le_32`: pooled mean recursive best-by-mass gain in scope
  `in_streak` / `delta_le_32` (level 1 plus at most 3 recursive rescues after it).
- `G_in_streak[m]`: the same mean over the episodes of mix `m` (60 at stage 1).
- `upper95(X)`: the 97.5th percentile of the cluster bootstrap of `X` (B = 10000, numpy
  `default_rng(20261004)`, the world seeds resampled with replacement, each seed carrying
  its episodes of `X`'s population, i.e. its three mix episodes for the pooled G; each draw
  is the mean over the episodes it drew); `lower95(X)` is the 2.5th percentile of the same
  bootstrap.
- `MDE_gate[m] = (c_final + z_0.80) * sqrt(SD_probe[m]^2 + SD_strict[m]^2) / sqrt(249)`, with
  `c_final` the final efficacy boundary of `sequential_gate_plan(249)` (2.1734),
  `z_0.80 = 0.841621`, `SD_probe[m]` the sample SD (ddof 1) of the per-episode `in_streak`
  recursive gains of mix `m` (zeros included), and `SD_strict[m]` the paired SD per world
  of the v8 strict gate (v7 -> v8, receipt 29b1f7f6): frozen 136.4, mixed 124.1, scripted
  165.0.
- `Ratio[m] = G_in_streak[m] / MDE_gate[m]`. `upper95(Ratio[m])` and `lower95(Ratio[m])` are
  the 97.5th and 2.5th percentiles of a bootstrap of `Ratio[m]` over the episodes (world
  seeds) of mix `m`, resampled with replacement (B = 10000, numpy `default_rng(20261006)`,
  a fresh generator with that seed for each mix), with `SD_probe[m]` and hence `MDE_gate[m]`
  recomputed in every draw.
- `R300` (hero level): over the fatal episodes whose `in_streak` level-1 best-by-mass
  alternative gains mass over the original and is alive after the original fatal frame, the
  fraction whose selected alternative dies at a loop index in `(d, d + 300]`. Undefined when
  no episode qualifies. Horizon censoring: for `d > 4699` the window ends at loop index 4999,
  and a selected alternative alive at 4999 counts as not dying again.
- `best_k(p)` (matched draws): at point `p` of an episode, the expected largest floored gain
  `max(0, MI - MI_original)` among `k` of `p`'s alternatives drawn without replacement,
  computed exactly over all `k`-subsets (no random subsample). `k` is the smallest number of
  alternatives among the episode's compared points that have any; a compared point without
  alternatives scores 0.
- `Gamma` (GO-B near/far gradient): over the fatal episodes that have a `Delta = 128` point,
  the mean of `mean_L(best_k(L)) - best_k(128)`, where `L` ranges over the episode's points
  with `Delta in {32, 16, 8, 4, 0}`, and `k` is taken over those points and the
  `Delta = 128` point.
- `Gamma_in` (GO-A in-streak near/far gradient): over the same episodes, the mean of
  `mean_j(best_k(s + 4j)) - best_k(128)` over the episode's first three in-streak points
  (`j = 0, 1, 2`, i.e. offsets 0, 4 and 8; fewer when the streak is shorter), with `k`
  taken over those points and the `Delta = 128` point.
- `lower95(Gamma)`, `upper95(Gamma)`, `lower95(Gamma_in)` and `upper95(Gamma_in)` use the
  cluster bootstrap above over those episodes' world seeds; `Gamma` and `Gamma_in` without a
  bound are the point estimates (the means).

Outcome, evaluated in this order (the first that holds):

1. `INVALID` if any fidelity check (F1-F4) fails in any attempt or the census inputs fail
   provenance checks.
2. `INCOMPLETE` if a population episode is missing, the final attempt of any population
   episode (fatal or placebo) is flagged incomplete (its episode CPU cap or a recursion
   error), or more than 1% of level-1 branches (both populations) were CPU-capped.
3. `GO-A` if `G_in_streak >= +20` AND `G_in_streak[m] >= 2 * MDE_gate[m]` in at least 2 of
   the 3 mixes AND `R300 < 0.50` (undefined `R300` fails this clause) AND
   `lower95(Gamma_in) > 0` (no qualifying episode fails this clause).
4. `GO-B` if `G_delta_le_32 >= +50` AND `lower95(Gamma) > 0` (no qualifying episode fails
   this clause).
5. `STOP` if any of the following holds:
   - (5a) `upper95(G_in_streak) < +10` AND `upper95(G_delta_le_32) < +25`;
   - (5b) `R300 >= 0.50`: rescues that mostly die again within 300 frames are delays, not
     rescues, so this gives STOP even when the gain clauses of GO-A hold;
   - (5c) `upper95(Ratio[m]) < 2` in at least 2 of the 3 mixes AND GO-B does not hold
     (implied by the order, stated so the clause reads alone): even at the optimistic end of
     its CI, the in-streak ceiling is below twice the per-mix gate MDE (computed with the
     oracle's own gain SD) in two of three mixes;
   - (5d) `upper95(Gamma_in) <= 0` AND GO-B is closed (`G_delta_le_32 < +50` or
     `upper95(Gamma) <= 0`): draw for draw, the first in-streak points gain no more than the
     point 128 frames before the streak, so GO-A cannot hold, and GO-B cannot either.
6. Otherwise:
   - at stage 1, `RERUN`: run stage 2 (see Stages) and decide once more with this rule on
     the pooled data. Given 1-5, a stage-1 RERUN means genuinely uncertain evidence: GO-A's
     mix clause fails while `upper95(Ratio[m]) >= 2` in at least 2 mixes (some mix has
     `Ratio[m] < 2 <= upper95(Ratio[m])`, so the 2-of-3 count is unsettled); or GO-A's mix
     clause holds while `R300` is undefined, `Gamma_in` is undefined,
     `lower95(Gamma_in) <= 0 < upper95(Gamma_in)`, or `upper95(Gamma_in) <= 0` with GO-B
     open (`G_delta_le_32 >= +50` and `lower95(Gamma) <= 0 < upper95(Gamma)`);
   - at stage 2, never RERUN (terminal): `GO-A` if `G_in_streak >= +20`, GO-A's mix clause
     holds, `R300 < 0.50` and `Gamma_in > 0`; otherwise `GO-B` if `G_delta_le_32 >= +50` and
     `Gamma > 0`; otherwise `STOP`.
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

### 6b. Why the amendments (A2, then A1; no population data seen for either)

**A2 (2026-10-04; statistics review of A1, approved by the research loop owner before `plan`;
revised after a review of the A2 code, still before `plan`).**

- **Dead zone between GO-A and STOP (blocker).** With `k = (c_final + z_0.80) / sqrt(249)`
  (0.191) and `SD_strict` 136.4 / 124.1 / 165.0, A1's GO-A needs `G_in_streak[m] >= 2 *
  MDE_gate[m]`, which with realistic per-rescue gains means rescuing roughly 75-90% of a
  mix's deaths, while A1's STOP (`upper95(G_in_streak) < +10`) already fails at about 10-15%
  rescued. Almost every plausible outcome was therefore RERUN, and a rerun at the same size
  has the same resolution, so it could not leave the band. A2's clause 5c mirrors GO-A's
  detectability: STOP when even the optimistic end (`upper95`) of `Ratio[m]` is below 2 in
  2 of 3 mixes and GO-B fails. RERUN now needs a mix whose ratio CI reaches 2 while its point
  estimate does not (or an undefined or uncertain guard).
- **Terminal stage 2 (revision; blocker of the A2 code review).** The first A2 text called
  that residue something "more data can resolve", but its RERUN reran the census at the same
  size and decided on the new sample alone: nothing pooled, no terminal rule. For a true
  ratio between about 1.4 and 2, the band where the oracle rescues most deaths but the
  rescued heroes hold rather than grow their mass, the point estimate stays below 2 and the
  upper bound at or above 2, so the rerun returned RERUN again with probability about
  0.9-1.0: the original dead zone, moved into the high band. Pooling alone does not end it
  (at a true ratio of 1.85 the pooled upper bound is still about 2.3). The revision runs
  stage 2 on both namespaces pooled and makes it final: whatever is still uncertain there is
  decided on the pooled point estimates (GO-A, else GO-B, else STOP), so there is at most
  one rerun and a second RERUN cannot occur (a unit test). A census-grounded check with the
  real analysis code (each death's gain = its census mass at death held, or grown, to
  H5000, a random share `p` of deaths rescued, guards passing; stage 2 pools the census
  with a resampled second namespace; 100 draws per cell; ratio bootstrap B = 2000 in this
  check only): at hold-mass, `p` <= 0.6 gives STOP at stage 1 (97-100%), `p` = 0.8 gives
  RERUN 84% and then STOP, `p` = 1.0 gives RERUN 100% and then STOP 88% / GO-A 12%; with
  1.25x growth, `p` = 0.8 gives RERUN 94% (then STOP 93 of 94) and `p` = 1.0 gives GO-A at
  stage 1; with 1.5x growth, `p` = 0.8 gives GO-A 53% at stage 1 and RERUN 47% (then GO-A
  12, STOP 35). Under the first A2 text the same stage-2 cells returned RERUN again in up to
  83% of draws (hold-mass, `p` = 1.0).
- **The bar this implies, in plain words.** STOP says: "even optimistically, a rescue layer
  that captured half of the oracle's in-streak ceiling would be too small for the strict
  gate to detect in two of the three mixes" (approximately: `MDE_gate` uses the oracle's own
  gain SD, and a layer capturing half of every gain has half that SD, so when `SD_probe` is
  much larger than `SD_strict` the half-gain layer is a little more detectable than the
  clause assumes: by about 5-12% at the census hold-mass gains, more for very skewed
  gains). GO-A still says: "at the point estimate, it would be detectable in two of
  three mixes". For orientation (constant gain `X` per rescued death, 24 / 19 / 26 deaths in
  the frozen / mixed / scripted mix of 60 episodes, the pre-registered ratio bootstrap): with
  `X = 250`, a mix counts toward STOP up to a mean gain of about 38-50 per episode (about
  40-50% of its deaths rescued) and toward GO-A from about 67-79 (about 70-85% rescued); with
  `X = 400`, up to about 40-47 (about 30% rescued) and from about 80-93 (about 55-65%
  rescued). So, per mix, an oracle gain below roughly 40-50 mass units per episode points to
  STOP, one above roughly 70-90 points to GO-A, and the band in between is RERUN at stage 1
  and decided on the pooled point estimate at stage 2. **Census-grounded orientation:** if a
  rescued hero merely holds its mass at death until H5000, the census deaths are worth about
  141 / 152 / 170 per rescued death (frozen / mixed / scripted), and even rescuing all of
  them gives ratios 1.85 / 1.73 / 2.01, one mix passing: RERUN at stage 1, then most likely
  STOP. In practice GO-A means "the oracle rescues nearly every death AND the rescued hero
  keeps growing" (about 1.25x its death mass by H5000 with every death rescued, or about
  1.5x with 80% rescued, where it is still close to a coin flip). A concrete case (a unit
  test): `G_in_streak[m] = 35` in every mix (9 of 60 episodes gaining 233.3 each) has
  `upper95(Ratio[m])` 1.79 / 1.90 / 1.57, so it is STOP under A2, while A1 would have
  returned RERUN.
- **GO-A had no chaos guard.** A1 guarded GO-B only. The in-streak oracle takes the best of
  up to ~5 alternatives at each of up to ~25 points, so best-of-draws chaos can inflate it
  just as it can GO-B's. A2 requires `lower95(Gamma_in) > 0` (the first in-streak points
  beat the point 128 frames before the streak, draw for draw) for GO-A.
- **`Gamma_in` near set (revision).** The first A2 text averaged `best_k` over every in-streak
  point. In the census the in-streak point counts are median 6, Q3 10, max 21 (29% of deaths
  have one), and late points are mostly past the point of no return and score about 0 under any
  hypothesis, so a real rescue at the streak start was diluted: 7 in-streak points of which only
  the streak start rescues (1 of 2 alternatives, +200) against a far point whose 5 alternatives
  include one +100 (`best_2` = 40) gave `Gamma_in` = 200 / 7 - 40 = -11.4, although the start
  beats the far point by 160 (a unit test). The revision compares the first three in-streak
  points (offsets 0, 4 and 8, where a decision-time layer entering `no_spacious` would act):
  +26.7 in that example. Dilution among those three remains possible (a rescue at the start
  only, against a far point at `best_2` = 80, still gives -13.3); the all-points and start-only
  variants are reported as annotations so that case is visible.
- **Clause 5d (revision).** STOP when `Gamma_in`'s whole CI is at or below 0, because then
  GO-A cannot hold and the in-streak ceiling is chaos, but only when GO-B is closed too
  (`G_delta_le_32 < +50`, or `Gamma`'s whole CI at or below 0). The first A2 text stopped
  even when GO-B's gain clause held with an uncertain guard; that case is now RERUN at stage
  1 and decided on the pooled point estimate at stage 2. Clause 5c keeps the owner-approved
  wording ("AND GO-B does not hold"), so it still stops in that case.
- **Matched-k near/far comparisons.** A1's `Gamma` compared the best of each point's own
  alternatives, so a point with 5 alternatives had more draws than one with 1; in-streak
  points (often 1-2 legal alternatives) would be compared with open pre-entry points
  (often 4-5). A2 compares the expected best of the same number `k` of draws at every
  compared point of an episode (`best_k`, computed exactly over all `k`-subsets, which is a
  seeded subsample averaged over every seed), and reports the mean number of alternatives
  per label and the mean `k`.
- **Bootstrap with unequal clusters.** A1's cluster bootstrap divided every draw by the
  original episode count. That is exact for the pooled G (every seed carries three
  episodes) but biased for `Gamma`, whose population (episodes with a `Delta = 128` point)
  has one to three episodes per seed. A2 divides each draw by the number of episodes drawn
  (the pooled G bounds are unchanged).
- **Cheap notes.** `merge` refuses (without `--partial`) while any latest attempt still
  needs a retry or more than 1% of level-1 branches are capped, and prints the capped
  counts, so a binding merge has no capped branch (section 4); a recursion error needs a
  code fix and a new plan (section 4); R300 windows are censored at the horizon for
  `d > 4699` (section 4 and the R300 definition).
- **`open_entry` (descriptive).** The vision check found 9 deaths where, at the last open
  moment, the hero chose a region smaller than 1.5 times its length while another move
  reached open space; the A1 grid (`s - Delta`, `s + 4j`) hits none of those moments (three
  are more than 128 decisions before the streak starts). The scope answers whether forcing
  the open move would have survived past `d + 300` (the question a cheap v7 re-rank fix
  depends on), with the 46 deaths where the hero already chose open space as a chaos
  control. It is single-level and kept out of every binding quantity. Its only couplings to
  the binding run are fail-closed and stated in the rule text: its keep-v8 fork is part of
  F2, and its CPU caps block a non-partial merge until retried. The first A2 code also made
  a non-reproducing anchor an F1 failure (INVALID); the revision excludes and reports such a
  point instead, because 16 of the 61 anchors come from the diagnostic's re-captures rather
  than from census windows, and a slip in a descriptive input should not void the binding
  run (F1's own checks cover the replay).

**A1 (review of the harness and the 2-death smoke).**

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

### 6c. The superseded A1 rule (commit 6dd4cfe, verbatim, not binding)

```text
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
```

`decision.json` reports the outcome this superseded rule would give
(`annotations.a1_rule_outcome_not_binding`; A1's unmatched `Gamma` and its fixed-denominator
bootstrap, everything else as computed for A2).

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
  missing, no episode is flagged incomplete or needs a retry, and at most 1% of level-1
  branches are capped (or the run is INVALID); `merge --partial` writes
  `merged-partial-<n>/` instead and never `merged/`.
- **Stage 2 (only after a stage-1 RERUN in `merged/decision.json`).** The census protocol
  runs once more on a fresh local namespace (~180 worlds, its own census root and seeds).
  The probe then needs its census inputs parametrized (domain, root, expected counts;
  `open_entry` stays specific to this census and is off for the new namespace), a plan
  recording `"stage": 2`, and the usual shards and `merge` under a new root (that merge's
  decision is marked non-binding). That is a code change, committed before the stage-2
  plan; the rule text (its sha256 must equal stage 1's), `analysis.decide`,
  `analysis.pool_namespaces` and `probe.py pool` stay as committed here. `pool --root
  <stage-2 root> --stage1-root <stage-1 root>` refuses unless both runs are merged, stage 1
  says RERUN, both plans carry this rule's sha256, and the census roots and seeds differ; it
  writes the final decision to `<stage-2 root>/merged-stage2/` (create-only).

## 8. Non-claims

- The oracle reads the true opponents' future. It is a ceiling, not a design: no realistic
  layer reaches it, and chaotic divergence inflates it (the highest-Q-survivor rule, the
  per-`Delta` random-alternative rates and the near/far gradient bound that inflation).
- One census namespace, 69 deaths: rates and gains are rough. CIs are bootstrap CIs over 60
  world seeds.
- Door slack and the v9 forecast features are cheap decision-time models (static opponent
  bodies, pessimistic opponent heads); their AUCs describe those models only.

## 9. Files, tests and the smokes (added after the pre-registration commit)

- `probe.py` (CLI: `plan`, `run`, `merge`, and `pool` for stage 2), `engine.py` (hook,
  replay, fork, digests),
  `features.py`, `analysis.py` (selection rules, statistics, the decision, and the
  superseded rule for transparency), `vendored_safety_veto_v9.py` (byte-identical to
  `veto-v9:src/evaluation/safety_veto_v9.py`, git blob
  `88d9e438af83851ca136c782560c754ce021e572`; its v2-v8 imports are identical on `main`).
  `plan.json` records the decision-rule text and its sha256; `run` refuses if the README
  rule block changed after the plan.
- **A2 files.** `open_entry_points.json` (the 69 deaths: 61 frozen last-open-moment points
  with their decision records, areas and classes, 8 censored; sha256
  `aa484b5657d2ed99769e7b3970b072b7ec6ec76e4ce226bc72160de1a1a97115`, pinned as
  `probe.OPEN_ENTRY_SHA256`) and `build_open_entry.py`, which made it once from the
  read-only diagnostic (`/private/tmp/claude-501/vision-check`: `open_entry.json`,
  `death_windows.json` and 14 long same-seed re-captures `L_*.pkl`, their sha256s recorded
  in the file) and re-checked every point against the census: 45 points lie in the census
  death window and match its full decision record; the other 16 come from re-captures that
  equal the census window bit for bit on all 1,920 decisions both recorded (Q included), and
  match the census decision series (`changed`, `boost`) at the point. `plan` repeats the
  census checks (plus the `in_census_window` flag), and the run checks every point against
  the probe's own replay (a point that does not reproduce is excluded and reported).
- `tests/test_oracle_rescue_probe.py`: unit tests with every episode runner fatal (including
  the shard loop driven by stub runners: sentinel, resume refusal, safety stop, retry, shard
  lock, merge refusal), plus one opt-in tiny-world integration test
  (`SNAKE_ORACLE_TINY_ROLLOUT=1`) that checks F1-F4 and fork == replay on real (tiny)
  episodes. A2 adds decide() tests (5c, 5d, the GO-A guard, and the dead-zone case
  `G_in_streak[m] = 35` that must be STOP and not RERUN, through the real MDE and ratio
  bootstrap), matched-k and bootstrap tests, the frozen file's pin and consistency, the
  plan-time and run-time anchor checks, the open_entry summary, retry eligibility and the
  merge refusals; the tiny test plays an `open_entry` point (off the grid in its first world,
  at the streak start in its second when that decision has an alternative), checks that it
  never enters the level-1 results, and that a non-reproducing anchor is excluded (no
  branch, reported) while F1 and the binding results are unchanged. The A2 revision adds:
  the terminal stage (stage 2 never returns RERUN, over a grid of inputs and on the
  census-grounded hold-mass case that is RERUN at stage 1), a check that every stage-1 RERUN
  matches the rule's enumerated residue, `pool_namespaces` and the `pool` command's
  refusals and output, the diluted early-rescue `Gamma_in` example, 5d's GO-B condition,
  the `in_census_window` plan check, and one decision sent through both the census capture
  (`capture_decisions`, pack, unpack) and the probe's hook record, which must agree field
  for field (the open_entry anchor format).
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
- `open_entry` (A2): 209 alternatives at 61 points plus 60 keep-v8 forks: about 0.03
  slot-hours if every alternative dies soon after `d`, at most about 0.5 if every one
  survived to H5000.

Late deaths (the majority) rescue few alternatives (3 of 74 in smoke 1) and early deaths many
(25 of 30), so **about 3.2-5 slot-hours is expected** with A2's `open_entry`, i.e. **about
1-1.7 h wall on 3 slots**; the bound for 100% rescue plus recursion is **about 9-10
slot-hours (about 3-3.5 h wall)**. Three
concurrent shards on 6 P-cores and 12 E-cores may run slower than the single-shard smoke.
The shard assignment balances an a-priori frame proxy, so shards can finish up to ~30 min
apart.

A stage-1 RERUN (section 6) costs one more census run on a fresh namespace (~180 worlds at
E = 1 in the census harness) plus this probe on it (about the same 3-10 slot-hours), after
which the pooled stage-2 decision is final.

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

# 5. Only if merge refuses and lists episodes needing a retry (episode cap, or CPU-capped
#    level-1, recursion or open_entry branches; merge prints their counts): retry that
#    shard's capped episodes with higher caps (deterministic; the result equals a higher-cap
#    first run). Set K to the shard first. A recursion error is NOT retried (a retry would
#    reproduce it): it needs a code fix, a commit, a new plan under a new root and a full
#    rerun (section 4).
tmux new-session -d -s oracle-rescue-$K-retry1 "cd $PWD && caffeinate -dimsu env \
SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY \
research/oracle_rescue_20261004/probe.py run --shard $K --retry-incomplete \
--episode-cpu-seconds 21600 --branch-cpu-seconds 900 \
>> $R/run-v1-shard$K.console.log 2>&1; echo exit=\$? >> $R/run-v1-shard$K.console.log"

# 6. Merge and decide (refuses until every shard wrote summary.json, nothing is missing or
#    incomplete, no episode needs a retry and at most 1% of level-1 branches are capped,
#    unless the run is INVALID; `merge --partial` writes merged-partial-<n>/ for a look)
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py merge
cat $R/run-v1/merged/decision.json
#    stage 1 RERUN only: rerun the census on a fresh namespace, run the probe on it under a
#    new root (code change, new plan with "stage": 2; section 7), merge it, then pool once.
#    The pooled decision is final (never RERUN):
#    $PY research/oracle_rescue_20261004/probe.py pool --root <stage-2 root> \
#      --stage1-root $R/run-v1; cat <stage-2 root>/merged-stage2/decision.json
#    the descriptive open_entry report (not read by the decision rule)
$PY -c 'import json, sys; s = json.load(open(sys.argv[1])); o = s["open_entry"]; \
print(json.dumps({k: o[k] for k in ("by_class", "decisive_minus_control", \
"decisive_speed_modes", "live_v7_area_agreement", "not_reproduced")}, indent=1))' \
  $R/run-v1/merged/summary.json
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

## Owner approval

Amendment A2, including the post-review revision in b77ed9b/f67f3c1, was approved on 2026-10-04 by the research loop owner under the user's standing authority. The approval covers four changes:
- terminal stage 2, deciding on point estimates;
- Gamma_in measured over the first three in-streak points;
- clause 5d requiring GO-B to be closed;
- an open_entry anchor mismatch is excluded and reported, not treated as INVALID.

Approved before `plan`.
