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
  bit-identical to the base over the whole branch window: per-frame hero alive, mass, head
  cell and a per-frame world digest (frame, alive, lengths, heads, directions, boost counters,
  segment counts, food cells of every snake), plus identical decision series.
- **F3 fork == replay.** In every episode one alternative branch, chosen before any branch
  runs by `sha256("oracle-rescue-f3|<population>|<mix>|<seed>")` modulo the number of
  level-1 alternative branches, is also run by full replay from frame 0. Its per-frame
  trajectory, per-frame world digests, decision series, outcome and a final full-state digest
  (all `BatchSim` arrays, food, env RNG state, runtime carry, v8 hook counters) must equal
  the fork's.
- **F4 recursion re-run identity.** Before a recursive rescue, the selected path is re-run
  from its fork snapshot to take the new snapshots; that re-run must reproduce the path's
  stored trajectory exactly.

## 3. Population and branch points

Frame indexing: the hero's decision at decision frame `f` (`BatchSim.frame` at the decision)
is made in loop iteration `t = f - 1`; trajectories are indexed by `t`.

- **Fatal population: the 69 census deaths.** `d` = loop index of the fatal frame, `F = d + 1`
  the fatal decision frame. The **streak** is the maximal run of consecutive `no_spacious`
  decisions ending at the fatal decision; `s` = its first decision frame.
- **Placebo population: the 13 non-fatal `no_spacious` runs** of the census (maximal runs
  that do not end at a fatal decision; 13 runs in 13 episodes, 3 of which die later). The run
  is `[s, e]` (decision frames).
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
- **Phase 1 window.** Fatal: until the hero dies or loop index `W = min(d + 300, 4999)`.
  Placebo: until death or `W = min(e - 1 + 300, 4999)`.
- **Avoid** = alive after the original fatal frame (`alive_post[d]`). **Re-death within 300**
  = avoided but died at a loop index in `(d, d + 300]`. **Rescued** = alive at `W`.
- **Phase 2 (fatal only).** A rescued branch continues to H5000 (loop index 4999) or death, so
  every fatal branch's H5000 mass integral is exact (dead frames count 0; the hero is terminal).
- **Recursion.** For each recursive scope (`all`, `in_streak`, `pre_entry`, `delta_le_32`)
  the best-by-mass selected path, if it dies again before H5000, is rescued again around its
  new death with the same scope's points (its own `no_spacious` streak), up to **3 recursive
  rescues after the first** (at most 4 interventions per episode). Greedy: only the selected
  path is recursed, so the recursive oracle is a lower bound on the true multi-intervention
  oracle.
- **Placebo windows** are not continued: a placebo branch that dies in its window has an
  exact H5000 delta (the original's future is known from the census); a survivor's delta is
  the window-truncated delta (reported as such).
- **CPU caps** (safety valves; deterministic results otherwise): 300 process-CPU seconds per
  branch and 7,200 per episode. A capped branch is censored at its last frame (mass-integral
  lower bound; rescued only if it reached `W`), and the episode is flagged.

## 5. Outputs (`merged/summary.json`)

- `G` per scope and selection rule, pooled over all 180 census episodes (survivors and
  unrescued deaths contribute 0) and per mix (60 each), with 95% bootstrap CIs.
  - **best-by-mass** (the oracle): per episode `max(0, max_branch MI - MI_original)`, level 1
    and recursive.
  - **highest-Q survivor**: at the first point (chronological) of the scope that has at least
    one rescued alternative, the rescued alternative with the highest masked Q (ties: lowest
    action index); 0 if none. Level 1. `chaos inflation = G_best_L1 - G_hq_L1`. The
    last-point variant is reported too.
- Per-world gain distribution: quantiles, SD over 180 episodes and per mix, and the
  probe-derived MDE at `N = 249` per mix (section 6).
- Random-alternative rescue rate, avoid rate and re-death-within-300 rate per `Delta` and per
  in-streak offset (the chaos baseline): mean over episodes of the per-point fractions.
- Re-death within 300 frames (`R300`) per scope.
- Placebo harm (13 runs): death-in-window rate and mass delta for a random alternative, the
  highest-Q alternative and each feature's argmax, per point label.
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

## 6. Pre-registered decision rule (written before any run; do not edit)

<!-- DECISION-RULE-BEGIN -->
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
<!-- DECISION-RULE-END -->

## 7. Compute and safety

- Local Mac only, $0. One process per shard, each holding one shared CPU slot lock (pool 3:
  slot 3, then 1, then 2) at
  `/Users/josenunez/Projects/ml/snake-dqn-artifacts/pqn-followup-20260909`, 2 torch threads.
  At most 3 shards.
- AC power (`pmset -g batt`) and lid open (`ioreg -r -k AppleClamshellState` = `No`) are
  checked at launch (refusal) and polled every 15 s; the simulation pauses inside the frame
  loop while either is false and aborts after one pause longer than `--max-pause-seconds`
  (default 3600). `research/compute/thermal_guard.py` admits every episode (normalized
  per-1,000-frame wall time feeds its slowdown detector).
- Output root `/Users/josenunez/Projects/ml/snake-dqn-artifacts/oracle-rescue-20261004/run-v1`.
  All outputs are create-only; per-episode results are written atomically (`link` of a
  finished temp file), so a killed shard resumes with `--resume` and skips finished episodes.

## 8. Non-claims

- The oracle reads the true opponents' future. It is a ceiling, not a design: no realistic
  layer reaches it, and chaotic divergence inflates it (the highest-Q-survivor rule and the
  per-`Delta` random-alternative rescue rates bound that inflation).
- One census namespace, 69 deaths: rates and gains are rough. CIs are bootstrap CIs over 60
  world seeds.
- Door slack and the v9 forecast features are cheap decision-time models (static opponent
  bodies, pessimistic opponent heads); their AUCs describe those models only.

## 9. Files, tests and the smoke (added after the pre-registration commit; rule unchanged)

- `probe.py` (CLI: `plan`, `run`, `merge`), `engine.py` (hook, replay, fork, digests),
  `features.py`, `analysis.py` (selection rules, statistics, the decision),
  `vendored_safety_veto_v9.py` (byte-identical to `veto-v9:src/evaluation/safety_veto_v9.py`,
  git blob `88d9e438af83851ca136c782560c754ce021e572`; its v2-v8 imports are identical on
  `main`). `plan.json` records the decision-rule text and its sha256; `run` refuses if the
  README rule block changed after the plan.
- `tests/test_oracle_rescue_probe.py`: unit tests with every episode runner fatal, plus one
  opt-in tiny-world integration test (`SNAKE_ORACLE_TINY_ROLLOUT=1`) that checks F1-F4 and
  fork == replay on real (tiny) episodes.
- **Smoke** (2026-10-04, scratch root, one slot, `--smoke --only` two deaths, full protocol,
  no caps): `fatal-frozen-3540219289` (death 4896, streak 73, 25 points, 74 alternatives) and
  `fatal-scripted-304421070` (death 207, streak 3, 7 points, 30 alternatives). F1, F2, F3 and
  F4 passed in both; 118,264 simulated frames in 449 s (3.8 ms per frame), peak RSS 0.49 GB.
  The numbers it produced are not evidence (2 of 69 deaths).

## 10. Compute estimate

From the smoke speed (3.8 ms per simulated frame, one slot) and the plan's 888 fatal and
108 placebo points (about 3.5 alternatives per point): base replays plus F3 replays plus
keep-v8 forks plus alternatives cost about 1.4 / 2.0 / 2.9 / 4.1 slot-hours if 5 / 15 / 30 /
50% of alternatives are rescued (each rescued branch runs to H5000), plus roughly 0.3-0.8
slot-hours of recursion. Late deaths (the majority) rescue few alternatives (3 of 74 in the
smoke) and early deaths many (25 of 30), so **about 2-3.5 slot-hours is expected** (bounds
1.6-5), i.e. **about 0.8-1.7 h wall on 3 slots**. The shard assignment balances an a-priori
frame proxy, so shards can finish up to ~30 min apart.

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
> $R/run-v1-shard$k.console.log 2>&1; echo exit=\$? >> $R/run-v1-shard$k.console.log"
done
#    progress: tail -f $R/run-v1/shard-*/events.jsonl ; results: $R/run-v1/shard-*/episodes/
#    after a stop (power, lid, thermal, crash): the same run command plus --resume
#    exit=3 in a console log = a fidelity failure (run INVALID; that shard stops at once)

# 3. Merge and decide (after all three shards wrote shard-k/summary.json)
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
  --only fatal-scripted-304421070,fatal-frozen-3540219289
env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  $PY research/oracle_rescue_20261004/probe.py merge --root $S --smoke
```
