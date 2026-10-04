# Tier-1 screen: Apex + v9 K8S (soft opponent forecasting) vs Apex + released v8(8) (pre-registration)

Label: **screen (Tier-1, non-authoritative)**. Governance: Tier 1 in
`docs/research/governance_tiers_2026-09-26.md`. Nothing here can change a default, the
champion, a deployment profile or the released Watch-hero veto (v8, `lambda = 8`). Written
2026-10-03 (UTC), before any episode of this screen ran.

- `screen_id`: `apex-veto-v9-screen-v1` (the namespace the v9 DEV sweep reserved for it in
  `research/apex_veto_v9_dev_sweep_20261003/protocol.md`).
- Harness: `screen.py` + `fanout_jobs.py` beside this file. Episodes are played by the RunPod
  fan-out runner (`research/runpod_fanout`, wrapper `apex-veto-v9-screen-v1` registered in
  `wrappers.py` -> `screen.SPEC`, **live engine**). Its pod side calls
  `research/apex_safety_20260926/dev_screen.run_episode` with this screen's `ScreenSpec`, so
  every record is what a local screen would write, plus the runner's `platform` and `fanout`
  stamps. Installers are the v9 DEV sweep's objects (`sweep.INSTALLERS["A"]` and
  `sweep.INSTALLERS["K8S"]`), unchanged.
- Owner: Apex safety lane.

## Question and the decision it informs

Does `free-space-veto/v9-opponent-forecast(lambda=8.0,k=8,hazard=soft)`
(`src/evaluation/safety_veto_v9.py`) raise the Apex champion's H5000 mass integral over the
released `free-space-veto/v8-space-and-head(lambda=8.0)`, without a significant loss in any
opponent mix? Decision informed: build a Tier-2 strict gate for v9 K8S against v8(8)
(`ADVANCE`) or stop (`NOT_ADVANCED`).

### Where K8S came from (disclosed)

The pre-declared DEV sweep `apex-veto-v9-dev-v1` (8 worlds per mix; arms v8(8) and v9 K4H,
K8H, K16H, K8S) returned `SELECTED` = K8S (pooled +18.3 vs v8(8), SD 77.0; frozen +18.2,
mixed +41.1, scripted −4.4; survival 18 vs 14 of 24). Write-up:
`docs/research/apex_veto_v9_dev_sweep_2026-10-03.md`. `screen.py export-jobs` binds to that
summary by sha256 (`1a8c483e...8eed6c`,
`snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/run-v1/merged/summary.json`) and refuses
unless the file still has those bytes, is not a smoke, and says `SELECTED` / `passes` /
`selected_arm = K8S` with `k = 8`, `hazard = soft`. The sweep's deltas are biased upward by
the selection (and 15 of its 24 K8S pairs were exact ties); they are not evidence here.

## Arms (paired: A and B play every world)

| Arm | Hero | Veto |
|---|---|---|
| A | `champion_a5_freespace_20260621.pth` (sha256 `43d4e2c5...d747ac93`) | released v8, `lambda = 8.0` |
| B | same | v9, `lambda = 8`, `k = 8`, soft, with the diagnostic-only reference v8(8) (counts decisions where B differs from A's rule; never decides) |
| C | same as A | determinism control: A repeated on the first 2 worlds per mix |
| D | same as B | replay control: B repeated on the first 2 worlds per mix |

C and D are separate fan-out episodes (separate processes, normally separate pods) on the
same platform: `merge-records` refuses to decide unless every record carries one
`platform.platform_id` (the runner also aborts a run whose pods differ in platform).

## Worlds

- Profile `promotion-v2-watch-rect`, horizon 5000, digest `d396d3ed...0e8b`; config
  `research/apex_safety_20260926/deployment.yaml` (sha256 `4146baa3...715aa5`).
- Mixes `frozen`, `scripted`, `mixed`. **60 worlds per mix** (180 world-mix pairs), the same
  seeds in every mix: `uint32(sha256("apex-veto-v9-screen-v1|worlds|<i>")[:4])`, i = 0..59.
- Construction-time disjointness (fail closed, in code, before any file is written): the v9
  DEV sweep's check for this domain (`sweep.disjointness`: the v8 death census's check — the
  v8 serving lane's `seed_report`, i.e. every earlier bank including the v7/v8 strict banks
  and observed seeds, v3–v8 screens and DEV sweeps, web serving, the census bank
  `apex-veto-v8-census-v1`, trap-horizon, challenger namespaces, seeds 0..999 — plus
  `dev_screen.disjointness_report` with the first 1000 seeds of `apex-veto-v9-dev-v1` and its
  smoke, `apex-veto-v8-dev-v1` and its smoke, the growth-ceiling domains and this screen's
  smoke domain) plus the first 1000 seeds of the exploratory soft-k mini-sweep's domains
  `apex-veto-v9-softk-dev-v1` and its smoke. The strict pilot recipe and roster parity checks
  must run and pass.

## Plan (372 episodes)

The 180 world-mix rows (dev_screen's strict balanced rosters), ordered by (world index,
mix), A then B per row (360), then C on the first 2 rows of each mix (6), then D on the same
rows (6). The exported `episodes.json` holds the plan with each arm's full identity (method,
`lambda`, `k`, hazard, reference, hero sha256 and the sha256 of every veto and SIMD source
file **as committed at the job commit**); `runpod_job.json` holds the same episodes with only
the runner's keys.

## Primary metric, estimator and decision rule (computed by `screen.summarize` in `merge-records`)

Exactly the v8 screen's (`research/apex_veto_v8_screen_20261002/protocol.md`); the code
calls that package's `mix_bounds`, `pooled_bound`, `decide`, `control_report` and
`pairing_failures` unchanged.

Primary: per world and mix the paired delta `d = mass_integral(B) - mass_integral(A)`.
Per mix m (n = 60): mean, SD, one-sided 90% bounds `mean -/+ t(0.90, n - 1) * sd / sqrt(n)`.
Pooled: the equal-weight mean of the three mix means with `SE^2 = (1/9) * sum_m s_m^2 / n`
and Welch-Satterthwaite df; one-sided 90% lower bound `LB = mean - t(0.90, df) * SE` (if
every SE term is 0 the bound is the mean).

Decision, in order:

1. `INVALID_SELF_CHECK_FAILED` if any record fails a gating self-check (below), a record's
   fan-out stamp does not match the exported plan (commit, wrapper, `spec_sha256`, engine),
   records come from more than one platform, a record is duplicated, or the arms of one
   (mix, seed) differ in roster or `world_identity`.
2. `INCOMPLETE` if any planned episode is missing.
3. `INVALID_NONDETERMINISTIC` if any C record differs from its A record or any D record from
   its B record (canonical JSON).
4. **`ADVANCE`** iff the pooled mean delta is > 0 **and** its one-sided 90% lower bound is
   > 0 **and** no mix shows a significant loss (a mix's one-sided 90% upper bound < 0).
5. `NOT_ADVANCED` otherwise.

`merge-records` refuses outright (exit 2, nothing written) if the episodes file is not this
screen's plan, if the package files at the job commit differ from the exported ones or from
the merging tree's, or if any record lacks a fan-out stamp or is not in the plan.

Reported only (never gating): per-mix and pooled means, SDs, both bounds, wins / losses /
ties; dev_screen's informational crossed and random-effects pools; survival fraction per arm
and the paired survival delta; hero death causes per arm and mix, with **head-on deaths**
(`head_on`) and **enclosure-type deaths** (`self` + `enemy_body`) totalled per arm; B's v9
counters (`no_spacious` and **rescue-switch rate per decision**, eligibility and landing
tightenings, re-rank changes, head vetoes, `action_differs_from_reference` vs A's rule,
per-decision cost including the reference v8). Say "harm" or "no effect" only when a bound
excludes the effect of interest; otherwise "not established".

### Size and power (stated before any episode)

60 worlds per mix. The only variance estimates are the DEV sweep's (8 worlds, 15 of 24 pairs
exact ties, so unreliable): SD of the K8S deltas 47.0 / 116.2 / 50.8 (frozen / mixed /
scripted). With those, the pooled SE is about 5.8 and the lower bound is positive when the
pooled mean exceeds about 7.5: power about 0.97 at a true +18.3 (the sweep's estimate) and
about 0.60 at +9 (halved for selection). A mix is flagged as a loss when its mean is below
about −7.9 (frozen), −19.4 (mixed) or −8.5 (scripted). If the sweep's scripted −4.4 were the
truth, scripted would block `ADVANCE` with probability about 0.27. The no-loss condition is
conservative by design.

## Self-checks (gating; `screen.check_entry`)

On every record: `probes.safety_veto` equals the arm's descriptor (A/C: v8(8)'s; B/D: v9
K8S's) plus exactly the seven v2 counters (`strict_promotion._validate_candidate_wrapper_probe`);
`record.seed` is the entry's world seed, the seed is planned and no (arm, mix, seed) appears
twice; `mass_integral` is finite; `evaluation_profile_digest` is the profile's,
`world_identity` matches the roster, `denominators.scored_frames = 5000` and
`counters.decisions = denominators.decision_frames`; entry schema, screen id, hero sha256,
`safety_veto: true` and the arm's method; on B/D the v9 diagnostics carry `k = 8`,
`hazard = soft`, `reference_lambda = 8.0` and `reference_decisions = counters.decisions`.
Reported only: the v9 counter identities and presence of A/C's v8 counters.

## Compute and operations (RunPod fan-out)

- Platform: the runner's policy (`research/runpod_fanout/fanout_policy.json`: cpu3c, secure
  cloud, 2 threads per episode, pinned torch/numpy). Every record of this screen must come
  from one platform (above). The runner aborts a run whose pods report different platform
  ids (for example different CPU models); the result is then `INCOMPLETE` and the recovery
  path below applies. It launches only pod sizes whose worst case fits the remaining
  budget, so large pods may never start under this budget (more, smaller pods instead).
- Export: `export-jobs` refuses unless the tree is clean (`git status --porcelain
  --untracked-files=all` empty) and `--commit` resolves to `HEAD`, so the plan, the
  disjointness check, the binding and the job validator ran on exactly the bytes the pods
  archive.
- Merge: `merge-records` pins, at the job commit, the package files AND the code the
  decision depends on (the v8 screen's statistics, the v7 sweep helpers, `dev_screen.py`,
  `src/scripts/eval_stats.py`, `src/evaluation/strict_promotion.py`); the merging tree must
  hold the same bytes, the exported episode list must equal a recomputation of the plan's
  episode specs at the job commit, and `summary.json` records the merging HEAD and its
  `git status --porcelain` (`source.merge_source`).
- Budget: at most **$3** for this job (the runner's hard cap; it refuses to start a pod whose
  worst case would exceed it and stops at its watchdog end). `runner.py plan` estimates the
  cost before launch. `max_wall_minutes = 240`. A stop or a budget end gives `INCOMPLETE`.
  Recovery (one mechanical-defect recovery, as Tier 1 allows): run the same job file again
  (a new run directory; nothing in the plan changes) and decide on that run's records, or
  combine runs with `runner.py merge` (which refuses mixed platforms and verifies any
  episode present in both runs byte-for-byte) and decide on the merged tree.
- Dispatch only from the commit recorded in `runpod_job.json` (`repo_commit`), from this
  branch's worktree: `wrappers.py` is a pinned runner file and must be byte-equal between
  the runner and the job commit.
- Test safety: every unit test of this package makes `tournament_eval.rollout`,
  `dev_screen.run_episode` and `run_simd_eval` raise.

## Operator commands

```bash
cd /Users/josenunez/.codex/worktrees/veto-v9/snake-dqn   # at the job commit, tree clean
PY=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
J=/Users/josenunez/Projects/ml/snake-dqn-artifacts/apex-veto-v9-screen-20261003/jobs-v1
$PY research/apex_veto_v9_screen_20261003/screen.py export-jobs --out-dir $J --commit HEAD
$PY research/runpod_fanout/runner.py plan $J/runpod_job.json --budget 3
$PY research/runpod_fanout/runner.py run $J/runpod_job.json --budget 3 --confirm
$PY research/apex_veto_v9_screen_20261003/screen.py merge-records \
  --records-root <run dir>/records --episodes $J/episodes.json --out $J/merged
```

## Non-claims

- `ADVANCE` is not promotion: v9 would still need a Tier-2 strict gate against v8(8) on fresh
  worlds with its own source binding, and a serving qualification.
- `NOT_ADVANCED` does not show v9 is worse; it says this rule at this size did not find a
  pooled gain free of a significant loss in some mix.
- The soft score, soft eligibility and the `no_spacious` rescue are bundled in B; the screen
  cannot attribute a difference to one of them. The exploratory soft-`k` mini-sweep
  (`research/apex_veto_v9_softk_sweep_20261003`) runs on other worlds and cannot change B.
- The released configuration is unaffected: no veto module changes.
