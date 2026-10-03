# Tier-1 DEV sweep: v9 opponent-aware enclosure forecasting vs the released v8(8) (pre-declaration)

Label: **development sweep (Tier-1 dev, non-authoritative)**. Governance: Tier 1 in
`docs/research/governance_tiers_2026-09-26.md`. It cannot change a default, the champion, a
deployment profile or the released Watch-hero veto (v8, `lambda = 8`), and it reaches no
screen decision. Its one output, pre-declared here, is the choice of ONE v9 configuration
`(k, hazard)` for a future, separately pre-registered v9 Tier-1 screen (not built in this
package), or a stop. Written 2026-10-03, before any episode of this sweep ran. The only
episodes allowed before GO are one plumbing smoke on the smoke namespace
`apex-veto-v9-dev-smoke-v1` (at most 2 episodes x 500 frames).

- `sweep_id`: `apex-veto-v9-dev-v1`
- Harness: `sweep.py` beside this file. It reuses `research/apex_safety_20260926/dev_screen.py`
  unchanged (seed recipe, roster-parity preflight, strict balanced rosters, checkpoint
  snapshots, `run_episode` with a `ScreenSpec` mapping every arm to its veto installer,
  `acquire_cpu_slots(..., pool=3)`, `make_thermal_guard`), the
  `research/compute/thermal_guard.py` admission gate, the v7 sweep's statistics helpers and
  the v8 death census's fail-closed disjointness check. No existing harness file changes.
- Output per local shard: `intent.json` (before any episode: git commit and dirty paths, this
  file's sha256, every arm's identity including the sha256 of each veto source file, the shard
  plan, the selection rule, the slot held, the guard configuration), `records/`,
  `events.jsonl`, `shard_summary.json`. `merge` writes one `summary.json` from the three
  shard directories; `merge-records` does the same from fan-out records.

## Question

The v8 death census (`docs/research/death_census_v8_2026-10-03.md`) found that under the
released v8 every death happens while v8 is in its passive `no_spacious` regime; in 16 of 27
resolved self-death traps the escape was closed by OPPONENT movement (a static search of the
previous frame's world still finds it); 13 enemy-body deaths are encirclements; and v8's
one-step count called the fatal move spacious at the point of no return in 27 of 29 cases.
Upper bound for any safety lever: about +45 (hold) to +70 (grow) pooled mass.

v9 (`src/evaluation/safety_veto_v9.py`, `OpponentForecastVeto`) is v8 with one change of
model: every area count the decision reads is computed against an opponent-aware hazard map
(cells an opponent head can reach within `k` frames: v6's reach at frame 1, then BFS
through free cells, 2 cells per frame for boost-capable opponents; a cell is closed for the
hero at frame `T = 1 + distance` iff an opponent arrives no later, or strictly earlier when
the hero would win that head-on under v6's 1.15x rule). It is used (a) in v7's space score
(v7 re-rank and v8's head replacement), (b) in v2/v5 eligibility and the boost landing
check, and (c) in a new `no_spacious` rescue: the base action is replaced by the
masked-legal action with the largest forecast area when that area is strictly larger.
`hazard = hard` makes closed cells impassable (forecast closures cut connectivity);
`hazard = soft` keeps them passable at weight 1/2. In both modes a move whose own new head
cell (or, for a boost, first traversed cell) is closed at frame 1 scores 0: that is v6's
head risk against an opponent the hero would not beat, never softened, so no v9 rule (the
rescue included) prefers a losing head-on to a move with any area. `k = 0` is v8 decision for decision
(tested). `lambda` stays 8 (the released value) in every arm; this sweep does not vary it.

Questions: does opponent-aware forecasting add mass over the released v8(8), and at which
horizon `k` and hazard mode?

## Arms (paired: every arm plays every world)

| Arm | Hero | Veto |
|---|---|---|
| A | `champion_a5_freespace_20260621.pth` (sha256 `43d4e2c5...d747ac93`) | released v8, `lambda = 8.0` (`safety_veto_v8.py` sha256 `faf3695f...4ac05`) |
| K4H | same | v9, `lambda = 8`, `k = 4`, hard |
| K8H | same | v9, `lambda = 8`, `k = 8`, hard |
| K16H | same | v9, `lambda = 8`, `k = 16`, hard |
| K8S | same | v9, `lambda = 8`, `k = 8`, soft |
| R | same | replay control: K8H repeated on the first world of each mix, in a different shard process from its K8H episode. Each R record must equal its K8H record exactly. |

Why this grid (at most four v9 arms): `k = 4` is about the census's "enclosure began about 4
decisions before death"; `k = 8` and `k = 16` span the 5–30 frame closure window (with
boost-capable opponents a 16-frame reach is a radius of about 31 cells, already very
pessimistic); hard is the primary hypothesis (forecast closures must cut connectivity to see
an enclosure), and one soft arm at the middle `k` checks whether a discount without cuts is
enough. `k = 2` was left out: it is little more than v6's one-frame head reach, which v8
already has.

The v9 arms are installed with `reference_lambda = 8.0`: each v9 decision also runs a
separate released v8(8) on the same inputs and counts `action_differs_from_reference`
(decisions where the arm differs from arm A's rule). It never decides, is not part of the
probe descriptor, and costs one more v8 decision per call. Vetoes are installed through
`dev_screen.hero_veto_installer` after rollout's built-in install (whose vector61 guard still
runs).

Every arm's identity (veto, method string, `lambda`, `k`, hazard, reference, hero sha256 and
the sha256 of `safety_veto.py`, `_v3`, `_v5`..`_v9`, `vector61_policy.py`,
`eval_engine.py`) is written to `intent.json` and to every exported episode spec.

## Worlds

- Profile `promotion-v2-watch-rect`, horizon 5000, digest `d396d3ed...0e8b`. Config
  `research/apex_safety_20260926/deployment.yaml` (sha256 `4146baa3...715aa5`).
- Mixes `frozen`, `scripted`, `mixed`. **8 worlds per mix** (24 world-mix pairs), the same
  seeds in every mix: `uint32(sha256("apex-veto-v9-dev-v1|worlds|<i>")[:4])`, i = 0..7.
- Construction-time disjointness (fail closed, in code, before any output): (1) the v8 death
  census's check `research/death_census_v8_20261003/census.py:disjointness` — the v8 serving
  lane's `seed_report` (every earlier bank: v2/v5/v7/v8 serving, the v7 and v8 strict banks
  and observed seeds, the v3–v8 screens and DEV sweeps and their smokes, web serving, the
  challenger namespaces, seeds 0..999) plus the first 1000 seeds of the v5/v2 census and
  trap-horizon domains, the v8 web-serving domains, the census bank
  `apex-veto-v8-census-v1` and its smoke, and the seeds saved in the v8 serving intent; (2)
  `dev_screen.disjointness_report` with the challenger namespaces, the strict pilot's
  observed seeds and the first 1000 seeds of `apex-veto-v8-dev-v1` (+ smoke),
  `apex-growth-ceiling-v1` (+ smoke), the reserved future screen domains
  `apex-veto-v9-screen-v1` and `apex-veto-v9-screen-smoke-v1`, and this sweep's smoke
  domain. The strict pilot recipe and roster parity checks must run and pass.

## Plan (123 episodes)

The 24 world-mix rows, in dev_screen's (mix-major) order j = 0..23, go to shard `j % 3`
(8 rows each). A shard plays its rows ordered by (world index, mix), the five arms per row in
the order A, K4H, K8H, K16H, K8S, then its R episode: R for a mix replays that mix's first
world in shard `(j0 + 1) % 3`, so every replay runs in a different process from its K8H
episode. 41 episodes per shard, 123 in total. The same plan, in the same order, is the
exported episode list (`export-jobs`): one spec per episode with the arm identity, mix, world
seed and index, roster, horizon, engine and the local shard it belongs to.

## Selection rule (pre-declared; computed by `sweep.summarize` in `merge`/`merge-records`)

For each v9 arm: per world and mix, the paired delta `mass_integral(arm) - mass_integral(A)`;
per mix the mean and SD over its 8 worlds; pooled the mean over all 24 pairs. Activity is
read from each v9 episode's `veto_diagnostics` (`action_differs_from_reference`,
`decisions`).

1. `SMOKE_NO_SELECTION` for a smoke (a smoke is never merged).
2. `INVALID_SELF_CHECK_FAILED` if any record fails a gating self-check (below).
3. `INCOMPLETE` if any planned episode is missing (for example a deadline or thermal stop).
4. `INVALID_NONDETERMINISTIC` if any R record differs from its K8H record.
5. An arm is **active** iff in EACH mix at least 1 of its episodes has
   `action_differs_from_reference > 0` and at least 1 world has a nonzero paired delta, and
   its pooled `action_differs_from_reference / decisions` is at least `1e-4` (the v8
   sweep's gate, unchanged).
6. An arm is a **clear loser** in a mix iff the one-sided 90% upper bound of its mean delta
   there, `mean + t(0.90, n-1) * sd / sqrt(n)` (`t = 1.4149` for 8 worlds), is below 0.
7. An arm **qualifies** iff it is active and a clear loser in no mix.
8. The best qualifying arm has the highest pooled mean delta (ties: the arm order K4H, K8H,
   K16H, K8S). `SELECTED` iff its pooled mean delta is above 0; otherwise
   `NONE_POSITIVE` (stop). New relative to the v8 sweep: the v8 sweep allowed a negative
   pooled mean to be selected; here a v9 screen is only worth writing if the best
   configuration at least points the right way on development worlds.
9. `NONE_ACTIVE` if no arm is active, else `NONE_QUALIFIES` if none qualifies: stop.

Only `SELECTED` allows a v9 screen to be written (`summary.selection.passes = true`). The
summary also records `source.commit` and `source.dirty_paths`. Everything else (per-mix means
of each arm, wins and losses, death causes, survival, rescue switches, eligibility
tightenings, v9 counters including the per-arm `no_spacious` and rescue-switch rates per
decision (a rescue that changes the action is still recorded as `fallback_no_spacious` in
the v2-shaped probe, so these two rates are the headline for how often the rescue acted),
per-decision cost (which on v9 arms includes the reference v8, about +0.6 ms), wall time) is
reported only. No significance
test is run.

## Self-checks (gating)

On every record: `probes.safety_veto` equals the arm's descriptor (A: v8(8)'s; K*/R: v9's at
that configuration) plus exactly the seven v2 counters
(`strict_promotion._validate_candidate_wrapper_probe`); `record.seed` is the planned world
seed and no episode appears twice; `mass_integral` is finite; outside a smoke,
`evaluation_profile_digest` is the profile's, `world_identity` matches the roster (live
engine), `denominators.scored_frames = 5000` and `counters.decisions =
denominators.decision_frames`; entry schema, sweep id, hero sha256, `safety_veto: true` and
the arm's method; on every v9 arm the diagnostics carry the arm's `forecast_frames` and
`hazard`, `reference_lambda = 8.0` and `reference_decisions = counters.decisions` (the
activity gate reads them); all records come from one engine. Reported only: the v9 counter
identities against the probe (`sweep.v9_identities_hold`) and arm A's v8 counters.

## Latency (measured before any episode; reported, not gating)

`bench_latency.py` (constructed seeded states on the 145 x 83 deployment arena, hero lengths
100/300/600/900, five opponents, half of them within 3–25 cells of the hero's head; one
thread; no reference diagnostic) on the operator's Mac, 2026-10-03, 400 states:

| Arm | p50 ms | p90 ms | p99 ms | max ms | p99 ms at L = 900 |
|---|---:|---:|---:|---:|---:|
| A = v8(8) | 0.63 | 1.35 | 1.76 | 2.65 | 2.57 |
| K4H | 1.49 | 2.36 | 2.80 | 3.01 | 2.95 |
| K8H | 1.84 | 2.63 | 3.23 | 3.89 | 3.53 |
| K16H | 2.55 | 3.20 | 3.88 | 4.09 | 4.06 |
| K8S | 2.11 | 3.01 | 3.88 | 4.20 | 3.94 |

All arms meet the p99 < 10 ms target (raw numbers: `latency.json` beside this file). The
sweep's v9 arms also run the reference v8 (about +0.6 ms p50). The same states also show how
often hard forecasting empties the spacious set (the states put half the opponents near the
hero, so these rates are an upper-end stress, not a game estimate): `no_spacious` in 76 / 151
/ 223 / 289 / 80 of 400 decisions for A / K4H / K8H / K16H / K8S, with the rescue switching
106 / 166 / 216 / 54 of them for the v9 arms. A large `k` with hard hazards therefore moves
many decisions into the rescue regime (largest forecast area, Q only as a tie-break); the
sweep measures whether that costs intake.

## Compute cap and operations

- 123 episodes in 3 shards of 41. Expected about 30–45 min per shard (a live v8 episode is
  about 30–40 s; a v9 arm adds about 1–3 ms per decision plus one reference v8 decision, i.e.
  about +10–15 s per H5000 episode).
- Cap: 3 h (10800 s) per shard. `sweep.py run` refuses a `--deadline-utc` more than 3 h after
  launch and stops at the deadline (an episode starts only with max(60 s, 2 x mean episode
  time) left); a stop gives `INCOMPLETE`.
- Required flags: `sweep.py run` refuses (exit 2, before any output, lock or episode) unless
  given `--use-slot-locks --slot-pool 3 --thermal-guard`. AC power AND an open lid are
  always required (it refuses to start otherwise, and the thermal guard's power reader
  re-checks both before every episode: `pmset` AC and `ioreg AppleClamshellState = No`).
- Size: outside a smoke it refuses any `--worlds-per-mix` other than 8 and any `--shards`
  other than 3. A smoke is one shard (`--shard 0 --shards 1`) playing arms A and K8H on one
  world of one mix (2 episodes, <= 500 frames, legacy path, smoke namespace), never R.
- Clean tree: outside a smoke it refuses a tree with tracked modifications.
- Slot lock: each shard takes ONE slot from pool 3 (`cpu-slot-3.lock`, then `cpu-slot-1.lock`,
  then `cpu-slot-2.lock` under `snake-dqn-artifacts/pqn-followup-20260909`, opened
  read-only, never created), taken before `--out` exists and held until
  `shard_summary.json` is written. A shard that cannot get a slot within 180 s refuses. 3
  slots with the thermal guard is the Tier-1/dev default since the v8 sweep's calibration
  passed (2026-10-03); strict runs stay on 2 slots, so do not launch while a strict run
  holds slots 1 and 2 unless only one shard is started.
- Thermal guard: before each episode, `admit_next_episode` with dev_screen's defaults
  (pmset thermal/performance warning levels 0, CPU speed/scheduler limits not below 100,
  power safe; slowdown baseline 12 / window 8 / 60 %; 60 s backoff, at most 5 in a row; a
  persistent slowdown or a still-not-ok guard stops the shard with a `thermal: ...`
  reason). The slowdown key is the whole shard (as in the v8 sweep).
- Output: real runs write only under
  `snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/run-v1/{shard-0,shard-1,shard-2,merged}`;
  `run` refuses a smoke whose `--out` is inside `snake-dqn-artifacts`.
- Test safety: every unit test that calls `sweep.main` first replaces
  `tournament_eval.rollout` and `dev_screen.run_episode` with functions that raise.

## Fan-out (RunPod) path

`sweep.py export-jobs --out-dir <dir> --commit <C> [--engine live|simd] [--draft]` runs the
same disjointness and roster preflight, then writes (create-only):

- `episodes.json` (`apex-veto-v9-dev-episodes/v1`): the 123 episode specs in plan order with
  each arm's full identity (source sha256s read from commit `C`, not the working tree), the
  commit, this file's sha256, seeds, profile, engine and `runner_ready`;
- `runpod_job.json` (`runpod-fanout-job/v1`, the schema of
  `research/runpod_fanout/jobspec.py`): wrapper id `apex-veto-v9-dev-v1`, the same episodes
  with only the runner's keys, the checkpoints the rosters use, `repo_commit = C`.

The runner archives commit `C` and imports its pod code from it, so `C` must contain
`research/runpod_fanout/{episode,jobspec,wrappers}.py` (the runner's own, reviewed version),
this package, and a `wrappers.py` that registers this sweep. `export-jobs` checks this and
refuses (exit 2) otherwise; `--draft` writes the job as `runpod_job.DRAFT.json` instead (with
`runner_ready: false`), for review only: a draft is never dispatched. In practice `C` is a
commit on which the runner branch and this branch are both merged and the registry entry
below is added. The entry is:
`"apex-veto-v9-dev-v1": {"module": "research.apex_veto_v9_dev_sweep_20261003.sweep",
"spec": "SPEC", "arms": ("A", "K4H", "K8H", "K16H", "K8S", "R"), "simd": None,
"tier": "tier1"}`. With `engine: live` its pod side calls `dev_screen.run_episode` with this
file's `SPEC`, so each entry equals a local shard's. `engine: simd` needs the runner's SIMD
mapping to pass v9's `k` and hazard (`sweep.simd_kwargs(arm)`), which the v1 runner's
`(variant, lambda, reference_lambda)` tuple cannot express; use `live` until it does.
Results are summarized with `sweep.py merge-records --records-root <runner out-root>
--episodes <dir>/episodes.json --out <dir>/merged` under the same selection rule. It refuses
(exit 2, no output) unless every record carries the runner's `fanout` stamp with
`repo_commit = C`, `wrapper = apex-veto-v9-dev-v1` and a `spec_sha256` equal to the exported
episode's, every record is in the plan, and all records ran on the plan's engine.

## Operator commands

```bash
cd /Users/josenunez/.codex/worktrees/veto-v9/snake-dqn   # tree clean for the real run
R=/Users/josenunez/Projects/ml/snake-dqn-artifacts/pqn-followup-20260909
A=/Users/josenunez/Projects/ml/snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/run-v1
PY=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
S=research/apex_veto_v9_dev_sweep_20261003/sweep.py
# 0. The plan (no side effects) and the slot files.
$PY $S plan
$PY research/compute/slot_setup.py --root $R
# 1. The one plumbing smoke (2 episodes x 500 frames, smoke namespace, outside artifacts).
SNAKE_DQN_DEVICE=cpu $PY $S run --shard 0 --shards 1 --out /tmp/v9-sweep-smoke-$(date +%s) \
  --deadline-utc $(date -u -v+20M +%Y-%m-%dT%H:%M:%S+00:00) \
  --smoke-frames 500 --worlds-per-mix 1 \
  --use-slot-locks --slot-pool 3 --thermal-guard --require-ac-power
# 2. The real sweep: three shards at once, then merge.
mkdir -p $(dirname $A)
D=$(date -u -v+3H -v-5M +%Y-%m-%dT%H:%M:%S+00:00)
for K in 0 1 2; do
  SNAKE_DQN_DEVICE=cpu caffeinate -dimsu $PY $S run --shard $K --out $A/shard-$K \
    --deadline-utc $D --use-slot-locks --slot-pool 3 --thermal-guard --require-ac-power \
    > $A-shard-$K.log 2>&1 &
done; wait
$PY $S merge --shard-dirs $A/shard-0 $A/shard-1 $A/shard-2 --out $A/merged
# Fan-out alternative: on a commit C that holds the runner + its v9 registry entry + this
# package (see "Fan-out"), export the job, dispatch it with the runner, then merge-records.
J=/Users/josenunez/Projects/ml/snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/jobs-v1
$PY $S export-jobs --out-dir $J --commit C --engine live
$PY $S merge-records --records-root <runner out-root> --episodes $J/episodes.json --out $J/merged
```

## Non-claims

The sweep is tuning on development worlds. Its deltas are not evidence that v9 helps; with 8
worlds per mix and a selection over four arms, the selected arm's delta is biased upward.
The forecast is a pessimistic reach model, not a prediction of what opponents will do; the
rescue is bundled with the forecast in every v9 arm, so the sweep cannot separate the two
(the reported `rescue_switches` and `spacious_tightened` counters show how often each acted).
The released configuration is unaffected: `safety_veto.py`, `safety_veto_v3.py` to
`safety_veto_v8.py` stay byte-identical (tests assert all seven), and no strict package is
edited.
