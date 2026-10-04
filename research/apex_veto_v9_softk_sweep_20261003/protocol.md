# EXPLORATORY soft-k mini-sweep: v9 soft at k = 4 / 12 / 16 vs released v8(8) (pre-declaration)

Label: **EXPLORATORY development sweep (Tier-1 dev, non-authoritative)**. Written 2026-10-03
before any episode of it ran. It **selects nothing** and **cannot change** the v9 screen's
pre-registered arm B = K8S (`research/apex_veto_v9_screen_20261003/protocol.md`), whatever it
shows. Its only use is to describe how soft forecasting behaves away from `k = 8`, to inform
a possible *later*, separately pre-registered study.

- `sweep_id`: `apex-veto-v9-softk-dev-v1`; harness `sweep.py` beside this file, played by the
  RunPod fan-out runner (wrapper `apex-veto-v9-softk-dev-v1` -> `sweep.SPEC`, live engine),
  intake and summary with the v9 screen's `fanout_jobs.py`.
- Why these arms: the v9 DEV sweep (`docs/research/apex_veto_v9_dev_sweep_2026-10-03.md`)
  found hard hazards harmful and growing worse with `k`, and soft `k = 8` (K8S) promising.
  Soft at `k` = 4, 12 and 16 brackets K8S.

## Arms (paired)

| Arm | Veto (champion `43d4e2c5...d747ac93` hero in every arm) |
|---|---|
| A | released v8, `lambda = 8.0` |
| K4S / K12S / K16S | v9, `lambda = 8`, soft, `k` = 4 / 12 / 16, each with the diagnostic-only reference v8(8) |
| R | K12S repeated on the first world of each mix (replay control, same platform) |

## Worlds and plan (99 episodes)

`promotion-v2-watch-rect`, H5000, mixes frozen / scripted / mixed, **8 worlds per mix**,
seeds `uint32(sha256("apex-veto-v9-softk-dev-v1|worlds|<i>")[:4])`, i = 0..7, fresh: the v9
DEV sweep's fail-closed check for this domain (every earlier bank incl. the v8 census bank,
the v9 DEV sweep and the reserved v9 screen domains) plus the first 1000 seeds of
`apex-veto-v9-screen-v1` and this sweep's smoke domain. Plan: per (world, mix) row the arms
A, K4S, K12S, K16S (96), then R on the first row of each mix (3).

## Report (pre-declared; `sweep.summarize` in `merge-records`)

Per v9 soft arm: the paired delta `mass_integral(arm) - mass_integral(A)` per world and mix;
per mix mean, SD, one-sided 90% upper bound, wins / losses / ties; pooled mean and SD;
decision-change and rescue-switch rates per decision; death causes per arm and mix.
Status, in order: `INVALID_SELF_CHECK_FAILED` (record self-checks as the screen's, fan-out
provenance, one platform per world — Amendment 1 below; *originally:* one platform —
duplicates), `INCOMPLETE`, `INVALID_NONDETERMINISTIC` (R vs K12S), else
**`EXPLORATORY_NO_SELECTION`**. No arm is selected and no significance test is run.

## Operations

RunPod fan-out (cpu3c, the runner's policy), budget at most **$1**, `max_wall_minutes = 120`,
dispatched from the job commit in this branch's worktree (pinned `wrappers.py`). Export,
intake and merge pinning are the screen's (clean tree at `HEAD` for export; package and
decision code pinned at the job commit for merge; one platform; the merging HEAD and its
porcelain recorded).

```bash
PY=/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python
J=/Users/josenunez/Projects/ml/snake-dqn-artifacts/apex-veto-v9-softk-sweep-20261003/jobs-v1
$PY research/apex_veto_v9_softk_sweep_20261003/sweep.py export-jobs --out-dir $J --commit HEAD
$PY research/runpod_fanout/runner.py plan $J/runpod_job.json --budget 1
$PY research/runpod_fanout/runner.py run $J/runpod_job.json --budget 1 --confirm
$PY research/apex_veto_v9_softk_sweep_20261003/sweep.py merge-records \
  --records-root <run dir>/records --episodes $J/episodes.json --out $J/merged
```

## Amendment 1 (2026-10-04 UTC, shared with the v9 screen)

The v9 screen's Amendment 1 (`research/apex_veto_v9_screen_20261003/protocol.md`,
`amendment_per_world_platform_2026-10-04.json`) also applies here: the platform rule is per
WORLD (all arms of one (mix, world_seed), R included, on one platform signature), not per run.
Nothing else changes. This sweep's only run (`v9softk-dev-v1`, 99/99 episodes, one pod CPU
model) was merged BEFORE the amendment from a tree holding the job commit's exact package
bytes (merge HEAD `68a6ead`, clean), so its summary does not depend on the amendment; the
per-world rule gives the same result on it (one platform for all 99 records).

## Non-claims

Eight worlds per mix with three arms is tuning-sized; its deltas are noisy and not evidence.
It runs concurrently with (or after) the screen on different worlds and never feeds the
screen's decision.
