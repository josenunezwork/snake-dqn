# v9 soft-k mini-sweep (EXPLORATORY): soft forecasting at k = 4 / 12 / 16 vs v8(8) (2026-10-04)

**Status: `EXPLORATORY_NO_SELECTION`.** This is an exploratory Tier-1 development sweep and
is non-authoritative. It was pre-declared in
`research/apex_veto_v9_softk_sweep_20261003/protocol.md` and run unchanged. It selects nothing
and **cannot change** the v9 screen's pre-registered arm B (K8S, soft, `k = 8`). No
significance test was pre-declared, so none is reported. The deltas below describe how soft
forecasting behaves away from `k = 8`; they are not evidence that any arm helps or harms.

| Item | Value |
|---|---|
| Arms | A = released v8 (`lambda = 8`); v9 soft (`lambda = 8`, reference v8(8)) at k = 4 (K4S), 12 (K12S), 16 (K16S); R = K12S replayed on the first world of each mix |
| Worlds | `apex-veto-v9-softk-dev-v1/worlds` i = 0..7, all three mixes, H5000 `promotion-v2-watch-rect` (fresh; disjointness check passed at export) |
| Run | RunPod fan-out (pods, cpu3c), job `v9softk-dev-v1` at commit `9902568f`, `runpod-fanout/v9softk-dev-v1/runpod-20261004T003349Z`, 00:33–02:26 UTC, 99/99 episodes, one CPU model (AMD EPYC 9655) |
| Output | `snake-dqn-artifacts/apex-veto-v9-softk-sweep-20261003/jobs-v1/merged/summary.json` (sha256 `05a6e11a...4ebf61a90`), merge exit 0 |
| Merge tree | `68a6ead` (veto-v9 after merging main), clean, holding the job commit's exact package bytes, so no amendment was involved |
| Checks | self-check passed (0 failures); replay R vs K12S identical on 3 of 3 worlds; no missing episodes |
| Cost | runner estimate $0.215. The account balance fell $0.935 over the same window, but that figure includes other runs that were live at the same time. |

All 99 records came from one platform, so the platform rule is satisfied under both the
original wording (one platform per run) and Amendment 1 (one platform per world;
`research/apex_veto_v9_screen_20261003/protocol.md`). Re-merging with the amended code gave
a `summary.json` identical to this one outside its `source` block.

## Paired mass-integral deltas vs v8(8)

There are 8 worlds per mix, so each arm has 24 pairs. W/L/T = wins / losses / ties against A.
"ub90" is the one-sided 90% upper bound and is reported only; it gates nothing.

| Arm | pooled mean (sd) | pooled W/L/T | frozen: mean, W/L/T, ub90 | mixed: mean, W/L/T, ub90 | scripted: mean, W/L/T, ub90 |
|---|---:|---|---|---|---|
| K4S (k = 4) | −1.5 (35.6) | 8/1/15 | −16.4, 3/1/4, +9.6 | +0.2, 2/0/6, +0.6 | +11.7, 3/0/5, +27.6 |
| K12S (k = 12) | +2.3 (64.8) | 8/3/13 | −14.0, 3/1/4, +12.7 | +0.2, 2/0/6, +0.6 | +20.6, 3/2/3, +71.3 |
| K16S (k = 16) | +4.3 (66.2) | 8/3/13 | −7.9, 3/1/4, +22.2 | +0.2, 2/0/6, +0.6 | +20.5, 3/2/3, +71.3 |

Per-world deltas, in world order i = 0..7:

| Arm | frozen | mixed | scripted |
|---|---|---|---|
| K4S | −144.5, 0, 0, 0, +8.8, +1.4, 0, +3.2 | 0, 0, +1.9, 0, 0, 0, 0, +0.1 | 0, 0, 0, +90.4, +3.1, 0, +0.3, 0 |
| K12S | −144.5, 0, 0, 0, +8.6, +21.0, 0, +3.2 | 0, 0, +1.9, 0, 0, 0, 0, +0.1 | 0, −0.6, 0, +89.8, +217.1, 0, +0.3, −141.4 |
| K16S | −144.5, 0, 0, 0, +8.6, +69.6, 0, +3.2 | 0, 0, +1.9, 0, 0, 0, 0, +0.1 | 0, −0.6, 0, +89.8, +217.1, 0, +0.3, −142.2 |

Arm A's mean mass integral was 287.8 / 360.3 / 310.9 (frozen / mixed / scripted), or 319.7
overall.

## Survival, deaths and how often v9 acted

| Arm | survived (of 24) | mean mass | deaths: self / enemy_body | differs from v8 per decision | rescue switches per decision | episode wall (mean, pod) |
|---|---:|---:|---|---:|---:|---:|
| A = v8(8) | 13 | 319.7 | 10 / 1 | — | — | 80.7 s |
| K4S | 13 | 318.2 | 10 / 1 | 5.9e-4 | 5.7e-4 | 92.1 s |
| K12S | 13 | 322.0 | 10 / 1 | 5.7e-4 | 5.0e-4 | 101.9 s |
| K16S | 14 | 324.0 | 9 / 1 | 4.6e-4 | 4.0e-4 | 100.5 s |

Death causes were the same in every arm and mix except one: K16S survived one more frozen
world than the others (frozen: 3 self deaths against 4). No arm had a head-on or wall death.
Totals over the 24 episodes per arm:

| Count | K4S | K12S | K16S |
|---|---:|---:|---:|
| `no_spacious` decisions | 401 | 381 | 309 |
| rescue switches | 56 | 49 | 39 |
| spacious tightenings | 55 | 56 | 56 |
| landing tightenings | 6 | 6 | 6 |
| decisions that differ from v8(8) | 58 | 56 | 45 |

Each arm made about 98,000 decisions.

## Reading (exploratory; nothing is selected)

- **Soft forecasting is a light touch at every `k` tested.** It changes about 1 decision in
  1,700 to 2,200 relative to v8(8), and 13 to 15 of the 24 pairs in each arm are exact ties.
  Larger `k` changes slightly fewer decisions and triggers fewer rescues.
- **A handful of worlds decide the means, in both directions.** All three arms lose −144.5
  on frozen world 0 (an identical delta in each arm). K12S and K16S also share a +217 / +90 /
  −141 swing on three scripted worlds. K4S has none of the scripted losses, but it has
  smaller scripted gains as well. The mixed deltas are identical across arms: two small
  gains and six ties.
- **No arm shows a consistent effect.** The pooled means are −1.5, +2.3 and +4.3, with SDs of
  36 to 66, on 24 pairs. Every per-mix upper bound is above 0. With 8 worlds per mix,
  "harm", "gain" and "no effect" are all **not established**.
- **This changes nothing about the screen.** The screen's arm B stays K8S, as
  pre-registered. The screen runs on its own reserved worlds. The DEV sweep's K8S estimate
  (+18.3 on its own 24 pairs) is not comparable with these numbers, because the worlds
  differ and that estimate carried a selection bias.
- **If a follow-up is ever wanted** (it would be a new, separately pre-registered study):
  frozen world 0 and scripted worlds 3, 4 and 7 are where soft forecasting changes outcomes
  most.
  Looking at what the hero does there would say more than another small sweep would.
