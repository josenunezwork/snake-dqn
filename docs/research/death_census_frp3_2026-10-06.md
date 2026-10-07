# Death census: served frp3-s12 + v8 vs champion + v8 (paired, H10000, Tier-1) — 2026-10-06

**Authority:** Tier-1 development diagnostic. Non-authoritative: not a screen, not gate evidence, no
decision rule. Every number below is descriptive; the paired CIs are t intervals over 144 paired
(world, mix) episodes and are not multiplicity-adjusted.

## What was run

| Item | Value |
|---|---|
| Code | branch `census-frp3`, commit `4caaa6b` (clean tree); package `research/death_census_frp3_20261006/` = fork of the v8 census (`research/death_census_v8_20261003/census.py`, census-v8 `7677189`) with `--arm`, H10000, prefix metrics and an extended disjointness check; analysis code unchanged |
| Arms | **frp3**: `frp3_m3_s12_u60000_20261005.pth` sha256 `eec144bf…3723` (the served default, checked against `web/backend/served_checkpoint.py`) + v8 (λ=8). **champion**: `champion_a5_freespace_20260621.pth` sha256 `43d4e2c5…ac93` + v8 (λ=8) |
| Engine | SIMD `run_simd_eval(vector61=True, hero_safety_veto="v8", λ=8, rowwise)`, the engine of FRP-v3 Phase R, LH-1 and the frp3 strict gate |
| Profile | promotion-v2-watch-rect with only `scored_horizon = 10000` (the LH-1 recipe, digest `c882e07f…5b15`, pinned); H5000 numbers are the exact first 5000 frames of each episode |
| Worlds | fresh domain `apex-frp3-census-v1` / `worlds`, 48 worlds, each played in all three mixes (frozen / scripted / mixed strict balanced rosters), **same worlds for both arms** (paired) |
| Namespace | registered in the campaign ledger (`death_census_frp3`) before any world; fail-closed disjointness report `run-v1/namespaces/namespace_report.json` (v8 census check, FRP-v3 training-exclusion file, FRP-v2/v3 stream prefixes, all-branch domain literals, artifact seed scan of newer roots): 0 overlaps |
| Compute | Mac, 3 shared slots (pool 3) × 2 threads, thermal guard, AC + lid polled every 15 s, `caffeinate -dimsu`, tmux `census-frp3-20261006`; 10:46–12:26 UTC (1 h 40 min); 0 thermal not-ok checks, 0 safety pauses, 0 analysis errors |
| Artifacts | `snake-dqn-artifacts/death-census-frp3-20261006/run-v1/{frp3,champion}/{shard-1..3,merged}`, `run-v1/compare/compare.json` |

Reproduce: `census.py run --arm {frp3|champion} --shard k` (k = 1..3), `census.py merge --arm …`,
`compare.py <run-v1>`; all outputs create-only.

## Headline (pooled over 144 paired episodes)

| | frp3 + v8 | champion + v8 | Paired Δ (95% t CI) |
|---|---|---|---|
| Mass integral, H5000 prefix | 399.2 | 349.4 | **+49.8** [+12.6, +87.1] (SD 228) |
| Mass integral, H10000 | 474.7 | 388.4 | **+86.2** [+17.0, +155.5] (SD 424) |
| Alive at 5000 | 0.653 | 0.653 | **0.000** [−0.109, +0.109] |
| Alive at 10000 | 0.243 | 0.201 | +0.042 [−0.044, +0.128] |
| Median mass at death | 1033 | 871 | |
| Median death frame | 5279 | 5508 | |

By mix, H5000 prefix Δ: frozen +70.7, mixed +42.6, scripted +36.2; H10000 Δ: +83 / +82 / +94.
Alive at 10000: scripted 0.167 vs 0.063 (frp3 better), frozen 0.25 vs 0.25, mixed 0.31 vs 0.29.
The H5000 Δ agrees with LH-1's C1 for the same candidate (+49.7) and is below Phase R's +99 for
seed 12 (selected on its own bank, so a winner's-curse shrink is expected).

## How frp3 wins: growth efficiency, not survival

| | frp3 | champion | Change |
|---|---|---|---|
| Boost fraction of alive frames | 0.018 | 0.079 | **−77%** |
| Mass lost while alive (per episode) | 30 | 131 | **−77%** |
| Food per 1000 alive frames | 200 | 185 | +8% |
| Net growth per 1000 alive frames | 194 | 158 | **+22%** |
| Late growth of survivors (mass/frame, 5000→10000) | 0.163 | 0.123 | **+33%** |
| Survivor median mass at 5000 / 10000 | 985 / 1797 | 820 / 1421 | +20% / +26% |
| Kills per episode | 21.7 | 18.8 | +15% (mostly passive, as before) |
| v8 overrides per 1000 decisions | 1.9 | 2.7 | −28% |

The gain is that frp3 almost stops burning mass on boost and so grows ~22% faster per alive frame.
Survival to 5000 is unchanged, and to 10000 is only slightly better.

## How it dies now

| Death cause (all 10,000 frames) | frp3 | champion |
|---|---|---|
| self | **100** (69% of episodes, 92% of deaths) | 89 (62%, 77% of deaths) |
| enemy_body | 9 | 21 |
| head_on | 0 | 2 |
| wall | 0 | 3 |
| survived | 35 | 29 |

* Non-self deaths were mostly removed: enemy_body 21 → 9, head_on and wall to zero.
  Of the 26 non-self champion deaths, 17 became self deaths in frp3's world, 6 survived and
  3 were still enemy_body.
* **What is left is big-body self-enclosure.** Median self-death length is 1068.5 (champion 964).
  Every death (109/109) happens while v8 reports `no_spacious`: the veto is passive. The median
  run of `no_spacious` decisions right before death is 32 (champion 20); 75% of deaths come after
  ≥ 10 such decisions.
* Hazard per 1000 alive frames by mass band (frp3 / champion): <300 0.039 / 0.039; 300–500
  0.095 / 0.072; 500–1000 0.113 / 0.144; 1000–1500 **0.211 / 0.266**; 1500+ 0.156 / (champion
  barely reaches, 4.4k frames). The hazard still rises steeply with body size.
  The 300–500 band is worse for frp3, as LH-1 also saw (0.121 vs 0.070); n is small (12 vs 11 deaths).
* **Caveat added after review — the next bullet is largely an artifact of the 160 cap.** The PNR
  search's `need` is capped at 160 cells (`trap_horizon_20261001/diagnose.py` `need_for` and
  `tail_aware_count`). For a length-~1000 snake, "escape" therefore means reaching a 160-cell
  pocket. That overstates escape, and every non-closed case is a "threshold" case by
  construction (73 − 29 − 44 = 0). Do not use these splits for decisions until they are rerun
  with a length-aware `need`.
* Trap structure (count-only point of no return, exact walks): frp3's own move at the PNR still
  had a count-only escape in 73/79. The trap closed on a later frame. The closure check (v8 census
  rule) attributes **29/73 (40%)** to other snakes' movement (champion 22/67, 33%). Most of the rest
  (44) are threshold cases: the post-move area equals the `need` cap, yet no continuation
  escapes. Median PNR is 33 frames before death (champion 23).
* v5/v8 categories (count-or-depth PNR): normal_fatal_choice 46, taken_escaped 40,
  boost_fatal_choice 7 (champion 13), unresolved 7. 12 death analyses hit the 300 s CPU cap
  (recorded `unknown`, never guessed).
* At the fatal frame, 1 of 100 self deaths had a legal alternative that both avoids death and
  keeps an escape. Fatal-frame rescue remains exhausted, as the oracle-rescue probe found.

## Mass trajectory and plateau

Mean mass including dead (= 0) peaks around frame 6000 (frp3 651, champion 536) and then falls
(frp3 440, champion 287 at 10000) as big snakes die. Survivors do not plateau: they grow linearly
(0.16/frame), reaching a median of 1797 at 10000. The population curve flattens because of
mortality, not because of a growth ceiling.

**Headroom at H10000** (mass-integral gain if a death had not happened; "hold" = keep the mass at
death, "grow" = keep growing at the survivor rate): frp3 self deaths +268 (hold) to +426 (grow);
enemy_body +19 to +44. The champion's corresponding self headroom was +190 to +276.

## What changed vs the champion, in one line

FRP-v3 fixed the boost-burn growth leak and most enemy/head-on/wall deaths. Big-body self-enclosure
is now ~92% of all deaths and essentially all of the remaining headroom. 40% of those enclosures
are closed by opponents after the hero's last open move.

## Caveats

* Tier-1, n = 48 worlds/mix, one candidate seed. Mix-level CIs are wide (scripted H5000 Δ
  [−46, +118]).
* SIMD engine only; the served Watch path is the live engine (SIMD v8 parity was shown for the
  champion; the frp3 strict gate used the same SIMD engine).
* "Hazard by band" attributes each death to the mass at death and uses alive frames per band.
  This is crude person-time, not LH-1's MH estimator.
* **Before frame 5000, small- and mid-body self deaths rose** (found in review): self deaths
  in 0–5000 went 31 → 44, and 0 of 44 frp3 (0 of 31 champion) were at L ≥ 1200. The H5000
  gain therefore comes despite more early self deaths, carried by growth.
* The paired CIs treat the 144 episodes as independent. They are 48 worlds × 3 mixes on the same
  world seeds, so world-clustered CIs would be somewhat wider.
* The v8 search caps (depth 40, 50k nodes, 300 s CPU) make 21% of count-only walks `unknown` for
  frp3's longer bodies.
