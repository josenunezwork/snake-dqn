# v9 DEV sweep result: soft opponent forecasting selected, hard forecasting harmful (2026-10-03)

Tier-1 development sweep (non-authoritative), pre-declared in
`research/apex_veto_v9_dev_sweep_20261003/protocol.md` and run unchanged from commit
`0ac0879` (branch `veto-v9`, tree clean). It selects ONE configuration for a later screen; its
deltas are biased upward by the selection and are not evidence that v9 helps.

| Item | Value |
|---|---|
| Arms | A = released v8 (lambda 8); v9 (lambda 8) K4H, K8H, K16H (hard hazard, k = 4/8/16), K8S (soft, k = 8); R = K8H replayed in another shard |
| Worlds | `apex-veto-v9-dev-v1/worlds` i = 0..7, all three mixes, H5000 `promotion-v2-watch-rect` (fresh; disjointness check passed) |
| Run | 3 local shards (pool-3 slots 1/2/3, thermal guard, AC + lid), 19:43–20:10 UTC, 123/123 episodes, no stops |
| Output | `snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/run-v1/merged/summary.json` (sha256 `1a8c483e...8eed6c`), merge exit 0 |
| Checks | self-check passed (0 failures, 0 warnings); replay R vs K8H identical 3/3 |

## Selection: `SELECTED` = K8S (k = 8, soft)

Paired mass-integral deltas vs v8(8) (8 worlds per mix; W/L/T = wins/losses/ties):

| Arm | pooled mean (sd) | frozen | mixed | scripted | active | qualifies |
|---|---:|---|---|---|---|---|
| **K8S** | **+18.3** (77.0) | +18.2, 3/0/5 | +41.1, 1/0/7 | −4.4, 3/2/3 | yes | **yes** |
| K4H | +9.2 (201.7) | −41.7, 2/6/0 | −9.1, 5/3/0 | +78.2, 5/3/0 | yes | yes |
| K8H | −24.3 (180.3) | −78.0, 3/5/0 | +8.2, 5/3/0 | −2.9, 4/4/0 | yes | yes |
| K16H | −181.2 (199.3) | −230.5, 1/7/0 | −91.1, 2/6/0 | −221.9, 1/7/0 | yes | no (clear loser in frozen and scripted) |

Arm A's mean mass integral: 356.1 / 333.9 / 304.6 (frozen / mixed / scripted).

## Survival, deaths and how often v9 acted

| Arm | survived (of 24) | mean mass | deaths (self / head-on) | differs from v8 per decision | rescue switches | eligibility tightenings |
|---|---:|---:|---|---:|---:|---:|
| A = v8(8) | 14 | 331.5 | 9 / 1 | — | — | — |
| K8S | **18** | **349.8** | 5 / 1 | 6.1e-4 | 58 (of 225 no_spacious) | 71 |
| K4H | 13 | 340.7 | 11 / 0 | 8.5e-3 | 231 (of 788) | 2,235 |
| K8H | 11 | 307.3 | 13 / 0 | 1.8e-2 | 475 (of 1,352) | 3,896 |
| K16H | 2 | 150.4 | 22 / 0 | 4.3e-2 | 649 (of 2,075) | 3,401 |

All deaths in every arm were `self` or `head_on`; there were no `enemy_body` or wall deaths
in these 123 episodes.

## Reading

- **Hard hazards are harmful, and more so with larger `k`.** K16H survives 2 of 24 and
  roughly halves the mass integral. Hard closures push many decisions into the `no_spacious`
  rescue regime (2–4% of decisions differ from v8, against 0.06% for K8S). In that regime
  Q-values only break ties, and the pessimistic reach (every opponent goes everywhere,
  2 cells per frame) makes the hero flee contested space. That trades food intake and,
  evidently, its own safety. K4H's +9.2 is noise around zero (sd 202; frozen −41.7).
- **Soft forecasting is a light touch that looks promising.** K8S changes about 1 decision
  in 1,600, yet survival rises 14 → 18 of 24 and every mix except scripted gains (scripted
  −4.4, 3 wins / 2 losses). Most K8S pairs are exact ties (15 of 24), so the +18.3 rests on
  a few worlds.
- **Selection is K8S.** Per the pre-declared rule, the next step is a separately
  pre-registered Tier-1 screen of v9 K8S (lambda 8, k 8, soft) against the released v8(8)
  on fresh worlds (the reserved `apex-veto-v9-screen-v1` domain).
- **Not established:** that v9 helps at all; whether the gain comes from the soft score,
  the soft eligibility or the rescue (bundled in every v9 arm); and behaviour at other soft
  `k` (an exploratory soft-`k` mini-sweep is the place for that, not the screen).

## Costs

The mean episode wall time on three concurrent local slots was 32.6 s for A and 42.0 s for
K8S. That includes the reference v8 that every v9 arm also ran. K8S's measured per-decision
cost (with the reference) averaged 2.6 ms, with a 51 ms single-decision maximum under
3-process load. The constructed micro-benchmark without the reference gives p99 3.9 ms
(`research/apex_veto_v9_dev_sweep_20261003/latency.json`).
