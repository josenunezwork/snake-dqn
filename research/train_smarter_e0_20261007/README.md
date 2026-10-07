# E0 — sight premise probe (Tier-0, pre-registered before any E0 code)

**Status:** pre-registration. Committed before `e0.py` exists. Owner: research loop owner (standing
user authority, 2026-10-07: "make this ai very good very fast"; owner decision 1: run E0 now on the
Mac, $0, <= 1 shared CPU slot, AC + lid checked).

**Source:** `docs/research/train_smarter_memo_2026-10-07.md` rev 2 (train-smarter `2637a21`),
§5.2 and §3.2. The rule block below is copied **unchanged** from §5.2. The operational definitions
that follow fill in what the memo left open; they are fixed here, before any E0 code or data.

**Authority:** Tier-0 development diagnostic. Not a screen, not gate evidence, no candidate. Its
only consequence is whether the S (sight 61 -> 66/67-D) lever is built in week 2.

## Decision rule (memo §5.2, verbatim)

```
Counting unit: hero self-death EVENTS (not decisions); each subset needs >= 40 events.
GO-S iff the world-clustered bootstrap (2000) one-sided 90% lower bound of
  AUC(augmented) - AUC(baseline) > 0.02 on all sampled decisions AND on the L in [300, 900] subset.
NO-S iff the upper bound < 0.02 on both: S is not built; memo A design 2 stays closed;
  sight returns only through the raster track.
UNDECIDED otherwise (including < 40 events in a subset): report; the owner decides
  (default: do not build S in this window).
```

## Operational definitions (fixed before code)

**Data.**
* Hero = served frp3-s12 (`eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723`)
  + v8 (lambda 8), on the bit-exact SIMD engine exactly as the frp3 death census plays it
  (`run_simd_eval(vector61=True, hero_safety_veto="v8", hero_safety_veto_lambda=8.0,
  vector61_forward="rowwise")`, profile `promotion-v2-watch-rect` with only `scored_horizon` =
  10000, the LH-1 digest pin `c882e07f…`, strict balanced rosters, all three mixes).
* Worlds: fresh domain `apex-train-smarter-e0-v1`, purpose `worlds`, indices 0..66 (67 worlds),
  each played in all three mixes = **201 episodes**, H10000. Before any episode, a fail-closed
  namespace report (registered in the campaign ledger as `train_smarter_e0`) must show the 67
  seeds disjoint from every earlier bank FRP-v4's preflight enumerates (FRP-v2/v3 banks, streams
  and exclusion files, v8 lanes, LH-1, frp3 strict / serving / census, all-branch domain
  literals, saved seeds in every artifact root including FRP-v4's), plus FRP-v4's own evaluation
  banks and training-stream prefixes, and seeds 0..999.
* Compute: 1 shared CPU slot (pool 3, 2 threads), thermal guard per batch, AC + lid polled every
  15 s (pause while unsafe; abort after a 1 h pause), caffeinate. Create-only outputs under
  `snake-dqn-artifacts/train-smarter-20261007/e0/run-v1`.

**Sampling.** Every hero decision at a frame `f` with `f % 25 == 0` and logical length
`L >= 150` (length read from the sim at decision time). Decisions with `f >= 9700` are
**excluded** (their 300-frame label window is censored by the horizon).

**Label.** `y = 1` iff the hero dies with cause `self` at death frame `d` with `f <= d < f + 300`
(`d` = the frame of the fatal decision, as the census defines it). Decisions whose hero dies of
another cause (`head_on`, `enemy_body`, `wall`) at `d` in `[f, f + 300)` are **excluded**
(competing risk). Every other sampled decision has `y = 0`.

**Features** (all computed at the decision, from the decision-time world; other snakes are frozen
walls, as in memo §2.1).
* Baseline (317): the 61 network inputs the policy acted on, plus frp3's 256-D `feature_layer`
  output on them (the input to both dueling streams).
* Augmented (323): baseline plus the 6 S features of memo §3.2:
  1. `log(L) / log(145 * 83)`;
  2.–4. for each normal-speed relative move (left, straight, right):
     `min(count_L / L, 1)`, where `count_L` is the tail-aware reachable count with limit `L`
     (uncapped; `diagnose.tail_aware_count`) after one exact own-move step
     (`diagnose.step_hero`), and 0 if that move dies at once;
  5. tail-reachable flag: 1 iff the tail-aware breadth-first search from the head (own-release
     timing with slack 1, uncapped, i.e. bounded only by the board) reaches the hero's current
     tail cell (see amendment A1);
  6. own-component free cells / L, capped at 2: cells 4-connected to the head through cells that
     are in bounds, not another snake's and not the hero's own body (head excluded from the count),
     search capped at `2L + 1` cells.

**Model.** L2 logistic regression, the same for both feature sets: features standardised with the
training fold's mean and SD (SD 0 -> 1), objective = sum of log-losses + 0.5 * ||w||^2 (C = 1,
intercept unpenalised), float64 L-BFGS to convergence. 5-fold cross-validation **grouped by world
seed** (a world's decisions from all three mixes share a fold): fold of world index `i` =
`i % 5`. Each decision gets one out-of-fold score per model.

**AUC and bootstrap.** AUC of the out-of-fold scores (ties count 1/2). World-clustered bootstrap:
2000 resamples of the 67 world seeds with replacement (numpy `default_rng(20261007)`); each
decision is weighted by its world's multiplicity; the statistic is the weighted
`AUC(augmented) - AUC(baseline)`. One-sided 90% lower bound = the 10th percentile, upper bound =
the 90th percentile of the 2000 replicates. Subset `L in [300, 900]` uses the same out-of-fold
scores restricted to decisions with `300 <= L <= 900` (models are fitted on all sampled
decisions).

**Events.** A self-death event counts for a subset iff at least one of its sampled decisions in
that subset has `y = 1`. A subset with fewer than 40 events is UNDECIDED, whatever the bounds.

**Also reported (descriptive, not part of the rule; memo review S2).** The survivor base rate of
§2.1's static closure: the share of sampled decisions at which **every** masked-legal action (all
6) yields a tail-aware count `< L` (or dies at once), by length band (150-299, 300-599, 600-899,
900-1199, >= 1200), split by `y = 1`, `y = 0`, and decisions in episodes with no death at all.
Plus each model's AUC, event and decision counts, and the bootstrap distribution summary.

**Invalid / incomplete.** A run that stops on a guard, a crash, a seed overlap, a checkpoint hash
mismatch or a capture inconsistency (decision count != probe decisions, trajectory mass != record)
is INCOMPLETE; it is reported as such and never relabelled. Nothing is re-run on the same domain
except an exact rerun of an INCOMPLETE run under a new run root, disclosed.

## Amendment A1 (2026-10-07, before any real E0 data; found in the 6-episode smoke)

The rev-0 text capped the tail-reachable search at `2L + 1` cells. A breadth-first search capped
at `2L + 1` cells only explores a diamond of radius about `sqrt(L)` around the head, while the
tail of an `L`-cell snake is typically `O(L)` steps away, so the flag would read 0 almost always
(the smoke read 0 on every sample). The search is now uncapped (bounded by the 145 x 83 board) and
stops as soon as the tail cell is reached. Nothing else changes; no real E0 episode had been
played when this was fixed.
