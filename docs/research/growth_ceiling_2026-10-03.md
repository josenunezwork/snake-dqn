# Growth ceiling: is food intake a worthwhile lever for the v8 hero? (2026-10-03)

This is a Tier-0 development diagnostic. It is not a screen, it is not gate evidence, and
it produces no candidate.

**Question.** The v8 death census (`docs/research/death_census_v8_2026-10-03.md`) found
that survivors are limited by their intake rate, and that +10% intake is worth about +27
pooled mass. How far is the released hero's intake below an achievable rate? Is
food-seeking a better next lever than survival?

**Answer.** Intake can be raised by about 20%, but only by dying much more often. Every
arm that eats more than the hero dies more, and no arm beat the hero on pooled mass.
Growth is not the bottleneck; survival is. Drop the food-seeking variants; the v9 survival
lever (opponent-aware enclosure forecasting) stands.

## Setup

| Item | Value |
|---|---|
| Code | `research/growth_ceiling_20261003/growth.py`, branch `growth-ceiling`, code commit `52ce43d`. Job `job_v1.json` and intent committed in `ada0455` |
| Tests | `tests/test_growth_ceiling.py`: 32 unit tests, with episode runners fatal. One opt-in tiny-episode test (`SNAKE_GROWTH_TINY_ROLLOUT=1`), which checks: <ul><li>arm H is identical to a plain v8 run in a frozen world that includes the champion as an opponent;</li><li>the episode is deterministic.</li></ul> |
| Review | Independent read-only review. First pass NO_GO on one blocker: boost burn was undercounted on frames with both a burn and a pellet. Fixed together with five SHOULD_FIX items; the re-review returned GO. |
| Engine | SIMD, `run_simd_eval(vector61=True, hero_safety_veto="v8", hero_safety_veto_lambda=8.0, vector61_forward="rowwise")`. One world per call. |
| Worlds | H5000, `promotion-v2-watch-rect`, strict balanced rosters. 20 worlds per mix, the same worlds for all three mixes and all four arms (paired). 240 episodes. |
| Namespace | Fresh `apex-growth-ceiling-v1/worlds`. Checked fail-closed against the v8 census's check (every earlier bank) and the first 1,000 seeds of 30 repo seed domains (one per purpose): disjoint. |
| Output | `snake-dqn-artifacts/growth-ceiling-20261003/run-v1/`, containing `episodes/` and `summary.json` (sha256 `f9d5ea3e03070b0b…`). Not committed. |
| Compute | 3 local shards (CPU slot pool 3, 2 threads each). AC power and lid were monitored the whole run; 0 safety pauses and 0 thermal backoffs. 240/240 episodes. |
| Wall time | 18:55–19:20 UTC, **about 25 minutes** |

### Arms

All four arms sit behind the same released v8 veto. Each arm changes only the Q row and
mask that v8 receives, so v8 always makes the final decision.

| Arm | What it does |
|---|---|
| **H** | The released hero, unchanged |
| **T** | **Food-first among v8-safe moves.** Keeps the network's speed mode. Within that mode, the shortest path to food wins and the network's Q only breaks ties. v8 then vetoes and re-ranks for space as usual. This was the cheap candidate improvement. |
| **G** | **Scripted greedy-food.** Never boosts and ignores the network. Ties go straight, then left, then right. |
| **N** | **Hero without boosting.** The network's Q with boost actions removed. |

### Oracle

Every 25 frames the world is frozen, and a greedy chain to the nearest pellet collects 20
pellets at one cell per frame. The `static` variant treats other snakes as walls.

This is a soft reference, not a hard ceiling:

- the frozen world gets no new pellets or corpse food;
- nearest-neighbour chaining is not an optimal tour;
- it does not boost.

## Results

### Headline (pooled, 60 episodes per arm)

| Arm | Food per 1,000 acting frames | Intake vs H | Deaths | Mass integral | Mass at 5,000 (dead = 0) | Survivors' final mass |
|---|---:|---:|---:|---:|---:|---:|
| **H** | 191.8 | 1.00 | **0.350** | **357.0** | **533.5** | 821 |
| T | **234.3** | **1.22** | 0.600 | 320.7 | 401.6 | 1,004 |
| G | 227.4 | 1.19 | 0.633 | 329.9 | 427.1 | **1,165** |
| N | 178.7 | 0.93 | 0.400 | 351.6 | 523.6 | 873 |

Mass at frames 1,000 and 2,500 (pooled):

| Arm | Mass at 1,000 | Mass at 2,500 |
|---|---:|---:|
| H | 176.9 | 412.1 |
| T | 205.1 | 375.7 |
| G | 194.2 | 394.6 |
| N | 188.5 | 409.8 |

The food-seeking arms lead early and fall behind after mid-game, because more of them are
dead.

Outcomes:

| Arm | Survived | Self | Enemy body | Wall |
|---|---:|---:|---:|---:|
| H | 39 | 16 | 3 | 2 |
| T | 24 | 35 | 1 | 0 |
| G | 22 | 35 | 3 | 0 |
| N | 36 | 19 | 5 | 0 |

The extra deaths are almost all **self** deaths.

### Paired differences vs H

Each value is the arm minus H on the same world. Brackets give the 95% percentile
bootstrap interval. The pooled interval resamples world seeds, after averaging each seed
over the three mixes, so it has n = 20. Each per-mix interval has n = 20.

**Food per 1,000 acting frames**

| Arm | Frozen | Mixed | Scripted | **Pooled** |
|---|---|---|---|---|
| T | +41.7 [32.0, 50.5] | +39.4 [29.2, 49.5] | +46.4 [33.7, 58.6] | **+42.5 [36.1, 48.5]** |
| G | +28.1 [15.5, 40.5] | +27.6 [14.1, 39.6] | +38.9 [20.3, 58.2] | **+31.6 [23.6, 39.2]** |
| N | −14.9 [−23.1, −6.7] | −8.2 [−17.5, +0.4] | −15.1 [−23.6, −6.0] | **−12.7 [−18.8, −6.8]** |

**Death probability**

| Arm | Frozen | Mixed | Scripted | **Pooled** |
|---|---|---|---|---|
| T | +0.20 [0.05, 0.40] | +0.20 [−0.05, 0.45] | +0.35 [0.10, 0.60] | **+0.25 [0.10, 0.40]** |
| G | +0.25 [−0.05, 0.55] | +0.35 [0.15, 0.55] | +0.25 [−0.05, 0.55] | **+0.28 [0.12, 0.43]** |
| N | 0.00 [−0.30, 0.25] | +0.05 [−0.20, 0.30] | +0.10 [−0.20, 0.35] | **+0.05 [−0.12, 0.22]** |

**Mass integral**

| Arm | Frozen | Mixed | Scripted | **Pooled** |
|---|---|---|---|---|
| T | **+59.5 [20.0, 95.1]** | −15.1 [−109.5, 68.5] | **−153.3 [−260.8, −34.7]** | −36.3 [−82.9, +11.5] |
| G | −4.3 [−110.6, 104.2] | −17.9 [−119.2, 76.7] | −59.2 [−188.3, 80.5] | −27.1 [−91.9, +38.8] |
| N | +3.0 [−75.2, 83.7] | −6.3 [−108.1, 89.4] | −12.7 [−94.1, 80.3] | −5.3 [−60.6, +50.4] |

**Mass at 5,000 (dead = 0), pooled**

| Arm | Difference vs H |
|---|---|
| T | −132.0 [−272.0, +2.1] |
| G | −106.5 [−260.3, +54.9] |
| N | −10.0 [−153.5, +136.2] |

How to read these tables:

- **The intake gain and the death increase are both clear.** For T and G, both pooled
  intervals exclude zero.
- **The pooled mass-integral loss is not clear at this sample size.** Both intervals
  include zero, but no arm's point estimate beats H.
- **T's mass depends strongly on the mix.**
  - In the frozen mix T *gains* about 60 mass, and the interval excludes zero.
  - In the scripted mix T loses about 153 mass, also excluding zero. There 16 of 20
    T heroes die, against 9 for H. Food-first steering collides with greedy_food
    opponents that chase the same pellets.
  - The frozen-mix gain is a single-mix Tier-0 result. It is not a basis for a
    candidate.
- **N looks like H on mass and deaths, but it eats 6.8% less.** It loses about 13 food
  per 1,000 frames, and the interval excludes zero. The missing food is offset by the
  boost burn it avoids: N's net growth per 1,000 acting frames is 178.7, against 166.8
  for H.

### Intake vs the oracle, by length bucket

The oracle rate is pooled: sum of pellets over sum of path cells, with other snakes as
walls (`static`). The `free` variant (no walls) is within 0.01 of it everywhere.

| Hero length | H intake per frame | Oracle (static) | **H / oracle** | T / oracle | G / oracle | N / oracle |
|---|---:|---:|---:|---:|---:|---:|
| 0–50 | 0.171 | 0.193 | **0.89** | 1.03 | 0.99 | 0.88 |
| 50–100 | 0.193 | 0.210 | **0.92** | 1.03 | 0.98 | 0.85 |
| 100–200 | 0.209 | 0.237 | **0.88** | 1.08 | 1.02 | 0.86 |
| 200–400 | 0.201 | 0.243 | **0.83** | 1.06 | 1.05 | 0.81 |
| 400–800 | 0.185 | 0.246 | **0.75** | 1.03 | 1.03 | 0.70 |
| 800+ | 0.191 | 0.267 | **0.72** | 1.02 | 0.97 | 0.66 |

Each arm is divided by the oracle sampled in its own episodes, so the oracle differs a
little from arm to arm.

- **Early game:** the hero already eats 0.88–0.92 of the oracle rate.
- **Long hero (400+):** the gap widens to 0.72–0.75.
- **T and G reach the oracle in every bucket**, at about 1.0–1.08. They can exceed it
  because the oracle's world is frozen while the real one keeps adding pellets.
- **So the oracle is effectively achieved.** The achievable intake headroom is about
  +10–12% early and about +35% late, and only greedier steering reaches it.

By game phase (H vs T):

| Frames | H intake per frame | T intake per frame |
|---|---:|---:|
| 0–1,000 | 0.193 | 0.230 |
| 1,000–2,500 | 0.205 | 0.235 |
| 2,500–5,000 | 0.182 | 0.236 |

### Boost: break-even and waste

- **Break-even.** Boosting moves 2 cells per frame and burns 1 segment every 3 frames
  (`boost_length_cost_frames = 3`). It therefore beats normal speed for food only if
  pellets per cell exceed 1/3. The oracle's pellet density is 0.19–0.27 pellets per
  cell in every bucket, so **boosting never pays for itself in food on average**.
- **The hero's actual boosting:**

  | Measure | H | T |
  |---|---:|---:|
  | Pellets per boost frame (2 cells) | 0.29 (0.15 per cell, below the 0.33 break-even) | 0.32 |
  | Boost fraction | 7.5% | 9.3% |
  | Burn per episode | 110 mass | 114 mass |
  | Bouts per episode | 248 | 231 |
  | "Wasted" bouts (no pellet during or within 10 frames after) | 18.6% | 8.0% |
  | Burn in wasted bouts, per episode | 20 mass | 9.5 mass |

- **Removing boosting (N) does not lose mass.** Pooled mass integral −5
  [−61, +50]; deaths +0.05 [−0.12, +0.22]. The hero's boosting is roughly neutral
  overall: it buys some intake and costs about the same in burn.
- **Correction to the death census.** The census reported a boost burn of about 74 per
  episode. It counted only frames where mass fell, so it missed burns on frames that also
  had a pellet. That is the same undercount the review caught here. The true burn is
  about 110.

### Competition and food proximity (pooled, per 1,000 acting frames)

| Arm | Pellets within 5 cells eaten by opponents | Hero's target pellet eaten by an opponent | Evicted (corpse cap) | Nearest pellet (Manhattan, cells) | No pellet within 5 / 10 cells |
|---|---:|---:|---:|---:|---:|
| H | 3.0 | 1.7 | 2.3 | 3.5 | 18.3% / 1.9% |
| T | 2.4 | 1.7 | 1.4 | 4.0 | 23.6% / 4.9% |
| G | 2.7 | 2.0 | 1.4 | 4.2 | 25.5% / 5.7% |
| N | 3.3 | 2.1 | 2.2 | 3.6 | 19.2% / 2.1% |

- **Losing food to opponents is negligible.** About 3 pellets per 1,000 frames are taken
  near the hero, against about 190 eaten. Every vanished pellet was attributed (0
  unexplained).
- **Food-optimal moves:** the hero's executed move was on a shortest path to food in
  85.8% of decisions where food was reachable. For T and G it was 99.5% and 99.7%.
- **T and G clear their neighbourhood.** Their nearest pellet is farther on average.
- **v8 changed the action given to it** in 0.19% (H), 0.39% (T), 0.32% (G) and 0.18% (N)
  of decisions.

## Conclusions

1. **Growth is not the binding constraint; survival is.**
   - The hero already eats about 0.9 of the static oracle rate early and 0.72–0.83 later.
   - Two controllers that reach the oracle (T, G) raise intake by +19–22% and their
     survivors end 22–42% heavier.
   - But they die far more often: deaths rise from 0.35 to 0.60–0.63 (pooled +0.25 and
     +0.28; both intervals exclude zero).
   - They lose on pooled mass: mass integral 357 → 321–330, and mass at 5,000 534 → 402–427.
   - The extra deaths are self deaths. Eating greedily drives the hero into the late
     enclosures that the census identified as the main killer.
2. **Drop the food-seeking variants** (T and G) as serving-time candidates. T's
   frozen-mix gain is real at Tier-0, but it is cancelled by a large scripted-mix loss.
3. **Boosting is roughly neutral.**
   - N matches H on mass and deaths.
   - Boosting never pays for itself in food (density 0.19–0.27 pellets per cell, against
     the 0.33 break-even).
   - About 19% of the hero's bouts are wasted, about 20 mass per episode.
   - A boost-pruning lever is worth at most a few mass and is not a priority.
4. **The v9 survival lever stands** (opponent-aware enclosure forecasting, from the
   census). Intake headroom only turns into mass if survival does not fall. The
   survivors' final mass under T/G (1,004–1,165 against 821) shows that growth would pay
   once survival is secured. A training-side intake objective could be revisited
   *after* a survival improvement, and only if it holds survival constant.

## Caveats

- **Tier-0 only:** 20 worlds per mix and one namespace. The mixes share their worlds, so
  the pooled intervals are clustered by world (n = 20). The mass-integral differences are
  not resolved at this sample size, while the intake and death differences are.
- **The oracle is a soft reference, not a true ceiling.** It uses a frozen world, a greedy
  chain and no boost. T and G exceed it slightly.
- **Distance biases.** Path distances treat other snakes' tails as walls and release the
  own tail even on growth frames. This is a small bias that affects T and G's steering
  and the food-optimal statistic.
- **Attribution edge cases.** Two rare cases are documented in the harness docstring.
  "Evicted" counts corpse-class pellets removed by the corpse cap.
- **T keeps the network's speed choice**, so its boost behaviour is not a pure food
  policy. G and N never boost.
