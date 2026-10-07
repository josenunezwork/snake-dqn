# FRP-v5-S2: FRP-v5-S re-registered with fresh worlds, every rule unchanged (Tier-1, non-authoritative)

**Status:** re-registration (user decision 2026-10-07, "Fresh version, same rule"; governance
record `governance/decisions.md`, committed at `3027d02` before any S2 code). FRP-v5-S ended
**fidelity NOT_PASSED (hazard 0.1533 per 1k vs <= 0.15)** at its ratified commit `4875413`; that
outcome stays on record unchanged under `snake-dqn-artifacts/frp-v5s-20261009/` and in
`research/frp_v5s_20261009/` (addendum A3). The hazard recovery route is not used.

**The protocol below is FRP-v5-S's README, verbatim** (pre-registration `36e711d`, addenda A1-A3),
including its decision-rule block, whose sha256 (`a225e5b0...3b06`) is pinned in `spec.py` and by a
test. Read it with only these substitutions (and nothing else changed):

| FRP-v5-S | FRP-v5-S2 |
|---|---|
| package `research/frp_v5s_20261009/` | `research/frp_v5s2_20261009/` (fork of FRP-v5-S's package at `4875413`; analysis code identical but for the import path) |
| study id / schema prefix `frp-v5s-20261009` | `frp-v5s2-20261009` |
| artifact root `snake-dqn-artifacts/frp-v5s-20261009/` | `snake-dqn-artifacts/frp-v5s2-20261009/` |
| domains `apex-frp-v5s-{train,hazard,fidelity,eval,smoke}-v1` | `apex-frp-v5s2-{train,hazard,fidelity,eval,smoke}-v1` |
| ledger entry `training_bet_frp_v5s` | `training_bet_frp_v5s2` |
| env prefix `FRP_V5S_` | `FRP_V5S2_` |

**Namespaces (D8, extended).** The fail-closed preflight checks the S2 banks against everything
FRP-v5-S's preflight enumerates **plus everything FRP-v5-S defined or played**: its evaluation
banks (seeds 40-47, F1, F4), the first `STREAM_PREFIX` indices of every training, **hazard** and
fidelity stream (recomputed with FRP-v5-S's own functions; fail closed if its hazard check played
more worlds than that prefix holds), its smoke banks, its five domains' web-purpose prefixes, its
written training-exclusion file (sha-verified) and every seed saved under its artifact root.
S2's training-world streams skip all of them.

**Amendment B1 (outcome-blind, before anything was written).** The S2 preflight's dry run found
one collision: seed 43's eval-bank raw index 30 (`2257643422`) is in FRP-v4's fidelity f5 stream
(and therefore in FRP-v5-H's and FRP-v5-S's exclusion files). Per the mechanism this protocol
pre-declares (`spec.EVAL_BANK_SKIPPED_INDICES`, as FRP-v5-H's A2), that index is skipped and seed
43's bank takes raw index 32 instead. No world was played and no result exists when this is fixed.

**Unchanged:** the decision rule, the hazard acceptance (300,000 frames, <= 0.15 hero deaths per
1k, arm S's config and step 0, learning off), every fidelity check, arms, configs, step 0, dose,
seeds (8 per arm, labelled 40-47 because the rule text names them; every world comes from the
fresh S2 domains), run seeds, the time box, the acknowledgements and D1-D8. **Horizon switch:**
re-resolved at S2 launch with S2's own create-only record (FRP-v5-H Phase R decision if one exists
then, else OFF "no FRP-v5-H decision at launch"); FRP-v5-S's switch record is not reused, nor any
other FRP-v5-S artifact.

---

# FRP-v5-S: sight widening 61 -> 67 (E0's length-aware inputs, exact zero-column warm start) vs a dose-matched control -- pre-registration (Tier-1, non-authoritative)

**Status:** pre-registration. This README is committed **before any FRP-v5-S code** on branch
`sight-widen` (git log shows the order: branch from main `68c0efe`, merge of `frp-v5h` `fdb26fa`
for the FRP training stack and the E0 package, then this file, then code). Its decision-rule
block will be sha256-pinned in `spec.py` and by a test. Nothing has been trained and no money has
been spent for this study when this file is committed.

**Sources.**
* Train-smarter memo rev 2 (`docs/research/train_smarter_memo_2026-10-07.md`, branch
  `train-smarter`, commit `2637a217ca86b3a67ccef064c0ae416a2e7e553f`, sha256
  `1461672e2a203f61b07777da3231034292fbad410ea093c7744637b00fdb5e3e`): §3.2 (S, rank 2), §3.5
  (mass-priced death "paired with S"), §5 (week 2: build S iff E0 says GO-S; S composes with H),
  §6 (the FRP-v5-H rule this study's rule is modelled on).
* E0 result **GO-S** (`docs/research/e0_sight_premise_result_2026-10-07.md`, branch `frp-v5h`,
  commit `2890463f0df9b8f3cb82e503c4316f7387526c01`, sha256
  `a8f2728e15714e22618cd01509035a3c251ddb804b22d558750892756989b0dc`; analysis
  `snake-dqn-artifacts/train-smarter-20261007/e0/run-v1/result.json`, sha256
  `8460d0fd8b75614dca0332028ebd89a8d8f0b4857908a3e667d539747feb8cdd`). AUC gain one-sided 90% LB
  +0.045 on all sampled decisions (144 events) and **+0.0202 on L in [300, 900]** (47 events): the
  early-death-band bound cleared the 0.02 bar by 0.0002. The premise is therefore **marginal for
  the H5000-driving early deaths** and clear only overall; this study is what tests whether the
  information converts into play.
* E0's feature definitions (pre-registration `research/train_smarter_e0_20261007/README.md`,
  sha256 `ffd91247b7c8fe7774f5b468bbedf9e2c2c79f8e3fd67df71a719bcdd3efa780`, amendment A1; code
  `research/train_smarter_e0_20261007/e0.py`, sha256
  `2f7c17e3f056494ca66c81864dca6bd3ff395c2b1c82ec35d9144377e166b978`, reusing
  `research/trap_horizon_20261001/diagnose.py`, sha256
  `1e2f1a8e00498c76cdd24eb8fecfc224f82563fc56e1fc440f5fb0f4c948d6f4`).

**Authority.** Tier-1 screen. Nothing here can promote. A GO-S buys LH-1, then a strict sequential
gate on one pre-declared checkpoint, then Mac serving qualification (with the serving obs check
below); never a champion change by itself. A GO-S_RECIPE makes the sight inputs a default of the
next round (re-screened there); it buys no gate.

**Incumbent I.** Served frp3-s12 (`saved_snakes/frp3_m3_s12_u60000_20261005.pth`, sha256
`eec144bf92509a42664e2d650b8741f7d7774b86d7b6601d012bdd9425dd3723`) + v8 (lambda 8), released
2026-10-06 (main `1cec648`). I does not change for this study, whatever FRP-v4 or FRP-v5-H do
(memo S5): a later release is compared in a later study on a fresh bank.

**Owner.** The research loop owner, under the user's standing authority (2026-10-07, "make this
ai very good very fast"; owner decision 2026-10-07: "build the sight-widening study package now
... no training runs").

## Owner decisions (2026-10-07, before any code)

* **D1 -- the six features are exactly E0's** (names, order, formulas, constants, caps and the
  normal-speed restriction), appended after the 61 vector61 inputs as indices 61-66, so the input
  is **67-D**. The memo's "66" counted 5 features; E0 validated 6 ("memo §3.2: 61 -> 66/67-D";
  E0's augmented model is baseline + 6). Nothing E0 did not test is added (no uncapped
  `L/1000`-scale length, no "every move < body" indicator as a separate input: the latter is a
  function of features 62-64, `max(62, 63, 64) < 1`).
* **D2 -- exact warm start.** Zero columns for the 6 new inputs in `feature_layer.0.weight`
  (online and target), nothing else changed except the contract `input_size` 67; verified
  **bitwise** (`torch.equal`) on recorded real states (E0's 45k+ recorded decision states with
  their recorded sight values), batched and row-wise, before the file is written; then in situ
  (F1s, below).
* **D3 -- opponents unchanged, not widened.** The state layout is per snake: a snake whose policy
  network has `input_size` 67 gets the 67-D state; every other snake keeps its exact 61-D state
  and its unchanged 61-D checkpoint (the memo assumed one state size for every snake and zero-col
  widening of the pool; per-snake layout makes the opponents byte-identical to FRP-v5-H's worlds
  and keeps the sight cost hero-only). Applies identically to the live engine and the SIMD
  `Vector61Runtime`.
* **D4 -- horizon switch** (composition with FRP-v5-H; below). Decided before launch from
  FRP-v5-H's merged Phase R summary, recorded create-only, bound by the ratification.
* **D5 -- mass-priced death (B4 / MAR) is NOT paired in this round** (below).
* **D6 -- 8 seeds per arm**, seeds **40-47**, both arms; clause (4) is ">= 6 of 8" (FRP-v5-H's
  8-seed mapping, matched operating characteristics, carried over unchanged); "k = 0" is seed 40.
* **D7 -- platform.** Build, unit tests, fidelity, training and (by default) Phase R on the Mac,
  one run at a time, at most 3 shared CPU slots (2 threads each), **only after FRP-v5-H's Mac use
  has finished** (its training, then its Phase R if that runs on the Mac). Phase R on pods only if
  the per-step >= 4x rule holds at launch (stock waits, setup and seeding included) **and** an
  addendum, a review and the user's upload approval exist; hard stop **$10** of balance drop for
  pods (project cap `research/runpod_fanout/fanout_policy.json` 77.47 and FRP-v4's lanes still
  bind; memo §5.1: a week-2 pod round probably needs a user-approved cap raise).
* **D8 -- namespaces.** Fresh `apex-frp-v5s-*` domains, checked fail-closed against every earlier
  bank: everything FRP-v5-H's preflight enumerates (FRP-v2/v3/v4 banks, streams and exclusion
  files including FRP-v4's B4 subdomain and smoke banks, v8 lanes, LH-1, frp3 strict / serving /
  census, all-branch domain literals, saved seeds in every artifact root, seeds 0..999), plus
  FRP-v5-H's own domains (`apex-frp-v5h-{train,hazard,fidelity,eval,smoke}-v1`), banks and
  written exclusion files (`namespaces`, `namespaces-r2`), and E0's
  `apex-train-smarter-e0-v1` / `-smoke-v1`.

## Mechanism (memo §3.2, with E0's definitions)

The network cannot see its size: input 4 is `min(L / 150, 1)` and the free-space inputs cap at
160 cells, while 98/100 frp3 self deaths happen at L > 150 and the reward prices death by length.
E0 showed the six inputs below add state-level hazard information over the 61 inputs plus frp3's
256-D features. S feeds them to the policy and fine-tunes.

### The six inputs (indices 61-66; E0 definitions, fixed here)

All are computed for one snake from its current world, every other live snake's cells being
static walls. `L = max(1, logical length)` (`Snake.length` / `BatchSim.length`), cells are
segment cells (`x // segment_size`), the board is `W x H` cells (rectangular arenas only; a
circular arena is refused).

| Index | Name | Definition |
|---|---|---|
| 61 | `log_length` | `ln(L) / ln(145 * 83)` (E0's constant 12035, whatever the board) |
| 62-64 | `move_left`, `move_straight`, `move_right` | for each normal-speed relative move: one exact own-move step (`diagnose.step_hero`: heading turn, one head push, `len > L` tail pop, the first pellet on the new head cell eaten, `L += 1`; wall, then self (`segments[3:]`), then other-snake death); `0` if the move dies at once, else `min(count / L, 1)` with `count` = the tail-aware breadth-first count from the new head with limit `L` (the **pre-move** `L`), own segment `j` passable from distance `L' - j + 1` (`L'` the post-move length, slack 1), uncapped otherwise (`diagnose.tail_aware_count`) |
| 65 | `tail_reachable` | `1` iff the same tail-aware search from the current head (slack 1), capped at `145 * 83 + 1` cells, reaches the current tail cell (a 1-cell body reads 1); else `0` (E0 amendment A1) |
| 66 | `own_free` | `min(max(count - 1, 0) / L, 2)`, `count` = cells 4-connected to the head through in-bounds cells that are neither another snake's nor the snake's own body (head excluded from the walls, head counted then removed), search capped at `2L + 1` cells |

Values are computed in float64 and stored as float32 in the state (both engines).

**Computation instant (disclosed).** The six inputs are built with the other 61, at state-build
time: the live `get_state` call that produces the carried selection state (post-step capture,
`compute_reward_and_train`) and the SIMD runtime's post-step capture. E0 computed them at decision
time from the decision-time world. The two worlds differ only when something changes between the
post-step capture and the next selection (ambient-food trimming and respawns; a respawn already
forces a fresh build), so the inputs differ only when a pellet on one of the three next-head
cells (or a pellet that shifts a release time) appears or disappears in between. Fidelity check
F8 measures the share of hero decisions where the carried inputs differ from decision-time ones
(descriptive).

### Step 0 (both arms; exact)

* **C** (control): its config's existing step 0, read in place and sha-verified (switch OFF:
  frp3-s12; switch ON: FRP-v5-H's H5 step 0, below).
* **S** (sight): `widen(C's step 0)`: `feature_layer.0.weight` of the online and target state
  dicts gets 6 zero columns appended (61 -> 67); every other tensor is byte-identical; `input_size`
  67 in every contract location the resume validator reads; a `state_layout` metadata key names
  the layout; optimizer state dropped (weights-only resume, fresh Adam, target = online).
* **Verification before writing (fail closed):** source sha; non-first-layer tensors identical;
  first-layer columns 0-60 identical, 61-66 exactly 0.0; `torch.equal(Q_S(x67), Q_C(x61))` and
  identical argmax, row-wise (batch 1, the live call shape) and batched (256), on (a) every E0
  recorded decision state with its recorded six inputs, and (b) a fixed random probe set with
  random sight columns; after writing, the eval loader reproduces it. Under switch ON the same
  holds with C = FRP-v5-H's H5 step 0 (whose Q is exactly 2 x frp3-s12's).

### Arms

| Arm | Config (switch OFF) | Config (switch ON) | Step 0 | Role |
|---|---|---|---|---|
| S | `arm_S.yaml` = `arm_C.yaml` + exactly `network.input_size: 67`, `network.use_sight: true` | `arm_SH.yaml` = `arm_CH.yaml` + the same two keys | widen(C's step 0) | decision arm |
| C | `arm_C.yaml` = FRP-v5-H's `arm_C.yaml` (= FRP-v4 `arm_R4.yaml`), parsed content unchanged | `arm_CH.yaml` = FRP-v5-H's `arm_H5.yaml`, parsed content unchanged | OFF: frp3-s12 in place; ON: FRP-v5-H's H5 step 0 in place (`frp-v5h-20261008/step0/frp3_s12_head2_gamma0995.pth`, sha256 `6a1c5679ee0092f48dcfb740992f92e534a2d0b32ce3125770f8101a73bace6d`, manifest re-verified) | in-study dose-matched control |

Tests pin each parsed difference. Shared recipe (both arms, both switch values): n 3, LR 1e-4,
batch 256, PER, replay cap 16, 5 Ape-X actors (epsilon 0.1 ... 0.01), gate world `mix_sampled`
(frozen / scripted / mixed strict rosters over the 61-D pool), v8(8) + route filter, H10000
training episodes, rewards x0.25 with death-length cap 8, 60,000 updates (marks 30k descriptive,
60k primary). S and C differ only in the six inputs (and their zero columns).

### D4 -- horizon switch (composition with FRP-v5-H)

* **Rule.** `switch = ON` iff FRP-v5-H's merged Phase R summary (`evaluate.py merge` output,
  `summary.json`) is a non-smoke summary of study `frp-v5h-20261008` whose README decision-rule
  sha equals FRP-v5-H's pinned `3881acdf...77dd` and whose `decision.status` is `GO_H` or
  `GO_H_RECIPE`. `switch = OFF` iff that status is `KILL_H`, `PARTIAL`, `INCOMPLETE` or
  `INVALID_ANALYSIS`. If no such summary exists when the owner launches, the owner may resolve
  `OFF` explicitly with the reason `no FRP-v5-H decision at launch` (recorded); otherwise the
  study waits.
* **Mechanics.** `switch.py resolve --summary <path>` (or `--absent-at-launch`) writes
  `<artifact root>/switch/horizon_switch.json` create-only (value, reason, the summary's path and
  sha256 and its status). It must exist **before** the S step 0 is written and before
  ratification; the ratification records its sha256; every check, run and shard re-reads it and
  refuses on a mismatch. It is never re-resolved (a later FRP-v5-H result does not change this
  study).
* **Why the arms, not the step 0, switch.** Under ON both arms carry the H bundle (gamma 0.995,
  heads x2 at step 0, target 1000) and differ only in sight, so the S - C contrast still
  attributes to sight; a GO-S candidate then carries both levers (the memo's "H + S combined
  round", rank 4). The memo's §5 warm-start list (H5's or FRP-v4's candidate) is **not** used:
  neither is a released incumbent, the exact-warm-start check needs a fixed, sha-pinned base, and
  the incumbent I stays frp3-s12 (memo S5). Step 0 is always derived from frp3-s12.

### D5 -- mass-priced death (B4 / MAR): not paired in this round

The memo pairs mass-priced death **with** S ("without a length input its price is aliased"; rank
6 "mass-priced death with S"); it does not require S to carry it. This round keeps S alone:
1. **Attribution.** E0's early-band bound cleared by 0.0002. A clean S - C contrast is what tells
   whether the sight inputs pay; an S+MAR bundle would make a KILL uninterpretable (sight or
   reward?) and a GO unattributable.
2. **MAR does not fit the current value contract.** MAR-v1's uncapped `-(12 + 1.5 L)` x 0.25 is
   -115.5 at L = 300 and -378 at L = 1000, beyond the learner's +-100 TD-target clamp: it needs a
   clip / scale redesign (and its own step-0 rescale) first.
3. **B4's readout is pending** (FRP-v4, measurement-only; its MI10 readout is confounded by the
   very aliasing S removes, so it is read only after S).
4. **Cost.** A third arm is +8 runs and +768 Phase R episodes (about +50%).

Pre-declared follow-up: if this study ends GO-S or GO-S_RECIPE, the next round may test S+M (a
sight-carrying arm with a length-priced death that fits the clamp) against S, reusing this
package's step 0 and parity tooling. If it ends KILL-S, MAR is closed for the vector61 line
(memo §3.5: MAR runs only with S).

## PRE-REGISTERED DECISION RULE (FRP-v5-H's rule with S in place of H5; 8-seed form)

<!-- DECISION-RULE-BEGIN -->
Status precedence: INCOMPLETE / INVALID_ANALYSIS > GO-S > GO-S_RECIPE > KILL-S > PARTIAL.
Cell S@60000 vs incumbent I (frp3-s12 + v8(8)), paired by (seed, mix, world); seeds 40-47;
both arms trained under the horizon switch recorded before launch:
GO-S iff ALL:
 (1) pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0;
 (2) scripted H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
 (3) frozen and mixed survival delta >= -0.03;
 (4) >= 6 of 8 seeds with positive H5000 effect;
 (5) all H5000-prefix identity controls pass AND pooled MI10 delta point >= +20;
 (6) cumulative guard vs the champion + v8 reference (seed 40's 96 episodes):
     S - champion pooled H5000 delta point > 0 AND scripted survival delta point >= -0.05;
 (7) gate feasibility: N_max (FRP-v4 section 5 formula, SD* and MDE* from this cell) <= 600/mix;
 (8) attribution: the S - C contrast points are >= 0 at H5000 AND > 0 at MI10.
Candidate: the S seed with the highest one-sided 90% WS lower bound of its own H5000 effect vs I
  (ties -> lowest seed).
GO-S_RECIPE iff not GO-S AND: S - C contrast points MI10 >= +20 AND H5000 >= 0, AND S's
  clauses (2), (3), (5-controls) and (6) hold. The six sight inputs become a default input of the
  next round (which is re-screened); no gate for this study.
KILL-S iff the Welch one-sided 90% UPPER bounds of the S - C contrast are < +25 at H5000 AND
  < +40 at MI10: closed AT THIS DOSE (60k updates, E0's six inputs, zero-column warm start,
  under the recorded horizon switch); other inputs or a longer dose need new evidence.
PARTIAL otherwise (list failed clauses). Default: no gate; report; the owner decides.
INCOMPLETE / INVALID_ANALYSIS as in FRP-v3, plus INVALID_ANALYSIS if any fidelity check of the
  ratified commit (F1s exact warm start, F8 live/SIMD sight parity included) did not PASS, or the
  horizon switch record differs from the ratified one in any check, run or shard.
<!-- DECISION-RULE-END -->

## Operational definitions (fixed here, before any code; they do not change the rule)

FRP-v5-H's operational definitions apply unchanged with **S** for **H5**, seeds 40-47 for 30-37
and seed 40 for seed 30:

* All deltas are `cell - incumbent`, paired by (seed, mix, world). "H5000" numbers come from the
  nested H10000 episodes' exact H5000 prefix blocks, "MI10" from the full nested records. A seed's
  effect = the mix-stratified mean of its three per-mix mean paired deltas over its own 96 (world,
  mix) episodes, variance `(1/9) sum_m s_m^2 / n_m`. Seeds pooled with DerSimonian-Laird +
  Hartung-Knapp (`screen_stats.random_effects_pool`); one-sided 90% bounds = ends of the
  two-sided 80% interval.
* (1)-(7) exactly as FRP-v5-H's README defines them (256 scripted / frozen / mixed episodes per
  mix; survival slack 1e-9; (4) strictly > 0 per seed; (5) controls = the incumbent (seed 40's
  first world of each mix), S@60000 and C@60000 (every seed's own first world of each mix) and the
  champion reference (seed 40's first world of each mix); (6) champion_a5 sha256 `43d4e2c5...` +
  v8(8) on seed 40's 96; (7) `SD*` pooled over 8 x 32 worlds per mix, `MDE* = max(LB90, 0.6 x
  point)`, `n_fixed` from `research/frp3_strict_20261005/preregistration.py`, `N_max =
  ceil(1.02 n_fixed)`, cap 600).
* (8) and the contrasts: `e_S(s)`, `e_C(s)` = each arm's seed effect vs I on seed s's own 96
  episodes; contrast point = `mean_s e_S - mean_s e_C`; Welch SE `sqrt(var(e_S)/8 + var(e_C)/8)`,
  Welch-Satterthwaite df, two-sided 80% t interval. Paired-by-seed contrasts are reported only.
* Candidate selection as FRP-v5-H (lower end of the two-sided 80% WS interval of the seed's
  S@60000 mix-stratified H5000 effect vs I; computed always, meaningful only for GO-S).
* **Validity (INVALID_ANALYSIS).** FRP-v5-H's (complete tier 1, one plan digest, every record
  once, one commit and ratification across shards, all 16 training runs `ok`) plus: every
  fidelity check below PASSED at the ratified commit (`verdict` read at analysis time), and the
  horizon switch record's sha256 equals the ratified one in every fidelity check, training run
  and Phase R shard.
* **Reported, not decided on:** the 30k marks (tier 2), paired-by-seed contrasts, MH big-body
  hazard ratios (mass >= 300 / >= 1000, by window), early (frames < 5000) self deaths overall and
  at L in [300, 900] (E0's marginal band), boost fraction and growth, per-mix paired SDs, each
  run's TD-target clamp fraction at 30k and 60k, the first-layer weight norm on columns 61-66 at
  each mark (how much S uses the inputs), F8's carried-vs-decision-time mismatch share, the
  actor throughput of each arm, effective exploration and per-mix exposure.

### Effective thresholds (disclosed; derived, not part of the rule)

As FRP-v5-H's table (same 8-seed design, same per-seed SD ~32 assumption): GO-S clause (1) needs
an S vs I point >= +20 (LB route >= ~+16); clause (7) at cap 600 needs an S vs I point >= ~+60;
GO-S_RECIPE needs an MI10 contrast point >= +20 (P ~0.8 under a true +40 MI10 effect); KILL-S
needs an H5000 contrast point < ~+3.5 **and** an MI10 contrast point < ~+9. Under a true null
P(KILL-S) ~0.4-0.45; under a true +20 H5000 contrast ~0.1. The memo's prior for S is H5000
0 ... +20, MI10 +10 ... +60 vs C, P(promotion) 0.05-0.1.

## Fidelity checks (all on the Mac, before any training run; all must PASS)

FRP-v5-H's checks, forked onto the v5s domains with S in place of H5, plus the sight checks:

* **F1s exact warm start in situ.** S's step 0 + v8(8) and C's step 0 + v8(8) reproduce C's step
  0 + v8(8) through Phase R's snapshot path: SIMD H5000 records identical (veto diagnostics minus
  wall-clock fields) on 4 fresh F1 worlds x 3 mixes, and on every S hero decision the raw Q row of
  S's 67-D state equals C's Q row on its first 61 columns bitwise.
* **F2** 0-update round trip, both arms (S: 67-D online and target).
* **F3** reward parity and the n-step accumulator (arm C; and arm S: its replay rows are 67-D and
  their first 61 columns and rewards follow the same formulas).
* **F4** epsilon = 0 actor decisions vs the eval harness (arm C's step 0) and **F4s** (arm S's
  step 0): on 3 fresh worlds per mix, the gate-world actor's v8 decisions over a 500-frame prefix
  equal the eval harness's **and every hero state the live actor builds equals the SIMD runtime's
  selection state bit for bit (all 67 columns)**.
* **F5**, **F6** as FRP-v4 (arm C's step 0).
* **F7** runtime contract: a real short `apex_train` run of each arm's config from its step 0
  records the expected learner and actor gamma / n-step / target period for the recorded switch,
  `input_size` 67 (S) / 61 (C) in the learner, the replay buffer and every actor, and u0 equal to
  the step 0.
* **F8 sight parity and definition match.** (a) Live <-> SIMD: on the F4s worlds' recorded
  frames, the six inputs of every snake that has them are bit-identical between engines (part of
  F4s's state equality, reported per column); (b) definition: at every S hero decision of the F1s
  worlds the six inputs computed by the package equal `research/train_smarter_e0_20261007/e0.py`
  `s_features` on the same decision-time world (float64, exact); (c) descriptive: the share of
  hero decisions whose carried inputs differ from the decision-time ones.
* **hazard** acceptance on arm S's config and step 0 (learning off, 300k frames, <= 0.15 hero
  deaths per 1k frames; S's actors behave like C's at step 0 and are the slower ones, so its wall
  projection bounds both arms).

## Concrete parameters (pre-declared)

* **Package** `research/frp_v5s_20261009/`, a fork of `research/frp_v5h_20261008/`; study id
  `frp-v5s-20261009`; outputs create-only under `snake-dqn-artifacts/frp-v5s-20261009/`.
* **Seeds** 40-47, both arms. Run seeds: S `2026100900 + seed` (2026100940 ... 947), C
  `2026100950 + seed` (2026100990 ... 997). Same training-world stream per seed
  (`apex-frp-v5s-train-v1/seed<s>/actor<i>`), shared by the two arms.
* **Training.** `apex_train.py` weights-only from the arm's step 0, `--max-replay-ratio 16`,
  `--max-learner-updates 60000`, marks 0 / 30000 / 60000 create-only; order (S, 40), (C, 40),
  (S, 41), ... (C, 47); per-run post-checks as FRP-v5-H plus `input_size` 67 / 61.
* **Phase R** (engine as FRP-v3/v4/v5-H: SIMD, row-wise forwards, v8(8) on every hero, strict
  balanced rosters, nested H10000 with exact H5000 prefixes, LH-1's H10000 digest `c882e07f...`):
  tier 1 = I on 8 x 32 x 3 = 768; S@60000 and C@60000 of seed s on seed s's own 96 (768 each);
  champion reference on seed 40's 96; direct-H5000 controls (54) -- 2400 nested + 54. Tier 2
  (descriptive, optional): S@30000 and C@30000. The decision uses tier 1 only.
* **Time box:** no ratification, check, run or shard starts after `2026-10-23T07:00:00+00:00`;
  the study is then INCOMPLETE and the owner decides.

## Serving and veto compatibility (required before any serving qualification of an S candidate)

* Old 61-D checkpoints load and serve exactly as before in the web app, the eval harness and the
  SIMD engine (per-snake layout; tests pin it).
* v8 is unchanged: it range-normalises Q and recomputes its own free-space counts; it never reads
  state columns >= 58.
* A 67-D checkpoint is served by the same live path (its snake builds the 67-D state); the Mac
  serving qualification of an S candidate must additionally show the served hero's states equal
  the SIMD runtime's on its qualification worlds (F4s's comparison) and report the per-decision
  latency of the sight inputs.

## Disclosed properties

* Everything FRP-v3/v4/v5-H disclosed carries over (heads/rewards x0.25 under Adam, effective
  exploration below nominal, a mixture training roster, the length input saturating at 150 -- now
  complemented, not replaced, by index 61).
* Under switch ON both arms also carry FRP-v5-H's disclosures (heads x2 transient, gamma 0.995).
* The sight inputs cost hero-only CPU (about 4 ms per state at L ~ 1000 on the Mac; the hazard
  check measures the training projection). Opponents pay nothing.
* Projected Mac time (planning, refined by the hazard check): fidelity + hazard about 1.5 h;
  training 16 runs about 5-6.5 h (C ~15 min, S ~20-25 min per run at FRP-v5-H's measured 1095
  transitions/s); Phase R about 12-14 h on 3 slots (about 1.5 h and $6-8 on pods if they qualify).

---

# Addendum A1 after the build (2026-10-07; before the review and ratification; the decision-rule block and its sha256 pin are unchanged)

* **Bitwise warm start is an empirical property, not a guarantee.** Appending zero columns makes
  the widened network's Q mathematically equal to its parent's, but floating-point equality also
  needs the BLAS kernel to accumulate the first layer in the same order for K = 67 as for K = 61.
  It does on this Mac's torch build (verified: frp3-s12 widened, every recorded E0 state, row-wise
  and batched 1 / 256 / 1024 / all rows, 1, 2 and 4 threads), but no BLAS contract promises it. The
  study therefore relies on the fail-closed checks, never on the argument: `step0.py` refuses to
  write unless `torch.equal` holds on every E0 recorded decision state and the probe set (row-wise
  and batched), and F1s re-checks it in situ on the Phase R path (identical records and bitwise Q
  rows). A different machine or torch build must re-run both before it may train or evaluate S.
* **Step-0 provenance (owner).** Every step-0 record names the file actually read (path +
  sha256) in addition to the frp3-s12 citation; under switch ON, C's step 0 is FRP-v5-H's H5 step
  0 (`6a1c5679...`), and S's is `widen()` of that file.
* **Recording-only src change (owner-accepted).** The actor stats gain `input_size`, the run
  summary `actor_input_size` per actor and `learner_contract.input_size` / `replay_state_size`, so
  F7 and the training post-checks can verify the 67 / 61 widths. Recording only; no behaviour
  changes. FRP-v4 and FRP-v5-H run from their own pinned commits / worktrees and are unaffected.
* **Accepted readings (owner).** F8(a) is derived from F4s's per-column state equality; F3s
  "same formulas" means the first 61 columns and the rewards of S's replay rows follow the arm-C
  formulas exactly (F3s rebuilds states for its comparison; that extra build must have no side
  effect on the actor's trajectory, which the review checks).

# Addendum A2 after the independent adversarial review (2026-10-07; before ratification; the decision-rule block and its sha256 pin are unchanged)

Review verdict: **GO-with-fixes** (0 blockers, 2 should-fix, 8 nits). It reproduced the bitwise
warm start itself on the switch-ON source too (FRP-v5-H's H5 step 0 widened: 3,000 E0 states +
the probe, 1 and 2 threads, row-wise and batched), the line-by-line E0 match, live/SIMD parity,
61-D byte identity, F3s's lack of side effects, the recording-only fields, and the rule code.

* **S1 fixed -- the switch is fail-closed against owner choice.** `switch.py` enumerates every
  valid (non-smoke, pinned-rule) FRP-v5-H decision summary under its artifact root;
  `--absent-at-launch` is refused if any exists; `--summary` must be under that root and be the
  only one; the enumeration is recorded in the switch record.
* **S2 disclosed -- GO-S_RECIPE under a null.** Its clause uses contrast points only. With the
  implied MI10 contrast SE of about 23, P(MI10 point >= +20 | no effect) is about 0.19, and
  jointly with H5000 >= 0 about 0.10-0.15. The consequence is bounded: GO-S_RECIPE buys no gate
  and the next round re-screens sight.
* **Nits fixed:** step 0 also verifies Q at 2 threads (F1s / Phase R's setting); the shared
  tail-aware BFS (`src/evaluation/safety_veto_v3.py`, sha256 `ed3a6d86...`) is pinned with E0's
  code for F8 (b); the web session reports `input_size` 67 for a served sight checkpoint.
* **Nits disclosed (no change):** the arms use different run seeds (S 2026100940-947, C
  ...990-997) on the shared world streams, so "S and C differ only in the six inputs" means in
  recipe and step 0, not in actor RNG (consistent with the unpaired Welch contrast); the Welch
  contrast ignores the covariance from the shared incumbent episodes, so it is conservative and
  KILL-S is slightly harder to reach than the point thresholds suggest; the S training estimate is
  revised to **about 25-30 min per run** (the uncapped tail search can cover the whole board when
  the tail is unreachable: ~40 ms on ~2.7% of E0 states), still well inside the 90-min concern and
  2-h cap; D7 ("after FRP-v5-H's Mac use") is governance, the shared 3-slot locks bound compute.
* **Before any GO-S strict gate (downstream, not this study):** add `src/game/sight_features.py`
  to `strict_promotion._REQUIRED_SOURCE_CLOSURE` (not changed now: it would invalidate the
  closure check of existing strict receipts) and exercise the strict / serving
  observation-contract tooling with a 67-D candidate.

**Revised Mac projection:** fidelity + hazard about 1.5 h; training about 6-7 h (8 C runs x ~15
min + 8 S runs x ~25-30 min); Phase R about 10-14 h on 3 slots (I, C and champion episodes ~38-50
s per H10000 episode, S episodes ~+20 s). Total about 18-22 Mac hours, or about 8 h plus ~1.5 h
of pods for Phase R if the >= 4x rule holds at launch (addendum, review and upload approval
required).

# Addendum A3 -- outcome (2026-10-07; the decision-rule block and its sha256 pin are unchanged)

**FRP-v5-S: fidelity NOT_PASSED (hazard 0.1533), superseded by FRP-v5-S2 per user decision
2026-10-07.** At the ratified commit `4875413` every fidelity check passed except `hazard`: 46
hero deaths / 300,000 hero frames = 0.1533 per 1k (rule <= 0.15; scripted 0.258, frozen 0.142,
mixed 0.087). F1s showed S's step-0 decisions identical to frp3-s12's, so the excess is the
incumbent's hazard on these worlds. No training run, Phase R shard or spend followed; the hazard
recovery route was not used; the study's artifacts are kept unchanged. The user decided "Fresh
version, same rule": FRP-v5-S2 (`research/frp_v5s2_20261009/`) re-registers this protocol with
fresh world namespaces and every rule unchanged (see its governance record).
