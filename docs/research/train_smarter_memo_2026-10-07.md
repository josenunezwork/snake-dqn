# Train smarter: ranked levers after frp3-s12, and the first experiment (2026-10-07, rev 2)

**Status:** design memo plus a *draft* pre-registration. Nothing was trained and no money was spent.
One Tier-0 probe ran locally: §2.1, about 22 s of CPU on 2 processes, reading census artifacts only.

* The rule in §6 becomes binding only when it is copied unchanged into a study README and committed
  before any code for that study.
* Revision 2 includes the independent adversarial review (§8). Its verdict on rev 1 was
  GO-with-fixes; all 4 blockers and all 10 should-fix items are addressed.

**Scope.** The user asked to "train smarter ... make this AI very good very fast". FRP-v4 (arm R4
decides, arm B4 measures; branch `frp-v4`) is running on RunPod. This memo does **not** duplicate
it. It plans what runs alongside it and after it.

**Incumbent.** Served frp3-s12 (`eec144bf…3723`) + v8 (λ=8), released 2026-10-06 (main `1cec648`).

**Inputs read:**
* AGENTS.md, `docs/ml_algorithm.md`, `docs/ml_redesign_blueprint_2026-07.md`;
* the frp3 death census (`census-frp3`, `docs/research/death_census_frp3_2026-10-06.md`);
* the next-lever memo rev 2 and its review (`next-lever`);
* the FRP-v4 pre-registration and pod-sizing doc (`frp-v4`);
* the FRP-v3 seed-12 training summary
  (`snake-dqn-artifacts/frp-v3-20261005/train/arm-M3/seed-12/run_summary.json`);
* memo A (`decision_memo_training_bet_and_LH1_2026-10-04.json`);
* the oracle-rescue, vision-vs-prediction, v9 screen, v8 census and growth-ceiling records.

---

## 1. Summary

### What limits the agent

frp3 already won the growth lever (boost fraction 0.079 → 0.018). What remains is self death: 100 of
109 deaths in the census.

| Self deaths | Count | Median length | Metric they move |
|---|---|---|---|
| Early (frame < 5000) | 44 | 614 | H5000, the gate primary |
| Late (frame ≥ 5000) | 56 | 1311 | MI10 only |

Three facts constrain what training can learn about them.

1. **The network cannot see its own size.**
   * Input 4 is `min(L / max_length, 1)` with `max_length = 150` (`src/game/snake_state.py:75`;
     `arm_R4.yaml` `game.max_length: 150`).
   * The free-space inputs cap at 160 cells (`FREE_SPACE_BFS_CAP`).
   * 98 of the 100 frp3 self deaths happen at L > 150. There, a length-300 snake and a length-1500
     snake look identical on the length input, yet the reward prices death by length (cap 8, at
     L = 1200).
   * So the value head can only learn the average death price given what it sees. This is certain
     from the code.
2. **Credit propagates slowly over long horizons (hypothesis, partly supported).**
   * The new probe (§2.1) finds that in 46 of 100 frp3 self deaths, every legal move already led to
     a tail-aware region smaller than the body at the start of the saved window. That is 92–119
     decisions before death, with opponents treated as frozen walls.
   * In a related measure, region < body occurs in 0.8% of survivor decisions vs 33.5% of pre-death
     decisions (vision-vs-prediction).
   * With γ = 0.99 and n = 3, a death 120 frames ahead is discounted to 0.30, and one 300 frames
     ahead to 0.05.
   * A 60k-update fine-tune with target syncs every 2500 updates moves credit back only about
     24 × 3 = 72 frames beyond the warm start (review B1).
   * The probe has **no survivor base rate yet**, so the 46/100 is a hypothesis generator, not
     proof. E0 measures the base rate.
3. **Death events are rare in training.**
   * One 60k-update FRP-v3 run had 960,553 hero frames and only 102 deaths: 47 at mass ≥ 1000,
     29 at 700–1000 and 26 below 700.
   * The learner sat at its replay-ratio cap of 16 (79,381 waits). It is **data-bound**.

### What not to bet on now

* **Decision-time fixes and per-decision search labels.** At the last length-aware open moment:
  * the hero's own move closed the trap in only 8 of 56 deaths, and in 48 of 56 the trap closed
    later;
  * restricted to the 3 normal-speed moves, length-aware counts add new information over the
    capped view in only **4 of 100 deaths**.
* **Long-range single-action labels.** Oracle-rescue showed that changing one action 128 frames
  back mostly yields chaotic divergence, not skill.

So expert iteration from a short-horizon search teacher is deferred. Its cheap reopen test T0 now
runs in week 1 (§3.8).

### Recommended 1–2 week program, ranked by expected gain per CPU-hour

1. **H: credit-horizon bundle** on the FRP recipe: γ 0.995, Q-head ×2 at step 0, target period
   2500 → 1000.
   * Config, a rescale tool that already exists, and tests: about 1–1.5 dev-days.
   * First experiment: **FRP-v5-H** (§5–§6) with an **in-study, Mac-trained, dose-matched
     control** C.
   * Training on the Mac at $0. Phase R on pods (≈ $3.5–5) when stock gives ≥ 4×, else on the Mac.
2. **S: sight** — 61 → 66-D, zero-column warm start: log-length, per-move length-aware region/L,
   tail reachability, own-component/L.
   * Gated by the Tier-0 premise probe **E0** (Mac, about 1 h, $0) in week 1.
   * Built in week 2 only if E0 says GO-S.
   * Its per-move premise is now weak (4/100), so its case rests on the state-level hazard
     information E0 tests.
3. **SIMD-actor port** (an enabler; engineering only, $0).
   * Moves the training actors from the live `GameState` (about 104 hero frames/s per actor on the
     Mac) to the bit-exact SIMD engine (about 3.5–5× faster per eval slot; training throughput
     not yet measured).
   * It makes later rounds cheaper and gives **reset curricula** (§3.3) their deep-copy forks.

Other levers:
* Mass-priced death (B4 / MAR) is paired with S, because without a length input its price is
  aliased.
* The kickstarted raster/PQN track is the big bet for "very good". Scope it now; do not launch it.
* Not recommended: self-play leagues, distilling v8, and replay-ratio / PER / batch tuning (§3).

---

## 2. Evidence base

### 2.1 New Tier-0 probe: length-aware re-analysis of the census death windows

The census review withdrew the PNR / closure splits because the 160-cell `need` cap made them
meaningless. This probe redoes the static analysis with `need = L`, uncapped.

**Code and data**
* Scripts in `research/train_smarter_20261007/`: `la_window_probe.py`, `la_window_analyze.py`,
  `la_window_split.py`, and `la_window_normal_speed.py` (review fix S1).
* They reuse `step_hero`, `tail_aware_count` and `world_and_state` from
  `trap_horizon_20261001/diagnose.py` in the `census-frp3` worktree.
* Raw output: `snake-dqn-artifacts/train-smarter-20261007/la-window-probe/{frp3,champion}.json`
  (sha256 `eaa4a15f…`, `f1bf6134…`).
* Printed summary: `la_window_probe_output.txt`.

**Method**
* Population: every self death in both census arms (frp3: 100, champion: 89).
* For each decision in its saved window (up to 120 decisions; one window has 92) and each
  masked-legal action (all 6):
  * step the hero once with the exact own-move model;
  * compute the tail-aware reachable count, with limit L (uncapped; −1 = the move dies at once);
  * other snakes are frozen walls at that frame.
* A move is *open* when its count is ≥ L. The *last open moment* is the last window decision with
  any open move.
* *Blind* means the window's stored 160-capped v2/v8 counts (`last_veto["counts"]`) read 160 for
  every legal direction.

| frp3 self deaths [champion] | All 100 [89] | Early, frame < 5000: 44 [31] | Late: 56 [58] |
|---|---|---|---|
| All moves statically closed at the window start (92–119 decisions before death) | **46** [42] | 15 [9] | 31 [33] |
| — of those, no open move anywhere in the window | 44 [41] | 13 | 31 |
| Has a length-aware open moment in the window | 56 [48] | 31 [22] | 25 [26] |
| — the hero's move closed it while another move was open | **8** [15] | 5 [4] | 3 [11] |
| — the hero's move was open, and the trap closed later | **48** [33] | 26 [18] | 22 [15] |
| — blind (capped counts all full) | 48 [39] | 25 [19] | 23 [20] |
| — blind, and length-aware counts of the **3 normal-speed moves** separate them | **4** [11] | — | — |
| Decisions from the last open moment to death: median (IQR) | 26 (7–62) [39] | 30 | 16 |
| Best-move region / L at the window start: median; share < 0.5 | 1.00; 0.29 [1.00; 0.24] | | |

* Death length: frp3 early median 614 (IQR 426–775); late median 1311 (IQR 1163–1486).
* Correction: rev 1 reported "13" for the blind-and-separating row. That figure counted
  immediately fatal boost variants (count −1) as closed alternatives. On the normal-speed moves the
  S feature encodes, it is 4.

**Caveats.** All of these lean pessimistic or incomplete:
* *Static.* Opponent bodies recede and food appears, so "closed" does not mean doomed. All 46
  "closed" heroes lived 91–119 more decisions.
* *Strict.* `need = L` is a strict test.
* *Windowed.* The windows are short.
* *Death-anchored.* There are no survivor windows, so no base rate. Closures are also counted at
  higher L (median 1158 vs 935).

**Reading**
* **(a) Supported.** A fatal own choice at the last open moment is rare (8/100; the champion had
  15/89). Decision-time fixes and short-horizon teacher labels have little left to take.
* **(b) Hypothesis.** In about half of deaths the hero's space was already smaller than its body
  about 100+ frames earlier, beyond γ 0.99's effective horizon. It needs E0's survivor base rate
  before it can be called a cause.
* **(c) Weak for per-move sight.** New per-move information at the last open moment appears in
  4/100 deaths. Any value of S must come from state-level hazard information ("I am big",
  "my region is smaller than my body"), which E0 tests.

### 2.2 Training-data accounting (FRP-v3 arm M3, seed 12, frp3's parent run; Mac, 1,849 s)

| Mass band | <200 | 200–400 | 400–500 | 500–700 | 700–1000 | ≥1000 | Total |
|---|---|---|---|---|---|---|---|
| Hero frames | 151,946 | 144,117 | 78,724 | 156,197 | 202,211 | 227,358 | 960,553 |
| Hero deaths (all causes) | 2 | 4 | 6 | 14 | 29 | 47 | 102 |

* 142 episodes, 5 actors (Ape-X ε 0.1 … 0.01).
* Deaths by cause: self 86, enemy 12, wall 4. Truncations: 35.
* Replay ratio 15.99 against a cap of 16, with 79,381 waits.
* Big-body frames are already plentiful: 45% at mass ≥ 700. **Big-body terminal events are not**:
  76 per run.

### 2.3 Earlier closed doors (not re-litigated)

| Record | Finding |
|---|---|
| Oracle-rescue STOP | In-streak gain +14; 81% of rescued heroes re-die within 300 frames; 128-frame-back changes are chaos |
| v9 forecast | NOT_ADVANCED, +5.4 |
| Vision-vs-prediction | Capped inputs are a minor cause at the fatal choice |
| Growth ceiling | Growth is not the bottleneck under v8 (frp3 then harvested boost discipline) |
| Kill census | Kills are mostly passive |
| frp3 census | Enemy-body deaths are 9/144 episodes |

---

## 3. Levers, one by one

**Rates used for costs**
* **Mac:** SIMD H5000 ≈ 19–20 s and H10000 ≈ 35 s per episode-slot (plan 35–50 s for frp3's
  bigger bodies). FRP training ≈ 31–45 min per 60k-update run, one run at a time.
* **Cloud:** cores ≈ 3.6× slower; 1 slot = 2 vCPU; cpu3c at $0.03 per vCPU-h.
* **Reference cost:** FRP-v3's Phase R cost ≈ $1.70 in about 25 min (serverless, 10 × 32 vCPU).
* **Money:** the recorded project cap is **$50 from 2026-10-06** (`frp-v4-launch-state`: fanout
  `project_cap_usd` 77.47). After FRP-v4's lanes (R4 ≤ $14, B4 ≤ $8, and a strict gate of about
  $7.5 if R4 passes), about **$20.5 or less** is left under the cap. The account balance (about
  $76) is not the binding limit.

### 3.1 H — credit-horizon bundle (rank 1)

**Mechanism.** Three changes, declared as one bundle; attribution is to the bundle.

| Change | Effect |
|---|---|
| γ 0.99 → 0.995 | The horizon grows from about 100 to about 200 frames. Discount on a death 120 frames ahead: 0.30 → 0.55. At 300 frames: 0.05 → 0.22. |
| Value and advantage output layers ×2 at step 0 (FRP-v2's head-rescale trick) | Removes most of the value-scale transient. The per-frame reward is ≈ 0.085 after the 0.25 scale, so V moves from ≈ 8.5 toward ≈ 17. Greedy argmax and v8 are unchanged, because v8 range-normalises Q (`safety_veto_v7.py`). |
| Target period 2500 → 1000 | 60 syncs instead of 24 in a 60k dose. Credit moves about 180 frames instead of about 72 (review B1). |

* **Implementation.** γ comes from the config in the weights-only resume path
  (`apex_train.py` → actor and learner). `rebase_checkpoint.py SRC DST gamma=0.995` only satisfies
  the package's contract checks.
* **Tests.**
  * A runtime check that the actor's n-step accumulator and the learner both use 0.995.
  * A learner-path clamp test against `q_value_clip` 100. The policy's hard-coded 50 is not the
    learner path.
  * Log the fraction of clamped targets at 30k and 60k.
* **Evidence.**
  * §2.1(b), as a hypothesis.
  * §2.2: the learner is data-bound and terminal events are rare.
  * Long-horizon RL commonly uses γ 0.997 (R2D2, with value rescaling). Ape-X used 0.99.
  * The γ axis was never tried in this lineage.
* **Expected gain** (author's priors):
  * contrast vs the dose-matched control C: H5000 0 … +20, MI10 +10 … +70;
  * P(GO-H_RECIPE) ≈ 0.3;
  * **P(GO-H) ≈ 0.05–0.1**, because clause (7) needs a pooled effect vs I of about +66–73 at the
    600 cap (FRP-v4 README);
  * P(promotion) ≈ 0.05.

  The value is mostly a **recipe default** for the next rounds.
* **Cost.**
  * Build: 1–1.5 dev-days.
  * Training: H5 and C, 5 seeds each, interleaved on the Mac. 10 runs × 31–45 min ≈ 5–7.5 h,
    $0.
  * Pods do not help training: FRP-v4 reserves 6.85 h per pod run, slower than the Mac.
  * Phase R: (H5 + C + I) × 5 × 96 + champion reference 96 ≈ 1,536 nested H10000 episodes.
    * Mac: ≈ 5–7 h on 3 slots.
    * Pods: ≈ 1–1.3 h on 64 slots, ≈ 108–150 vCPU-h ≈ **$3.5–5**.
    * Pods qualify (≥ 4×) only if stock is there when the poll runs (see §6 platform).
* **Risk.**
  * The ×2 rescale overstates the death term's share of Q near death. Training corrects this;
    the 30k mark is reported.
  * A longer horizon brings more variance and overestimation. Mitigations: Double-DQN, the clip,
    PER.
  * It could trade early growth for caution. Mitigations: the survival and scripted floors, and
    the boost/growth readouts.
* **Governance.** FRP-v5-H pre-registration (§6) → Phase R → LH-1 → strict sequential gate (band v2
  `pooled_ni_continue`) → Mac serving qualification → checkpoint swap. The veto stays v8.

### 3.2 S — sight: a length-aware representation (rank 2, gated by E0)

* **Mechanism.** Widen 61 → 66-D with zero columns, so step 0 is function-identical. New inputs:
  * `log(L) / log(L_max)`;
  * for each of the 3 moves, `min(count_L / L, 1)`;
  * a tail-reachable flag;
  * own-component free cells / L, capped at 2.

  This is the minimal core of memo A's 70-D design 2.
* **Evidence.**
  * For: the length aliasing is certain. The early deaths that drive H5000 sit at L ≈ 430–780,
    where both caps already bind.
  * Against: per-move information appears in only 4/100 deaths (§2.1(c)), and
    vision-vs-prediction rated the caps a minor cause.
* **Expected gain** (if E0 passes): H5000 0 … +20, MI10 +10 … +60; P(promotion) ≈ 0.05–0.1.
* **Cost.**
  * Build: 3–4 dev-days. Features in the live state builder **and** the SIMD `Vector61Runtime`
    with bit-exact parity; zero-column widening of the frozen opponent pool (every snake gets one
    state size); a new `obs_spec` for the InferenceAgent and the web server.
  * Feature compute: about 1–2 ms per tail-aware BFS at L ≈ 1000. Computed for the hero only,
    that adds 30–60% actor time.
  * Training: about 4–5 h on the Mac for 5 seeds (plus a control). Phase R: about $4–5.
* **Risk.** Parity bugs, guarded by fidelity F1/F2 and the SIMD parity battery. Serving latency
  (the BFS is hero-only). A failed premise, which E0 checks first.
* **Governance.** E0 → FRP-v5-S pre-registration → the same chain as H, with a serving obs-spec
  check in the serving qualification.

### 3.3 Curriculum / reset distribution from big-body states (rank 5; needs 3.4)

* **Mechanism.** Start about half of the training episodes from a bank of mid- and big-body
  states (L 400–1500). The bank comes from earlier training and evaluation episodes, never from
  gate worlds. Those episodes skip the ≈ 55% of frames spent below mass 700, and would raise
  terminal events at mass ≥ 700 from about 76 to about 150–200 per run.
* **Evidence.** §2.2: terminal events are the scarce resource. For the early-death regime, resets
  help less, because about 45% of training frames are already at mass 400–1000.
* **Expected gain.** H5000 0 … +15; MI10 +20 … +80. Partly overlaps H.
* **Cost.** 2–3 dev-days **after** the SIMD-actor port. Live-`GameState` snapshots have the
  closure pitfall (`serving_time_search_feasibility_2026-10-03.md`); SIMD deep-copy forks are
  proven bit-exact (oracle-rescue F3).
* **Risk.** Start-state bias, and early behaviour shift (early self deaths already rose 31 → 44
  under frp3).
* **Governance.** An FRP-v6 arm. The bank namespace is checked fail-closed against every
  evaluation bank.

### 3.4 Sample efficiency (SIMD actors rank 3 as an enabler; the rest is mostly not recommended)

* **SIMD-actor port.**
  * Training actors play the live gate world at ≈ 104 hero frames/s per actor. SIMD is bit-exact
    with it for evaluation and about 3.5–5× faster per eval slot.
  * Training throughput, including the learner, is unmeasured. The 10–15 min round is a guess.
  * A parity test must show the transition stream is identical to the live actor's on fixed
    worlds.
  * Cost: 3–5 dev-days, $0. Risk: reproducing the v1 reward knobs bit-exactly in the SIMD reward
    path.
* **n-step and target period** (review S6). These set how far credit propagates per update. They
  are folded into H, through the target period. A larger n (8–10) is the next dose if H is
  adopted but under-powered. With ε-exploration at 0.01–0.1, longer n-step returns carry an
  off-policy bias; v8 routing limits it.
* **Dose and seeds.**
  * FRP-v2's slope was still positive at 60k, so a 120k dose is a cheap follow-up once SIMD actors
    exist.
  * More seeds per arm (8–10) is the main power lever for recipe contrasts (§6, effective
    thresholds).
* **Replay ratio above 16, PER and batch tuning: not recommended.** The bottleneck is new terminal
  events, not reuse. The implementation is already best-practice; that memory audited
  implementation quality, not hyperparameters.
* **More actors per run** (an ops knob). It changes data density, so it counts as a new arm.

### 3.5 Reward / value: mass-priced death (B4 / MAR), survival bootstrapping, distributional (rank 6)

* **B4** (cap 10, H20000) is measurement-only inside FRP-v4. Its MI10 readout is **confounded by
  length aliasing**: the price changes only above L = 1200, which the network cannot see.
* **Follow-up.** MAR-v1's uncapped −(12 + 1.5·L) runs only with S, as S + MAR.
* **Survival-to-horizon bootstrapping.** Already in place (non-terminal H10000 truncation).
* **Distributional / CVaR.** Rejected: the metric is risk-neutral, and a new serving path would be
  needed. A C51 auxiliary head is low value per dev-day.

### 3.6 Self-play league vs scripted (rank 9, not now)

* Enemy-body deaths are 9/144 episodes; MI10 headroom is only +19 … +44.
* Training against newer opponents shifts away from the fixed gate pool.

### 3.7 Distilling the v8 veto into the policy (rejected)

* v8 overrides 1.9 per 1,000 decisions, is passive at 109/109 deaths, and is already in the
  training loop.

### 3.8 Search-based policy improvement / expert iteration (rank 8: deferred, cheap reopen test T0 in week 1)

* **Mechanism.** At sampled decisions, fork the deterministic SIMD world. For each move, roll out
  K frames with frp3 + v8, M times, with perturbed opponent ε. Then distil:
  * a DQfD large-margin loss, or
  * Monte-Carlo Q targets mixed with TD.
* **Feasibility.**
  * SIMD forks are proven bit-exact.
  * At ≈ 4–8 ms per frame, one label (3 moves × M 4 × K 300) costs 15–30 s of Mac slot time.
  * 10k labels ≈ 40–80 Mac slot-h ≈ $9–17.
* **Why it is deferred.**
  * At the last open moment, the hero's own move is rarely the closing move (8/100).
  * The decisive structure may lie about 100+ frames back (§2.1(b)), where oracle-rescue found
    single-action changes chaos-dominated.
  * With the policy as the rollout policy, the teacher is Monte-Carlo Q^π. Its edge is
    counterfactual coverage and an undiscounted horizon, and H buys part of the horizon for about
    1 dev-day.
* **Reopen test T0.** Tier-0, week 1, **$0**, ≤ 2 Mac slot-h, about 1 dev-day adapting the
  oracle-rescue fork harness to frp3 + H10000. No SIMD-actor port is needed (review S7).
  * At 200 decisions sampled 120–480 frames before census deaths, run M = 8 rollouts per legal
    normal-speed move.
  * Reopen if the split-half (rollouts 1–4 vs 5–8) best-move agreement is ≥ 0.7 in ≥ 30% of
    states **and** the agreed move differs from frp3's in ≥ 20% of those.
  * Otherwise keep it closed.

### 3.9 Kickstarted raster / PQN (the big bet; scope now, do not launch in this window)

* **Mechanism.** The dual-scale ego raster covers about 125×125 cells of the 145×83 board, so it
  sees the body layout directly.
* **Kickstart, not scratch.**
  * Distil frp3 + v8 into `RasterDuelingNetwork` (behaviour cloning plus Q regression on
    SIMD-generated states, CPU).
  * Then fine-tune with PQN and an annealed kickstarting loss.
  * 1e9 steps at about 7–8k/s on a community 3090 ≈ 35–40 h ≈ $8–12 (cap permitting).
* **Not in this window:**
  * v8 must be ported to the raster hero path;
  * strict tooling is vector61-first;
  * P(beating the incumbent in 2 weeks) < 0.1;
  * the money competes with the $20.5 cap.
* **This window:** a 1-page scoping note. The owner decides after H/S/FRP-v4 show whether the
  vector61 line is near its ceiling.

---

## 4. Ranking

| Rank | Lever | Effect (see note) | MI10 | Mac h / pod $ to a decision | Dev days | P(promote) | Main risk |
|---|---|---|---|---|---|---|---|
| (running) | FRP-v4 R4 (+B4) | 0 … +30 vs I | +10 … +90 | (in flight) | — | ≤ 0.1 | saturation, MDE |
| **1** | **H: horizon bundle** | 0 … +20 vs C | +10 … +70 | 5–7.5 h training + Phase R ($3.5–5, or 5–7 h on the Mac) | 1–1.5 | ≈ 0.05 | transient, power |
| **2** | **S: sight 61 → 66** (after E0) | 0 … +20 vs C | +10 … +60 | E0 ≈ 1 h; 4–5 h + $4–5 | 3–4 | 0.05–0.1 | parity, premise |
| **3** | SIMD-actor port (enabler) | 0 direct | 0 direct | 0 | 3–5 | — | reward parity |
| 4 | H + S combined round (week 2) | +5 … +35 vs I | +20 … +100 | as S | 0 extra | 0.1–0.15 | drift, cap |
| 5 | Big-body reset curriculum | 0 … +15 vs C | +20 … +80 | as an FRP round | 2–3 (after 3) | ≈ 0.05 | start-state bias |
| 6 | Mass-priced death with S | 0 … +15 | +20 … +90 | as an FRP round | 1 | ≈ 0.05 | aliasing without S |
| 7 | Kickstarted raster / PQN | very wide | very wide | $8–12 GPU + dev | 7–10 | < 0.1 in window | scratch gap, v8 port |
| 8 | Search teacher / expert iteration | 0 … +30 | ? | T0 $0; then $9–17 per 10k labels | 1 + 4–6 | low | chaos-noise labels |
| 9 | Self-play league | ≤ +5 | ≤ +44 headroom | ≈ $10 | 2 | low | eval-pool shift |
| — | Distil v8; replay / PER / batch / distributional tweaks | ≈ 0 | ≈ 0 | — | — | ≈ 0 | — |

* **Effect column.** H5000 effect against the reference named in each cell (I = incumbent,
  C = dose-matched control). A recipe lever's gain vs I adds to whatever the continuation itself
  gives.
* **Priors.** All ranges are the author's priors, anchored on FRP-v2 (+41), FRP-v3 (+65 Phase R →
  +50 census) and the census headroom. All self deaths are worth +268 … +426 at MI10. Removing
  10–25% of the targeted deaths is worth roughly the ranges shown. None of this is measured.

---

## 5. Recommended program (1–2 weeks)

**Week 1, alongside FRP-v4.** All Mac steps run one after another, never concurrently, inside the
3-slot policy, on AC with the lid open.

1. **Day 0–1, build FRP-v5-H.**
   * Branch `frp-v5h` from `frp-v4`; package `research/frp_v5h_20261008/`.
   * Step 0 = frp3-s12 with Q-head ×2 and γ 0.995 in the contract.
   * Arms H5 and C (`arm_R4.yaml` unchanged).
   * Fresh namespaces, checked fail-closed against every earlier bank, including
     `apex-frp-v4-train-v1` (with its B4 subdomain).
   * Tests: the H5 config differs from R4 only in `gamma` and the target period; the step-0
     weights equal frp3-s12 × 2 in the output layers; the greedy actions and v8 decisions match at
     step 0 on fidelity worlds; the runtime γ check; the learner-path clamp test.
   * Commit the README (§6 block) **before any code**, then the adversarial review, then
     ratification.
2. **Day 1, E0 (§5.2):** Mac, about 1 h on 3 slots, $0.
3. **Day 1–2, train H5 and C** (seeds 30–34), interleaved H5/C per seed, on the same training
   world streams. Mac: 5–7.5 h, $0.
4. **Day 2–3, Phase R:** pods if the per-step ≥ 4× test passes at launch, else the Mac (5–7 h).
   Decide by §6.
5. **Day 3–4, T0 search-teacher reopen test (§3.8):** Mac, ≤ 2 slot-h, $0.
6. **Engineering track (no spend):** start the SIMD-actor port, parity test first.

**Week 2, conditional:**
* If E0 says GO-S, build S (3–4 days). FRP-v5-S then warm-starts from:
  * H5's candidate if GO-H or GO-H_RECIPE (with H adopted), else
  * FRP-v4's released candidate, else
  * frp3-s12.
* If FRP-v4 is KILL-v4 **and** H is KILL-H, the vector61 fine-tune line is near its ceiling.
  Escalate to the owner with the raster scoping note.
* A GO candidate goes LH-1 → strict → serving, one at a time.

### 5.1 Budget (under the $50 project cap)

| Item | Cost |
|---|---|
| E0, T0, training | Mac, $0 |
| H Phase R | ≈ $3.5–5 on pods, or $0 on the Mac |
| LH-1, if GO | ≈ $1 |
| Strict gate, if GO | ≈ $7.5 |
| **H program, worst case** | **≈ $14** |

* **Hard stop:** a balance delta of min($14, $20 − actual FRP-v4 spend). If that leaves less than
  the Phase R cost, Phase R runs on the Mac.
* The week-2 S round (≈ $4–5 on pods) and any raster GPU spend probably need a **user-approved cap
  raise**. That is a decision to request before ratifying FRP-v5-S.

### 5.2 E0 — sight premise probe (Tier-0 rule draft)

* **Data.** About 200 nested H10000 SIMD episodes of frp3 + v8, on a fresh domain
  `apex-train-smarter-e0-v1` checked disjoint from every bank. Mac, 3 slots, about 50–60 min.
* **Sampling.** One decision every 25 frames at L ≥ 150.
* **Label.** Hero self death within the next 300 frames.
* **Features.**
  * Baseline: the 61 inputs plus frp3's 256-D `feature_layer` output (the input to both
    streams).
  * Augmented: baseline plus the S features (§3.2).
* **Model.** L2 logistic regression, 5-fold CV grouped by world.
* **Base rate (review S2).** E0 also reports the survivor base rate of §2.1's static closure
  (every move gives region < L) by mass band, which is what tests §2.1(b).

```
Counting unit: hero self-death EVENTS (not decisions); each subset needs >= 40 events.
GO-S iff the world-clustered bootstrap (2000) one-sided 90% lower bound of
  AUC(augmented) - AUC(baseline) > 0.02 on all sampled decisions AND on the L in [300, 900] subset.
NO-S iff the upper bound < 0.02 on both: S is not built; memo A design 2 stays closed;
  sight returns only through the raster track.
UNDECIDED otherwise (including < 40 events in a subset): report; the owner decides
  (default: do not build S in this window).
```

---

## 6. First experiment: FRP-v5-H, pre-registered decision rule (DRAFT)

**Design (to copy into the pre-registration)**

* **Step 0.** frp3-s12 (`eec144bf…3723`): value and advantage output layers (weights and biases)
  × 2, and the contract γ set to 0.995 via `rebase_checkpoint.py`. Fresh Adam; weights-only resume.
  * F1′: frp3-s12 + v8 SIMD records on the fidelity worlds show identical actions and outcomes,
    because v8 is scale-free and the argmax is unchanged.
  * F2: a 0-update round trip is identical.
* **Arms.**

  | Arm | Config | Role |
  |---|---|---|
  | H5 | `arm_R4.yaml` with `gamma`/`apex.gamma` 0.995 and `target_update_frequency`/`apex.target_update_freq` 1000; nothing else changes | decision arm |
  | C | `arm_R4.yaml` unchanged, from frp3-s12 unscaled | in-study dose-matched control (review B2) |

  Shared recipe: n 3, LR 1e-4, batch 256, PER, replay cap 16, 5 Ape-X actors, gate world
  `mix_sampled`, v8 + route filter, H10000 training episodes, 60,000 updates (marks 30k
  descriptive, 60k primary).
* **Seeds.** 30–34 for both arms.
  * H5 run seed: `2026100830 + k`. C run seed: `2026100860 + k`.
  * Same training-world stream per k (`apex-frp-v5h-train-v1/seed<s>/actor<i>`).
  * Trained interleaved on the Mac (H5 then C per k).
* **Incumbent I.** frp3-s12 + v8, sha-pinned at ratification. If FRP-v4 releases a candidate
  before Phase R, I does not change for this study; that comparison is a later study on a fresh
  bank (review S5).
* **Evaluation.**
  * Each k plays its own 32 fresh worlds × 3 mixes, nested H10000 with exact H5000 prefix
    controls.
  * Cells H5@60k, C@60k and I play every (world, mix). The champion + v8 reference plays k = 0's
    96 episodes.
  * Estimators: H5 vs I as FRP-v3/v4 (DerSimonian–Laird + Hartung–Knapp over seeds).
  * **Contrasts H5 − C are two-sample**: the 5 H5 seed effects vs the 5 C seed effects (each vs I
    on its own worlds), with a Welch t interval (df ≈ 8). Pairing by k is reported descriptively
    only (review N3).

```
Status precedence: INCOMPLETE / INVALID_ANALYSIS > GO-H > GO-H_RECIPE > KILL-H > PARTIAL.
Cell H5@60000 vs incumbent I (+ v8(8)), paired by (seed, mix, world):
GO-H iff ALL:
 (1) pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0;
 (2) scripted H5000 mean delta >= 0 AND scripted survival delta >= -0.03;
 (3) frozen and mixed survival delta >= -0.03;
 (4) >= 4 of 5 seeds with positive H5000 effect;
 (5) all H5000-prefix identity controls pass AND pooled MI10 delta point >= +20;
 (6) cumulative guard vs the champion + v8 reference (k = 0's 96 episodes):
     H5 - champion pooled H5000 delta point > 0 AND scripted survival delta point >= -0.05;
 (7) gate feasibility: N_max (FRP-v4 section 5 formula, SD* and MDE* from this cell) <= 600/mix;
 (8) attribution: the H5 - C contrast points are >= 0 at H5000 AND > 0 at MI10.
Candidate: the H5 seed with the highest one-sided 90% WS lower bound of its own H5000 effect vs I
  (ties -> lowest seed).
GO-H_RECIPE iff not GO-H AND: H5 - C contrast points MI10 >= +20 AND H5000 >= 0, AND H5's
  clauses (2), (3), (5-controls) and (6) hold. The bundle becomes the default recipe of the next
  round (which is re-screened); no gate for this study.
KILL-H iff the Welch one-sided 90% UPPER bounds of the H5 - C contrast are < +25 at H5000 AND
  < +40 at MI10: closed AT THIS DOSE AND PROPAGATION RATE (60k updates, target 1000, n 3);
  a larger-n or longer-dose bundle needs new evidence (e.g. SIMD actors making 120k cheap).
PARTIAL otherwise (list failed clauses). Default: no gate; report; the owner decides.
INCOMPLETE / INVALID_ANALYSIS as in FRP-v3 (not scientific outcomes).
```

**Effective thresholds** (disclosed; derived, not part of the rule). They use FRP-v3's per-seed
H5000 effect SD ≈ 32: two-arm contrast SE ≈ 20, MI10 contrast SE ≈ 29 (review estimate), and
t(0.90, 8) ≈ 1.40.

| Outcome | Needs about |
|---|---|
| GO-H, clause (1) | an H5 vs I point ≥ +22 |
| GO-H, clause (7) | a pooled H5 vs I point ≥ +66–73 (as FRP-v4) |
| GO-H_RECIPE | an MI10 contrast point ≥ +20; under a true +40 MI10 effect, P ≈ 0.75 |
| KILL-H | H5000 contrast point < about −3 **and** MI10 point < about −1 |

* KILL-H and GO-H_RECIPE are disjoint, because KILL needs an MI10 point below about −1.
* Under a true null, P(KILL-H) ≈ 0.3–0.4. Under a true +20 H5000 effect it is ≈ 0.1.
* With 5 seeds per arm, a +20 H5000 contrast is **not** resolvable. The study is powered for MI10
  recipe adoption and for coarse kills only. 8 seeds per arm (about 4 more Mac hours) would cut
  the SE to ≈ 16. The owner may choose this at ratification.

**Downstream on GO-H:**
1. LH-1 against I (as ratified 2026-10-05, with the G3 note).
2. Strict sequential gate (band v2 `pooled_ni_continue` option 1). On pods only with a **fresh
   Mac↔RunPod identity check**. G1 was granted for FRP-v4 only, and the check is cheap because H5
   is on the Mac.
3. Mac serving qualification.
4. Checkpoint swap. Rollback: `SNAKE_SERVE_CHECKPOINT=frp3-s12`.

Serving needs no change: γ and the target period are learner-only, and v8 is scale-free.

**Platform per step** (≥ 4× rule, wait times included):

| Step | Platform |
|---|---|
| Build, tests, E0, T0, training | Mac |
| Phase R | pods only when the poller shows stock for the 8/16/32-vCPU block sizing (FRP-v4 pod-sizing doc) **at launch** and the projected wall time, including setup and seeding, is ≤ 1/4 of 5–7 h; otherwise the Mac |
| LH-1, strict | as above, plus the identity check for strict |
| Serving qualification | Mac |

* If the Mac goes off AC, **pause**. Pod training fails ≥ 4×, so it needs an explicit user decision.
* **Uploads needing user approval** (`runpod-access`): the H5 candidate checkpoint, plus the C and
  H5@60k checkpoints if Phase R or LH-1 runs on pods. Pods are deleted at job end, and the balance
  stop applies.

---

## 7. What this memo does *not* claim

* §2.1 is static, windowed and death-anchored. It does not show that the 46 "closed" deaths were
  doomed, nor that a longer horizon would have changed them. E0's base rate is the first test of
  that.
* No gain in §4 is measured. P(promotion) is ≤ 0.1 for any single lever this window. The strict
  detectability problem (MDE ≈ 44–65 at the 600 cap) is unchanged. MI10-only levers need template
  v3 mode L (approved, unbuilt) before they can be promoted on that endpoint.

## 8. Adversarial review (independent, read-only, 2026-10-07)

**Verdict on rev 1: GO-with-fixes.** The reviewer spot-checked 28 numbers: 24 correct, 4 wrong or
misleading (the "13%", the Ape-X γ, the pod training speed, the "$46 left").

**Blockers**

| ID | Finding | Resolution in rev 2 |
|---|---|---|
| B1 | 60k updates with target 2500 / n 3 propagate only about 72 frames; the γ test would mostly measure the warm-start transient | Horizon *bundle*: head ×2 at step 0 plus target 1000 (≈ 180 frames); KILL scoped "at this dose and propagation rate" |
| B2 | The R4 control was not platform-, time- or dose-matched and could not be sha-pinned at ratification | In-study, Mac-trained C on the same training-world streams; R4 is no longer used |
| B3 | The budget ignored the recorded $50 project cap (about $20.5 left after FRP-v4 lanes) | Budget re-based; hard stop min($14, $20 − FRP-v4 spend); a cap raise is needed for week-2 pod spend |
| B4 | Low power; KILL nearly unreachable; no precedence order | Precedence fixed; Welch two-sample contrasts; KILL on resolvable margins (+25 / +40); effective-threshold table; 8-seed option |

**Should-fix**

| ID | Finding | Resolution |
|---|---|---|
| S1 | The "13%" included immediately fatal boost variants | Corrected to 4/100 (normal-speed; new script) |
| S2 | §2.1(b) has no survivor base rate | Labelled a hypothesis; E0 measures the base rate; vision-check's 0.8% cited |
| S3 | Probe wording | Window 92–119; the 46/44 overlap shown; docstring fixed (all 6 actions) |
| S4 | P(GO-H) too high | 0.05–0.1; effect columns say "vs C" or "vs I" |
| S5 | Cross-study candidate pick | Removed; a later study on a fresh bank |
| S6 | n-step and target period dismissed | Folded into H; named as the next dose |
| S7 | Search reopen test needlessly gated | T0 moved to week 1, $0 |
| S8 | E0 underpowered; layer misnamed | ≥ 40 death *events* per subset, about 200 episodes; 256-D `feature_layer` named |
| S9 | Platform and governance gaps | Stock waits in the ≥ 4× test; off-AC → pause; fresh identity check; uploads listed; Mac steps sequential |
| S10 | Namespace check | Includes `apex-frp-v4-train-v1` and its B4 subdomain |

**Nits:** N1 runtime γ test (γ comes from the config on weights-only resume); N2 learner-path clamp
at 100 plus clamp-rate logging; N3 two-sample analysis; N4 Ape-X 0.99 / R2D2 0.997; N5 pods are
slower for training; N6 the throughput claim is marked unmeasured; N7 FRP-v3 Phase R $1.70 cited.

**N8 (open):** the `rebase_checkpoint.py` docstring says γ stays byte-identical, which is
misleading for this use. Fix it in the FRP-v5-H package. It is not changed here.

**Second review:** not run. The pre-registration review (§5 step 1) covers the package.
