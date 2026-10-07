# FRP-v2 Stage 0: fine-tune response probe of champion_a5 (Tier-1, non-authoritative)

Source: decision memo 2026-10-04, section A (FRP-v2), approved by the research loop owner
under the user's delegation. Code: this package plus the opt-in `src/` seams listed at the
end. Every number below is pinned in `spec.py`; a change to any of them needs a new intent.

**Question.** Does TD continuation of `champion_a5_freespace_20260621.pth` in the world it
is served in (deployment world, mechanics v2, v8 in the loop) move champion+v8's H5000 mass
integral by a strict-relevant amount, either generically (arm C) or with mass-priced death
(arm M)? The unit of analysis is the training seed; the single parent is the declared unit
(governance tiers, "Screen statistics standards"). Nothing here can promote.

## Recipe (both arms)

* **Parent / step 0.** `rescale.py`: champion with `value_stream.2` and `advantage_stream.2`
  (weights, biases; online and target) multiplied by 0.25; optimizer state dropped. Q is
  exactly `Q_champion / 4` (power of two) and argmax is unchanged; v7/v8's normalized
  `Qn = (q - max) / max(|max - min|, 1e-6)` is unchanged except for raw Q ranges below 4e-6
  (none on the 8,196 probe rows, smallest range 1.9; F1 checks step-0 identity directly).
  Paired with `rewards.scale: 0.25`. Resumed weights-only (fresh Adam, target = online,
  step 0); the learner checks the 61/512/6/3/0.99 contract on load. The learning dynamics
  are not A5's (see "Disclosed properties").
* **Reward (rewards.version 1).** A5's real June reward
  (`logs/campaign_configs/A5_dls3_fb15_s04.yaml`): death -12 x (1 + 3 min(L/150, cap)),
  **unfloored** (`death_floor: false`, the pre-f6f763c code), food 1.5, survival 0.04,
  boost 3.0 per burned segment, non-death clamp [-12, 5], kill_max 5; everything x 0.25.
  * Arm C: cap 2 (-84 raw / -21 scaled at L >= 300); actor episodes H5000.
  * Arm M: cap 8 (-300 raw / -75 scaled at L >= 1200, inside the +-100 Q clip); actor
    episodes H10000. Truncation is non-terminal in both arms (rows bootstrap).
* **World (gate world, `src/training/gate_world.py`).** Built exactly as
  `tournament_eval.rollout` builds a promotion-v2-watch-rect episode: full board, food
  multiplier 1.0, 6 snakes, mechanics v2; the arm configs resolve to the pinned profile
  digest `d396d3ed...` (checked by every actor). Opponents: the unvetoed `dev_screen.POOL`
  (champion, best_apex_fs, stage1_fs, pre_fs) in the strict frozen-mix rotation, respawning;
  the hero has `auto_respawn = False` and its death ends the episode; only the hero pushes
  transitions.
* **v8 in the loop.** The hero runs v8 (lambda 8) on greedy actions, and epsilon-random
  actions are routed through v8 (`AISnake.veto_filter_exploration`) with the exploration
  filter the loop owner ratifies (`ratify.py`; `src/training/explore_filter.py`):
  * `route` (the memo's literal wording): the random action is v8's base action, so v8
    decides exactly as for a greedy action (v7's re-rank reverts much of it to greedy);
  * `safety`: the random action is kept unless v5 or v8's head layer would veto it (then
    v8 decides with it as base); v7's soft space preference is not applied to it.
* **Learner.** LR 1e-4, batch 256, n 3, gamma 0.99, PER alpha 0.6 / beta 0.4 -> 1 over the
  run, buffer 200k, warm-up 10k, hard target update every 2500, Huber, grad clip 10.
  `--max-replay-ratio 16` (updates x 256 / pushed transitions <= 16; A5 ran ~10.7).
* **Actors.** 5 actors, Ape-X epsilon `0.1^(1 + i/4)` = 0.1, 0.056, 0.032, 0.018, 0.01;
  boost and danger exploration 0.
* **Dose and marks.** 60,000 updates; marks saved create-only at 0, 15k, 30k, 60k
  (u0 = the loaded weights, verified bit-identical to step 0 after every run).
* **Seeds.** Arms C and M x seeds 0-4; run seed 2026100500 + k in both arms (paired actor,
  buffer and torch streams); training worlds from `apex-frp-v2-train-v1/seed<k>/actor<i>`.
* **Order.** One run at a time: C0, M0, C1, M1, ..., C4, M4 (`train_driver run-all`).

## Stage 0 gates, in order

0. **Registration and ratification (before any episode).** The study's seven domains are
   registered in the campaign ledger entry `training_bet_frp_v2` (memo step 1;
   `namespaces.py` refuses to write the exclusion file otherwise). The loop owner writes
   `ratifications/<commit>.json` (`ratify.py write`): the exploration filter (`route` or
   `safety`, chosen once for the study) and four acknowledgements (effective exploration,
   optimizer scale, guard-stop rule, extension semantics; texts in `ratify.py`). It binds to
   the clean checkout's commit, this file's sha256 and the package hashes; a code change
   needs a new ratification. Every fidelity check, training run and screen shard refuses to
   start without a valid one, after the time box, or from a dirty checkout.
1. **Fidelity (`fidelity.py`, ~1 h).** F1 step-0 SIMD records == champion+v8 (4 worlds x 3
   mixes); F2 0-update round trip identical; F3 reward parity per arm on >= 1000 live hero
   transitions including >= 1 live hero death (plus an in-situ death-formula probe and
   n-step row recomputation; term-level parity of the non-death terms rests on the reward
   helpers being unchanged from June, found AST-identical to aeb5695 by the review); F4
   epsilon=0 actor v8 decisions == eval harness on 3 frozen worlds x 500 frames; F5 lifecycle
   (terminal hero death and no n-step row across a death, both without a veto and with v8 +
   the ratified filter on arm M, whose death rewards must equal the June formula with cap 8;
   non-terminal truncation; opponents respawn; a forced-dead hero never respawns); hazard
   acceptance per arm world (learning off, 300k frames, the ratified filter): hero hazard
   <= 0.15 deaths / 1k hero frames, with the L >= 400 share, each actor's effective
   exploration and a training wall-time projection reported. Any check failing twice for
   non-guard reasons (one mechanical recovery, `--recovery`) is a **KILL** (no science).
2. **Training (~5.5 h).** 10 runs. `train_driver` refuses to start unless the fidelity
   verdict (read in-process from every check's latest attempt) is PASS and its recorded
   step-0, exclusion file and exploration filter match the run's, and unless the hazard
   check's projection for the arm fits the 2 h wall cap (> 90 min is flagged). A run passes
   iff exit cause `learner_update_budget`, every mark saved and hashing to its sidecar, u0
   identical to step 0, replay ratio <= 16. **Attempt rule** (training, extension and the
   hazard check): an attempt stopped by the compute guard (AC unplugged, lid closed, or
   thermal not ok for > 5 min; `result.status = guard_stopped`) is not a failure and is
   rerun fresh into the next `recovery-N` with the same seeds and streams (`run-all` does it
   once the guard is ok again); at most one attempt may fail for any other reason (`run
   --recovery`); a second such failure is a KILL. At most 6 attempts per run.
3. **Phase 1, selection (~2.5 h, 1,680 SIMD H5000 episodes).** Seed k's own 16 fresh worlds
   per mix (`apex-frp-v2-phase1-v1/seed<k>`); incumbent champion+v8(8) on all 240 worlds,
   each of the 6 cells (C, M x 15k, 30k, 60k) plays seed k's checkpoint + v8(8) on seed k's
   worlds. Per seed: mix-stratified mean of per-mix mean paired deltas (variance
   `(1/9) sum s_m^2/n_m`); pooled over seeds with DerSimonian-Laird + Hartung-Knapp
   (`hksj_floor`); one-sided 90% bounds = the two-sided 80% interval.
   * Best cell = highest pooled delta (ties: C before M, earlier mark first).
   * **KILL_FUTILITY** if the best pooled delta < +5; else **ADVANCE** with that cell.
   * Label **destructive** if C@60k's one-sided 90% upper bound < 0 (diagnostic).
   * Secondary (descriptive): per-mix survival, paired SDs, big-body (mass >= 500) hazard
     rate ratio, learning curves (AUC / last-k / final), per-seed slopes, M - C contrast.
4. **Phase 2, decision (~2.2 h, 960 SIMD episodes + 6 controls).** The selected cell only,
   fresh worlds (`apex-frp-v2-phase2-v1/seed<k>`, 32 per mix per seed), nested H10000 with
   the H5000 metrics read from the exact prefix (frame observer feeding an
   `EvaluationMetricsAccumulator(5000)`); prefix-identity controls replay the first world of
   each mix of seed 0 at H5000 for both heroes (any difference -> INVALID_PREFIX).
   * **GO-H5000:** pooled H5000 delta >= +15, one-sided 90% HK lower bound > 0, and every
     mix's survival delta (point estimate, all seeds and worlds) >= -0.02.
   * **GO-L:** H10000 mass-integral delta >= +30 with its lower bound > 0 and the H5000
     prefix lower bound > -15. Counts only through the reversed (MI10-primary) strict
     variant of template v3 (memo B).
   * **EXTEND_ONCE:** neither GO, H5000 delta in [+10, +15) and the selected arm's Phase 1
     slope (per-seed OLS of the seed effect on updates; one-sided 90% t lower bound) > 0:
     `train_driver extend` (60k more updates from each seed's u60000, weights-only: fresh
     Adam, a fresh 10k replay warm-up and the beta schedule restarted, fresh
     `seed<k>/ext/actor<i>` worlds; the distributed recipe cannot resume its optimizer across
     a changed beta horizon), then `evaluate --phase ext` on fresh `apex-frp-v2-extension-v1`
     worlds with the Phase 2 rules and no further extension. The re-test cell keeps the
     label `<arm>@120000`, but it measures a **u60000 + 60k weights-only restart**, not the
     60k learning curve continued (every ext intent and summary records
     `cell_semantics`). Extension runs follow the attempt rule above.
   * Otherwise **KILL**. Also reported: measured policy-level paired SDs (H5000, H10000),
     LH-1-style C1/C2 stratified estimates (descriptive), big-body hazard ratio.
5. **Time box** 2026-10-08 (end of day, America/Los_Angeles = 2026-10-09T07:00Z); missing
   it is a KILL. Enforced: no ratification, fidelity check, training run or shard starts
   after it, and shard deadlines are capped at it. No RunPod.

After a KILL: record "vector61 continuation of A5 closed (<= 60-120k updates)"; no reward,
epsilon, dose or slot variants of this recipe. Every decision records its scope
(`spec.KILL_SCOPE`): the evidence is about this recipe as run, i.e. heads x0.25 with rewards
x0.25 under Adam (below) and epsilon-exploration filtered through v8 at the measured
effective rate; the "destructive" label carries the same scope.

## Worlds and namespaces

Fresh SHA-prefix domains (`uint32(sha256("<domain>|<purpose>|<i>"))`): `apex-frp-v2-train-v1`,
`-hazard-v1`, `-fidelity-v1`, `-phase1-v1`, `-phase2-v1`, `-extension-v1`, `-smoke-v1`.
`namespaces.py` first requires the seven domains to be registered in the campaign ledger
(`training_bet_frp_v2`; `--print-campaign-fragment` prints the entry), then checks every
evaluation bank fail-closed against the v8 death census's `disjointness` (v8 serving /
strict / v7 / v5 / v2 lanes), the v8 strict package's `excluded_seeds`, the first 1000 seeds
of every `*DOMAIN*` / `*_ID` literal under `research/` in this checkout and on every local
branch (LH-1's rule, so unmerged studies such as LH-1 are covered whatever the run order),
of the not-yet-merged studies' domains (including LH-1's `apex-lh1-calibration-v1` and its
smoke domain), every integer under a key containing "seed" in every JSON file of every
artifact root (files > 8 MiB and files that do not parse by a streaming regex), seeds
0..999, and the banks against each other. It writes the training exclusion file (prior
banks plus every FRP evaluation bank); training, hazard, F3 and F5 world streams skip those
seeds, so a training world is never an evaluation world. Every driver re-verifies the report
and the file's sha256.

## Compute policy

Tier-1, Mac CPU only. Training and the hazard check hold the 3 shared slot locks (pool 3)
for the child's lifetime and run 5 actors + learner + buffer at 1 thread each. Fidelity
checks, each evaluation shard, the namespace preflight and the rescale hold 1 slot at <= 2
threads (3 shards in parallel; BLAS/OpenMP thread variables are set unconditionally when a
module runs as a script). AC power, lid open (ioreg `AppleClamshellState`) and pmset thermal
state are checked before start (fail closed). During training and the hazard check they are
polled every 15 s: power or lid failing (or unreadable) writes the run's stop file at once;
thermal not-ok for > 5 min does the same; the child stops cooperatively and the attempt is
`guard_stopped` (rerun fresh under the attempt rule, not a failure). Evaluation shards
check before every unit (60 s backoff x 5, then stop). `caffeinate -dimsu -w <pid>` keeps
the Mac awake. All outputs are create-only under
`/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v2-20261004/`.

## Disclosed properties

* **Effective exploration under the `route` filter is well below the nominal epsilon.**
  v8's v7 layer re-ranks the base action's speed mode by `Qn + 8 g` (`g` capped area
  score); in open space (`g = 1` for every candidate) the highest-Q action of the random
  action's speed mode wins, so routed exploration mostly varies the speed mode in open space
  and the direction in tight space. Pre-ratification probe (step-0 weights, smoke worlds, 5
  actors x >= 2000 hero frames each per filter): `route` changed 60% of routed proposals and
  kept 0.62x of the non-greedy ones (effective non-greedy rates 0.049 / 0.026 / 0.015 /
  0.008 / 0.003 for nominal 0.1 / 0.056 / 0.032 / 0.018 / 0.01: the last two below the
  memo's 0.01 floor in effect; 1 hero death in 26,644 frames); `safety` kept 99% of
  proposals (effective 0.086 / 0.046 / 0.024 / 0.013 / 0.009; 4 hero deaths in 17,529
  frames, 0.23 per 1k against the 0.15 acceptance limit, Poisson 95% CI about 0.06-0.58).
  Every actor counts `explore.changed_by_veto`, `kept_by_filter`, `final_is_greedy` and
  `final_not_greedy`; the hazard check and every run summary report per actor the nominal
  epsilon, `proposed_nongreedy_rate`, `effective_nongreedy_rate` (= `final_not_greedy` per
  hero frame) and `retained_fraction`.
* **The x0.25 rescale is exact at step 0 but changes the optimizer's view.** Adam normalizes
  gradient size, so the x0.25 heads still take steps of about LR: about 4x faster relative to
  the 4x smaller Q scale (a head LR near 4e-4 in A5 units while the trunk stays near 1e-4).
  On 6.4k real gate-world rows (review probe, step-0 champion vs rescaled) the share of TD
  errors in Huber's linear regime fell from 51% to 15%, and Adam's eps (1.5e-4) attenuates
  trunk steps more (advantage_stream.0 mean |g|/(|g|+eps) 0.43 -> 0.30). Arm C is therefore
  a continuation of A5's weights, not of A5's learner; both arms share the setup (the M - C
  contrast compares like with like), but a "destructive" C@60k label or a KILL may come from
  this optimizer setup rather than from the data, and is scoped to it.
* **The extension is a restart, not a continuation** (EXTEND_ONCE above).
* Opponents are the frozen pool only (no scripted opponents in training); per-mix results
  show any scripted-mix lag.
* The length input saturates at 150, so arm M can learn only one generic "big snake"
  posture; a KILL is scoped to vector61 continuation of A5.
* LH-1's Mantel-Haenszel C3 is not computed here; records carry per-world hazard counts by
  mass band (< / >= 500) and period (before / after frame 5000) for the LH-1 harness.

## Opt-in `src/` seams (defaults unchanged)

* `rewards.death_length_cap` (2.0), `rewards.death_floor` (true), `rewards.scale` (1.0);
  the reward contract omits a knob at its default.
* `AISnake.veto_filter_exploration` (False) and `AISnake.exploration_safety_filter` (None;
  `src/training/explore_filter.py` installs the `safety` filter).
* `ApexActor(gate_world=...)` and `src/training/gate_world.py` (`explore_filter`: `route`
  default, `safety`).
* `apex_train.py`: `--gate-world-spec`, `--max-replay-ratio`, `--save-at-updates`,
  `--learning-off`, `--stop-file`, `--run-summary-out`, `--checkpoint-metadata`.
