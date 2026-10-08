# FRP-v5-S2 governance decision log

Owner: the research loop owner, under the user's standing authority (2026-10-07, "make this ai
very good very fast"). Each entry is dated; later entries never rewrite earlier ones. This record
is committed **before any FRP-v5-S2 code**.

## 2026-10-07 -- re-registration of FRP-v5-S as FRP-v5-S2 (before any code)

### Why

FRP-v5-S (`research/frp_v5s_20261009/`, ratified commit `4875413`, study `frp-v5s-20261009`)
ended **fidelity NOT_PASSED**: every check passed except `hazard`, 46 hero deaths / 300,000 hero
frames = **0.1533 per 1k** vs the pre-registered `<= 0.15` (scripted 0.258, frozen 0.142, mixed
0.087). F1s proved S's step-0 decisions identical to frp3-s12's, so the excess is the incumbent's
hazard on those particular hazard worlds. **User decision (2026-10-07, in chat): "Fresh version,
same rule"** -- re-register with fresh worlds and the identical 0.15 hazard rule, every other rule
unchanged, and keep the FRP-v5-S failure on record (it is: "FRP-v5-S: fidelity NOT_PASSED (hazard
0.1533), superseded by FRP-v5-S2 per user decision 2026-10-07" in FRP-v5-S's decisions, README
addendum A3 and the campaign ledger). The hazard `--recovery` route is **not** used. Disclosed: a
re-draw after a near-miss can pass by chance on the same incumbent; the user accepted that the
0.15 rule is applied as written to fresh worlds, once.

### What changes (only these)

* **Study id / schema prefix / artifact root:** `frp-v5s2-20261009`, outputs create-only under
  `snake-dqn-artifacts/frp-v5s2-20261009/`. Package `research/frp_v5s2_20261009/`, a fork of
  `research/frp_v5s_20261009/` at `4875413` (FRP-v5-S's package stays unchanged as its record).
* **Fresh seed bank (world namespaces):** `apex-frp-v5s2-{train,hazard,fidelity,eval,smoke}-v1`,
  registered in the campaign ledger (entry `training_bet_frp_v5s2`) and checked fail-closed
  against every earlier bank FRP-v5-S's preflight enumerates **plus everything FRP-v5-S defined
  or played**: FRP-v5-S's evaluation banks (Phase R banks of seeds 40-47, F1, F4), the first
  `STREAM_PREFIX` indices of every FRP-v5-S training, **hazard** and fidelity stream (recomputed
  with FRP-v5-S's own functions), its smoke banks, the five `apex-frp-v5s-*` domains' web-purpose
  prefixes, its written training-exclusion file (sha-verified against its namespace report), and
  every seed saved under `frp-v5s-20261009/` (the artifact scan, which includes the hazard and
  fidelity worlds FRP-v5-S actually played).
* Labels that name the study (log prefixes, ledger entry name, slot-lock owner strings, docs).

### What does not change

* **Every rule**, byte for byte: the decision-rule block (sha256 `a225e5b0...3b06`, pinned in
  `spec.py` and by a test), the hazard acceptance (`HAZARD_FRAMES` 300,000, `<= 0.15` hero deaths
  per 1k, arm S's config and step 0, learning off), every fidelity check and its threshold,
  INVALID_ANALYSIS conditions, the time box (`2026-10-23T07:00:00+00:00`), the ratification
  acknowledgements, the guard-stop / one-mechanical-recovery rule, D1-D8 and addenda A1-A2.
* **Arms** S (67-D, decision) and C (61-D, control), their configs (`arm_{S,C,SH,CH}.yaml`, parsed
  content identical), step 0 (exact zero-column widening of C's step 0; bitwise check before
  writing), the recipe and dose (60k updates, marks 30k / 60k).
* **Seeds: 8 per arm, labelled 40-47**, run seeds S `2026100940-947` / C `2026100990-997`. The
  decision-rule block itself names "seeds 40-47" and "seed 40's 96 episodes", so the protocol ties
  the seed labels to the rule; relabelling them (e.g. 50-57) would change the rule text. The labels
  only index streams inside the study's domains: every world (training, hazard, fidelity, eval)
  comes from the fresh `apex-frp-v5s2-*` domains, so all S2 worlds are fresh. The run seeds drive
  only actor RNG; no FRP-v5-S training run ever used them.
* **Analysis and decision code:** byte-identical to FRP-v5-S's except the package import path
  (a test pins this).

### Horizon switch (D4)

Re-resolved at S2 launch with S2's own create-only record (FRP-v5-S's record is not reused): if a
valid FRP-v5-H Phase R decision summary exists by then, `switch.py resolve --summary` uses it (ON
iff GO_H / GO_H_RECIPE); otherwise `--absent-at-launch` records **OFF** ("no FRP-v5-H decision at
launch"). The switch module refuses `--absent-at-launch` if any valid FRP-v5-H decision exists.

### Launch (as FRP-v5-S)

Mac, detached run worktree at the ratified S2 commit; switch resolve; namespaces preflight (fail
closed); step-0 write (bitwise check); ratification by the research loop owner; then `fidelity
all` -> `train_driver run-all` chained in a unique tmux session under caffeinate, stopping on the
first failure; guard stops are rerun, only crashes get the one mechanical recovery. AC power and
lid checked; at most 3 CPU slots via the shared slot locks. Nothing from FRP-v5-S (namespaces,
step 0, fidelity results, ratification) is reused as S2 evidence.

## 2026-10-07 -- amendment B1 (before anything was written; outcome-blind)

The S2 namespace preflight, dry-run read-only before launch, found one collision: seed 43's
eval-bank raw index 30 (`2257643422`) is in FRP-v4's fidelity f5 stream (hence also in FRP-v5-H's
and FRP-v5-S's written exclusion files; a 32-bit hash coincidence). Using the protocol's
pre-declared mechanism (`spec.EVAL_BANK_SKIPPED_INDICES`, as FRP-v5-H's amendment A2), seed 43's
bank skips raw index 30 and takes index 32. No S2 world was played and no S2 artifact existed.

## 2026-10-07 -- Phase R pods addendum P1 (before any pod code; no spend)

Under the user's approval of pods for FRP-v5-S's Phase R (incl. checkpoint uploads; S2 superseded
S), the owner pre-registers `governance/P1_phase_r_pods_addendum.md` on branch
`frp-v5s2-phaser-rp` (from `d143212`): FRP-v5-H's pod path (`research/pod_phaser/`, P'' `0db78ba`)
with an S2 profile, decision code byte-identical to `d143212`, a blinded Mac <-> pod identity check
(three S@60000 units), per-hero speed classes over FRP-v5-H's 0.052 s/fw slow-host floor, the
setup speed probe, lane `V5S2` ($40 reservations, $30 balance-drop stop) and a guard against
overlapping FRP-v5-H's pods. Pending user confirmation: the >= 4x waiver and the lane (which does
not fit the account's project headroom while FRP-v5-H's $60 lane holds its reservations).

## 2026-10-07 -- user decision on the Phase R pods addendum P1 (erratum E2)

User, in chat: S2 Phase R on pods approved -- lane `V5S2` $40, hard stop $30, the >= 4x rule
waived for S2's Phase R (as for FRP-v5-H). Recorded as addendum P1 erratum E2 before the pin
commit; the overlap guard with FRP-v5-H's pods stays.

## 2026-10-08 -- Phase R pod identity check FAIL; Phase R falls back to the Mac (addendum P1 section 4)

At `P` = `3861eb9` (ratified with addendum P1 + errata E1-E3; `fd233ee` superseded before use)
the blinded Mac <-> pod identity check concluded **FAIL** (verdict
`frp-v5s2-20261009/pods/identity/3861eb9ac568/verdict.json`, 2026-10-08 00:33:45 UTC): all 54
episodes present on both sides, 53 equal, 1 different -- unit 0, the incumbent (frp3-s12, 61-D),
frozen mix, world 1628800207 (fields `frame_stats`, `prefix_h5000`, `record`). Every S@60000,
C@60000 and champion episode was equal. Pod: AMD EPYC 9655P; Mac 0.0057 vs pod 0.0089 s per
frame-world. Only salted digests exist; no record or metric was looked at; the Mac key was
deleted per the rule. The verdict is preserved and is not re-run at this `P` (create-only, once
per commit). The divergence is handed to a separate diagnostic (not this study's evidence).

**Consequence (pre-registered, owner-confirmed):** no Phase R shard runs on a pod. Phase R runs
on the Mac exactly as the README plans (D7): tier 1, 3 shards x 1 slot, in the ratified
`d143212` run worktree, starting after FRP-v5-H's Mac Phase R has completed (AC / lid / thermal
guard, caffeinate, a unique tmux session). The V5S2 pod lane is closed (`stopped`; settled
$0.235 = identity pod $0.225 + seeding; no live pod). The decision is the study's own `evaluate
merge` on the Mac.

## 2026-10-08 -- Mac Phase R run (deadline clarification) and the merged decision GO_S_RECIPE

**Deadline clarification (operational, no rule change).** The study's `evaluate run` refuses a
real shard without `--deadline-utc` (`effective_deadline`). The first Mac start (09:07 UTC, right
after FRP-v5-H's Mac Phase R ended) passed none: all three shards refused at once (rc 2) and wrote
nothing (logs kept under `phaseR/logs/attempt0-no-deadline/`). The shards were relaunched at
09:08-09:09 UTC with `--deadline-utc 2026-10-23T07:00:00+00:00`, the ratified time-box end
(`d143212`'s ratification; the study caps any deadline at it anyway), as FRP-v5-H did (its
`98ce201`). Tier 1, 3 shards x 1 slot, ratified `d143212` run worktree (clean), caffeinate, AC /
lid / thermal guard and the shared slot locks; every shard exited rc 0 (18:34-19:10 UTC), 818
records each, attempt 0 complete.

**Merged decision** (`evaluate merge --run-root phaseR/run-v1 --out phaseR/merge-v1`, on the Mac
at `d143212`; `summary.json` sha256 `af0750f9...32e9`): **GO_S_RECIPE** (failed clause: c7 gate
feasibility only). Tier 1 complete (2454 records, 0 missing), plan digest `0eed3852...5c86`,
decision-rule sha256 `a225e5b0...3b06`, validity ok (fidelity PASS, one switch record OFF
everywhere). S@60000 vs I: pooled H5000 +21.5 (LB90 +8.4), MI10 +55.7 (LB90 +28.2); scripted
+30.4, survival deltas scripted +0.028 / frozen +0.002 / mixed +0.023; 6 of 8 seeds positive;
prefix identity controls pass; champion guard +58.8 (scripted survival -0.016). c7: MDE* 12.9,
SD* 279.6 (scripted) -> N_max 5551 > cap 600, so no GO-S. Attribution S - C: H5000 +8.3 (Welch
LB90 -9.6, UB90 +26.1), MI10 +36.7 (LB90 -7.7, UB90 +81.2); KILL-S not met. Control C@60000 vs I:
H5000 +12.7 (LB90 -0.8). Default action: the six sight inputs become a default input of the next
round (re-screened there); no gate for this study. Promotion not authorized (tier-1 screen).
