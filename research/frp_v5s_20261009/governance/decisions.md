# FRP-v5-S governance decision log

Owner: the research loop owner, under the user's standing authority (2026-10-07, "make this ai
very good very fast"; owner decision 2026-10-07: "build the sight-widening study package now ...
no training runs"). Each entry is dated; later entries never rewrite earlier ones.

## 2026-10-07 -- before any code (README D1-D8, pre-registration commit 36e711d)

* **D1 the six features are exactly E0's** (names, order, formulas, constants, caps and the
  normal-speed restriction), appended after the 61 vector61 inputs as indices 61-66 (67-D).
  Nothing E0 did not test is added.
* **D2 exact warm start.** Zero columns for the six new inputs in `feature_layer.0.weight`
  (online and target), nothing else changed except the contract `input_size` 67; verified
  bitwise on E0's recorded decision states (with their recorded six inputs), batched and
  row-wise, before the file is written; then in situ (F1s).
* **D3 opponents unchanged, not widened.** Per-snake state layout: only a snake whose policy
  network is 67 wide gets the 67-D state; every other snake keeps its exact 61-D state and
  checkpoint, in the live engine and the SIMD `Vector61Runtime`.
* **D4 horizon switch** (composition with FRP-v5-H): decided before launch from FRP-v5-H's merged
  Phase R summary (ON iff GO_H / GO_H_RECIPE), recorded create-only by `switch.py`, bound by the
  ratification, never re-resolved. Without an FRP-v5-H decision at launch the owner may record
  OFF explicitly ("no FRP-v5-H decision at launch"); otherwise the study waits.
* **D5 mass-priced death (B4 / MAR) is NOT paired** in this round (attribution; MAR does not fit
  the +-100 TD-target clamp; B4's readout pending; cost).
* **D6 8 seeds per arm**, seeds 40-47; clause (4) is ">= 6 of 8"; "k = 0" is seed 40.
* **D7 platform.** Build, unit tests, fidelity, training and (by default) Phase R on the Mac, one
  run at a time, at most 3 shared CPU slots, only after FRP-v5-H's Mac use has finished. Pods for
  Phase R only under the per-step >= 4x rule with an addendum, a review and the user's upload
  approval; hard stop $10.
* **D8 namespaces.** Fresh `apex-frp-v5s-*` domains, checked fail-closed against every earlier
  bank: everything FRP-v5-H's preflight enumerates plus FRP-v5-H's own domains, banks and written
  exclusion files (`namespaces`, `namespaces-r2`), and E0's domains.

## 2026-10-07 -- outcome: FRP-v5-S fidelity NOT_PASSED (hazard), superseded by FRP-v5-S2

**FRP-v5-S: fidelity NOT_PASSED (hazard 0.1533), superseded by FRP-v5-S2 per user decision
2026-10-07.**

* Ratified commit `4875413` (ratification `ratifications/4875413e...json`, switch OFF via
  `--absent-at-launch`), chain 15:03-15:35 UTC on the Mac. F2, F3, F3s, F4, F4s, F5, F6, F7, F1s
  and F8 PASSED; **hazard FAILED**: 46 hero deaths in 300,000 hero frames = **0.1533 per 1k**
  against the pre-registered `<= 0.15` (by mix: scripted 0.258, frozen 0.142, mixed 0.087).
  F1s proved S's step-0 decisions identical to frp3-s12's, so this is the incumbent's own hazard
  on these hazard worlds, not a sight defect. No training run started; no Phase R; no money spent.
* The failure stays on record: nothing in `frp-v5s-20261009/` is relabelled, edited or deleted,
  the hazard `--recovery` route was **not** used, and no FRP-v5-S result exists beyond the
  fidelity verdict.
* **User decision (2026-10-07, in chat): "Fresh version, same rule"** -- re-register as
  **FRP-v5-S2** with fresh worlds and the identical 0.15 hazard rule and every other rule
  unchanged. The S2 record is `research/frp_v5s2_20261009/governance/decisions.md`.
