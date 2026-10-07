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
