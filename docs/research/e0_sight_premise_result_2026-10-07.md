# E0 sight premise probe: result (2026-10-07) -- **GO-S**

Tier-0 diagnostic, pre-registered in `research/train_smarter_e0_20261007/README.md` (commit
`efc4f55`, amendment A1 `before any real data`), rule = train-smarter memo rev 2 §5.2 verbatim.
Run root `snake-dqn-artifacts/train-smarter-20261007/e0/run-v1` (namespace report disjoint;
201 H10000 SIMD episodes of frp3-s12 + v8, 67 worlds x 3 mixes; 1 CPU slot, 7,693 s; 0 safety
pauses; analysis `result.json`).

## Decision (pre-registered rule)

| Subset | Events (self deaths) | Decisions | AUC baseline (317) | AUC augmented (323) | Diff | 1-sided 90% LB | UB |
|---|---|---|---|---|---|---|---|
| All sampled decisions | 144 | 45,625 | 0.788 | 0.843 | +0.055 | **+0.045** | +0.065 |
| L in [300, 900] | 47 | 21,464 | 0.805 | 0.839 | +0.034 | **+0.020** (0.02019) | +0.049 |

Both lower bounds exceed 0.02 and both subsets have >= 40 events: **GO-S** (build S in week 2).
The L in [300, 900] bound clears the threshold by 0.0002, so the early-death regime evidence is
marginal; the all-decisions bound is clear.

## Survivor base rate of the static closure (memo review S2, descriptive)

Share of sampled decisions where every masked-legal action gives a tail-aware region < L (other
snakes frozen):

| Length band | y = 1 (self death within 300 f) | y = 0 | episodes with no death |
|---|---|---|---|
| 150-299 | 0.20 (n 20) | 0.000 | 0.000 |
| 300-599 | 0.35 (n 208) | 0.001 | 0.001 |
| 600-899 | 0.37 (n 325) | 0.003 | 0.005 |
| 900-1199 | 0.48 (n 453) | 0.004 | 0.002 |
| >= 1200 | 0.50 (n 711) | 0.012 | 0.005 |

Static closure is ~100x more common in the 300 frames before a self death than in survivor
decisions, which supports memo §2.1(b) (space already smaller than the body well before death) as
a real hazard signal rather than a death-anchored artifact.

## Notes

* Deaths: 146 self, 18 enemy-body, 0 wall, in 201 episodes; 708 decisions excluded (censored
  f >= 9700, or a non-self death within 300 frames).
* The augmented model adds 6 hero-only features; the gain is state-level hazard information
  (the memo's §2.1(c) caveat: per-move information at the last open moment was rare).
* Not gate evidence; no candidate. Consequence: the S lever (61 -> 66/67-D length-aware inputs)
  is built in week 2 per memo §5, possibly combined with H depending on FRP-v5-H.
