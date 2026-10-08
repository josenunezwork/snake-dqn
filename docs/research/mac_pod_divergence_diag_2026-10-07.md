# Mac vs pod divergence in FRP-v5-S2's identity check (diagnostic, 2026-10-07)

This is a diagnostic only. It is not part of any study decision and changes no verdict.

## The failure

FRP-v5-S2 ran its Phase R identity check at `3861eb9` (branch `frp-v5s2-phaser-rp`). The
verdict (`.../frp-v5s2-20261009/pods/identity/3861eb9ac568/verdict.json`) is FAIL on 1 of 54
episodes: unit-0, the incumbent frp3-s12 (61-D, v8 with lambda 8) on the frozen mix, world
1628800207, nested H10000. The fields that differ are `frame_stats`, `prefix_h5000` and
`record`. Because `prefix_h5000` differs, the trajectories split before frame 5000. The Mac
ran on Apple Silicon (torch 2.9.1, Accelerate BLAS). The pod ran on an EPYC 9655P (x86 torch
wheel, MKL, `MKL_CBWR=COMPATIBLE`, `ATEN_CPU_CAPABILITY=avx2`, `PYTHONHASHSEED=0`).

## Method

`research/diag_divergence_20261007/replay_tie.py` repeats `identity.run_side`'s settings:
the pinned config, the promotion-v2 profile digest, the snapshotted checkpoints of unit-0,
`common.design_rows` over the 8 identity worlds, and `evaluate.run_unit` with v8(8), the
row-wise vector61 forward and the strict rosters. It leaves out slots, the key and
create-only outputs. It hashes each entry the way `identity.canonical` does (seconds
stripped, unsalted sha256). With `--instrument` it logs every vector61 decision, for the
hero and for the opponents:

- the float32 masked-argmax margin;
- `|q32 - q64|`, using a float64 copy of the network;
- whether the float64 Q values would change the argmax;
- for the hero, whether the full v8 decision changes under float64 Q, or when any valid
  Q value is nudged by plus or minus 4 float32 ulps.

All runs used 1 torch thread under `nice -n 10`, outside the slot locks. The original
units used 2 threads (see the limits below).

## Results

**(1) The Mac is deterministic for this episode.**

| run | setting | target-world digest |
|---|---|---|
| R1 | instrumented, single world, PYTHONHASHSEED=0 | `c6be8deeb75585fd...` |
| R2 | plain, single world, PYTHONHASHSEED=0 | `c6be8deeb75585fd...` |
| R3 | plain, single world, PYTHONHASHSEED=777 | `c6be8deeb75585fd...` |
| R4 | plain, all 8 worlds batched (as the identity unit), PYTHONHASHSEED=0 | same `record`, `frame_stats` and `prefix_h5000`; only `unit_worlds` differs (8 vs 1), as expected |

The Mac result does not depend on the hash seed or on how the worlds are batched, and the
instrumentation does not perturb it. In this run the hero dies of self-collision at frame
6671 at mass 1268.

**(2) S2 and v5-H share the same code path for a 61-D incumbent.**

`git diff 0db78ba 3861eb9 -- src/` touches only the sight plumbing:

- `sight_features.py` (new), config `use_sight`, `snake_state` per-snake sight;
- `eval_engine` builds a `sight` mask;
- `Vector61Runtime.bind/_featurize` widen only when `sight.any()`;
- `Vector61SimdPolicy.actions` slices 61 columns for a 61-D policy in a 67-D run.

Unit-0 has no 67-D row: the incumbent and every frozen-pool opponent (the 4 `dev_screen.POOL` checkpoints) are 61-D. So
`sight.any()` is False and the width stays 61. `_featurize` returns the featurizer's states
unchanged, and no slicing happens. The veto, the featurizer, the simulator, BLAS and
threading are unchanged. v5-H's 54/54 used different identity worlds (`pod-identity-p1`),
so it is not evidence that the incumbent path is any different.

**(3) Mechanism: an exact float32 Q tie in an opponent's decision at frame 3997.**

The decision is slot 3, checkpoint `768306b1...` (`best_apex_fs.pth`, from the frozen pool):

| action | q32 | q64 |
|---|---|---|
| 0 | 97.75667572 | 97.75668334 |
| 1 | 98.92675018 | 98.92675377 |
| **2** | **99.66497040** (`0x1.8ea8eep+6`) | 99.66497525 |
| 3 | 96.84499359 | 96.84500074 |
| 4 | 98.89579773 | 98.89579967 |
| **5** | **99.66497040** (`0x1.8ea8eep+6`) | **99.66497859** |

Actions 2 and 5 are the same normal-action / boosted-action pair. Their true values differ
by 3.3e-6, which is less than one float32 ulp at this magnitude (7.6e-6). On the Mac both
round to the same float32, and the first argmax picks 2. Float64 prefers 5. A different
gemv reduction order, such as MKL AVX2 versus Accelerate NEON, only needs to move one value
by one ulp to make the pod pick 5.

**The counterfactual is decisive.** Forcing slot 3 to take action 5 at frame 3997 on the
Mac (`FORCE=3997:3:5`) changes exactly the field set the verdict reports: `frame_stats`,
`prefix_h5000` and `record`. The hero now dies at frame 5890 at mass 1094 instead of 6671 at
1268. In the H5000 prefix, kills change from 5 to 2 and max mass from 1008 to 964. No other
fragile decision exists before frame 5000. Over the episode's 56,671 decisions:

- margins of at most 1 ulp: 2 (frame 3997, slot 3, margin 0; frame 6970, slot 4, after the
  hero's death);
- margins of at most 2 ulps: 3 (the third is frame 557 on the hero, which v8 makes robust);
- float64 argmax flips: 1 (frame 3997);
- hero v8 decisions that change under float64 Q or a 4-ulp nudge: 0.

The hero's minimum raw argmax margin is 1.5e-5, about 2 ulps. The hero's own decisions are
robust, and the split comes from an opponent's network.

We also ruled out a featurizer or libm cause. The sector table (`math.atan2`) has 255 cells
that a 1-ulp atan2 change would flip; all of them are exact axes or diagonals. Mac atan2
differs from the correctly rounded value in 48 of 50,445 cells, but none of those changes
the table. A table difference would hit almost every episode, not 1 of 54.

Status: the cause is highly likely, but not proven on the pod. Pod Q values were not
recorded, and the key was deleted by design, so we cannot test the Mac digests against the
original Mac run.

## Does this threaten other studies?

- **Same-platform determinism is intact.** Mac results are reproducible, and pods pinned to
  one CPU model with `MKL_CBWR`/`avx2` should be reproducible among themselves. No result
  produced on a single platform is affected.
- **Bitwise checks between Mac and x86 will flake at random.** One episode in this sample
  held one sub-ulp tie, and roughly 1 in 50 H10000 episodes may contain such a tie (one
  sample, so this is a rough estimate). v5-H's 54/54 was the lucky draw from the same
  distribution. A rerun of S2's check with other worlds could pass or fail for the same
  reason. A failure like this one is a numerical tie, not a code defect.
- **FRP-v4 (pod Phase R, each world on one CPU model)** remains valid as a paired
  comparison. Each world's paired episodes share one platform, so a flip is an equally
  valid draw of the same policy, not a bias between arms. Any claim that pod results
  reproduce the Mac bit for bit is subject to the same flake rate.
- **FRP-v5-H (Mac Phase R)** is unaffected.
- **Serving qualification stays on the Mac**, so it is unaffected. Note that live serving
  on a different CPU could make different choices on such ties. That is behaviorally
  irrelevant (the Q values differ by less than 1e-5), but not reproducible bit for bit.

## Recommended fixes for future pod evaluation (each needs governance before use)

1. **Pick actions from float64 Q values.** Run the tiny network in float64, or accumulate
   in float64, before the argmax and the v8 inputs. Differences between platforms then
   drop to about 1e-14 on Q values near 100, and a flip needs a margin below that. The
   chance of that per decision is about 1e-9, against roughly 4e-5 now. This changes
   behavior on exact float32 ties, so references must be regenerated, and live serving
   must make the same change if serving parity matters.
2. **Do not rely on a tolerance-based tie-break alone.** Calling values "tied within eps,
   so take the lowest index" moves the discontinuity from 0 to eps but does not remove
   it. Use it only together with fix 1.
3. **Make the identity check explain divergences instead of failing outright.** Record a
   per-decision action-hash stream (plus the top-2 margin) on both sides. Accept an
   episode only if it is identical, or if its first diverging decision has a margin of at
   most k ulps on the Mac side (for example k = 4) and both sides are internally
   deterministic. Otherwise FAIL. This also points to the exact frame and slot. Change
   the PASS rule only through a pre-registered amendment.
4. **Use the same BLAS everywhere** (for example, a Linux arm64 pod, or an x86 Mac image,
   with the same kernels). This is hard to guarantee and is not recommended over fix 1.
5. **Keep the "one CPU model per world" rule (FRP-v4).** It keeps paired comparisons
   valid regardless of ties.

## Optional pod confirmation (not run, no spend)

Confirmation would need one small CPU pod on the same image and environment as the
identity pod (EPYC 9655P class, `MKL_CBWR=COMPATIBLE`, `ATEN_CPU_CAPABILITY=avx2`), with a
checkout of `3861eb9` and the 5 unit-0 snapshot checkpoints (about 24 MB), running:

`DIAG_REPO=<checkout> DIAG_SNAP=<ckpts> python research/diag_divergence_20261007/replay_tie.py --instrument --out out`

This is a single world, H10000, about 2-4 min of compute. The prediction is that
`dump.json` shows `q32[5] > q32[2]` (or `a32 = 5`) at frame 3997, slot 3, and that the
digest differs from `c6be8dee...`. The cost is about 15 minutes of a small CPU pod,
including setup, which is well under $0.10. Run it only with explicit approval.

## Limits

- The replays used 1 thread; the identity units used 2. With batch-1 row-wise forwards on
  this small network, thread count is very unlikely to change the reduction order, but
  this was not tested (the CPU budget allowed 1 thread).
- The pod side was inferred, not observed.
