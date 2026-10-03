# Kill-opportunity census of v8: how many cut-offs does it pass up? (2026-10-03)

**Tier-0 development diagnostic.** This is not a screen and not gate evidence, and there is no decision rule. Arms played: the champion with the v8 veto (lambda 8, the released Watch configuration).

## Recommendation

**Do not build a v8 "hunting" variant.**

- **v8 already takes most real cut-offs.** A choice-dependent cut-off is a safe move that guarantees an opponent dies within 4 frames, while some other legal move would not. These occur about once per episode or less: 1.18 (scripted), 0.45 (frozen) and 0.25 (mixed). v8 already takes 72% of them (54 of 75).
- **The untaken ones are worth little.** The 21 untaken windows in 120 episodes carry an upper bound of +4.7 mass-integral per episode, about 1.3% of the 361 mean. That bound assumes the hero eats the whole corpse at once and keeps it to the horizon.
- **The large replay headroom is an artifact.** In open-loop replay, opponents repeat their recorded moves and never react. In that model the cut-offs look abundant (about 15 windows per episode, upper bound 170–230 mass-integral). The worst-case search shows that almost all of them are escapable: about 15 replay windows per episode against at most 1.2 forced ones. Hunting on replay predictions means betting on opponents not reacting. That would need a model of each opponent's policy, which would fit the evaluation roster and not serving.
- **Corrected premise:** "v8 almost never kills" is false on the H5000 evaluation. v8 averages 22.6 / 4.5 / 6.1 kills per episode (scripted / frozen / mixed).
  - About 81% of these are passive. The opponent's head was more than 17 cells from v8's head on the frame before it died, so it ran into v8's body.
  - Only 49 of the 1,325 kills (3.7%) match a cut-off the census flagged.
  - Corpse mass from kills is already large: 736 / 88 / 73 segments per episode.

If hunting is revisited, the only evidence-backed target is the forced m ≤ 4 cut-off. Its ceiling (about +1%) is below what a 40-world screen can resolve.

## Design

- **Wrapper:** fan-out wrapper `kill-census-v8-v1` in `research/kill_robust_20261003/kill_census.py`.
- **Setup:** live engine, H5000, profile `promotion-v2-watch-rect`, strict balanced rosters.
- **Worlds:** 40 worlds per mix (scripted, frozen, mixed) from the fresh domain `kill-opportunity-census-20261003-v1`. They are disjoint from every earlier seed bank, including both v8 census domains; see `research/kill_robust_20261003/jobs/seed_disjointness.json`.
- **Arms:**
  - `K` = v8 with a census that only reads the world: no RNG, no mutation, and the v8 action is returned unchanged.
  - `V8` = the v8 screen's arm-B installer, on 4 worlds per mix, as a control.

For each hero decision, the census looks at every opponent whose head is within 17 cells of the hero's head:

- **Safe set.** These are the moves v8 is willing to make:
  - the move is masked-legal;
  - its direction passes v2's free-space ("spacious") check;
  - it is not head-risky under v6;
  - for a boost, it also passes v5's landing check.
- **Hero line.** The hero plays action `a` on frame 1, then goes straight in the same speed mode. Moves use v5's `simulate_move` in cell units, so boost burns are exact.
- **Forced (worst case).** A depth-4 search over every opponent action sequence (3 turns × normal/boost) against:
  - the hero line;
  - walls and the opponent's own body;
  - the other snakes, with their tails released one cell per frame and their heads frozen.

  A branch where the hero dies counts as an escape for the opponent. Size-resolved head-ons follow mechanics v2 (the opponent's length is taken as +1, since it may eat).
- **Opportunity at m.** Some safe `a` forces the opponent's death within m frames while some legal `a'` does not.
  - **Inevitable:** every legal action forces it, so it is not counted as an opportunity.
  - **Taken:** v8's own action forces it.
- **Replay (optimistic).** Each opponent's recorded next 4 moves, played open loop against the hero line. The rest of the actual world is the obstacle set (excluding the tracked opponent), and the game's body and head-on rules apply between the two snakes.
- **Actual kills.** Taken from `gs.frame_kills` (read-only). A kill is matched to a flagged-and-taken cut-off for the same opponent within the 4 preceding frames.
- **Windows.** Flagged frames for the same opponent with gaps of 4 frames or less are merged into one window. A window's corpse is the opponent's segment count (mechanics v2 drops 100% of the body as corpse food).

## Run

- **Job:** `kr-census-c` at commit `9a41a6b`, 132 episodes, all completed and 0 failed.
- **Hardware:** RunPod cpu3c secure, AMD EPYC 9654.
- **Run dir:** `snake-dqn-artifacts/runpod-fanout/kr-census-c/runpod-20261003T201209Z`.
- **Summary:** `census_summary.json`, sha256 `2c93ddf9…8810e`.
- **Spend:** $0.358 (balance delta; the runner estimated $0.355).
- **Cleanup:** no runner pods were left.
- **Census cost:** 0.8 ms per decision on the pods. Locally it was 0.3 ms, and K and V8 ran in the same wall time (37.6 s vs 37.8 s).

**Controls:**
- K vs V8 records are byte-identical on 12 of 12 worlds, so the census does not change play.
- Census-attributed kills are 1,325 of the 1,327 the rollout counted. The other 2 fall in the hero's final observed frame, which the census cannot see.
- No episode hit the 1,500-event cap.

## Results

Means per episode (90% t-interval) over 40 worlds per mix. "UB" is the mass-integral upper bound defined in the recommendation.

| | scripted | frozen | mixed |
|---|---|---|---|
| mass_integral | 370 [329, 412] | 333 [297, 368] | 380 [352, 408] |
| survival fraction | 0.85 | 0.87 | 0.94 |
| kills (rollout) | 22.6 | 4.5 | 6.1 |
| kills with opponent head ≤ 17 cells | 3.98 | 1.33 | 1.10 |
| kills matching a taken flagged cut-off | 0.80 | 0.20 | 0.23 |
| corpse segments from kills | 736 | 88 | 73 |
| frames with an opponent ≤ 17 cells | 677 | 715 | 726 |
| inevitable forced pairs, m ≤ 4 | 5.78 | 1.73 | 1.78 |
| **forced windows, m ≤ 1** | 0.03 | 0.05 | 0 |
| **forced windows, m ≤ 2** (taken) | 0.75 (0.60) | 0.23 (0.13) | 0.18 (0.08) |
| **forced windows, m ≤ 4** (taken) | 1.18 (0.88) | 0.45 (0.30) | 0.25 (0.18) |
| untaken forced corpse, m ≤ 4 | 14.9 | 11.4 | 1.8 |
| untaken forced mass_integral UB, m ≤ 4 | 7.6 [2.6, 12.7] | 5.4 [-1.5, 12.4] | 1.1 [-0.2, 2.4] |
| untaken forced windows where the killer had less free space | 0 | 0 | 0 |
| replay windows, m ≤ 1 / 2 / 4 | 5.5 / 9.2 / 14.8 | 2.7 / 7.4 / 15.0 | 3.1 / 6.7 / 14.2 |
| replay windows taken, m ≤ 4 (lower bound, see limitations) | 4.65 | 3.03 | 2.23 |
| untaken replay corpse, m ≤ 4 | 368 | 436 | 380 |
| untaken replay mass_integral UB, m ≤ 4 | 202 | 229 | 170 |
| untaken replay windows whose kill line dies within 4 frames in replay | 2.3 | 1.8 | 2.5 |

**Reading:**
- Real cut-offs are rare: about 0.6 per episode pooled, against about 15 replay windows. When one exists, v8 usually takes it already (72%).
- The killing move never had less free space than v8's choice, so taking the rest would cost no space.
- They are worth at most about 1–2% of the mass integral, though: 75 windows in 120 episodes, mostly small or late corpses.
- The replay windows are not forced. They depend on the opponent continuing as it actually did. In about 15% of them the killing line itself dies within 4 frames against the actual world.

## Limitations

- **Hero line.** Only "action, then straight" lines are searched. Turning lines over 2–4 frames could find more forced cut-offs, so the forced count is a lower bound on what a deeper planner could find.
- **Search simplifications:**
  - other snakes' heads are frozen;
  - growth is ignored;
  - the engine's head-swap rule is not modelled.
- **Replay "taken" undercounts.** The deployment config has `frame_rate: 1`, so a dead opponent respawns before the next hero decision and its fatal move cannot be observed. Replay "taken" therefore misses kills on the fatal frame; the actual-kill attribution above is the reliable "taken" measure. The untaken replay windows are not inflated by this: an opponent that actually died has no replay hit.
- **Scope.** One hardware platform (EPYC 9654) and Tier-0 only. Nothing here is gate evidence.
