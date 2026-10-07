# FRP-v5-S2 addendum P1: Phase R on RunPod CPU pods (pre-registered before any pod code)

**Status.** Written and committed on branch `frp-v5s2-phaser-rp` (from `sight-widen`
`d143212`, the ratified S2 run commit) **before any pod code** for this study (git log shows the
order). When it is committed (2026-10-07): S2 training is still running at `d143212` in its
detached run worktree (13 of 16 runs finished at 22:13 UTC, chain expected to finish ~23:30
UTC); no Phase R
episode has been played on any platform; no pod has been created and no money has been spent for
FRP-v5-S2. This addendum is the "pod addendum" README D7 and the `mac_platform` acknowledgement
require; it changes neither the decision rule nor how a record is produced. It reuses FRP-v5-H's
pod path (`research/pod_phaser/`, branch `frp-v5h-phaser-rp` at P'' = `0db78ba`: addendum P1 and
errata E1-E4 of `research/frp_v5h_20261008/governance/P1_phase_r_pods_addendum.md`) with an S2
profile; everything below that is not marked "S2" is that path's rule unchanged.

**Approval.** User, in chat, 2026-10-07: pods approved for FRP-v5-S's Phase R, including the
checkpoint uploads to the private network volume `9ybxzl88ve` (`rpf-sls-eu-ro-1`, EU-RO-1).
FRP-v5-S2 superseded FRP-v5-S (user decision 2026-10-07, "Fresh version, same rule"); the
research loop owner applies that approval to S2 (same protocol, same uploads class: the 16
trained Phase R heroes). **Pending user confirmations** (the owner asks; recorded below as an
erratum when answered): (a) the >= 4x waiver (section 6), (b) the S2 lane of section 7.

## 1. What does not change (mechanically checked, fail closed)

* **Decision and analysis code byte-identical to `d143212`.** Phase R runs at one commit `P` of
  this branch. `git diff --name-only d143212 P` must be a subset of: `research/pod_phaser/*`,
  `tests/test_pod_phaser*.py`, `research/frp_v5s2_20261009/governance/*.md` (this file, the
  decisions log), `research/runpod_fanout/checkpoint_allowlist.json` (the upload pins),
  `research/runpod_fanout/fanout_policy.json` and `tests/test_runpod_fanout.py` (the account's
  $100 project cap the user approved for FRP-v5-H on 2026-10-07, carried over byte-identical from
  `0db78ba` so every runner reads one cap). In particular `research/frp_v5s2_20261009/*.py`, its
  `README.md` (with the pinned decision-rule block), `configs/`, `src/`,
  `research/apex_safety_20260926/` and every other file of `research/runpod_fanout/` are
  identical. `common.package_hashes()` at `P` must equal the `package` recorded in `d143212`'s
  ratification. The runner checks both before every launch (`codeid`) and a test pins them. No
  file is ever added under `research/frp_v5s2_20261009/pods/`.
* **Evaluation semantics identical.** A Phase R shard is the study's own entry point, unchanged:
  `python -m research.frp_v5s2_20261009.evaluate run --tiers 1 --shards 96 --shard K --out
  <phaseR>/run-v1/shard-K[.recovery-N] --deadline-utc D` (SIMD, row-wise vector61 with S's per-row
  sight columns, v8(8) on every hero, strict balanced rosters of 61-D opponents, nested H10000
  with the exact H5000 prefix, direct-H5000 controls; every shard asserts S cells resolve to 67-D
  and C / incumbent / champion to 61-D checkpoints, and refuses unless the recorded horizon
  switch is the ratified one). The decision is the study's own `evaluate merge --run-root
  <phaseR>/run-v1`, run on the Mac at `P`. The tier-1 plan digest stays
  `0eed3852e963349dd4b9dce8b2041f7d77fdebc48e0a3559241a475b8a625c86` (354 tier-1 units of the
  full plan; pinned by the study's test and by the S2 profile, checked before every launch).
* **The decision rule, its 8-seed mapping, the validity conditions (fidelity verdict, horizon
  switch record OFF `no FRP-v5-H decision at launch`, every run ok)** are untouched.

## 2. Commit and ratification

* `P` = the commit of this branch after the 16 trained checkpoints are pinned on the upload
  allow-list (the pin commit). The research loop owner ratifies `P` with the study's own
  `ratify write` (filter `route`, the same eight acknowledgements; the horizon switch record is
  the one already ratified at `d143212`) and a `--note` that names this addendum and its sha256
  at `P`. The runner refuses unless the ratification of `P` exists, re-verifies (the study's
  `load_ratification`, switch included) and its note carries this file's sha256.
* Nothing trains at `P`. Training and fidelity evidence stays at `d143212`; section 1's byte
  identity is what lets Phase R at `P` read the `d143212`-trained checkpoints. Every Phase R shard
  (pods, and any Mac completion) runs at `P` under that one ratification.
* **README A1 (bitwise warm start on another machine), S2 reading.** A1 asks a different machine
  to re-run step 0's bitwise check and F1s "before it may train or evaluate S". Nothing trains on
  pods, and the warm-start equality (S step 0 == C step 0) is a property of the Mac-trained
  history, already established at `d143212`. What a pod must show before it evaluates S is that
  it computes S's Phase R episodes exactly as the Mac does; section 5's identity check shows that
  directly and more strongly (three of its six units are S@60000 nested H10000 units, one per
  mix, digested over the full episode record, plus their controls). The owner accepts this
  reading at ratification of `P`; a pod CPU model the identity check did not verify is refused.

## 3. Shards, pods, per-world rule

* **Tier 1 only.** Tier 2 (S@30000 / C@30000) is not run; the 30k marks are not uploaded.
* **96 shards** = the 96 tier-1 world groups (seed x mix x 8-world batch), one group per shard
  (`evaluate.shard_units(tier 1, 96)`); every paired episode of a world, its controls included,
  runs in one shard, on one machine and one CPU model (the study's merge checks
  `per_world_platform`). Shard cost 240k-340k frame-worlds (3-4 nested 8-world H10000 units +
  3-4 direct-H5000 controls; a quarter to a third of it S@60000's).
* **Blocks** (P1 E3 packing): the 24 aligned 4-shard blocks `phaser-<4j>-<4j+3>`, launched by
  name, 8 vCPU preferred and 16 accepted, one shard per 2-vCPU slot, cpu3c preferred, cpu5c up to
  $0.04 per vCPU-hour, SECURE, EU-RO-1, the private volume mounted.
* **Pod life (S2: per-hero speed classes).** A block's max runtime replays the study's own shard
  stop rule (a unit starts only if >= max(its cloud budget, 2 x the slowest unit so far) is left)
  for every shard of the block from a 15-min setup allowance, each unit taking `cost x s(unit) x
  1.25 (contention) x 1.29 (tail)`, + the 10-min soft margin, rounded up to 5 min (the shard's
  `--deadline-utc` = create + max runtime - 10 min). S2 sizes the 67-D hero's units separately,
  because the sight inputs cost hero-only CPU (README: ~+20 s per H10000 episode on the Mac):
  * `s(unit)` for incumbent / C / champion units = `s_base` = max(the PASS verdict's slowest pod
    nested non-S unit, **0.052 s/fw**, FRP-v5-H's slow-host floor, P1 E4);
  * `s(unit)` for S@60000 units = `s_S` = max(the verdict's slowest pod nested S unit, 0.052 x
    `r_S`), where `r_S` = max(1, mean pod S-unit rate / mean pod non-S-unit rate) measured on the
    S2 identity pod (one host, one time: a host-independent ratio).
  * **Cap 14 h** (FRP-v5-H: 12 h). At the floor and `r_S` 1.3 / 1.45 / 1.6 the largest block is
    ~11.9 / ~12.8 / ~13.7 h; above 14 h a block is a recorded refusal (its shards go to section 4's
    Mac fallback). Pods still self-delete ~15 min after their shards end, so a fast host costs a
    fraction of its reservation.
* **Speed probe (P1 E4, unchanged).** Every pod runs the fixed host-speed probe at setup; the
  reference is the S2 identity pod's own probe at `P` (no reference = no Phase R launch); a Phase
  R pod whose probe takes > **3x** the reference, or fails, is refused before the runner's `/go`
  (no task can start; attempt not spent, recorded `cpu_rejected`).
* **Runner "go" and CPU models (P1 E2/E3, unchanged).** Phase R agents start no task before the
  runner's authenticated `/go`, sent only after the CPU-model check (models the identity pod ran
  on) and the speed probe passed.
* **Recovery (completeness only; outcomes never looked at).** A launched shard without a
  complete attempt reruns whole and fresh as `shard-K.recovery-N` on a pod (at most 2 pod attempts
  per shard), then on the Mac at `P` (whole shard, fresh attempt dir, 1 shared slot, AC / lid /
  thermal guard). The merge takes each shard's first complete attempt (`complete_shard_attempt`).

## 4. Order of operations and fallback

1. After S2 training ends: pin the 16 checkpoints S@60000 and C@60000 x seeds 40-47 (refuses
   unless every run is `ok`, trained at `d143212` under its ratification and under the recorded
   switch, `verify_run` passes again under that switch, and each mark re-hashes to `result.json`);
   commit `P`.
2. The owner ratifies `P` (section 2).
3. Lane baseline (account balance) recorded, **then** seeding of `P` and the 16 checkpoints.
4. Identity check (section 5): pod half and Mac half, then the comparison.
5. The launch rule (section 6), recorded create-only at every block launch.
6. Phase R blocks, pulls, recoveries, Mac completion if needed, the study's merge at `P`.

If the identity check does not PASS, **no Phase R shard runs on a pod**: Phase R runs on the Mac
exactly as the README plans (3 shards x 1 slot, in the ratified `d143212` run worktree, after
FRP-v5-H's Mac use, D7). Once a Phase R block has launched on a pod, tier 1 uses the 96-shard
split for good: shards that never get a pod (money stop, refused blocks) or exhaust their pod
attempts run on the Mac at `P` from that same split (one world group per machine).

## 5. Mac <-> pod identity check (before any Phase R shard)

* **Sample** (fixed here). Worlds `W` = `dev_screen.screen_seeds(8, "apex-frp-v5s2-fidelity-v1",
  "pod-identity-s2p1")` = `[1371494547, 2849680211, 1737851225, 1628800207, 1255805667,
  3076494142, 2197951544, 1672616710]`, disjoint from every bank of S2's namespace report (eight
  eval banks, `fidelity/f1`, `fidelity/f4`), from its training exclusion file, and (checked when
  this was written) from every bank and exclusion file of FRP-v2/v3/v4/v5-H/v5-S; the code
  re-checks S2's, fail closed. Rosters `common.design_rows(W)`. Six nested units (8 worlds,
  H10000 with the exact H5000 prefix) through `evaluate.run_unit` with exactly a shard's
  settings: (incumbent, frozen), (S@60000 seed 40, frozen), (S@60000 seed 40, scripted),
  (S@60000 seed 40, mixed), (C@60000 seed 40, scripted), (champion reference, mixed); plus six
  direct-H5000 controls (each unit's hero and mix on `W[0]`). 54 episodes per side. No decision
  world is played.
* **Sides, blinding, verdict:** FRP-v5-H P1 section 5 + E3 item 2 unchanged (one identity pod,
  16 vCPU, life 2.5 h; the Mac half at `P` on 3 shared slots under the AC / lid / thermal guard;
  a random 32-byte key, HMAC-SHA256 digests of each episode with every `seconds` key removed,
  per-field HMACs, per-unit walls; PASS iff all 54 episodes are present on both sides and every
  digest is equal; create-only, once per `P`; the Mac key is deleted after the verdict). The S2
  verdict also records, per side, the slowest and mean rate of the S units and of the other
  nested units (section 3's sizing inputs).

## 6. The launch rule (README D7's >= 4x rule), recorded at every block launch

* **Recorded with every input, create-only** (`pods/rule4x/`): `s_mac`, `s_pod` (identity
  halves), the Mac projection (3 shards x 1 slot), the pod projection (seeding + 15-min stock
  wait + setup + waves x slowest shard x `s_pod` x 1.25 x 1.29 + 5 min; S2: waves = the number of
  waves the money headroom implies), the speed-up, stock, the block's sized runtime, every
  headroom and the projections below.
* **PASS iff:** stock now; the block fits its sized window (section 3) under the study's own stop
  rule; **this block's worst-case reservation fits min(lane headroom, project cap - spent -
  reserved, balance - $5 floor - reserved)** (S2: waves allowed; FRP-v5-H required one wave);
  **the stop margin**: attributed drop + the live pods' expected remaining spend + this block's
  expected life (15-min setup + its slowest shard at the verdict's mean pod speeds, per class,
  floored as in section 3, x 1.25, + the 15-min done grace) <= the $30 hard stop - $2; and the
  >= 4x speed-up.
* **>= 4x waiver: PENDING user confirmation.** The user waived the 4x speed-up for FRP-v5-H's
  Phase R (2026-10-07, option A). The owner asks the user whether the same waiver applies to
  S2. Until a confirmation is recorded as an erratum here (with the `rule4x` waiver entry added in
  the same commit, before the pin commit `P`), the speed-up is enforced at every block launch.

## 7. Money (S2 lane `V5S2`: $40 reservations, $30 balance-drop hard stop)

* **Lane `V5S2`**, ledger `<S2 artifacts>/pods/ledger.json`: cap **$40** of worst-case
  reservations (rate x (max runtime + 5 min delete grace + 1 min) x 1.02) and a separate
  **$30 balance-delta hard stop**: the drop attributed to S2 = (baseline - balance) - (a lower
  bound on what pods of FRP-v4 (`frp4-`) and FRP-v5-H (`frp5h-`) runs accrued since the baseline,
  P1 E2's rules); seeding and anything unattributed count as S2's. Above $30: every V5S2 pod gets
  its stop flag and is deleted, the lane stops, nothing launches until the owner records a
  review. The baseline is mandatory and precedes seeding; a top-up locks launches until a
  rebaseline. Every pod self-deletes (epoch = max runtime + 5 min; done grace; 45 min without
  runner contact), has a detached watchdog and is deleted by the runner after its pull. No
  serverless fallback. Pods run only while the Mac is attended, on AC, lid open (`caffeinate`).
* **Account headroom (stated, not assumed).** Project cap $100 (`fanout_policy.json`) - spent
  $36.98 (shared ledger, 2026-10-07, no live pod) = **$63.02**. FRP-v5-H's live `V5H` lane may
  still reserve up to $59.10 ($60 - $0.90 settled). **Both lanes do not fit at once:** while
  FRP-v5-H holds its reservations S2 has at most ~$3.9 of project headroom (one identity pod at
  most). S2's $40 fits only once FRP-v5-H's spent + reserved is <= $23.02; its pods self-delete
  when done, so this is expected after FRP-v5-H's Phase R pods finish if they settle near its
  fast-host cost. The shared ledger enforces the project cap and the $5 floor at every create
  regardless (fail closed: a launch that does not fit is refused, nothing is created).
* **Cross-study attribution (S2 guard).** FRP-v5-H's lane subtracts only `frp4-` runs, so any
  S2 spend while a V5H pod is live counts toward FRP-v5-H's $40 stop and could delete its pods
  mid-wave (losing their attempt). S2 therefore launches no identity or Phase R pod while any pod
  named `rpf-frp5h-*` is listed (`GET /pods`; a failed listing refuses). FRP-v5-H's owner, in
  turn, should not launch V5H pods while S2 pods are live (FRP-v5-H's code is not changed here;
  this is disclosed to it). FRP-v4's ledger attributes unexplained drops to itself as P1 section
  7 disclosed (its owner avoids overlap).
* **Expected** (24 blocks on 8 vCPU at $0.24/h, + identity pod <= $1.3 + seeding ~$0.2): a host
  as fast as FRP-v5-H's P' identity pod (~0.008 s/fw) ~$9-10 total; hosts at the 3x probe limit
  ~$19-20; every host at the 0.052 floor ~$40, which the stop margin does not allow: launches
  stop at ~$28 projected and the remaining shards complete on the Mac (section 4). Worst-case
  reservations of all 24 blocks at the floor are ~$59-69 (> $40), hence several waves: a block
  launches when its reservation fits, as earlier pods settle.

## 8. Uploads (the allow-list; nothing else leaves the Mac)

* **Code:** `git archive` of `P` (tracked files only).
* **Checkpoints:** the 16 trained marks S@60000 (67-D) and C@60000 (61-D), seeds 40-47, each
  pinned by sha256 from its run's `result.json` after the re-verification of section 4 step 1.
  Already on the volume and allow-listed: champion A5, the three pool opponents, frp3-s12 (the
  incumbent, read in place from `saved_snakes`). The 30k marks, step 0 and E0 samples are not
  uploaded.
* **Governance JSON** (sha-pinned, create-only on the volume): the ratification of `P`,
  `namespaces/namespace_report.json` and `training_exclusions.json`, the 16 runs' `result.json`
  chains, the horizon switch record `switch/horizon_switch.json` (OFF, no referenced summary;
  shards and `load_ratification` re-verify it), and the identity key (identity pod only; deleted
  from the volume when its tasks finish, never pulled back).
* No secrets, no other artifacts. Outputs come back create-only and sha-verified; outputs of a
  task that did not end ok go to `pods/<pod>/quarantine/`, never the study tree.

## Erratum E1 (during the build, before any pod, seeding, ratification of `P` or Phase R episode)

Section 7's "Expected" figures, recomputed with the built code (`stages.phaser_runtime_seconds`,
`rule4x.projected_block_seconds`; 24 blocks on 8 vCPU at $0.24/h): worst-case reservations of all
24 blocks at the floor are **$48.9 / $58.7 / $63.8 / $68.7** for `r_S` 1.0 / 1.3 / 1.45 / 1.6
(largest block 10.3 / 11.9 / 12.8 / 13.7 h, so `r_S` above ~1.65 makes the largest blocks
recorded refusals); a single block's worst case is $2.5-3.4. The **expected** spend of all 24
blocks is ~$8 at FRP-v5-H's fast P' host speed (~0.008 s/fw, `r_S` 1.45), ~$17 at the 3x
probe limit, and **$30-35 if every host ran at the 0.052 floor** (not ~$40 as written above);
with the identity pod (<= $1.27 reserved) and seeding (~$0.2), the floor case still exceeds
the $30 stop - $2 margin, so section 7's consequence stands: launches stop at ~$28 projected and
the remaining shards complete on the Mac. Implemented as written otherwise (the stop margin counts
the attributed drop, every live pod's expected remaining life and this block's; FRP-v5-H's
one-wave check is off for S2; the overlap guard lists `GET /pods` at every identity / Phase R
launch, fetch pods exempt).

## Erratum E2 (user decision, 2026-10-07, in chat; before the pin commit `P`, any pod or episode)

**User decision:** FRP-v5-S2's Phase R on pods is **approved** with lane `V5S2` **cap $40**
(worst-case reservations) and the **$30 balance-drop hard stop** (section 7, as written), and the
**>= 4x speed-up rule is waived** for S2's Phase R, as for FRP-v5-H. Both "pending user
confirmation" items of this addendum (sections 6 and 7) are thereby resolved. In code:
`rule4x.SPEEDUP_WAIVERS` gains the S2 entry (the speed-up and per-slot speeds are still computed
and recorded at every block launch; stock, the window fit, the headroom and the $30 stop margin
still gate every launch). The overlap guard stays: S2's identity and Phase R pods launch only
after FRP-v5-H's `rpf-frp5h-*` pods are gone. Nothing else changes.

## Erratum E3 (2026-10-07; before the pin commit `P`, any S2 pod or episode)

**What happened (FRP-v5-H, not S2).** FRP-v5-H's Phase R wave failed because the shared network
volume `9ybxzl88ve` (10 GB) filled up: every Phase R shard snapshots its checkpoints (~7 MB each,
6-8 per shard, ~50 MB) onto the volume at start, on top of older studies' files.

**User decision** (chat, 2026-10-07): resize the volume 10 -> 30 GB (~+$1.40/month) for S2's
Phase R pods. Done by the owner (`PATCH /networkvolumes/9ybxzl88ve {"size": 30}`, increase-only
per the API; no pod attached was required; `GET` now reports size 30, EU-RO-1 unchanged).

**Volume free-space gate (code, in `P`).** Every pod agent reports the volume's free bytes in its
`/health` (`shutil.disk_usage` of the volume root; also logged at the pod's first health). A
Phase R pod gets the runner's `/go` only if free >= its block's shards x 128 MiB + 1 GiB
(`profile.volume_shard_bytes`, ~2.5x the measured ~50 MB per shard, + margin; 1.5 GiB for a
4-shard block); otherwise it is deleted before any task starts and its attempt is not spent
(recorded `cpu_rejected`, reason `volume free ...`), exactly like the speed-probe refusal. A
shortfall stops the wave cheaply; the owner frees space or reports to the user. FRP-v5-H's
profile has no gate (unchanged behaviour). Nothing else changes.

*E3 review (read-only, GO):* the gate is per pod, so pods passing it at the same moment could jointly
overrun the volume. Disclosed rather than coded: all 96 shards' snapshots total ~5 GB (96 x ~50
MB) against the 30 GB volume, so this only matters if other files fill it; a pod whose volume
reads as unreadable (`None`) is refused (fail closed).

## Erratum E3 revision (2026-10-07 23:40 UTC; before any S2 Phase R or identity pod; supersedes `P` = `fd233ee`)

**Finding.** The first seed attempt at `fd233ee` (aborted on the known transient 404, ~$0.003)
showed the volume's `statfs` reporting ~662 TB free: a network volume's statfs shows the backing
store, not its 30 GB quota, so E3's gate as built would always pass. `fd233ee` was pinned and
ratified but nothing ran on it beyond 4 minutes of the identity Mac half (stopped by the owner;
no digest written, its key is discarded); it is superseded.

**Fix (in the new `P`).** The pod agent counts the bytes of every regular file on the volume at
setup (`volume_used_bytes`, symlinks not followed, <= 300 s; recorded in `/health` as
`setup.steps.volume_usage`), and the runner takes free = min(statfs free, `volume_quota_bytes`
30 x 10^9 - used); a missing count refuses the pod before `/go` (fail closed, attempt not spent).
The rule (need = shards x 128 MiB + 1 GiB) is unchanged. `tests/test_runpod_fanout.py` gains
the S2 pins' clause (the pin commit had made its allow-list test fail). The new `P` is HEAD of
this branch after this commit (the allow-list pins are already committed); it is ratified
afresh and gets its own identity check.

*E3 revision review (read-only, GO-with-fixes; fixes applied):* the walk raises on an unlistable
directory (no silent under-count) and checks its budget per file; only plans of a quota-bound
profile (`count_volume`, S2) count the volume, so FRP-v5-H's setup is unchanged. Disclosed: the
count is taken once at setup and each pod checks only its own shards, so concurrent writes by
other pods are not counted; all 96 shards' snapshots total ~5 GB against the 30 GB quota.
