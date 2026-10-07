# FRP-v5-H addendum P1: Phase R on RunPod CPU pods (pre-registered before any pod code)

**Status.** Written and committed on branch `frp-v5h-phaser-rp` (from `frp-v5h` `fdb26fa`)
**before any pod code** for this study (git log shows the order). When it is committed: all 16
training runs are `ok` at the ratified commit `9bb2e11` (chain finished 2026-10-07 05:05 PT); no
Phase R episode has been played on any platform; no pod has been created and no money has been
spent for FRP-v5-H. This addendum is the "pod addendum" that README O3 and the `mac_platform`
acknowledgement require; it changes neither the decision rule nor how a record is produced.

**Approval.** User, in chat, 2026-10-07: run FRP-v5-H's Phase R on RunPod cheap CPU pods and
upload the trained checkpoints to the private network volume `9ybxzl88ve` (`rpf-sls-eu-ro-1`,
EU-RO-1); about $6-8; within the project cap (`research/runpod_fanout/fanout_policy.json`,
`project_cap_usd` 77.47); FRP-v4's live lanes (R4 $14, B4 $8) still bind.

## 1. What does not change (mechanically checked, fail closed)

* **Decision and analysis code byte-identical to `9bb2e11`.** Phase R runs at one commit `P` of
  this branch. `git diff --name-only 9bb2e11 P` must be a subset of:
  `research/pod_phaser/**`, `tests/test_pod_phaser*.py`,
  `research/frp_v5h_20261008/governance/**` (this file, the decisions log),
  `research/runpod_fanout/checkpoint_allowlist.json` (the upload pins), and
  `docs/research/e0_sight_premise_result_2026-10-07.md` (already on `frp-v5h` after `9bb2e11`).
  In particular `research/frp_v5h_20261008/*.py`, its `README.md` (with the pinned decision-rule
  block) and `configs/`, `src/`, `configs/`, `research/apex_safety_20260926/` and every other
  file of `research/runpod_fanout/` are identical. In addition `common.package_hashes()` at `P`
  must equal the `package` recorded in `9bb2e11`'s ratification. The runner checks both before
  every launch and a test pins them. No file is ever added under
  `research/frp_v5h_20261008/pods/` (it is part of the package hash).
* **Evaluation semantics identical.** A Phase R shard is the study's own entry point, unchanged:
  `python -m research.frp_v5h_20261008.evaluate run --tiers 1 --shards 96 --shard K --out
  <phaseR>/run-v1/shard-K[.recovery-N] --deadline-utc D` (SIMD, row-wise vector61, v8(8) on every
  hero, strict balanced rosters, nested H10000 with the exact H5000 prefix, direct-H5000
  controls). The decision is the study's own `evaluate merge --run-root <phaseR>/run-v1`, run on
  the Mac at `P`. The plan digest stays `6704b0b8...afc4`.
* **The decision rule, its 8-seed mapping and the operational definitions** are untouched.

## 2. Commit and ratification

* `P` = the commit of this branch after the 16 trained checkpoints are pinned on the upload
  allow-list (the pin commit). The research loop owner ratifies `P` with the study's own
  `ratify write` (filter `route`, the same seven acknowledgements) and a `--note` that names this
  addendum and its sha256: that is "a pod addendum is ratified" (`mac_platform`). The runner
  refuses unless the ratification of `P` exists, re-verifies, and its note carries this file's
  sha256.
* Nothing trains at `P`. Training and fidelity evidence stays at `9bb2e11`; section 1's byte
  identity is what lets Phase R at `P` read the `9bb2e11`-trained checkpoints.
* Every Phase R shard (pods, and any Mac completion below) runs at `P` under that one
  ratification (the merge's provenance check requires one commit and ratification).

## 3. Shards, pods, per-world rule

* **Tier 1 only** (the decision tier). Tier 2 (H5@30000 / C@30000, descriptive, optional in the
  README) is not run; the 30k marks are not uploaded.
* **96 shards** = the 96 tier-1 world groups (seed x mix x 8-world batch), one group per shard
  (`evaluate.shard_units(tier 1, 96)`): every paired episode of a world, its controls included,
  runs in one shard, i.e. on one pod and one CPU model (the per-world rule; the study's merge
  checks `per_world_platform` and returns INVALID_ANALYSIS otherwise). Shard cost: 240k-340k
  frame-worlds (3-4 nested 8-world H10000 units + 3-4 direct-H5000 controls).
* **Blocks** (FRP-v4's layout): aligned blocks of 4 / 8 / 16 shards on 8 / 16 / 32 vCPU pods, one
  shard per 2-vCPU slot, every shard of a block started at once (one wave). cpu3c preferred,
  cpu5c accepted up to $0.04 per vCPU-hour, SECURE cloud, EU-RO-1, the private volume mounted.
* **Pod life.** Phase R pod max runtime 1.5 h; a shard's `--deadline-utc` is pod create + 70
  min (the shard stops between units after it; an incomplete shard reruns whole). Identity pod
  max runtime 1.25 h.
* **Recovery (completeness only; outcomes are never looked at).** A launched shard without a
  complete attempt is rerun whole and fresh as `shard-K.recovery-N` on a pod (at most 2 pod
  attempts per shard). A shard still without a complete attempt after that may be completed on
  the Mac at `P` (whole shard, fresh attempt dir, 1 shared slot, AC/lid/thermal guard; still one
  world group on one machine). The merge takes each shard's first complete attempt by number
  (`evaluate.complete_shard_attempt`, unchanged).

## 4. Order of operations and fallback

1. Pin the 16 checkpoints (refuses unless every run is `ok`, trained at `9bb2e11` under its
   ratification, `verify_run` passes again, and each mark re-hashes to `result.json`); commit `P`.
2. The owner ratifies `P` (section 2).
3. Lane baseline (account balance) recorded, **then** seeding of `P` and the 16 checkpoints on
   the volume (so seeding counts against the lane).
4. Identity check (section 5): pod half and Mac half, then the comparison.
5. 4x rule (section 6), recorded create-only, re-checked at every block launch.
6. Phase R blocks (section 3), pulls, Mac completion if needed, the study's merge at `P`.

If the identity check does not PASS, or the 4x rule fails at the first block launch, **no Phase
R shard runs on a pod**: Phase R runs on the Mac exactly as the README plans (3 shards x 1 slot,
in the ratified `9bb2e11` checkout). Once a Phase R block has launched on a pod, the platform is
pods (+ the Mac completion of section 3) for the rest of tier 1.

## 5. Mac <-> pod identity check (before any Phase R shard)

* **Sample** (fixed here). Worlds `W` = `dev_screen.screen_seeds(8, "apex-frp-v5h-fidelity-v1",
  "pod-identity-p1")` = `[1237063076, 2934559127, 698998416, 4048427646, 4077167951, 3027228800,
  3644956996, 3927279454]`, checked disjoint from every bank of the namespace report (the eight
  eval banks, `fidelity/f1`, `fidelity/f4`) and from the training exclusion file (both verified
  when this addendum was written; the code re-checks, fail closed). Rosters:
  `common.design_rows(W)`. Six nested units (8 worlds, H10000 with the exact H5000 prefix), each
  through `evaluate.run_unit` with exactly a shard's settings (profile digests checked, 2 torch
  threads, v8(8), row-wise vector61, checkpoints snapshotted by sha256):
  (incumbent, frozen), (incumbent, scripted), (H5@60000 seed 30, mixed),
  (H5@60000 seed 30, frozen), (C@60000 seed 30, scripted), (champion reference, mixed); plus six
  direct-H5000 controls (each unit's hero and mix on `W[0]`). 54 episodes per side. No decision
  world is played.
* **Pod side.** One identity pod, one task per unit (+ its control), at `P`.
  **Mac side.** The same 12 runs on the Mac at `P` (a clean checkout of this branch), 3 shared
  slots, AC power + lid + thermal guard fail closed, only when the Mac is otherwise free.
* **Blinded comparison (salted digests).** A random 32-byte key `K` is generated once on the Mac
  (create-only) and travels to the identity pod as a declared, sha-pinned JSON. Each side keeps,
  per episode, only HMAC-SHA256 under `K` of the entry's canonical JSON with every key that
  contains `seconds` removed (wall timings, at any depth), plus one HMAC per top-level field (for
  diagnosis), and per-unit wall seconds (for section 6). No record and no metric is kept or shown.
* **Verdict** (create-only, once per `P`). PASS iff all 54 episodes are present on both sides and
  every digest is equal. Anything else is FAIL. After the verdict the Mac copy of `K` is deleted
  (its sha256 is kept). A pod half that produced no digest (setup failed, pod lost) may be run
  again before a verdict exists; a completed comparison is never re-run.

## 6. The >= 4x rule (README O3), recorded at launch

* **Mac projection** (README platform: tier 1 on 3 shards x 1 slot):
  `max_k cost(evaluate.shard_units(tier 1, 3)[k]) x s_mac`, with `s_mac` = (sum of the Mac
  identity unit walls) / (sum of their horizon x worlds), measured on the same units as `s_pod`.
* **Pod projection, end to end:** seeding wall (from the seed run's receipt; 10 min if unknown)
  + 15 min stock-wait allowance + setup (the identity pod's first health -> setup ready, at least
  10 min) + waves x (max shard cost x `s_pod` x 1.29) + 5 min pull and teardown. `s_pod` = the
  pod identity unit walls / their frame-worlds; 1.29 is FRP-v3's measured one-wave tail factor.
  waves = 1 if the lane's headroom covers the worst-case reservations of every block still to
  launch at the current stocked rate, else 2. No stock now for the block's size: no PASS now.
* **PASS** iff `4 x pod wall <= Mac wall` AND the projected slowest shard (`max shard cost x
  s_pod x 1.29`) + setup fits the 70-min shard window. Each check is written create-only with
  every input (`pods/rule4x/`); a block launch needs a PASS computed at that launch.

## 7. Money (hard stop $10 for FRP-v5-H Phase R pods)

* **Lane `V5H`, cap $10**, ledger `<study>/pods/ledger.json`. Baseline = the account balance when
  `podrun baseline --confirm` runs (before seeding). The **balance-delta hard stop**: the drop
  attributed to this lane = (baseline - balance) - (what pods of OTHER studies' runs accrued since
  the baseline, read from the account-level shared ledger; only runs whose job id carries another
  study's prefix, e.g. `frp4-`, are subtracted; seeding and anything unattributed count as this
  lane's). When it exceeds $10: every V5H pod gets its stop flag and is deleted, the lane is
  stopped, nothing launches until the owner records a review.
* **Before every create** (under the ledger lock): settled + live worst-case reservations + the new
  pod's (rate x (max runtime + 5 min delete grace + 1 min) x 1.02) <= $10, and attributed drop +
  remaining live reservations + new <= $10; a balance above baseline minus accounted spend + $1
  (a top-up) locks launches until a rebaseline. The account ledger's project cap and $5 floor
  still apply. Every pod self-deletes (epoch = max runtime + 5 min; done grace; 45 min without
  runner contact), has a detached watchdog and is deleted by the runner after its pull; a pod
  whose agent cannot self-delete is deleted at once. No serverless fallback.
* **Expected** about $5-7: 96 shards x 2 vCPU x ~0.7 h x $0.03 + per-pod setup, the identity pod
  (~$0.3) and seeding (~$0.2).
* **Cross-study disclosure.** FRP-v4's lane ledger attributes any balance drop its other lane
  does not explain to itself, so V5H spend can trip FRP-v4's R4/B4 balance stops while both
  run (fail-safe direction: FRP-v4 pods stop). FRP-v4's code is not changed here; its owner
  avoids overlap or rebaselines with a note recording V5H's spend.

## 8. Uploads (the allow-list; nothing else leaves the Mac)

* **Code:** `git archive` of `P` (tracked files only).
* **Checkpoints:** the 16 trained marks H5@60000 and C@60000, seeds 30-37, each pinned by sha256
  from its run's `result.json` after the re-verification of section 4 step 1 (the 30k marks are
  not uploaded). Already on the volume and allow-listed: champion A5, the three pool opponents,
  frp3-s12 (the incumbent).
* **Governance JSON** (sha-pinned, written create-only on the volume): the ratification of `P`,
  `namespaces-r2/namespace_report.json` and `training_exclusions.json`, the 16 runs'
  `result.json` (hero resolution reads them), and the identity key `K` (identity pod only).
* No secrets, no other artifacts. Outputs come back create-only and sha-verified to the Mac study
  tree; outputs of a task that did not end ok go to `pods/<pod>/quarantine/`, never the study
  tree.

## 9. Reuse (FRP-v5-S)

The pod path is a generic package, `research/pod_phaser/` (a fork of FRP-v4's `pods/` runner,
parameterised by a study profile). FRP-v5-S reuses it with a thin addendum of its own: a profile
(study id, module, `FRP_V5S_` env prefix, lane and cap, training commit, allowed-diff set,
identity heroes, its extra governance JSON such as the horizon-switch record), its own identity
check and 4x record, its ratification and the user's upload approval.

## Erratum E1 (during the build, before any pod, seeding or Phase R episode)

* **Shard window: create + 80 min (was 70).** The study's own shard loop (unchanged) starts a
  nested unit on a pod only if at least max(1500 s, 2 x the slowest unit so far) is left before
  `--deadline-utc`; replayed on the 96 shards, a 70-min window makes a 4-unit shard stop before
  its last unit once a pod slot is ~2x slower than the Mac, so it would rerun whole. The soft
  deadline and `--deadline-utc` are therefore pod create + max runtime - **10** min (1.5 h max
  runtime unchanged, so every reservation and the $10 cap are unchanged). The kill-at-hard-
  deadline margin is 10 min.
* **Section 6's window condition is that replay**: PASS needs every one of the 96 shards to
  reach its last unit inside the window when each unit takes its frame-worlds x `s_pod` x 1.29,
  starting `setup` into the window (`rule4x.shard_fit`), instead of "slowest shard + setup <=
  window".

## Erratum E2 (after the independent review, GO-with-fixes; before any pod, seeding or episode)

* **Other studies' spend is subtracted only as a lower bound** (section 7): only shared-ledger
  rows bound to a pod id; a deleted row at its recorded cost pro rata; a live row only while its
  pod is in the current `GET /pods` listing. A dead runner's stale row can no longer delay V5H's
  balance stop.
* **The baseline is mandatory and precedes seeding:** every reservation is refused without a
  baseline (none is set implicitly), and every launch is refused when a seed run of `P` started
  before the baseline. A rebaseline is refused unless a top-up is detected.
* **The identity key does not outlive its pod half:** the identity pod deletes its volume copy
  once its tasks finished, and pulls of the study's `pods/` tree exclude `pods/identity/`.
* **CPU models:** a Phase R pod whose CPU model is not one the identity pod ran on is deleted at
  its first health, before any task starts (the identity check vouches only for verified models).
* **Contention:** the identity pod runs 6 tasks on >= 8 slots, Phase R pods run every slot; the
  4x rule multiplies `s_pod` by a pre-declared 1.25 (in the shard-window replay and the pod wall).
* **Allowed diff:** only `*.md` under the study's `governance/`.
* **Disclosed (not fixable here):** pod self-delete with the pod-scoped key is unverified live;
  the Mac runner, its watchdog and the account ledger horizon are the other backstops, so Phase
  R pods run only while the Mac is attended, on AC, lid open (`caffeinate`). With the $10 cap
  six 32-vCPU blocks barely fit one wave at the cpu3c list price; if the headroom forces two
  waves the 4x rule may fail and Phase R then runs on the Mac (section 4).

## Erratum E3 (after the first identity pod half at P = `d48cd84`; before any Phase R episode)

**What happened (measured, outcomes never looked at).** P = `d48cd84` was pinned, ratified,
baselined (V5H baseline $68.247) and seeded (2 seeder attempts aborted on a transient Cloudflare
404 on `/health` within seconds of ready, see "Known issue"; the 3rd seeded). The identity pod
(cpu3c, 16 vCPU, AMD EPYC 9655P) ran the 6 units in parallel and hit its 1.25 h life: units 2
and 5 finished (nested H10000 walls 3758 s and 3559 s for 80k frame-worlds, i.e. 0.0470 and
0.0445 s per frame-world; the Mac is ~0.015, README: ~20 min per nested unit), units 0, 1, 3
and 4 were killed at 4194 s (slower than 0.052). Only salted digests and walls exist; no
verdict was written for `d48cd84` and none will be (its two pod digests stay preserved under
`pods/identity/d48cd84ee4a8/`). Replayed on the study's own shard stop rule (a unit starts only
if >= max(its cloud budget, 2 x the slowest unit so far) is left), no shard fits P1's 80-min
window at that speed, so P1 as written could only fall back to the Mac (~34 h on 3 slots).

**User decision** (chat, 2026-10-07; option A, "Raise cap, run on pods"): keep Phase R on pods,
~$35, ~6-7 h, with the changes below. A new commit P' of this branch carries them; P' is
ratified again (same seven acknowledgements, a note citing this file's new sha256 and the
decision), re-seeded, and gets its own fresh identity check (a verdict is per commit).

1. **Money.** `research/runpod_fanout/fanout_policy.json` `project_cap_usd` 77.47 -> **100.00**
   (approved note: "user chat 2026-10-07: project cap raised to $100 total for FRP-v5-H Phase R
   pods"; that file and `tests/test_runpod_fanout.py`, which pins the cap, join the allowed
   diff). The **V5H lane cap is $60** (worst-case reservations, section 7's rules unchanged) and
   the **balance-delta hard stop is a separate trip wire at $40** of attributed drop since the
   original baseline (it now stops the lane and deletes its pods at $40, and refuses launches
   past it). The lane ledger keeps its baseline, pods and settled spend; its cap moves up once,
   recorded (`podrun raise-cap --note ... --confirm`; never down). Expected spend ~$25-32 +
   ~$1.3 identity rerun; the account's $5 floor and project cap still apply.
2. **Identity pod life 2.5 h** (was 1.25 h; tasks time out at the same 2.5 h). Same sample,
   units, comparison and PASS rule as section 5. The verdict additionally records each side's
   **slowest nested unit** (seconds per frame-world, the H10000 units only; the small
   direct-H5000 controls are recorded separately as `slowest_entry_...`).
3. **Phase R pod life sized to the measured speed.** A block's max runtime = the study's own
   shard stop rule replayed for every shard of the block with each unit taking
   `cost x s_slowest x 1.25 (contention) x 1.29 (tail)` from a 15-min setup allowance on, + the
   10-min soft margin (the shard's `--deadline-utc` = create + max runtime - 10 min, as E1),
   rounded up to 5 min; more than **12 h** refuses the block. `s_slowest` is the PASS verdict's
   slowest pod nested unit of P'. Units take >= 1.61 x the measured slowest unit, and the stop
   rule's 2 x slowest-unit reserve adds more (the user's ">= 1.5 x margin"). Computed with the
   code at 8 vCPU x $0.03: s_slowest 0.0445 / 0.047 / 0.0525 / 0.060 s/fw -> largest block
   8.8 / 9.3 / 10.3 / 11.75 h, the 24 blocks' worst cases $42.2 / $44.5 / $49.4 / $56.0;
   above ~0.062 a block exceeds 12 h or one wave exceeds the lane, so **no block launches** and
   the owner reports to the user (the Mac fallback of section 4, or a further decision). Pod self-delete
   epoch = max runtime + 5 min, the agent's hard deadline = max runtime, the runner's and
   watchdog's horizons follow (all from the same stage runtime, as before).
4. **Packing and one wave.** The 24 aligned 4-shard blocks `phaser-<4j>-<4j+3>` are launched
   by name (not the meta `launch phaser` picker, which would put 8-shard blocks on 16 vCPU), one
   tmux session each, staggered, as one wave. A 4-shard stage prefers 8 vCPU and accepts 16
   vCPU (the same 4 shards, half the slots idle, twice the rate) within the price ceiling and
   the money checks. The 4x record (section 6) is still written at every block launch with all
   inputs; it now requires: stock; every shard of the block fitting its sized window at
   `s_slowest` (a block over 12 h is a recorded refusal); **one wave**: the worst cases of every
   block still to launch, at their sized runtimes, fit min(lane headroom, project cap - spent -
   reserved, balance - $5 floor - reserved); and **the $40 stop margin**: attributed drop + the
   live pods' expected remaining spend + every block still to launch at its *expected* life
   (15-min setup + its slowest shard at the verdict's average pod speed x 1.25 + the 15-min
   done grace) <= $40 - $2 (a mid-wave trip would delete every pod and spend attempt 1). If
   that refuses at the measured speed, nothing launches and the numbers go to the user. The
   **>= 4x speed-up is waived by the user** for this
   Phase R (projected ~3.3-3.8x on wall time, pods fully parallel vs the Mac's 3 slots ~34 h);
   the speed-up and the per-slot speeds (`s_mac`, `s_pod`, `s_slowest`) are still computed and
   recorded.
5. **Runner "go" and CPU-model refusals.** A Phase R plan carries `await_go`: its agent starts
   no task before the runner's authenticated `POST /go`, which the runner sends only after its
   CPU-model check passed (the governance may already be on the volume from an earlier pod, so
   "setup ready" alone does not hold tasks back). A pod refused at its first health for a model
   the identity check did not verify (E2) is deleted; only if that health shows no go and every
   task unstarted are its shard claims of that attempt released (recorded `cpu_rejected`), so
   the block may be relaunched at the same attempt; otherwise the attempt is spent. A block's
   pod body is refused if its stage runtime differs from the runner's. Recovery otherwise is
   unchanged (attempt 2 on a pod, then the Mac at P').
6. **Unchanged:** decision and analysis code (byte-identical to `9bb2e11`, `codeid`), the
   package hash, the plan digest, tier 1 only, 96 shards = the 96 world groups, the per-world
   rule, the identity sample and blinded comparison, the uploads (no new upload class: the same
   16 marks, re-seeded with the archive of P'), the merge on the Mac at P'.

**Independent review (read-only, GO-with-fixes)** of this erratum's code before any pod at P':
fixes applied (the go gate, the $40 stop-margin check, the min-of-three one-wave headroom, the
recorded >12 h refusal, the single runtime source, this text's packing), tests added.

**Known issue (no code change; `runpod_fanout` stays byte-identical):** in
`research/runpod_fanout/serverless.py` the seeder's `pod.last_ok` starts at 0, so a single
transient proxy error right after `seeder_ready` aborts the seed at once instead of after the
intended 300 s grace (`now - last_ok > 300`). Seeding is idempotent and cheap (~$0.002 per
attempt): a failed seed is simply re-run (a logging-only wrapper that leaves the code
unchanged may be used to see the failing request).

## Erratum E4 (after the identity pod half at P' = `4423a01`; before any Phase R episode)

**Finding: ~10x host-to-host speed variance on one CPU model.** The identity pod half at P'
(cpu3c, 16 vCPU, AMD EPYC 9655P, same setup and runtime as at P) finished all 6 units in
394-658 s: 0.0043-0.0077 s per frame-world (slowest nested unit 0.0077), i.e. ~2x FASTER than
the Mac (~0.015). The identity pod at P (same model, same plan shape, identical setup records)
ran at 0.045-0.052+. No cause is visible in either pod's records; it is host variance (noisy
neighbours / throttling), one slow host in two so far. E3's sizing from P''s slowest unit alone
(blocks 1.6-1.9 h) would kill every block that lands on a slow host. Recorded for RunPod work in
general in `~/.claude/skills/runpod/NOTES.md`.

**Owner decision** (under the user's E3 approvals: $60 lane, $100 cap, $40 stop; the user also
agreed in chat 2026-10-07 to the setup speed test below). A new commit P'' carries:

1. **Sizing floor.** Phase R block runtimes and the $40 stop-margin projection use
   `max(measured, 0.052 s/fw)` (`profile.phaser_speed_floor`, the slow host measured at P):
   sizing at max(the P'' verdict's slowest nested unit, 0.052); projection at max(the verdict's
   average pod speed, 0.052). Blocks then live 7.9-10.3 h; the 24 blocks' worst cases total
   ~$48.9 (fits the $60 lane and the account headroom); pods still self-delete ~15 min after
   their shards finish, so a fast host costs ~1/8 of that.
2. **Setup speed test.** Every pod agent runs a fixed host-speed probe at setup (2 torch threads:
   40000 forwards of a 61-256-256-9 MLP on a 64-row batch, plus a 40M-step pure-Python loop;
   ~3.8 s on the Mac). It touches no study code, world or output, and its seconds go to the pod's
   status. The **reference** is the P'' identity pod's own probe (its pulled `status.json`; no
   reference = no Phase R launch). A Phase R pod whose probe takes more than **3x** the reference
   (or fails) is refused before the runner's `/go`, so no task can start; its attempt is not
   spent (recorded `cpu_rejected` with reason `speed probe ...`, E3 item 5's rule) and the block
   is relaunched on another host.
3. **Unchanged:** everything E3 lists as unchanged; the identity sample, comparison and PASS
   rule; the go gate; the money checks (now at the floor).

## Erratum E5 (after the failed pod wave at P'' = `0db78ba`; before any Mac Phase R episode)

**Incident: the network volume filled.** At P'' the identity check PASSED (54/54 salted digests
equal; Mac 0.0042 s/fw, pod 0.0054 s/fw on a fast EPYC 9655P host, speed-probe reference
6.54 s). The one wave of 24 four-shard blocks launched 22:43-22:52 UTC. Many hosts were EPYC
9654 / 9655 (refused by E2 before any task, attempt not spent) and one 9655P host failed the E4
speed probe (46 s vs a 19.6 s limit). Every shard that started then **failed**. Each shard
snapshots its ~37 MB of checkpoints onto the shared 10 GB volume `9ybxzl88ve` at start
(`evaluate.snapshot`, unchanged), so after a dozen blocks the volume was full. The early shards
died at their first record write after 8-10 min, the later ones within seconds: rc 120, 0-byte
logs, records and `intent.json`. (That the volume was full is an inference from those writes;
no usage reading was available.) The owner stopped the lane with deletion (`podrun stop
--delete`, twice: a stop request does not refuse new launches, so one more block launched
after the first). No pods remain, the V5H lane is closed (`stopped`), and its spend is
~$1.7-2.0 of the $60 lane (balance $68.247 -> $66.555). No shard completed. Every failed task's
outputs were pulled create-only to `pods/<pod>/quarantine/` and are kept, never deleted or
relabelled, never read for outcomes. The lane ledger counts attempt 1 of all 96 shards as
spent (every block had a non-refused pod at some point).

**User decision (chat, 2026-10-07): FRP-v5-H Phase R moves to the Mac; no more FRP-v5-H pods.**
Section 4 makes the platform pods + section 3's Mac completion once a block has launched, and
section 3 allows the Mac completion only after two pod attempts. This erratum **skips pod attempt
2**: every one of the 96 tier-1 shards is completed on the Mac through section 3's Mac-completion
path, with nothing else changed:

* At commit P''' = the commit of this erratum (decision code still byte-identical to `9bb2e11`,
  `codeid`), ratified by the owner with the same seven acknowledgements and a note citing this
  file's sha256 and the decision. All 96 shards run at P''', one ratification, so the merge's
  provenance check holds; no pod shard ever completed.
* Each shard runs whole, in a fresh attempt directory `phaseR/run-v1/shard-K.recovery-1` (attempt
  1 is recorded as spent on pods), with exactly section 1's entry point: `evaluate run --tiers 1
  --shards 96 --shard K --out <phaseR>/run-v1/shard-K.recovery-1`, without `--deadline-utc`. One
  world group per shard runs on one machine (the per-world rule).
* At most 3 shards run at once. Each holds one shared CPU slot through the study's own slot lock
  (`common.acquire_slots`, 2 threads), under the study's AC / lid / thermal guard between units,
  under `caffeinate`. They start only when the Mac is otherwise free (after FRP-v5-S2's training
  chain and its identity Mac half). Measured Mac speed (identity at P''): ~102k slot-seconds in
  all, ~9-10 h on 3 slots.
* A shard that fails or is stopped by the guard reruns whole in the next fresh directory
  (`.recovery-2`, ...). The merge takes each shard's first complete attempt by number
  (`evaluate.complete_shard_attempt`, unchanged). The study's own `evaluate merge --run-root
  <phaseR>/run-v1` on the Mac at P''' gives the decision.
* Unchanged: the decision rule and its 8-seed mapping, the plan digest, tier 1 only, the 96
  world-group shards. The README's original 3-shard Mac plan is not used: blocks were already
  launched under section 4, and the 96-shard split keeps the per-world rule with the pod-era
  attempt naming.
