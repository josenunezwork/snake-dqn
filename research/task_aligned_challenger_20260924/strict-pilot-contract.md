# Strict-challenge pilot-v1 controller contract

`strict_pilot.py` runs **only** the development stage and the pilot stage of the
pre-registered strict challenge of ORIGINAL 6102
(`8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f`) against Apex.
Then it runs the independent stdlib audit (`strict_pilot_audit.py`), writes one
closeout, and stops. It never runs the final bank, serving episodes, promotion or
a retry. Scientific choices come from
`docs/research/task_aligned_strict_challenge_preregistration_2026-09-26.md`
(sections 2-5) and `protocol.md` ("Fixed scientific choices for the later strict
challenge"). The intent binds both documents by path and hash.

## Commands

| Command | Effect |
| --- | --- |
| `prepare --deadline-utc --authorization-quote --authorization-utc` | Checks that every closure file is committed at `HEAD` and that the `src`/`web/backend` trees are clean. Verifies the v4 intent (`8bda18fb…`) and the final seal (`90bdbb35…`), checks the v4 shakedown `physical-report.json` counters against the cap basis, checks the supervisor hash against the v4 closure, and requires the qualified-closure match described under Stage child. Then it writes `pilot-v1/intent.json` once. It never runs anything. |
| `run --intent --intent-sha256` | Verifies the supervisor bytes, runs `capacity_preflight` and acquires the shared slots **before** `output/` exists, so a transient RAM shortage, busy slot or supervisor mismatch refuses with no record and does not spend the attempt. Then it admits the attempt exactly once (`output/` is created with `exist_ok=False`) and supervises the stages below. |
| `child --stage development\|pilot` | Internal. It proceeds only if `output/started.json.pid == getppid()`, `admitted.json.child_nonces[stage]` equals `--nonce`, and the stage directory holds only `started.json` and `child.log`. Otherwise it returns 1 and writes nothing. |

## Intent (`task-aligned-strict-pilot/v1`, attempt `pilot-v1`)

`validate_intent` rebuilds the intent from its variable fields and requires exact
equality, so every fixed field is pinned. The variable fields are:

- the prepared time, the deadline and the authorization
- the preregistration hash
- the source closure: the git commit plus the SHA-256 of `strict_pilot.py`,
  `strict_pilot_audit.py`, `public_artifacts.py`, `remaining_qualification.py`,
  `physical.py` and `heartbeat.py`
- the `src_tree_sha256` digest of every `*.py` file under `src/` and `web/backend/`
- the supervisor hash
- the shakedown-report hash

The fixed fields are:

- the v4 intent and final-seal pins
- the science block: candidate, stages, mixes, horizon, MDE and non-inferiority
  fractions, and the floor 40 / stop above 120 bounds
- the caps and their derivation
- the audit command
- the scope and non-claims, with `retry_authorized`, `promotion_authorized`,
  `final_bank_authorized` and `serving_authorized` all `false`

The deadline window must be at most 6 h.

## Caps

These caps are frozen in the intent under `caps.counters.<stage>`, with the full
derivation stored in `caps.counter_derivation`:

- `episodes` is exact: 48 for development, 96 for pilot.
- `frame_attempts`, `frames_completed` and `lifecycle_frames` are exactly
  5000 × episodes: 240000 for development, 480000 for pilot.
- These counters are forced to 0: `optimizer_updates`, `checkpoint_saves`,
  `test_cases`, `activation_forwards`, `parity_frames` and `parity_actions`.
  The stage child installs no parity probe.
- `hero_transition_attempts` is capped at 5000 × episodes (240000 / 480000). This
  is the one minimal adaptation of the sampled formula. The ledger charges
  `int(hero alive)` once per frame, so the counter can never exceed
  `frame_attempts`, which is already capped exactly; its usage depends on hero
  survival, and the sampled cap (2391 per episode, from 2 v4 samples per cell)
  left an estimated ~2% risk that the single no-retry attempt closes
  `INVALID_STOP` for no safety gain. Every other sampled counter has a worst-case
  bound below its sampled cap. Recorded in `counter_derivation.horizon_bounded`.
- Every other counter is `ceil(v4_shakedown_counter / 12 × episodes × 1.5)`,
  computed in integer arithmetic. For example, `checkpoint_loads` is 522 for
  development and 1044 for pilot.

`PhysicalLedger` accepts these caps unchanged. A test constructs one ledger per stage.

The other limits are:

- **Wall time:** development 2400 s, pilot 4800 s, audit 900 s, plus a separate
  handoff reserve of 120 s.
- **Deadline:** before admission and again before each stage, the sum of the
  remaining stage caps, the audit cap and the handoff reserve must fit before the
  deadline.
- **Resources:** 2 intra-op threads and 1 inter-op thread, `SNAKE_DQN_DEVICE=cpu`,
  RSS at most 8 GiB, and available RAM at least 9.6 GiB. The supervisor's
  `capacity_preflight` runs before `output/` is created and again before each
  stage. The shared slots (`acquire_all_slots`) are acquired before `output/` is
  created, held across **both** numeric stages by the same verified supervisor
  instance, and released before the audit (or on any refusal).

## Stage child

The stage child runs these steps in order:

1. Load and validate the intent, then verify the source bytes. Source
   verification (parent and child) also requires the qualified closure: every
   `src/`, `web/backend/` and `configs/` entry of the admission-v4
   `producer.evaluator_source.source_manifest`, plus `public_artifacts.py`,
   `physical.py`, `heartbeat.py` and `remaining_qualification.py`, must hash-match
   the manifest, and no `*.py` under `src/` or `web/backend/` may be unlisted. The
   records stamp this closure (`source_closure_sha256` d2aabb4e…), so drift fails
   before admission instead of producing records that misname their code.
2. Read the v4 intent by its hash and call
   `remaining_qualification.consume_carried(v4_intent, admission-v4/run, v4_sha)`.
   This validation is read-only. The qualified-closure check is repeated against
   the resolved producer manifest.
3. Before the ledger exists (so the reads are not charged): require the resolved
   candidate to be ORIGINAL 6102 and the incumbent to differ from it, then
   stream-hash every carried snapshot (`inputs.specs`, regular file, no symlink,
   stable stat, named `<sha>.pth`) and require the digest to equal its sha. This is
   the only byte check of the hero checkpoints: `consume_carried` checks path shape
   only and the rollout hashes only opponent slots, and ORIGINAL 6102 is never an
   opponent. The digests are recorded in `report.evidence` and re-checked after
   the producer returns, before `ledger.finish("PASS")`.
4. Apply the torch thread settings.
5. Replace `public_artifacts.build_final_request`, `run_serving` and
   `assemble_serving_bundle` with raising guards.
6. Create `PhysicalLedger(stage_dir, caps, allowed_checkpoints=sorted(allowed))` and
   start `StageHeartbeat(stage_dir/heartbeat.json)`.
7. Under `ledger.instrument()`, run the stage:
   - development: `run_development(resolved, inputs, stage_dir/producer, ledger)`
   - pilot: `run_pilot(resolved, inputs, calibration, stage_dir/producer, ledger)`,
     where `calibration = {"value": calibration.json, "artifact": {path, sha256}}`.
     `calibration.json` is authenticated by the hash recorded in the development
     `report.json`. The pilot result's `candidate_sha256` must equal ORIGINAL 6102.
8. Check that every loaded `research.*` module is in the closure.
9. Call `ledger.finish("PASS")` and check the counters: `episodes` exact,
   forced-zero counters at 0, frames at most 5000 × episodes.
10. Write `report.json` in the qualify.py shape:
   `{schema_version: 1, stage_id, status, counters, details, artifacts: [{path, sha256}], evidence}`.

On any error, the child calls `ledger.finish("FAIL")`, writes `failure.json`, and
exits 1. The stage `report.json` status is `PASS` whenever the producer returns.
The sizing verdict lives in `details.status` and in `producer/sizing.json`.

## Layout (under `.../task-aligned-strict-challenge-20260926/pilot-v1`)

```
intent.json
output/started.json  admitted.json  closeout.json  audit.log
output/development/{started.json, child.log, heartbeat.json, physical-report.json,
                    physical-events.jsonl, report.json | failure.json,
                    producer/records/incumbent-<mix>-<seed>.json,
                    producer/calibration.json | producer/stop.json}
output/pilot/{same stage files, producer/records/{candidate,incumbent}-<mix>-<seed>.json,
              producer/pilot.json, producer/sizing.json}
output/audit/{report.json | failure.json}      (created by the audit itself)
```

## Outcomes (`closeout.status`)

| Producer shape | `producer_outcome` |
| --- | --- |
| Development exits 1 cleanly, with `producer/stop.json == {"status":"STOP","reason":"nonpositive_reference_mean"}`, no `calibration.json` and no `report.json`, a FAIL physical report and 48 episodes. The pilot is never launched. | `DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE` |
| The pilot report is PASS and `sizing.json` has `status == "STOP"` and `final_n > 120`. | `PILOT_STOP_INFEASIBLE_AT_FIXED_MDE` |
| The pilot report is PASS and `sizing.json` has `status == "PASS"` and `final_n <= 120`. The final bank is **not** run. | `PILOT_PASS_FINAL_NOT_AUTHORIZED` |
| Anything else: timeout, RSS or RAM watchdog, an unclean exit, descendants, a mismatched report or hash, a changed v4 snapshot, an interrupt, or a deadline miss. | `INVALID_STOP` |

The audit runs only for the three pre-registered producer outcomes. `closeout.status`
carries the producer outcome only if all of the following hold:

- the audit exits 0
- `output/audit/report.json` has `status == "PASS"`
- `output/audit/failure.json` does not exist
- the audit report has `schema_version == 1`, `root` equal to the pilot-v1 root,
  `non_claims.retry_authorized == false`, and a `producer_outcome` equal to the
  controller's own classification (the audit reaches it independently)
- the deadline is met

When the audit fails, the status is `INVALID_STOP_AUDIT_FAILED` and
`unaudited_producer_outcome` holds the producer outcome. Every record repeats the
non-claims: no final bank, no serving episodes, no promotion authority, no
gameplay-superiority or behavioral-improvement claim, admission-v4 not reopened,
and `retry_authorized: false`.

## Audit interface

The controller runs this command:

```
<python> -I <PKG>/strict_pilot_audit.py --root <pilot-v1> --out <pilot-v1>/output/audit
```

The audit runs supervised in its own process group, with a 900 s wall cap and
the same RSS and available-RAM limits. The controller writes the audit's log to
`output/audit.log`, outside `--out`. The controller does **not** create `--out`;
the audit creates it, and refuses (exit 2) if `--out` already holds a verdict.

The audit is stdlib only. It reads `producer/` files, stage `report.json` and
`physical-report.json` for both numeric stages. It recomputes the development
means and calibration, and the paired pilot SDs, required N (its own Student-t
inverse), `final_n` and PASS/STOP. It also checks who was compared, with
identities pinned from the sealed admission-v4 intent: `pilot.json`
`candidate_sha256` is ORIGINAL 6102; `calibration.reference_checkpoint_sha256`
is the Apex incumbent (43d4e2c5…) and equals `pilot.json.incumbent_sha256`;
`profile_digest` (d396d3ed…) and `source_closure_sha256` (d2aabb4e…) agree across
calibration and pilot, and every record's `evaluation_profile_digest` is the pinned
profile. For a completed stage, the report's artifact rows must cover **exactly**
every file under `producer/` plus `physical-report.json` (each hash-matched, none
missing, none unlisted), must bind the audited `calibration.json`, `pilot.json`
and `sizing.json`, and `frames_completed`/`lifecycle_frames` must equal
5000 × episodes (the rollout always steps the full horizon). Any mismatch, or any
read error, writes `failure.json` and exits 1.

The development-stop shape is handled on both sides: no `calibration.json`, the
exact `producer/stop.json`, a development `failure.json` and no PASS
`report.json`, and no `pilot/producer`. The audit independently confirms that
some mix mean is nonpositive before it reports
`DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE`.

`tests/test_strict_pilot.py::test_controller_and_real_audit_agree_on_one_tree`
builds one synthetic tree per pre-registered outcome, shapes the stage records as
`stage_child` writes them, and checks that `classify_stage` and the real isolated
audit subprocess (run with the command above) reach the same outcome.

## Deviations and limits

- The parent watchdog enforces wall time, RSS and free RAM. It does not monitor
  heartbeat freshness; `heartbeat.json` is evidence only.
- Imported `src/` and `web/backend/` code is bound by a tree digest, the
  clean-at-`HEAD` check and, file by file, the qualified admission-v4 manifest.
  `strict_pilot*.py` are outside that manifest and bound by the intent closure.
- `run` refuses before creating `output/` in these cases: identity failure,
  source or qualified-closure mismatch, deadline misfit, a boundary or symlink
  problem, an existing `output/`, supervisor identity, capacity preflight, or
  slot acquisition. In those cases no closeout exists.
