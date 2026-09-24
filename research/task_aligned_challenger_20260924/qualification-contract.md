# Prospective bridge qualification accounting

Status: SOURCE PREPARATION ONLY; NOT ADMITTED. No test, model, checkpoint load,
game, or fixture was executed while implementing these files. A new reviewed
intent, source freeze, physical caps and deadline are required after the active
continuation closes. This is an interface qualification of original candidate
6102, not a promotion result or evidence of improved behavior.

## Stage interface

`qualify.py --stage-id fixtures|shakedown|watch|play --intent PATH --root PATH
--out PATH --heartbeat PATH` runs one stage once. The external controller owns
source/authority authentication, serialized admission, resource monitoring,
deadline accounting, authenticated predecessor manifests and natural-exit
receipts. It must reject an existing stage admission and never retry a partial
stage. The CLI checks `admitted`, study identity, and its frozen stage caps.

Required intent keys are `study_id=task-aligned-bridge-qualification-20260924`,
`admitted=true`, `stages[].id/counter_caps`, and
`qualification.{expected_test_cases,inputs_path,
resolved_intent_path}`. The latter two point at completed capture outputs. The
controller authenticates both files against that stage's artifact manifest
before launching a child. Their resolved producer binds newly captured pool
identities without mutating the original intent. Every stage uses the same
`PhysicalLedger` counter inventory; zero ceilings prohibit work outside scope.

The fixture stage starts with an empty real-checkpoint allowlist. Each live
child authenticates five bounded JSON objects: capture completion, its report,
inputs, resolved intent and capture receipt. It checks receipt/report hashes,
the artifact manifests, snapshot-list equality and exact `inputs.specs` equality.
Only the five paths `ROOT/capture/output/capture/<sha256>.pth` are added to its
ledger. Original checkpoint paths and arbitrary directories are never allowed
for these children. This metadata validation does not open or hash payloads.

The proposed controller sequence is capture 180 seconds, fixtures 900,
shakedown 3600, Watch 600, Play 600, audit 900: 6780 capped seconds plus 120 for
handoff, within a new 7200-second window. These are proposals, not permission.
Remaining full caps plus handoff must fit before each child. Watch and Play are
separate fresh processes. Play includes its required unstepped Watch bootstrap.

## Actual-operation accounting

`PhysicalLedger(out, caps, allowed_checkpoints=..., synthetic_root=...)` exposes
`charge`, `charge_many`, `phase` (context manager), `episode`, `call_episode`,
`instrument`, `snapshot`, and `finish`. Producers use phase/episode wrappers;
they must not double charge instrumented operations. Capture uses explicit
charges around its bounded `os.open/read/write` operations instead.

Instrumentation surrounds pytest collection and all producer work. It counts
GameState construction, both Apex online/target construction, raster base
construction, ordinary and activation whole-network computations (including
direct base-method calls), forward rows, torch load/save attempts, checkpoint
file opens and physical read calls/bytes. The task-aligned wrapper delegates
once to the base raster computation; its Q scaling is not another forward.
Optimizer-step hooks deny every attempted update before execution.

Frame counters reserve before GameState.update and record completed frames
after normal return. `actor_transition_attempts` reserves **every roster slot**
on every frame, including dead slots and possible opponent respawns; it is a
physical upper reservation, not an observed valid-transition count.
`hero_transition_attempts` counts alive terminal-hero slots before the frame.
All checkpoint paths must be declared, except new synthetic files under the
stage's private pytest directory. Counts include repeated header/profile and
inference reads, even when they concern identical bytes.

Reservations are in memory before each operation. The JSONL journal compacts
up to 1024 charge calls per record and flushes at phase, episode, handled failure
and final boundaries; those boundaries fsync. It does **not** promise durable
per-operation accounting. An abrupt kill can leave up to 1023 unflushed charge
calls; its surviving journal is an incomplete lower bound and cannot PASS or
authorize recovery. A handled failure seals the current ledger and error,
retaining earlier files. No restart or retry is implemented.

## Source-derived ceilings requiring freeze

| Stage | Episodes / worlds | Frames | Network calls / rows | Constructions | torch loads |
|---|---:|---:|---:|---:|---:|
| Synthetic modules | 0 | 0 | 21 / 129 | 6 raster | 2 |
| Paired shakedown | 12 | 60000 | at most 360000 / 660000 | at most 96 total | at most 156 |
| Watch | 1 | at most 5000 | at most 5000 / 30000 | 1 raster/game | 1 |
| Play | 1 scored + unstepped Watch bootstrap | at most 5000 | at most 5000 / 30000 | 2 raster/games | 2 |

Synthetic source currently declares 75 parameter-expanded cases in the five
explicit modules. Collection must match the final frozen count and every
setup/call/teardown must pass; skip, failure, collection error or count drift
stops qualification. The case suite performs one synthetic save and no games
or optimizer steps. Independent source review found one actual synthetic load;
the two-load ceiling is deliberately conservative. Three of the 21 computations
are activation forwards. The exact draft ceilings for every stage and all 23
counters are in `counter-caps.json`; none authorizes execution by itself.

The twelve public rollouts have six slots. Initial GameState construction makes
one training-default Apex online/target pair before policies are replaced:
24 initial network constructions are included in the 96 ceiling. Per rollout,
six header reads, at most six unique inference reads and one candidate profile
read give the conservative 13-load bound. A native hero computes six raster rows
alongside at most five individual Apex rows, giving the eleven-row/frame bound.
The candidate parity samples use existing calls only: six rollout samples and
actions, one Watch sample/six actions, one Play sample/five actions.

Capture's separate bounded byte-copy plus freeze-input authentication proposal
is 16 opens, 42 reads, 86308029 reserved/read bytes and one deserialization;
zero network/game construction. Its five source sizes and identities are
declared by capture.py. Shakedown library deserialization read counts are not
equal to torch.load counts: PyTorch seeks and rereads zip records. A proposed
hard stop is 2 GiB aggregate checkpoint read reservation / 320000 read calls;
this is a conservative ceiling, not a measured cost or an authorization. Root
must freeze every counter explicitly, including checkpoint opens/bytes,
synthetic file size allowance, activation calls and parity/lifecycle checks.

## Live checks and saved evidence

For the first actual candidate policy frame of each scored world, the probe
independently reconstructs live legal/advisory/resolved masks and observations,
then compares the literal restricted inputs with those actually received by
the base network. It verifies captured base Q times 0.1 equals served Q and
existing live actions equal resolved-mask greedy actions. It reconstructs both
H256 and H5000 observations and checks equality only **after** excluded inputs
are zeroed; it never claims raw observation-byte parity across denominators.
No additional model query is made. Every attempted frame checks Watch dynamics,
learning disabled, terminal hero, opponent respawn configuration, monotonic
frame and no hero resurrection. Observed hero deaths are reported; an absent
death is not evidence that the death branch was dynamically exercised.

Outputs are create-only `physical-events.jsonl`, `physical-report.json`,
`synthetic-results.json` or `parity-report.json`, producer JSON records, and
standard `report.json` with schema/study/stage/status/counters/artifacts/evidence.
Only new JSON/JSONL artifacts are hashed recursively; pytest temporary files
and the heartbeat are excluded. Heartbeat stops before sealing. The independent
audit reconstructs counters from reservation batches and validates every
expected cell and parity sample against authenticated saved evidence, without
loading a checkpoint or replaying a simulator.

Episode durations and counter deltas include setup and bootstrap work. They
provide hardware-fit evidence for a separately frozen full challenge. A future
fit decision must charge capture/setup, all calibration/pilot/serving/final
worlds, audit, and handoff conservatively. Shakedown returns and durations do
not select another candidate, change the benchmark or establish superiority.
