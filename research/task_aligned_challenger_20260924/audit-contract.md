# Remaining qualification audit proposal

Status: source preparation only. No execution, new deadline or admission follows
from this document. A separately reviewed final plan and new direct user approval
are required. All three closed attempts, all successful receipts and the interrupted
shakedown remain immutable.

The audit owns no model/game/checkpoint operations. It authenticates named saved
metadata and source bytes, checks receipts and produces a new JSON decision about
qualification integrity. It does not replay tests or games or independently
reproduce numerical results. Its CLI remains `--intent --root --out --heartbeat
--stage-id audit`, with the shared `StageHeartbeat` implementation preserved.
The shared helper must recognize the first saved monotonic heartbeat through the
actual frozen monitor reader before audit work, and close before report sealing.

## New work versus carried evidence

The new fixed stages are heartbeat60, shakedown3600, Watch600, Play600 and audit900
seconds. Their5,760-second total plus a separate120-second administrative handoff
fits a new7,200-second window. The1,320-second remainder is setup/administrative
margin, not additional tests, gameplay, retries or recovery.

Carry only the prior successful handoff and fixture stages: four handoff cases,
fifteen authenticated metadata files and75 passed fixtures. Authenticate their
original intent, source identity, started/admitted/supervisor/completed receipts,
reports and their exact artifact manifests. They retain their original execution
source. Check original receipt/report counter equality, declared caps and saved
case outcomes without reconstructing old journal arithmetic or rerunning any test. A carried PASS does not make the old enclosing attempt successful.

Preserve the v3 closure `CLOSED_INVALID_STOP_SHAKEDOWN_HEARTBEAT_SCHEMA`. The old
first shakedown cell was interrupted, not completed or exactly resumable. Preserve
its administratively sealed persisted lower bounds and admitted per-counter caps,
with exact consumption unknown and an unflushed tail. Up to1,024 charge calls may
be unpersisted when termination interrupts a threshold flush; this is not a bound
in frames, model rows or bytes. Do not read or replay the interrupted raw journal
or gameplay to recompute those quantities. The completed-stage elapsed total is
not an exact elapsed duration for the whole failed attempt.

Keep inherited capture costs, completed v3 costs, interrupted v3 lower bounds,
unknown tail and new attempt counters separate. Never relabel inherited work as
new, erase it, or promote a lower bound to an exact total. The old failed capture
and its original E0 remain origin evidence under their own source closure.

## New heartbeat checks and remaining cells

Exactly seven new heartbeat-only cases run once. Their saved case IDs, complete
setup/call/teardown phases, zero skips/retries and zero game/model/checkpoint work
must agree with the new physical ledger. The isolated test worker is limited to
one subprocess,45 seconds and the same supervised process group; it must exit0
naturally with confirmed reaping. The saved worker receipt must match the stage
report, record a0.2-second polling interval, and stay within the8GiB sampled
aggregate parent/worker-subtree RSS ceiling. Successful observed-exit elapsed time
must be no greater than45 seconds; polling does not extend that success bound. A timeout, error, terminated/killed exit
or failed subtree guard cannot pass. These are sampled bounds, not a claim of
continuous instantaneous memory measurement. These cases qualify the changed writer,
reader recognition and failure handling; the prior75 fixture cases are not rerun.

The new public shakedown has12 complete cells: candidate/incumbent × three mixes ×
two saved world IDs at shakedown namespace indices2/3. It never starts the old
interrupted index0 cell again. Watch uses index2 and Play index3, as previously
declared. These are deliberately shared qualification worlds, not disjoint or
independent new samples. This finite interface check makes no utility inference,
seed-population claim or promotion decision.

Keep existing5000-frame public rollout checks, exact scripted/frozen/mixed roster
identities, six candidate parity samples and one each for Watch/Play. Watch must
finish its external horizon; Play may finish at actual human death under its
unchanged explicit lifecycle contract. No absent-death observation proves behavior
after a death that did not occur.

## Source and artifact boundaries

The new executable closure must be authenticated separately. The producer/input
projection may change only declared executable provenance and necessary metadata
paths; original source E0, checkpoint digests and paths, architecture, deployment
profile, masks, rosters, seed IDs and scientific choices remain fixed. Changed
source files are reported explicitly rather than presenting old fixtures as tests
of new code they never executed.

The heartbeat stage copies exactly24 named JSON/YAML/Markdown records, totalling
1,288,737 bytes in the proposed binding, at most1MiB each. Its frozen growth-detection
read ceiling is total size plus24 bytes. The auditor reads only these new copies,
never their original paths. The tail clarification is authenticated text, not an
executable input. Only selected metadata from the full original receipt inventory
is reopened as a copied artifact; old journals remain unopened.

Read only the new admitted intent, explicit source/config closure, these carried
successful-stage copies and administrative closure bindings, and new saved
stage evidence. `pytest.ini`, the exact counter-caps JSON and both current contracts
are mandatory frozen source dependencies. A JSON source allowance is restricted
to that counter declaration, not arbitrary historical data. No checkpoint payload, raw trajectory, interrupted shakedown
journal or historical training/selection source is admitted. Cache each named
metadata file after one exact-byte authentication. Reject missing or duplicate
keys, nonfinite JSON, truncated JSONL, path escape, changed bytes and unbound files.

All new completed physical journals must reconstruct to their own report and
controller receipt, within their original caps. Missing terminal flush, incomplete
frame, denied operation, restart or retry fails closed. Four new prior-stage
receipts are checked; root must reconcile the audit child's own natural exit once.

Create `audit-evidence.json` and `report.json` once, with zero audit physical
counters and separate carried/new cost inventories. Any failure preserves its
prefix and reports `INVALID_STOP`; no recovery is authorized by the audit.
A PASS establishes finite qualification evidence integrity only. Apex remains
incumbent unless a separately authorized promotion gate later supports replacement.
