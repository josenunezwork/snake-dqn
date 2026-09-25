# Remaining bridge qualification — unadmitted source proposal

This version is preparation only. It creates no permission, deadline, controller,
world, model or checkpoint read. `prepare.py` requires a later authenticated
`EXPLICIT_USER_AUTHORIZED_REMAINING_BRIDGE_QUALIFICATION` record bound to the exact
reviewed plan SHA, `attempt_id=admission-v4`, one new attempt only, no automatic
retry, and the matching unused campaign authorization.

The five sequential caps are heartbeat 60 seconds, shakedown 3600, Watch 600,
Play 600, audit 900: 5760 seconds. A separate 120-second handoff reserve fits
inside the 7200-second elapsed window. The remaining 1320 seconds is administrative
and setup slack, not additional work, extensions, recovery or retries.

The first stage carries 24 explicitly named records from closed admission-v3.
They are successful handoff/fixture receipts, reports and selected saved metadata,
plus administrative closeout/failure/counter/tail records. It never reads an old
JSONL journal, checkpoint, trajectory, history source or namespace input. The
binding declares exact paths, SHA256 and sizes: expected payload 1,288,737 bytes;
each read is frozen size plus one byte, so all attempted carry reads are bounded
by 1,288,761 bytes. Successful copies preserve original bytes. Per-record maximum
is 1 MiB. On incomplete carry there is no PASS report or claim of complete reads.
Copies go to `heartbeat/output/carried/<role>.<suffix>`; their provenance map is
`carry-forward.json`. The original E0 remains a historical copied record.

The previous handoff's four cases and the fixture stage's 75 cases are retained
as completed evidence, never rerun. Historical report/receipt/physical-report
counter agreement is checked without reconstructing old journal arithmetic. The
old shakedown remains INVALID_STOP, with administrative persisted lower bounds,
unknown pending tail, and no exact resume. None of its partial state is loaded.

The current producer inherits the resolved candidate/pool IDs, all generated
namespaces and provenance, profile and serving plan unchanged. Only execution
source provenance and config location change. New inputs may change exactly
`e0.path`, `config_path`, `producer_sha256`, and
`serving_contract.source_closure_sha256`. Checkpoint specs remain the five exact
absolute digest-named old captured files; no directory-wide permission is added.
Each of the three live `consume_carried` calls reads exactly five new JSON
records: heartbeat completion, heartbeat report, inputs, resolved intent and
carry manifest. Each read is bounded by 1 MiB plus one probe byte. These calls
do not revisit old admission metadata. The public producer separately reads
config bytes for hashing and again through the config loader; source and
controller artifact checks are further administrative reads. This is not an
exhaustive whole-stage I/O total.
Independent audit reads the new authenticated copies under its separate bounds.

Seven NEW tests run only in an isolated `python -I` worker, with the exact frozen
repository inserted from the launcher source path. Plugin autoload is disabled;
`PYTEST_PLUGINS`, `PYTEST_ADDOPTS` and `PYTHONPATH` are removed. Pytest receives
`--noconftest`, the exact source-bound `pytest.ini`, `-o addopts=`, explicit prepend
import mode, no cache provider, and the single new heartbeat test file. The worker
has a 45-second timeout within the enclosing 60-second stage. There is one real
harness subprocess in the existing process group; it is not a model/game process.
The real stage heartbeat runs in the parent, isolated from fixture monkeypatches.
Worker process failure or timeout is terminal, with no retry. The legacy parent
monitor samples only its direct child RSS; the new stage therefore separately
samples its own process plus every worker descendant each 0.2 seconds and stops
on aggregate RSS above 8 GiB. Cleanup uses TERM/wait 2 seconds then KILL/wait
2 seconds; its receipt is attempted even if cleanup raises. Global available-RAM
and other outer guards remain unchanged. The worker shares the stage process
group and the existing supervisor retains final stop/reap authority.

Successful fixture physical counts are seven test cases and zero for every other
physical counter. The seven cases themselves have 11 tiny heartbeat writes, 21
heartbeat JSON reads and nine bounded monitor-source reads. These are fixture
counts, not entire-stage counts: one real heartbeat reader extraction and periodic
five-second publications/readbacks are additional bounded-by-time infrastructure
I/O. Tests use fake clocks and fake monitor process/resource functions; they do
not establish parent acknowledgment or exercise every monitor termination branch.

Live model/game caps are unchanged from admission-v3. New twelve-cell shakedown
uses already materialized indices 2 and 3 across three mixes and two roles. Watch
uses index 2 and Play index 3. This is explicitly shared-world interface coverage,
not four independent worlds or a held scientific comparison. Indices 0 and 1 are
retired. No capture, namespace generation, old qualification, optimizer, model
selection, strict challenge or promotion decision is part of this proposal.
