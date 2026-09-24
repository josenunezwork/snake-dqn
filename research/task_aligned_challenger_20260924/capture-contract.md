# Original 6102 challenge: bounded identity capture

Status: source implementation only. This document does not admit a process,
read checkpoint payloads, or establish current runtime authentication.

The capture stage belongs to `task-aligned-bridge-qualification-20260924`.
Its separately frozen controller reserves 180 seconds for capture, plus its
other stages and handoff. `capture.py` accepts the common `--intent`, `--root`,
`--out`, `--heartbeat`, and `--stage-id capture` arguments. It neither prepares an
intent nor starts later stages.

## Exact inputs and source preconditions

`capture_spec()` returns five absolute source paths, their observed sizes, two
previously recorded digests, six ordered role references and physical ceilings.
The admitted intent must bind this exact object as `capture`, declare this
study ID, set `admitted: true`, and supply `repo`, `source_revision`,
`source_sha256`, and `output_root`. The repository must be the clean declared
commit. Before any checkpoint open, authenticate the conservative mandatory source/config/test closure through
`admission.authenticate_source_closure`, limited to 1,000 files and 32 MiB.
Only the exact declared `supervisor_source` may be outside the checkout. The CLI
authenticates once before historical metadata reads and passes that revision to
the byte-copy helper; standalone helper callers authenticate by default. This
source check reads code/config only and is separate from checkpoint accounting.

The five sources are the main repository's champion, best_apex_fs,
best_apex_stage1_fs, best_apex_pre_fs, and the original6102 completed endpoint.
Their sizes respectively are 6,898,955; 3,451,633; 3,451,651; 3,449,513; and
17,268,175 bytes. Both champion and candidate hashes must match their declared
prior identities. The other three digests are previously unavailable and are
captured as new identities; no earlier authentication is claimed.

Default role order is incumbent, pool champion, pool best_apex_fs, pool
best_apex_stage1_fs, pool best_apex_pre_fs, candidate. Thus six role references
use five unique byte snapshots. No pool substitution or implicit deduplication
of role declarations occurs.

## Admitted namespace materialization

The CLI verifies source freeze before calling the separately frozen
`namespaces.materialize_namespaces` helper. The original intent must contain
`namespace_materialization == namespaces.namespace_spec()`. That helper is the
only owner of the declared new seed generator and the four historical metadata
reads (role caps1/1/1/8 MiB,11 MiB aggregate). It returns a detached intent and
writes a receipt; it does not alter the original frozen intent. No namespace or
old world ledger is generated during source authoring. Byte capture follows this
phase; namespace failure therefore stops before any checkpoint source is opened.

## Physical delivery

`capture_checkpoints(intent, out, ledger)` requires a new capture subdirectory
under the declared output root, outside the source checkout. It uses an
**uninstrumented** PhysicalLedger and manually charges operations before access.
The byte-copy helper never imports Torch, constructs a model, deserializes a checkpoint,
executes a game, or invokes the older evaluator main.

Exact successful checkpoint counters:

| Counter | Value |
|---|---:|
| Source file-open attempts |5|
| New snapshot file-open attempts |5|
| Combined `checkpoint_file_opens` |10|
| `checkpoint_read_calls` |36|
| `checkpoint_bytes_reserved` and `checkpoint_bytes_read` |34,519,927 each|
| Supplemental hash passes started/completed |5 each|
| Supplemental bytes hashed/written |34,519,927 each|
| Supplemental snapshot copies completed |5|
| Checkpoint loads, Torch saves, model calls, updates, games |0|

The stream uses at most 1 MiB per read, reserves each exact remaining chunk
before `os.read`, and fails on a short read rather than retrying. SHA256 updates
consume those already-read bytes; they do not reopen a payload. Snapshot copies
are byte copies, not Torch serializer saves. Writes may complete a partial OS
write using the already-read memory buffer; no additional checkpoint read is
performed. All other PhysicalLedger counters must remain zero.

The existing EvaluationArtifacts primitive supplies the receipt format, but
its copy loop lacks this phase's exact-size read bounds, no-symlink policy and
attempt accounting. The new helper therefore implements only the required
stdlib stream and emits the identical checkpoint snapshot receipt shape.

Every source path and ancestor is checked for symlinks. The source open uses
`O_NOFOLLOW`, accepts only the declared regular file, and compares device,
inode, size, mtime, ctime and mode before open, after copying and at its pathname.
The destination is created exclusively. Publication uses a create-only hard
link followed by read-only mode, preserving the exact copied bytes without a
second content pass. A known digest mismatch, source mutation, existing output,
short read or physical cap failure stops. No retry is authorized.

## Receipts and failure prefix

`capture-events.jsonl` is create-only and flushed/fsynced after each event.
Attempts are recorded before source/destination opens and each read. A failure
appends an error and writes `capture-failure.json`, preserving completed
snapshots and any partial output. The outer CLI closes the physical ledger and
writes its own `failure.json`. There is no resume or automatic cleanup/retry.

The helper's `capture.json` includes `checkpoint_snapshots`, `source_agents`,
`capture_counters`, `physical_counters`, `source_revision`, `status`, and
`known_digest_policy`. Each snapshot has exactly the existing E0 fields:
`artifact_kind`, `source_path`, `source_identity` (device, inode, size_bytes,
mtime_ns), `sha256`, `size_bytes`, and `snapshot_path`.

After byte capture, the CLI uses `resolve_captured_producer` to fill only the
three previously unknown pool digests in a detached intent. It saves
`capture/output/resolved-intent.json`; the original admitted intent is unchanged.
The just-created snapshot paths are then added to the explicit physical reader
allowlist. Before input-freeze imports, the child sets `SNAKE_DQN_DEVICE=cpu`,
Torch intra-op threads to 2 and inter-op threads to 1. Under
`ledger.instrument()`, `freeze_inputs` reauthenticates each of
the five snapshots once and loads/hashes the candidate bytes once for serving
metadata validation. This constructs no network or game. It owns the YAML
snapshot and E0 receipt. The saved freeze/inputs.json is copied byte-for-byte to
`capture/output/inputs.json` for subsequent stages.

That input-freeze phase adds six checkpoint opens, six reads,51,788,102 bytes,
six byte-hash passes and one deserialization. Thus the complete capture stage
has exactly16 checkpoint opens,42 reads,86,308,029 bytes reserved/read and
11 checkpoint byte-hash passes; one checkpoint load and zero model/game/update/
Torch-save calls. Pure byte-copy counters remain separate from input-freeze
counters, and their sum must equal the finished physical ledger. Namespace
metadata IO is separately reported; it does not inflate checkpoint counters.
Its completed receipt has four metadata file reads, four read calls, four hash
passes and6,339,153 actual bytes (11 MiB admitted ceiling); the four validator
callbacks reuse the authenticated parsed objects without another physical read.
The stage report binds the original intent byteSHA, namespace receipt and its
supplemental metadata counters.

The CLI writes the standard stage report.json with schema_version1, study_id,
stage_id, statusPASS, full counters, metadata artifacts and the snapshot list
separately. The manifest names namespace JSON/JSONL, capture JSON/JSONL, physical
JSON/JSONL, resolved-intent.json, both inputs.json copies, E0 JSON and the frozen
YAML config. **Checkpoint payloads are never put in the controller's generic
rehash inventory.** E0 construction reuses snapshot descriptors without
resnapshotting; its six additional payload reads are explicitly counted here.
Any later strict reauthentication or deserialization requires another explicit
metered budget.

## Named metadata binding proposal

`METADATA_BINDINGS` is inert source data for the four already resolved JSON
sources. It records absolute paths, prior exact-byte hashes, observed sizes and
exact leaf-field inventories. Capture does not open or authenticate them.
Consumers project `{path, sha256, fields}` into the reviewed seed-provenance
schema; `size_bytes` remains the prospective IO declaration.

The four observed metadata sizes are 642,843; 33,461; 41,127; and 5,621,722
bytes (6,339,153 total). Their reviewed role caps are respectively 1,1,1 and8
MiB, totaling11 MiB. The large CZ report must not be placed under the earlier
4 MiB cap. Typed root seeds remain distinct from recorded uint64 world IDs;
previous research exclusions and explicitly incomplete ancestry are retained.
No old raw world ledger or gameplay parsing is introduced by capture.

## Qualification and remaining limits

Implementation checks in this authoring task are static only. No imports,
helper invocation, checkpoint hashing, fixture execution or runtime admission
are performed. Future qualification must validate stable-copy mutation stops,
known-digest mismatch, partial output preservation and exact counter/report
joins under its own finite intent. This capture establishes byte identity only;
model compatibility, live serving behavior and scientific promotion remain
separate required stages.
