# Bridge qualification saved-output audit

Status: source preparation only. This contract does not admit execution, repeat
completed science, authorize a strict challenge, or promote the candidate.

`audit.py` is an independent standard-library consumer. Its callable interface is
`audit_qualification(intent_path, root, out, heartbeat=None) -> dict`. The CLI is
`--intent PATH --root PATH --out PATH --heartbeat PATH --stage-id audit`.
The controller creates `root/audit/output` and admits the child separately.
Root must authenticate the audit's own final controller receipt once after exit;
the audit cannot certify its own exit or the enclosing controller's completion.

## Inputs and bounded reads

Read exactly the newly frozen intent, its explicit source/config closure, and
new saved metadata under its declared output root. Authenticate each producer
artifact against its completed stage receipt before interpretation. Only JSON,
JSONL and YAML artifact suffixes are allowed; YAML bytes are hashed, not parsed.
Source closure entries are limited to code/document/config suffixes. No source
or artifact allowlist admits `.pth`, `.pt`, checkpoint content or trajectory
files. The audit never opens, stats or hashes any checkpoint source or snapshot.
Checkpoint identity is evidence from the admitted one-pass capture and its
instrumented input-freeze phase, not an independently repeated payload read.

Each named JSON/config artifact is cached after its first read and exact-byte
SHA256 validation; repeated references cannot cause another read. Per-artifact
cap is64MiB and aggregate new-artifact cap256MiB. The separate intent has the
same64MiB per-file cap. Source closure is at most1000 files/32MiB. Duplicate JSON
keys, nonfinite constants, truncated JSONL, file changes during reads, paths
escaping the output root and unbound references fail closed. The final report
records actual audit metadata reads/bytes and zero model/game/checkpoint reads.

## Required completion evidence

Five prior stages, in fixed order: capture, fixtures, shakedown, Watch, Play.
Their started/admitted/supervisor/completed/report records must bind the same
intent, source and stage. Require natural zero exit, stage wall cap, sequential
UTC intervals, the full remaining-stage reservation plus120-second handoff,
all23 physical counter keys and zero optimizer updates. An existing root
failure/closeout, repeated stage, altered artifact or incomplete receipt stops
the audit. No recovery, retry, shortened rollout or source replacement is allowed.

Reconstruct every compact `reserved` delta in each new physical journal; totals
must equal the unique final physical report and the controller receipt. Reject
denied/failed/unknown events, missing terminal flush, cap violations, duplicate
episode labels and unfinished frames. Compact batches are bounded producer
accounting; a hard-killed prefix with unflushed work cannot PASS. Counters denote
attempts reserved before work, not an inferred count from scored frames.

Capture must contain five source-path identities with original candidate and
champion digests fixed. Pure copy/hash phase:10 opens,36 reads,34,519,927 bytes,
zero loads. Input freeze:6 opens,6 reads,51,788,102 bytes,one load. Full capture
stage:16 opens,42 reads,86,308,029 bytes,one load; zero games/forwards/updates.
The resolved producer may add the declared seed materialization and replace
three previously null pool hashes by the captured identities, without changing
paths, role order, world, thresholds or scientific choices.

Inspect new namespace receipts and their saved uint64 training/selection IDs;
never reopen the four historical metadata sources. Check their named hashes,
sizes and4-read/4-hash/6,339,153-byte receipt, the11MiB cap,25087 training IDs,
160 selection IDs, frozen SHA256 uint32 namespace derivation and all declared
non-overlap checks. Preserve explicit incomplete ancestry and absence of
all-history/geometric-novelty claims.

Require75 prospective synthetic cases across the five named new modules, each
with one passing setup/call/teardown and no skips/retries. Inspect saved results
only; do not collect or rerun tests. Require12 exact candidate/incumbent × three
mixes × two-world public rollout records, each5000 physical frames, with exact
deterministic per-slot rosters and paired identity. One Watch and one Play cell
complete the14-cell qualification. Watch must finish5000 frames; Play follows
its actual human-terminal-or-external-horizon rule without treating early human
death as an infrastructure failure.

Bind the serving seed API/derived global stream, checkpoint/profile/source
digests, actual serving contract, deployment manifest, source/deployed lifecycle,
participant dispatch and terminal hero evidence. Require six existing-forward
parity samples for candidate rollout worlds and one each for Watch/Play, with
masked inputs, excluded-progress invariance and Q scaling checked. Tie samples
to exact episode labels and physical counters. No extra model queries are
authorized. Observed hero deaths are descriptive; absent deaths do not prove
behavior after a death that was never observed.

## Outputs and limits

Create `audit-evidence.json` then `report.json` once. A failure preserves
`failure.json` and any prefix, with retry authorization false. Report physical
counters are all zero; prior stage physical totals are separate evidence.
The root controller authenticates these files and this audit's natural exit.

A PASS establishes saved receipt consistency, source identity, completed
synthetic/interface checks and finite physical accounting. It is not numerical
proof independently reproduced by the audit, evidence of behavioral improvement,
a statistical utility comparison, promotion authority or a deployment decision.
