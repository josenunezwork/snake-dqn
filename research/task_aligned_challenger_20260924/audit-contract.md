# Saved-prefix recovery qualification audit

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
Checkpoint identity is inherited evidence from the saved one-pass capture and its
instrumented input-freeze phase, not an independently repeated payload read.

Each named JSON/config artifact is cached after its first read and exact-byte
SHA256 validation; repeated references cannot cause another read. Per-artifact
cap is64MiB and aggregate new-artifact cap256MiB. The separate intent has the
same64MiB per-file cap. Source closure is at most1000 files/32MiB. Duplicate JSON
keys, nonfinite constants, truncated JSONL, file changes during reads, paths
escaping the output root and unbound references fail closed. The final report
records actual audit metadata reads/bytes and zero model/game/checkpoint reads.

## Required completion evidence

Five prior NEW stages, in fixed order: handoff, fixtures, shakedown, Watch, Play.
Their started/admitted/supervisor/completed/report records must bind the same
intent, source and stage. Require natural zero exit, stage wall cap, sequential
UTC intervals, the full remaining-stage reservation plus120-second handoff,
all23 physical counter keys and zero optimizer updates. An existing root
failure/closeout, repeated stage, altered artifact or incomplete receipt stops
the audit. This is the one explicitly authorized saved-prefix recovery. No further recovery, retry,
shortened rollout or unbound source replacement is allowed.

Reconstruct every compact `reserved` delta in each new physical journal; totals
must equal the unique final physical report and the controller receipt. Reject
denied/failed/unknown events, missing terminal flush, cap violations, duplicate
episode labels and unfinished frames. Compact batches are bounded producer
accounting; a hard-killed prefix with unflushed work cannot PASS. Counters denote
attempts reserved before work, not an inferred count from scored frames.

## Failed prefix versus new handoff

The original failed attempt remains `INVALID_STOP`. There is no manufactured
capture completion or PASS receipt. The new handoff authenticates the specifically
bound prefix metadata once and saves unchanged copies under its new output root.
The auditor reads those copies only, never the original prefix, checkpoint bytes,
or the four historical metadata sources. The fixed15 metadata copies are each at most1MiB and at most15MiB aggregate.
The E0 SHA and config SHA/path are resolved only through the already authenticated
copy of saved inputs; the E0 path is fixed and config must stay in the declared
old freeze/config directory. Each old E0/config/intent reference must
resolve through the exact copied-metadata inventory; no reference grants arbitrary
filesystem access.

Validate the saved byte-capture subphase's five identities, original source paths,
unchanged snapshot paths, candidate/champion hashes, journal and completion. Its
subphase PASS does not make the enclosing failed stage PASS. Preserve10 opens,
36 reads and34,519,927 bytes for that copy/hash phase. Reconstruct the old terminal
INVALID_STOP physical journal:16 opens,42 reads,86,308,029 bytes and one metadata
load, with zero models, forwards, tests, episodes, gameplay or optimizer updates.
The old failure must remain recorded. None of these costs are relabeled new work.

Inspect the copied namespace receipts, event journal and saved uint64 IDs without
reopening history. Check the four named hashes/sizes,4-read/4-hash/6,339,153-byte
receipt,11MiB cap,25087 training IDs,160 selection IDs, the frozen206 executable
uint32 IDs and declared non-overlap rules. Preserve incomplete ancestry and the
absence of all-history/geometric-novelty claims. Reuse their existing values;
never regenerate a namespace after a collision or choose new IDs.

Old E0 retains its authentic old evaluator git revision and source manifest.
The new executable source closure is independently authenticated against the new
intent. Only the explicitly declared handoff projection may relocate metadata
references and bind the new executable producer; policy identities, five snapshot
paths, profile, rosters, seeds and scientific choices stay fixed. The old E0 is
origin evidence, not a statement that the old code executed the new stages.

The new intent retains the original unresolved template. Compare that template to
the old admitted template, allowing only the declared evaluator source and config
path to change. Inherit the saved resolved IDs and pool hashes unchanged; do not
replace them by unresolved values or newly generated values.

The new handoff has four bounded standard-library fixture cases and no checkpoint,
model or game operations. The joined builder/write/read/consumer fixture and the
tampered saved-input rejection are new wrapper checks. They reserve14 synthetic
reads and6 writes, leave exactly five tiny JSON files with at most1MiB aggregate,
and do not authenticate old prefix files. Its report and manifest separate inherited failure/costs
from newly reserved physical counters. The independent audit's own physical counters
remain zero. Aggregate NEW stage costs never include inherited costs a second time;
both inventories remain visible in audit evidence.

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
