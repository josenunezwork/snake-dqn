# Explicit saved-prefix recovery, prospective only

The new `handoff` stage consumes an explicitly frozen 15-file metadata inventory
from the failed admission-v2 prefix. It does not execute capture, regenerate
namespaces, reread the four historical inputs, or open, hash, copy or deserialize
a checkpoint. The old outer stage remains `INVALID_STOP`; no old capture report
or completion receipt is manufactured. Only a newly admitted handoff can receive
a new PASS and controller completion.

`saved_prefix.py --stage-id handoff --intent PATH --root PATH --out PATH
--heartbeat PATH` is stdlib-only. It uses the existing physical ledger without
installing numerical instrumentation. Its only new physical counter is four
`test_cases`; all checkpoint/model/game/forward/update counters must remain zero.
Root owns source/authorization authentication, the new deadline, resources,
predecessor completion and no-retry enforcement. No execution occurred while
preparing this implementation.

## Frozen input inventory

`intent.saved_prefix` is `saved-prefix-recovery/v1`, with source_output_root,
failed_intent_sha256, failed_source_revision, inherited_counters,
inherited_metadata_counters, inherited_guarded_seconds, authorization and an
inventory of exactly: failed_intent, source_closeout, attestation, namespaces,
namespace_intent, namespace_events, resolved_intent, capture, capture_events,
physical, physical_events, failure, inputs, e0 and config.

Every entry specifies path, SHA256, max_bytes and optionally top-level
required_fields. The sole permitted indirections are E0's SHA256 from
`inputs.e0.sha256`, and config's path/SHA256 from inputs.config_path/config_sha256.
Inputs are authenticated first. E0's path must be exactly the old
`freeze/e0.json`; config must remain inside old `freeze/config` with its declared
`within` boundary. Every file is limited to 1 MiB; 15 files imply 15 MiB total.
Each old inventoried file is opened/read/hashed once, then copied byte-identically
to new `handoff/output/prefix/<key>.json`, `.jsonl` or `.yaml`. Saved new copies
may be authenticated again by the controller and audit. Failures retain the
available current counters and files without retry.

The helper checks old admitted/source identities, required failure/closure
fields, genuine PASS of only namespace and pure-copy subphases, INVALID_STOP of
the outer stage, physical totals, namespace receipt/digest joins, saved producer
digest, profile/E0/config joins, and exact five old digest-named snapshot paths
and candidate/pool roles. The independent audit additionally reconciles the
saved journals and namespace/copy accounting using only the new metadata copies.

## Representation and provenance boundary

`public_artifacts.json_native` makes a detached JSON-compatible value using
strict JSON serialization and parsing. `freeze_inputs` now normalizes before
both writing and returning its public result. This changes tuples to lists;
it does not erase substantive shape, mask, identity or other value differences.
The recovery does not invoke freeze_inputs again.

The new readless producer template must match the old failed intent's template
except evaluator_source and config path, with the same config SHA. Saved resolved
checkpoint identities, generated namespaces, provenance and serving plan are
inherited without regeneration. The projected new executable producer replaces
only evaluator_source and config with reviewed current values.

New inputs have exactly four allowed changed leaves: e0.path (the byte-identical
new E0 copy), config_path (the byte-identical config copy), producer_sha256, and
serving_contract.source_closure_sha256. Original E0 bytes and original producer/
evaluator identities remain separately recorded in handoff.rebindings. Original
E0 is inherited evidence, not proof that the new executable existed during the
failed attempt. Later legitimate checkpoint loads remain charged to their new
stages; metadata snapshot records do not prove today's payload bytes.

`qualify.py` dispatches explicitly to consume_handoff only for a saved_prefix
intent. The consumer authenticates the new handoff completion/report/artifacts,
uses bounded metadata reads, checks configured input paths and the exact five
old snapshot paths, then grants only those payload paths to the physical ledger.
It never fabricates or consumes an old capture completion.

## Four newly authored synthetic cases

The cases run first inside the admitted handoff; they are not run during source
preparation. Their names are fixed:

1. `tuple-list-builder-write-read-consumer`: actual handoff builder, JSON writes,
   synthetic new completion envelope and actual consumer. Invented metadata
   supplies unrelated historical records; no checkpoint exists or is accessed.
2. `changed-contract-leaf-rejected`: a changed shape on the returned observation
   is rejected by semantic comparison; tuple/list normalization remains allowed.
3. `missing-or-tampered-prefix-rejected`: missing inventory is rejected; then a
   substantive mutation of the newly saved synthetic input is rejected by the
   actual consumer's unchanged artifact hash binding.
4. `inherited-new-counters-separated`: inherited deserialization remains inherited;
   new work remains four tests, and combined accounting retains both.

The source-planned synthetic work is five final JSON files, six writes including
one intentional mutation, and 14 reads; aggregate fixture size is below 1 MiB.
These cases do not exercise the real old-prefix filesystem reader or establish
any checkpoint validity, gameplay parity, behavioral improvement or promotion.

## New outputs and audit boundary

New outputs are handoff-fixtures.json, handoff.json, inputs.json,
resolved-intent.json, byte-identical prefix copies, physical journal/report,
synthetic fixture files and standard stage report.json. All are manifest-bound;
the heartbeat stops before sealing and is excluded. Handoff records inherited
costs/status, new metadata costs, explicit representation/provenance rebindings
and five old snapshot descriptors. The standard report keeps inherited and new
physical counts separate and also exposes their sum. The independent audit reads
only authenticated new copies, not old evidence or checkpoint payloads.
