# Public challenger artifact producer

This is source for a future, separately admitted execution. No checkpoint, world,
fixture, model forward, game, or statistical calculation has been executed to
qualify this producer. The original completed lineage 6102 endpoint is fixed at
`8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f`.
The controller authenticates the intent, clean source commit and complete closure,
applies the physical ledger before entering these functions, and owns process
isolation, deadlines, resource caps, failures and independent audit.

## Inputs and APIs

`read_frozen_intent(path, expected_sha256)` authenticates resolved intent JSON bytes.
`resolve_captured_producer(intent, capture)` creates a detached derived binding:
only declared null checkpoint hashes are replaced, exact five paths and all six
ordered roles must match capture, and every known hash must agree. It preserves
the original producer digest and capture snapshot digest without mutating the
frozen intent. The capture controller saves/binds this resolved object and makes
all subsequent producer calls with it. The returned
intent has a `producer` object with these fields:

- `candidate`, `incumbent`, `checkpoint_pool`: each identity is `{path, sha256}`;
  pool order is fixed before any games. The incumbent can also occur in the pool.
- `config: {path, sha256}` names a separately declared deployment YAML. It must
  resolve exactly to the supplied full `profile: {descriptor, digest}`: public
  Watch, S6, H5000, capacity 10400, with honest normalization and source metadata.
  Existing YAML is not relabelled as though undeclared overrides had happened.
- `evaluator_source: {evaluator_sha256, source_manifest, closure_sha256, git_commit}`
  uses the strict consumer's complete closure, including all Python under `src/`
  and `web/backend/` and the admitted research/test instrumentation.
- `seed_namespaces` supplies training IDs, development16, shakedown4, pilot16,
  final120 and serving50. No producer generates or searches for seeds. The final
  reserve is ordered prospectively; only its prefix selected by pilot size runs.
- `seed_provenance` is the existing strict v1 descriptor: four authenticated metadata
  sources (`completed_evaluation`, `preview`, `training_intent`, `cz_report`), exact
  field inventories, recorded 25,087 training IDs and 160 selection IDs. The
  provenance consumer owns bounded metadata validation. Neither ancestral
  completeness nor geometry novelty is claimed.
- `serving_plan`: 50 explicit `{episode_id, serving_seed, mode}` objects in seed
  order, exactly one Watch and 49 Play. Scientific constants are source-fixed:
  NI fraction .05, MDE fraction .10, survival offsets -.02/+1, N floor40/cap120.

These settings are resolved from the prospective intent and admitted capture
before games. Unknown pool hashes cannot be guessed; admitted byte capture fixes
them. The controller must bind this resolved producer object and persisted inputs
in its own immutable stage receipts. `producer_sha256` prevents accidental reuse
of inputs with another resolved producer object; it is not a substitute for the
controller's intent and source authorization.

| Function | Result and physical behavior |
| --- | --- |
| `freeze_inputs(intent, capture, out, ledger)` | Reuses capture's five existing `checkpoint_snapshots` (standard E0 receipt fields); rehashes each snapshot once as an explicitly counted verification read, snapshots only config, reads/deserializes candidate once via reviewed serving loader, emits `e0.json` and `inputs.json`. Does not construct a network/game. |
| `run_shakedown(intent, out, ledger, *, inputs)` | First two shakedown IDs × three mixes × candidate/incumbent = 12 public rollout attempts. Saves each actual rollout result. It does not claim the other two serving episodes passed. |
| `run_serving(intent, inputs, episode, out, ledger, *, shakedown=False)` | Exactly one call in one fresh instrumented child; public serving receipt writer preserves success/failure. Qualification Watch and Play use shakedown indices2/3. A second call in the same process is rejected. |
| `run_development(intent, inputs, out, ledger)` | D16 incumbent only, all three mixes, 48 games; strict calibration artifact plus individual raw public rollout records. Nonpositive reference mass in any mix saves STOP and raises. |
| `run_pilot(intent, inputs, calibration, out, ledger)` | P16 paired, all three mixes, 96 games; strict pilot pairs and both actual rollout records. Calls existing `paired_delta_pilot_size`; writes PASS/STOP sizing. No rerun on an oversized pilot. |
| `assemble_serving_bundle(intent, inputs, receipts, out)` | Checks exact 50-reference order and receipt byte hashes; writes existing serving bundle schema. Strict consumer validates actual receipt contents. |
| `build_final_request(intent, inputs, calibration, pilot, serving, out)` | Writes strict request v3, first N of final reserve, all materialized rosters and four artifact byte bindings. Structural validation uses existing strict `_request`. |

Stage result envelopes carry `artifact: {path, sha256}` and the artifact `value`.
The input bundle holds E0 reference, checkpoint digest→agent-spec lookup, config
snapshot path/hash, profile, derived serving contract and producer settings digest.
Output directories for physical stage functions must be absent; all publications
use exclusive creation. A partial attempt is retained and not restarted in place.

## Existing authority and scoring

Every game calls `src.scripts.tournament_eval.rollout`; every serving episode calls
`write_serving_episode_receipt`. Rosters and world identities come from strict
consumer helpers, not a parallel implementation. The roster comprises frozen,
scripted and mixed designs with five opponent slots, GreedyFood scripted anchors,
and the strict alternating checkpoint/RandomSafe mixed-slot rules.

Calibration implements the exact strict consumer's reference formulas: scripted
incumbent mean mass × .05 for absolute NI; each mix's incumbent mean mass × .10
for its MDE; one per-mix candidate survival band from incumbent mean -.02/+1.
Pilot uses the existing paired-delta sizing method and its declared marginal
power, without asserting joint power. `N=max(40, required_final_worlds)` must be
≤120; otherwise STOP before final worlds. The whole fixed sample runs with no
interim candidate selection or success-based stopping.

After request construction, the controller must call the real
`freeze_strict_request` with E0, calibration, pilot and serving paths, then execute
the existing strict tournament path and independent audit. A producer PASS means
artifact production only. It is never a promotion verdict. The consumer reopens
and verifies checkpoint bytes, source closure and metadata; those later physical
reads/loads are additional budgeted work, not credited to earlier capture.

## Physical accounting and prospective bounds

`ledger.instrument()` is entered by the controller before physical work.
`with ledger.phase(label):` marks the stage and `ledger.call_episode(label, callable)`
charges the attempt before entering the public rollout/serving writer. Producers
do not manually charge instrumented loads, frames, forwards or constructions.
The operations ledger must include checkpoint header reads, native profile
validation, inference/policy loads, disposable Apex construction in the public
factory, and Play's initial Watch build before its Play rebuild. No optimizer
update or checkpoint save is authorized. All fresh-child ledgers require explicit
aggregation by the controller.

| Stage | Episode maximum | GameState update maximum |
| --- | ---: | ---: |
| Shakedown tournament | 12 | 60,000 |
| Qualification Watch + Play | 2 | 10,000 |
| Development | 48 | 240,000 |
| Pilot | 96 | 480,000 |
| Strict serving | 50 | 250,000 |
| Final | 6N, 240–720 | 30,000N, 1,200,000–3,600,000 |

These are game updates, not hero-only transition counts or model calls. A public
raster hero forward can evaluate all six live rows while vector opponents still
perform their own forwards. Serving Play additionally builds a disposable Watch
world but does not run it for 5000 frames. Conservatively each tournament update
has at most six forward calls and eleven forward rows; incumbent-only development
has at most six rows. Serving has at most one six-row forward per update. These
bounds do not omit constructor/load operations: operations must derive and freeze
separate caps for those before admission. Runtime and throughput remain unknown
until the separately admitted finite qualification, with no scientific thresholds
changed in response. No physical count in this document is an executed result.
