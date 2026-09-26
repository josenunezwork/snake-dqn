# Fixture subtest reporting correction and audit-only protocol (draft)

Status: **PREPARED — SOURCE CORRECTION REVIEWED, AUDIT-ONLY WRAPPER IMPLEMENTED
AND REVISED AFTER ONE REVIEW (REVISION NOT RE-REVIEWED), NO INTENT PREPARED, NOT
AUTHORIZED, NOT EXECUTED.**

This document does not reopen admission-v4, reuse its deadline, or authorize any
execution. Admission-v4 stays `CLOSED_INVALID_STOP_AUDIT_FAILED_LIVE_RESULTS_PROVISIONAL`
(final seal `90bdbb358aeaf687510da53cc291b9e04652d047ed023ce408cc8f5b3e8dab5f`).
Its failed audit, failure records and costs are preserved unchanged.

## 1. Failure and cause

The v4 audit raised `fixture repeated or missing phase` in `validate_fixtures`.
It raised it on the carried schema-1 `fixtures_results.json`
(sha256 `513ea8b3d59cd819e6e3ab86e0b45b76d36ed251d089fb7db15c1d82b30fd2d6`).
That file has 75 nodes, 75 setup reports, 82 passed call reports and 75 teardown
reports.

Mechanism, verified by reading pytest 9.0.1 source (`_pytest/unittest.py`
`TestCaseFunction.addSubTest`, `_pytest/subtests.py`):

- Each unittest `subTest` passes through `addSubTest`.
- `addSubTest` builds `CallInfo(start=0, stop=0, duration=0, when="call")`.
- It then logs a `SubtestReport` through the same `pytest_runtest_logreport`
  hook the producer plugin uses, before the outer call report.

The producer kept only `nodeid/when/outcome/duration`. That discarded the report
class and the subtest context.

The saved rows match that mechanism exactly:

- Each extra row is a passed `call` with an **integer** `0` duration.
- The extra rows sit contiguously between setup and a float-timed outer call.
- `test_rejects_duplicate_and_cross_namespace_ids` has 3 extra rows and
  `test_rejects_narrowing_and_noninteger_ids_before_reads` has 4. Those are the
  subTest loop counts in the reviewed test file (sha256 `e1f7ed4f…c3fa4de`,
  bound in the carried admission-v3 producer source manifest).

## 2. What saved evidence can and cannot establish

| Question | Answer from saved evidence |
|---|---|
| Was any outer test executed twice through pytest's item protocol? | **No.** The fixture physical counter `test_cases = 75` is charged in `pytest_runtest_logstart`, which fires once per item protocol, and there are exactly 75 setup and 75 teardown rows. |
| Are the 7 extra rows `SubtestReport`s? | **Not recorded.** The report class and context were never saved. The integer-zero duration, the position and the source-matched counts are a strong structural fingerprint of pytest 9.0.1 `addSubTest`, but that is inference, not provenance. |
| Did every subtest pass? | Every saved row says `passed`, and the run's `exit_code` is 0. A failed subtest would have produced a `failed` SubtestReport row and a nonzero exit (verified synthetically; see §4). |
| Can explicit provenance be recovered without re-running tests? | **No.** Recovering it would need a fresh execution of the two fixture nodes under the schema-2 producer. That would be new evidence about the frozen source, and it is not proposed here (it would repeat completed checks). |

A corrected audit of the saved v4 evidence therefore cannot claim authenticated
subtest provenance. The corrected validator reports
`subtest_provenance: "schema1-structural-inference"` for this evidence, and any
closeout must carry that label.

## 3. Source correction (branch `task-aligned-subtest-report-boundary`: `4a4a21f` plus review fixes `ae9c7b6`)

Isolated checkout: `/Users/josenunez/.codex/worktrees/task-aligned-subtest-report-boundary/snake-dqn`,
based on the frozen `344a7974544669194889caca93f8ef8c4590a664`. The frozen
checkout is unchanged.

- **Producer** `qualify.run_synthetic`: writes `schema_version: 2`. Every row adds
  `report_type` (`type(report).__name__`) and `subtest`, which is either
  `{msg, kwargs: {k: repr(v)}}` or `null`, with `msg` stored as `str` or `null`.
  It also runs pytest with `xfail_strict=true`, and sets `status` from the rows
  as well as the exit code, because a skipped subtest leaves pytest's exit code
  at 0.
- **Consumer** `audit.fixture_case_rows` plus `validate_fixtures`:
  - Each node's rows must be contiguous, in the form
    `setup, N × subtest call, one outer call, teardown`.
  - N comes from a declaration; it is never inferred from the rows.
  - Every row must be `passed`, and its key set must be exact for its schema.
  - Every node must come from a frozen module, and every declared node must be
    collected.
  - The summary adds `subtest_reports` and `subtest_provenance`.
  - **Schema 2**: outer rows must be `TestReport` with `subtest: null`. Subtest
    rows must be `SubtestReport` with contexts equal, in order, to
    `intent.qualification.expected_subtests[node]`. A missing inventory is a
    `require` failure. No admitted intent declares one yet, so schema 2 is
    producer-side only until a future admission does.
  - **Schema 1**: subtest rows must be integer `0`, and the outer call must be a
    float. Counts come only from `LEGACY_SUBTEST_COUNTS`, which applies only when
    the authenticated intent pins `tests/test_strict_seed_provenance.py` to
    `e1f7ed4f…`. Otherwise no subtests are permitted.
- Unchanged: heartbeat validation (fail-closed exact triple; the heartbeat
  module has no subTest), the stage physical-count binding, and every other
  audit check.

## 4. Focused synthetic coverage (`tests/test_fixture_subtest_reports.py`, 39 cases)

No saved evidence, checkpoint, model, game, or frozen qualification module is
read or run.

- Accepts: the exact v4 shape (75 nodes, 3+4 int-zero calls); a schema-1 run with
  no subtests; schema-2 declared contexts; a producer round trip on a throwaway
  unittest module.
- Rejects duplicate outer execution: a contiguous duplicate triple; a later
  repeat; interleaved rows; a second measured call; a zero-duration outer call;
  a `TestReport`-typed extra call in schema 2.
- Rejects missing phases: setup, call or teardown each removed.
- Rejects failed or skipped subtests: in schema 1 and schema 2; also end to end,
  where the producer raises, `exit_code != 0` and `status FAIL`.
- Rejects unexpected nodes: an unfrozen module; a declared node not collected;
  extra calls on an undeclared node; count ±1; an unpinned legacy source.
- Rejects malformed or ambiguous provenance: extra or missing row keys; a
  float-zero legacy "subtest"; a subtest placed after the outer call;
  `SubtestReport` in an outer position; an outer row with context; a repeated,
  missing or unknown-type context; an undeclared schema-2 inventory; an unknown
  schema version.
- Producer end to end: a skipped subtest is saved as `status FAIL` despite
  exit code 0; an unexpected xfail pass is rejected (`xfail_strict`).
- Documented producer behavior: on a failing subtest, pytest flips the outer
  outcome only later (`pytest_report_teststatus`), so the logged outer call row
  still reads `passed`. Rejection relies on the `failed` SubtestReport row, the
  exit code and the status, and the audit checks all three.

Runtime check executed: `pytest tests/test_fixture_subtest_reports.py` →
39 passed, stable across repeats.

### Independent review record

- **Lane A** (read-only, frozen source against the saved v4 records): found no
  content failure after `validate_fixtures`, and five blockers to rerunning under
  v4 (§5). Its read-set estimate is used in §6.
- **Lane B** (adversarial review of `4a4a21f`, synthetic probes only) found no
  blocker. The schema-1 int-zero fingerprint held under probe, and the source pin
  was judged not to overclaim. Fixes applied in `ae9c7b6`:
  - xfail/xpass accepted as a pass → `xfail_strict=true`.
  - Saved `status` PASS on a skipped subtest → status derived from rows.
  - Schema-2 missing inventory raised `KeyError` → `require`.
  - Non-string `msg` → coerced to `str`.

  Not changed: `repr` kwargs are unambiguous for the pinned values and fail
  closed for address-bearing reprs. Subtests from the `subtests` fixture have
  float durations and are rejected under schema 1, which is fail-closed and
  irrelevant to the pinned `self.subTest` nodes.
- The review fixes in `ae9c7b6` have not had a second independent review.

## 5. Why the corrected validator cannot simply be rerun as the v4 audit

This was verified by independent read-only review of the frozen source against
the saved v4 records. Every check *after* `validate_fixtures` statically passes
on the saved records, but:

1. `audit.py:326-329` rejects a root with `run/failure.json`, which v4 has by
   design.
2. `source_authentication` (`audit.py:242-291`) binds audit.py's own bytes to
   `intent.source_sha256`. A corrected audit.py cannot authenticate under the v4
   intent.
3. `attempt_id == "admission-v4"` is hard-coded, and every stage's
   `intent_sha256` must equal the audited intent's hash.
4. `runner.py` cannot relaunch: it creates its root with `exist_ok=False`,
   checks against the closed v4 deadline, and checks sources.
5. `audit/output/` inside the sealed v4 tree already holds `failure.json` and
   `heartbeat.json`. A rerun there would overwrite or add files inside sealed
   evidence.

## 6. Audit-only admission (implemented in `audit_only.py`; not executed)

The specification below is now implemented in
`research/task_aligned_challenger_20260924/audit_only.py`, with a small
default-preserving parameterisation of `audit.py`. It still needs independent
review, a prepared intent and explicit authorization before any run.

### 6.1 `audit.py` changes (v4 semantics unchanged)

- `validate_saved_qualification(intent, intent_sha, root, heartbeat, *, records,
  audit_source, expected_root_failure)` is the unchanged validator chain from
  `audit_qualification`, extracted so it writes nothing. `audit_qualification`
  and `main` call it with no keywords and build the same evidence and report.
- `validate_stages(..., *, expected_root_failure=None)`. With the default, the
  old rule stands: `run/failure.json` or `run/completed.json` is rejected. With
  a pinned sha256, `completed.json` is still rejected, and `failure.json` must
  exist with those bytes. Its content must be exactly the known controller
  record: keys `error/retry_authorized/status/utc`, `INVALID_STOP`,
  `RuntimeError: failed or ambiguous child`, `retry_authorized: false`. Its time
  must fall after the last completed stage and before the v4 deadline.
- `source_authentication(intent, *, audit_source=None)`. The default still
  requires this file's own path in the frozen closure. The audit-only child
  passes the **frozen** `audit.py` path under the v4 repo. It re-hashes the
  whole frozen `344a797` closure exactly as before. This is a fourth
  self-binding that §5 did not list: the corrected audit.py runs from a
  different path, so it can never appear in the v4 closure.

### 6.2 Intent (`audit_only.py prepare`, write-once to `audit-only-v5/intent.json`)

`build_intent` is pure; `validate_intent` rejects any other shape. The fields
are:

- `schema` (`task-aligned-bridge-audit-only/v1`), `attempt_id` (`audit-only-v5`)
  and `study_id`.
- `prepared_utc` and an explicit, prospective `deadline_utc`. The window must be
  between 420 s and 7200 s.
- `output_root`, and `output_dir` = `output_root/output`. Both must lie outside
  `admission-v4/`, and neither may contain the other.
- `audited`: the v4 admission root; the v4 intent path and sha (`8bda18fb…`);
  the final-seal path and sha (`90bdbb35…`); the seal-bound
  `failure-attestation.json` path and sha (`b71dd5b1…`); a `run/started.json`
  pin; the v4 run root; `admission-v4`; source revision `344a797…`; and the seal
  status.
- `prior_failure_files`: the sha256 of `run/failure.json` and of every file in
  `run/audit/` (admitted, started, supervisor, child.log, output/failure,
  output/heartbeat). `root_failure_path` names the root record. `prepare`
  requires every one of these that the attestation records (the root failure and
  the five audit-stage files) to equal the attested hash. Only
  `run/audit/output/heartbeat.json` and `run/started.json` are pinned on first
  use; both are small and reviewable.
- `audit_source`: the repo, the git commit, and the sha256 of `audit.py`,
  `audit_only.py` and `heartbeat.py`. `prepare` requires each file's bytes to
  equal its blob at that commit.
- `supervisor_source`: the path and sha of the shared `supervise.py`. `prepare`
  requires the sha to equal the v4 intent's `source_sha256` entry for that path
  (`487385d5…`), and the child checks the same.
- `python`.
- `caps`, exact: `audit_seconds` 300, `handoff_reserve_seconds` 120,
  `max_json_reads` 120, `max_json_bytes` 4 MiB, `rss_bytes` 8 GiB, available
  RAM ≥ 9.6 GiB, CPU 2 intraop / 1 interop, one child, poll 0.2 s, grace 5 s,
  and zero checkpoint payload reads, model constructions, games and pytest runs.
  A stat-only count of the saved v4 run records (outside `run/audit/`) gives 87
  JSON/config files and about 2.6 MB; with the three admission records and seven
  pinned files, the total is bounded by about 97 reads, under both caps.
- `read_scope`: the read caps cover the v4 intent, the seal, the attestation, the
  pinned files and every record under `run/`. Source-closure hashing is reported
  separately.
- `scope`: interface/accounting only. It carries the shared-world caveat, the
  expected label `schema1-structural-inference`, and no gameplay, behavioral or
  promotion claim.
- `authorization` (`quote`, `recorded_utc` ≤ prepared), `retry_authorized: false`
  and `promotion: false`.

The `run` command also compares the intent against hard pins: the v4 root, the
two v4 shas, the `audit-only-v5` root, the supervisor path and the interpreter.

### 6.3 `run` (parent) and `child`

1. It verifies the intent sha given on the CLI, validates the intent, and checks
   that the intent sits at `output_root/intent.json`.
2. It hashes its own closure, and requires the loaded `audit_only`, `audit` and
   `heartbeat` module files to be exactly that closure.
3. It requires the deadline to leave 300 s + 120 s. It requires the output root
   to be a real directory that resolves to itself (not a symlink), with a
   non-symlink intent, and to resolve outside `admission-v4/`. Refusals up to
   this point leave no record.
4. It installs SIGTERM/SIGHUP handlers and then creates `output/` with
   `exist_ok=False`, so a second run always refuses. From here on, every outcome
   ends in `failure.json` or PASS, followed by `closeout.json`. A failure writing
   `started.json` is included. The handlers raise once. Inside the watchdog, the
   signal becomes `watchdog_error` and the child's process group is stopped.
   Then the slots are closed and both records are written. Later signals are
   recorded and ignored during closeout. The previous handlers are restored.
5. It checks the supervisor sha and executes the helper module from exactly
   those verified bytes (no second read). It never calls the supervisor's main.
   It takes `capacity_environment(2)`, runs `capacity_preflight(9.6)`, and takes
   a stat-only snapshot of the whole `admission-v4/` tree (path, kind, size,
   mtime_ns, mode, inode; no payload reads). An unreadable directory raises
   instead of being skipped. `ctime_ns` is recorded and any change is reported
   as advisory only (`v4_ctime_changed_paths_advisory`).
6. It runs `acquire_all_slots`, then re-checks the deadline, the intent and the
   sources, and runs `capacity_preflight` again → `admitted.json`, which carries
   a fresh 128-bit `child_nonce`.
7. It launches one child in a new process group:
   `python -I -B -X pycache_prefix=<output>/child-pycache-unused audit_only.py child … --nonce`.
   The prefix does not exist, so the child compiles the authenticated `.py`
   bytes and never loads cached bytecode. The child has a 300 s wall cap. Group
   RSS, available RAM and the descendant count are sampled every 0.2 s. On any
   breach the group gets SIGTERM, then SIGKILL after 5 s. The slots are closed
   in `finally`.
8. Before it reads any evidence, the child refuses unless it is that supervised
   launch. It exits 1 and **writes nothing** if any of these fail:
   - `--result` equals the hard-constant `audit-only-v5/output/child-result.json`
     and does not resolve into `admission-v4/`;
   - `output/` is a real directory that resolves to itself;
   - `started.json`, `admitted.json` and `child.log` exist, and
     `child-result.json` does not;
   - `started.json.pid` equals the child's parent pid;
   - the nonce equals `admitted.json.child_nonce`.

   A standalone `child` invocation therefore cannot give a silent dry run or a
   verdict peek.
9. The child then authenticates the intent and its own bytes, and reads the v4
   intent and the final seal. The seal must bind that intent sha and be closed
   with no retry or promotion. The v4 closure must bind the supervisor sha. The
   child hashes each pinned prior-failure file and requires `run/audit/` to
   contain exactly those files. It requires `audit/output/failure.json` to be
   exactly the diagnosed record (`fixture repeated or missing phase`, stage
   `audit`, INVALID_STOP, no retry).
10. **Sealed anchor.** The child reads `failure-attestation.json` with the pinned
    sha, and requires the seal to bind that sha. It requires the attestation's
    schema, attempt, study, intent sha, source revision, status and closed
    window, with no audit completion, retry, promotion or qualification claim.
    Its `root_failure_sha256` must equal the `run/failure.json` pin, and its
    `root_failure` must equal the saved root record. Its `audit_failure` must
    equal the saved audit failure. Its stage inventory must be
    heartbeat/shakedown/watch/play/audit, and its audit-stage
    started/admitted/supervisor/log/failure hashes must equal the pins.
11. Next, the child pre-reads `run/started.json` (pinned) and `run/failure.json`
    into the same `CappedRecords` used by the validators. It also pre-reads each
    completed stage's `started.json`, `admitted.json`, `completed.json`,
    `supervisor.json` and `output/report.json`, each with its **attested**
    hash. The validators therefore see only cached, authenticated bytes. A
    `completed.json` (with a matching report and artifacts) rewritten after the
    seal fails here. After `validate_saved_qualification` (pinned root failure,
    frozen audit path), the attested hashes are re-compared with the cache.
    Every read is charged to a shared ledger against the caps *before* its bytes
    are read. The child fails if torch, numpy, src, psutil, pytest or _pytest is
    loaded. It writes one `child-result.json` with `O_NOFOLLOW`. That result
    always carries the ledger summary, PASS or INVALID_STOP. On PASS it also
    carries `authenticated_files` (every path → sha read) and
    `attested_stage_files`.
12. After the child, the parent re-snapshots `admission-v4/` and requires it to
    be identical. It re-verifies the intent and sources, and requires a natural
    exit 0 within the cap with no sampled descendants. It re-checks the read
    counts against the caps. It then writes write-once `audit-evidence.json` +
    `report.json` (PASS) or `failure.json` (INVALID_STOP), and always writes
    `closeout.json`.
    - The closeout holds elapsed seconds and the remaining seconds to the
      deadline at launch and at handoff. It also holds child supervision (exit
      code, termination, peak RSS, maximum descendants, minimum available RAM),
      both snapshot digests, and reads and bytes. On failure these come from
      `child-result.json` when it parses, else `"unknown"`.
    - `failure.json` records `interrupted_by_signal`,
      `report_written_before_failure` and `evidence_written_before_failure`.
    - `closeout.json` and `failure.json` take precedence over any `report.json`
      left by a failed write.

    There is no retry path.

`report.json`, `audit-evidence.json` and `closeout.json` all repeat the
non-claims:

- `qualification_scope` (interface/accounting on saved evidence);
- `world_scope` (shakedown indices 2/3 are shared with Watch/Play);
- `v4_seal_status`, and `admission_v4_reopened_or_requalified: false`;
- false `gameplay_qualification_claim`, `behavioral_improvement_claim`,
  `promotion_authority` and `retry_authorized`.

The evidence also carries:

- `subtest_provenance` and `fixture_subtest_reports`;
- `zero_work_basis`. The zero checkpoint/model/game/pytest fields are structural
  guarantees (the Records suffix whitelist, the forbidden-module check, one
  launch with zero sampled descendants), not measured counters.

| Reusable as saved (read-only) | Not reusable |
|---|---|
| All four v4 completed stage receipts, reports, supervisor and physical records (anchored by the sealed attestation) | The v4 intent as *audit authority* for a new audit source |
| 24 carried records, including schema-1 `fixtures_results.json` | The v4 root as a write location; `run/audit/output/` |
| `heartbeat-results.json` (7 cases) and the shakedown, Watch and Play receipts and parity reports | The v4 deadline, controller PID 44630, `runner.py` relaunch |
| Frozen source closure at `344a797` (hash-verified by the audit) | Any game replay, model reload, checkpoint recapture, test rerun or namespace regeneration |

New numerical evidence needed: **none**. The only new evidence is the audit-only
run's own read log and verdict.

### 6.4 Synthetic coverage (`tests/test_audit_only.py`, 31 cases, ~3 s)

Everything runs under `tmp_path`. The synthetic admission-v4 is sealed: a seal
binds an attestation that records every stage receipt hash. The supervisor
module and the child process are synthetic. The cases cover:

- **Intent:**
  - determinism and binding, including the attestation and `run/started.json`
    pins;
  - retry, promotion, cap and binding edits rejected;
  - output under v4 rejected;
  - an output root symlinked into v4 refused before any write;
  - a pin mismatch (v4 identity, interpreter) or a wrong CLI sha rejected;
  - a deadline too close, at build and at run.
- **Source identity:**
  - own-source tamper, and a moved closure, rejected before `output/` exists;
  - the supervisor executed from verified bytes, not from disk;
  - the child command ignores cached bytecode;
  - pytest is a forbidden module.
- **Child guards:**
  - a foreign result path (inside v4) refused with no write, under both the real
    and the synthetic pins;
  - a standalone child refused with no evidence read and no write when:
    `output/` is missing, the parent pid is wrong, the nonce is wrong, or a
    result already exists;
  - a wrong intent sha records INVALID_STOP;
  - a failing child still reports its read counts.
- **Prior failure:**
  - a sha mismatch, a missing file, or an unpinned extra file rejected;
  - a prior audit failure other than the diagnosed record rejected.
- **Sealed anchor:**
  - a rewrite after the seal of a stage `completed.json`, `report.json` or
    `supervisor.json`, or of `run/started.json`, rejected before the validators
    run;
  - attestation mismatches rejected: root-failure sha, root-failure content,
    audit-stage hash, intent sha, stage inventory, rewritten bytes, or a sha the
    seal does not bind;
  - prepare-time pin cross-check against the attestation.
- **Unchanged behaviour:**
  - the old strict root rule without the override;
  - the override requiring the exact bytes, the known content and no
    `completed.json`;
  - the default `source_authentication` self-binding;
  - the child's evidence plumbing (pins, frozen audit path, attested cache,
    authenticated-file map, provenance label, exact read count).
- **Supervised run:**
  - read and byte cap overflow, both in the ledger and as reported by the child
    (reads still recorded in the closeout);
  - a PASS run with non-claims in report, evidence and closeout, and a second run
    refused with files unchanged;
  - v4 tree mutation detected, and an unreadable directory raising;
  - a failed child result copied into the closeout reads;
  - a child that spawns a descendant closes the attempt;
  - a timeout that kills the process group and yields `failure.json`, with one
    launch, no retry and reads `"unknown"`;
  - SIGTERM to the parent: the child group is stopped, the slots are closed,
    `failure.json` and `closeout.json` are written, and the handlers are
    restored.

Runtime check executed:
`pytest tests/test_audit_only.py tests/test_fixture_subtest_reports.py` →
70 passed (~3 s).

### 6.5 Second review disposition

The second review's evidence-integrity, fail-closed and scope findings were
applied:

- **Blocker, sealed attestation anchor:** fixed (§6.3 steps 10–11).
- **Unvalidated child result path:** fixed (step 8).
- **Standalone child dry run:** fixed (step 8, with a pid and nonce).
- **Symlinked output boundary:** fixed (step 3).
- **SIGTERM/SIGHUP orphaning:** fixed (step 4). `runner.py` keeps its existing
  gap, which is out of scope here.
- **Read counts on failure:** fixed (steps 11–12).
- **`report.json` non-claims:** fixed.

Nits applied:

- `os.walk` errors raise, and ctime is advisory;
- the diagnosed prior-audit failure content is checked;
- the supervisor is executed from verified bytes;
- report-before-failure is flagged and closeout/failure precedence is stated;
- the `started.json` write sits inside the closeout path;
- bytecode caching is bypassed;
- remaining seconds are recorded at launch and at handoff;
- supervisor and interpreter pins, with a supervisor cross-check against the v4
  closure;
- pytest is a forbidden module, descendants are sampled, and the zero-work basis
  is labelled.

## 7. Unexecuted work

- Audit-only wrapper: implemented and revised after one independent review. The
  revision has **not been re-reviewed**.
- `prepare` was not run: no intent exists and `audit-only-v5/` was not created.
  Preparing needs a fresh deadline and an explicitly recorded authorization.
- `run` and `child` have never been executed against saved evidence. The
  corrected validators have still only been run on synthetic rows. The only
  CLI invocation was a `child` refusal smoke check on a scratch result path,
  which was refused by the path guard before any read or write.
- Nothing is promoted, pushed or published. Apex/vector61 remains the incumbent.
