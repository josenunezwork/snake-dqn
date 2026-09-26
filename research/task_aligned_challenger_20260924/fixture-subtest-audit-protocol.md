# Fixture subtest reporting correction and audit-only protocol (draft)

Status: **PREPARED — SOURCE CORRECTION REVIEWED, AUDIT-ONLY ADMISSION NOT
IMPLEMENTED, NOT AUTHORIZED, NOT EXECUTED.**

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

## 6. Proposed audit-only admission (requires separate review and explicit authorization)

**Not yet implemented.** It needs its own reviewed wrapper, specified here:

- New attempt ID (for example `audit-only-v5`) and a **new output root** outside
  `admission-v4/`. It writes nothing under `admission-v4/`.
- New intent binding:
  - the corrected audit source closure (`ae9c7b6` plus the wrapper);
  - the v4 intent, read-only, by sha `8bda18fb…`;
  - `run/started.json`, the four completed stage receipts, and their artifact
    manifests;
  - `run/failure.json` and `run/audit/*` as **expected prior-failure evidence**,
    not errors.
- The wrapper calls the existing validators with the v4 intent as the audited
  object. It replaces only the three self-binding checks in §5 items 1-3, each
  with an explicit audit-only equivalent.
- Fresh prospective deadline. The v4 deadline and controller PID 44630 are never
  used.
- Caps:
  - one audit process, 300 s, plus a separate 120 s handoff reserve;
  - reads limited to the 77 declared JSON/config files (~2,694,406 bytes; exact
    list and byte total to be frozen in the intent) plus source-closure hashing;
  - zero checkpoint payload reads, model constructions, games or pytest runs;
  - CPU 2 intraop / 1 interop, RSS ≤ 8 GiB, available RAM ≥ 9.6 GiB, through the
    shared locks and Mac supervisor.
- Outcomes:
  - PASS means *interface/accounting audit PASS on saved v4 evidence, fixture
    subtest provenance = structural inference*. It is not qualification of
    gameplay, not independent world coverage, and not promotion.
  - FAIL closes the audit-only admission with no retry.

| Reusable as saved (read-only) | Not reusable |
|---|---|
| All four v4 completed stage receipts, reports, supervisor and physical records | The v4 intent as *audit authority* for a new audit source |
| 24 carried records, including schema-1 `fixtures_results.json` | The v4 root as a write location; `run/audit/output/` |
| `heartbeat-results.json` (7 cases) and the shakedown, Watch and Play receipts and parity reports | The v4 deadline, controller PID 44630, `runner.py` relaunch |
| Frozen source closure at `344a797` (hash-verified by the audit) | Any game replay, model reload, checkpoint recapture, test rerun or namespace regeneration |

New numerical evidence needed: **none**. The only new evidence is the audit-only
run's own read log and verdict.

## 7. Unexecuted work

- Audit-only wrapper: not written and not reviewed.
- Audit-only intent, admission and authorization: none exist.
- The corrected validator has never been run on the saved v4 files; only on
  synthetic rows.
- Nothing is promoted, pushed or published. Apex/vector61 remains the incumbent.
