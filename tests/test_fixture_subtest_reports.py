"""Synthetic producer/consumer contract for pytest subtest reports in fixture rows.

No saved study evidence, checkpoint, model or game is read or run here.
"""

import copy
import json

import pytest

from research.task_aligned_challenger_20260924 import audit, qualify

MODULE = "tests/test_strict_seed_provenance.py"
CLASS = MODULE + "::StrictSeedProvenanceTests::"
DUPLICATE = CLASS + "test_rejects_duplicate_and_cross_namespace_ids"
NARROWING = CLASS + "test_rejects_narrowing_and_noninteger_ids_before_reads"
MODULES = [
    "tests/test_task_aligned_checkpoint_serving.py",
    "tests/test_task_aligned_live_contract.py",
    "tests/test_task_aligned_profile_bridge.py",
    MODULE,
    "tests/test_strict_provenance_integration.py",
]
NODES = [DUPLICATE, NARROWING] + [CLASS + f"test_other_{i}" for i in range(73)]


def legacy_rows(extra: dict | None = None) -> list[dict]:
    """Schema-1 rows shaped like pytest 9 output: int-zero subtests before a timed call."""
    extra = audit.LEGACY_SUBTEST_COUNTS if extra is None else extra
    rows = []
    for node in NODES:
        rows.append({"nodeid": node, "when": "setup", "outcome": "passed", "duration": 5e-05})
        for _ in range(extra.get(node, 0)):
            rows.append({"nodeid": node, "when": "call", "outcome": "passed", "duration": 0})
        rows.append({"nodeid": node, "when": "call", "outcome": "passed", "duration": 0.0165})
        rows.append({"nodeid": node, "when": "teardown", "outcome": "passed", "duration": 2e-04})
    return rows


CONTEXTS = {
    DUPLICATE: [
        {"msg": None, "kwargs": {"namespace": repr(name)}}
        for name in ("training", "pilot", "serving")
    ]
}


def explicit_rows(contexts: dict = CONTEXTS) -> list[dict]:
    rows = []
    for node in NODES:
        outer = {"outcome": "passed", "report_type": "TestReport", "subtest": None}
        rows.append({"nodeid": node, "when": "setup", "duration": 5e-05, **outer})
        for context in contexts.get(node, []):
            rows.append(
                {
                    "nodeid": node,
                    "when": "call",
                    "outcome": "passed",
                    "duration": 0,
                    "report_type": "SubtestReport",
                    "subtest": copy.deepcopy(context),
                }
            )
        rows.append({"nodeid": node, "when": "call", "duration": 0.0165, **outer})
        rows.append({"nodeid": node, "when": "teardown", "duration": 2e-04, **outer})
    return rows


def check_legacy(rows, subtests=audit.LEGACY_SUBTEST_COUNTS):
    return audit.fixture_case_rows(rows, MODULES, subtests, explicit=False)


def check_explicit(rows, subtests=CONTEXTS):
    return audit.fixture_case_rows(rows, MODULES, subtests, explicit=True)


def rejects(rows, message, explicit=False, subtests=None):
    if subtests is None:
        subtests = CONTEXTS if explicit else audit.LEGACY_SUBTEST_COUNTS
    with pytest.raises(ValueError, match=message):
        audit.fixture_case_rows(rows, MODULES, subtests, explicit=explicit)


def index(rows, node, when, nth=0):
    return [i for i, r in enumerate(rows) if r["nodeid"] == node and r["when"] == when][nth]


# --- legacy schema-1 saved shape -------------------------------------------------


def test_legacy_pinned_subtest_shape_is_accepted_with_exact_counts():
    counts = check_legacy(legacy_rows())
    assert len(counts) == 75
    assert {n: c for n, c in counts.items() if c} == {DUPLICATE: 3, NARROWING: 4}
    assert sum(counts.values()) == 7


def test_legacy_without_subtests_still_requires_exact_triple():
    assert sum(check_legacy(legacy_rows({}), subtests={}).values()) == 0
    rejects(legacy_rows(), "repeated or missing phase", subtests={})


@pytest.mark.parametrize("count", [2, 5])
def test_legacy_wrong_subtest_count_is_rejected(count):
    rejects(legacy_rows({**audit.LEGACY_SUBTEST_COUNTS, DUPLICATE: count}), "missing phase")


def test_legacy_extra_zero_call_on_undeclared_node_is_rejected():
    rejects(legacy_rows({**audit.LEGACY_SUBTEST_COUNTS, NODES[5]: 1}), "missing phase")


def test_legacy_repeated_measured_outer_call_is_rejected():
    rows = legacy_rows()
    rows[index(rows, DUPLICATE, "call", 0)]["duration"] = 0.0164
    rejects(rows, "legacy subtest report shape")


def test_legacy_zero_duration_outer_call_is_rejected():
    rows = legacy_rows()
    rows[index(rows, DUPLICATE, "call", 3)]["duration"] = 0
    rejects(rows, "legacy subtest report shape")


def test_legacy_float_zero_subtest_is_not_the_pytest_fingerprint():
    rows = legacy_rows()
    rows[index(rows, NARROWING, "call", 0)]["duration"] = 0.0
    rejects(rows, "legacy subtest report shape")


def test_duplicate_outer_execution_contiguous_is_rejected():
    rows = legacy_rows()
    at = index(rows, NODES[7], "teardown") + 1
    rows[at:at] = [dict(r) for r in rows if r["nodeid"] == NODES[7]]
    rejects(rows, "missing phase")


def test_duplicate_outer_execution_later_is_rejected():
    rows = legacy_rows()
    rows += [dict(r) for r in rows if r["nodeid"] == NODES[7]]
    rejects(rows, "interleaved or repeated")


def test_interleaved_node_rows_are_rejected():
    rows = legacy_rows()
    i = index(rows, NODES[3], "call")
    rows.insert(i, dict(rows[index(rows, NODES[4], "setup")]))
    rejects(rows, "interleaved or repeated")


@pytest.mark.parametrize("when", ["setup", "call", "teardown"])
def test_missing_phase_is_rejected(when):
    rows = legacy_rows()
    del rows[index(rows, NODES[9], when)]
    rejects(rows, "missing phase")


def test_subtest_after_outer_call_is_rejected():
    rows = legacy_rows()
    zero = rows.pop(index(rows, DUPLICATE, "call", 0))
    rows.insert(index(rows, DUPLICATE, "teardown"), zero)
    rejects(rows, "legacy subtest report shape")


@pytest.mark.parametrize("outcome", ["failed", "skipped"])
def test_failed_or_skipped_subtest_is_rejected(outcome):
    rows = legacy_rows()
    rows[index(rows, NARROWING, "call", 1)]["outcome"] = outcome
    rejects(rows, "failed/skipped")
    rows = explicit_rows()
    rows[index(rows, DUPLICATE, "call", 1)]["outcome"] = outcome
    rejects(rows, "failed/skipped", explicit=True)


def test_unexpected_module_and_undeclared_collection_are_rejected():
    rows = legacy_rows()
    for row in rows:
        if row["nodeid"] == NODES[10]:
            row["nodeid"] = "tests/test_other.py::test_x"
    rejects(rows, "unfrozen test module")
    rows = [r for r in legacy_rows() if r["nodeid"] != NARROWING]
    rejects(rows, "declared subtest node not collected")


def test_legacy_rows_with_unknown_or_missing_fields_are_rejected():
    rows = legacy_rows()
    rows[0]["report_type"] = "TestReport"
    rejects(rows, "provenance fields")
    rows = legacy_rows()
    del rows[1]["duration"]
    rejects(rows, "provenance fields")


# --- explicit schema-2 provenance ------------------------------------------------


def test_explicit_declared_contexts_are_accepted():
    counts = check_explicit(explicit_rows())
    assert {n: c for n, c in counts.items() if c} == {DUPLICATE: 3}


def test_explicit_rows_without_provenance_fields_are_rejected():
    rejects(legacy_rows({}), "provenance fields", explicit=True, subtests={})


def test_explicit_subtest_report_in_outer_position_is_rejected():
    rows = explicit_rows()
    rows[index(rows, DUPLICATE, "call", 3)]["report_type"] = "SubtestReport"
    rejects(rows, "outer fixture report provenance", explicit=True)


def test_explicit_extra_test_report_call_is_not_a_subtest():
    rows = explicit_rows()
    first = rows[index(rows, DUPLICATE, "call", 0)]
    first.update(report_type="TestReport", subtest=None)
    rejects(rows, "subtest provenance", explicit=True)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(subtest={"msg": None, "kwargs": {"namespace": "'pilot'"}}),
        lambda r: r.update(subtest=None),
        lambda r: r.update(report_type="RerunTestReport"),
    ],
    ids=["repeated-context", "missing-context", "unknown-type"],
)
def test_explicit_ambiguous_subtest_provenance_is_rejected(mutate):
    rows = explicit_rows()
    mutate(rows[index(rows, DUPLICATE, "call", 0)])
    rejects(rows, "subtest provenance", explicit=True)


def test_explicit_undeclared_subtests_are_rejected():
    rejects(explicit_rows(), "missing phase", explicit=True, subtests={})


def test_explicit_outer_report_with_context_is_rejected():
    rows = explicit_rows()
    rows[index(rows, NODES[4], "setup")]["subtest"] = {"msg": None, "kwargs": {}}
    rejects(rows, "outer fixture report provenance", explicit=True)


# --- validate_fixtures schema dispatch -------------------------------------------


def fixture_stage(results, monkeypatch, schema=1, collected=75):
    result = {
        "schema_version": schema,
        "status": "PASS",
        "exit_code": 0,
        "collected": collected,
        "modules": MODULES,
        "results": results,
    }
    monkeypatch.setattr(audit, "artifact", lambda stage, rel, records: result)
    counters = dict.fromkeys(audit.COUNTERS, 0)
    counters["test_cases"] = 75
    return {"report": {"counters": counters}}


def fixture_intent(source_sha=audit.LEGACY_SUBTEST_SOURCE[1], subtests=None):
    intent = {
        "qualification": {"expected_test_cases": 75},
        "producer": {"evaluator_source": {"source_manifest": {MODULE: source_sha}}},
    }
    if subtests is not None:
        intent["qualification"]["expected_subtests"] = subtests
    return intent


def test_validate_fixtures_labels_legacy_inference(monkeypatch):
    stage = fixture_stage(legacy_rows(), monkeypatch)
    summary = audit.validate_fixtures(fixture_intent(), stage, None)
    assert summary["cases"] == 75
    assert summary["subtest_reports"] == {DUPLICATE: 3, NARROWING: 4}
    assert summary["subtest_provenance"] == "schema1-structural-inference"


def test_validate_fixtures_unpinned_legacy_source_permits_no_subtests(monkeypatch):
    stage = fixture_stage(legacy_rows(), monkeypatch)
    with pytest.raises(ValueError, match="missing phase"):
        audit.validate_fixtures(fixture_intent("0" * 64), stage, None)
    stage = fixture_stage(legacy_rows({}), monkeypatch)
    summary = audit.validate_fixtures(fixture_intent("0" * 64), stage, None)
    assert summary["subtest_provenance"] == "none-permitted"


def test_validate_fixtures_physical_count_still_binds(monkeypatch):
    stage = fixture_stage(legacy_rows(), monkeypatch)
    stage["report"]["counters"]["test_cases"] = 76
    with pytest.raises(ValueError, match="fixture physical count"):
        audit.validate_fixtures(fixture_intent(), stage, None)


def test_validate_fixtures_schema2_requires_declared_inventory(monkeypatch):
    stage = fixture_stage(explicit_rows(), monkeypatch, schema=2)
    with pytest.raises(ValueError, match="declared subtest inventory"):
        audit.validate_fixtures(fixture_intent(), stage, None)
    summary = audit.validate_fixtures(fixture_intent(subtests=CONTEXTS), stage, None)
    assert summary["subtest_provenance"] == "recorded-report-type"
    with pytest.raises(ValueError, match="declared subtest inventory"):
        audit.validate_fixtures(fixture_intent(subtests={DUPLICATE: []}), stage, None)


@pytest.mark.parametrize("schema", [0, 3, "1"])
def test_validate_fixtures_unknown_schema_is_rejected(monkeypatch, schema):
    stage = fixture_stage(legacy_rows(), monkeypatch, schema=schema)
    with pytest.raises(ValueError, match="synthetic fixture completion"):
        audit.validate_fixtures(fixture_intent(), stage, None)


# --- producer round trip on a throwaway synthetic module -------------------------

SYNTHETIC = """
import unittest


class Cases(unittest.TestCase):
    def test_plain(self):
        pass

    def test_loop(self):
        for name in ("a", "b", "c"):
            with self.subTest(name=name):
                self.assertTrue(name)
"""


class Ledger:
    def __init__(self):
        self.counts = {"test_cases": 0}

    def charge(self, key):
        self.counts[key] += 1

    def flush(self):
        pass


def produce(tmp_path, monkeypatch, body):
    # A distinct name per test: nested sessions share this process's sys.modules.
    module = tmp_path / f"test_subtests_{tmp_path.name}.py"
    module.write_text(body)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setattr(qualify, "TEST_MODULES", (str(module),))
    ledger = Ledger()
    intent = {"qualification": {"expected_test_cases": 2}}
    # The nested session roots at tmp_path, so node IDs are module-relative.
    return qualify.run_synthetic, intent, out, ledger, module.name


def test_producer_records_subtest_provenance_accepted_by_consumer(tmp_path, monkeypatch):
    run, intent, out, ledger, module = produce(tmp_path, monkeypatch, SYNTHETIC)
    result = run(intent, out, ledger)
    assert result["schema_version"] == 2 and ledger.counts["test_cases"] == 2
    loop = module + "::Cases::test_loop"
    subtests = [r for r in result["results"] if r["report_type"] == "SubtestReport"]
    assert [r["nodeid"] for r in subtests] == [loop] * 3
    assert all(r["duration"] == 0 and type(r["duration"]) is int for r in subtests)
    declared = {loop: [{"msg": None, "kwargs": {"name": repr(n)}} for n in "abc"]}
    counts = audit.fixture_case_rows(result["results"], [module], declared, explicit=True)
    assert counts == {module + "::Cases::test_plain": 0, loop: 3}
    written = (out / "synthetic-results.json").read_text()
    assert '"SubtestReport"' in written


def test_producer_rejects_failed_subtest(tmp_path, monkeypatch):
    body = SYNTHETIC.replace("self.assertTrue(name)", "self.assertNotEqual(name, 'b')")
    run, intent, out, ledger, module = produce(tmp_path, monkeypatch, body)
    with pytest.raises(ValueError, match="failed or skipped"):
        run(intent, out, ledger)
    rows = json.loads((out / "synthetic-results.json").read_text())["results"]
    failed = [r for r in rows if r["outcome"] != "passed"]
    assert [r["report_type"] for r in failed] == ["SubtestReport"]
    assert failed[0]["subtest"] == {"msg": None, "kwargs": {"name": "'b'"}}
    # Pytest marks the outer test failed only later, in pytest_report_teststatus,
    # so its logged call row still reads "passed". Rejection therefore rests on the
    # subtest row, exit code and status, each of which the audit checks.
    outer = [r for r in rows if r["report_type"] == "TestReport" and r["when"] == "call"]
    # unittest orders test_loop first and -x stops the session after it.
    assert [(r["nodeid"], r["outcome"]) for r in outer] == [
        (module + "::Cases::test_loop", "passed")
    ]
    saved = json.loads((out / "synthetic-results.json").read_text())
    assert saved["exit_code"] != 0 and saved["status"] == "FAIL"
    with pytest.raises(ValueError, match="failed/skipped"):
        audit.fixture_case_rows(rows, [module], {}, explicit=True)


def test_producer_skipped_subtest_is_not_saved_as_pass(tmp_path, monkeypatch):
    body = SYNTHETIC.replace(
        "self.assertTrue(name)", "self.skipTest(name) if name == 'b' else None"
    )
    run, intent, out, ledger, module = produce(tmp_path, monkeypatch, body)
    with pytest.raises(ValueError, match="failed or skipped"):
        run(intent, out, ledger)
    saved = json.loads((out / "synthetic-results.json").read_text())
    # Pytest exits 0 here; the saved status must still say FAIL.
    assert saved["exit_code"] == 0 and saved["status"] == "FAIL"
    skipped = [r for r in saved["results"] if r["outcome"] == "skipped"]
    assert [r["report_type"] for r in skipped] == ["SubtestReport"]


def test_producer_unexpected_xfail_pass_is_rejected(tmp_path, monkeypatch):
    body = "import pytest\n\n\n@pytest.mark.xfail(reason='x')\ndef test_a():\n    pass\n\n\n"
    body += "def test_b():\n    pass\n"
    run, intent, out, ledger, _ = produce(tmp_path, monkeypatch, body)
    with pytest.raises(ValueError, match="failed or skipped"):
        run(intent, out, ledger)
    saved = json.loads((out / "synthetic-results.json").read_text())
    assert saved["status"] == "FAIL" and saved["exit_code"] != 0
