"""The base-commit check must flag a new test that passes without the change."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence

import pytest

from tools import check_new_tests_fail_on_base as tool

OLD = """
def helper():
    return 1

def test_kept():
    assert helper() == 1

def test_edited():
    assert helper() == 1

class TestGroup:
    def test_method(self):
        assert True
"""
NEW = """
def helper():
    return 1

def test_kept():
    # a comment is not a change
    assert helper() == 1

def test_edited():
    assert helper() == 1
    assert helper() != 2

def test_added():
    assert True

class TestGroup:
    def test_method(self):
        assert True

    def test_new_method(self):
        assert True
"""


def test_only_new_or_edited_test_functions_are_selected() -> None:
    assert tool.new_or_changed_tests(OLD, NEW) == [
        "test_edited",
        "test_added",
        "TestGroup::test_new_method",
    ]
    assert tool.new_or_changed_tests(OLD, OLD) == []
    assert tool.new_or_changed_tests(None, OLD) == [
        "test_kept",
        "test_edited",
        "TestGroup::test_method",
    ]


def test_short_summary_is_parsed_with_parameters_and_messages() -> None:
    out = "\n".join(
        [
            "tests/test_a.py .F",
            "PASSED tests/test_a.py::test_one",
            "PASSED tests/test_a.py::test_two[0.0]",
            "FAILED tests/test_a.py::test_two[-1] - AssertionError: got -1 - twice",
            "ERROR tests/test_b.py - ImportError: cannot import name 'new_thing'",
            "SKIPPED [1] tests/test_a.py:9: no gpu",
            "1 failed, 2 passed in 0.10s",
        ]
    )
    assert tool.parse_outcomes(out) == {
        "tests/test_a.py::test_one": "PASSED",
        "tests/test_a.py::test_two[0.0]": "PASSED",
        "tests/test_a.py::test_two[-1]": "FAILED",
        "tests/test_b.py": "ERROR",
    }


def test_passing_cases_are_listed_and_missing_results_are_not_counted_as_failing() -> None:
    selected = [
        "tests/test_a.py::test_one",
        "tests/test_a.py::test_two",
        "tests/test_a.py::test_three",
        "tests/test_a.py::test_skipped",
        "tests/test_a.py::test_inline_import",
        "tests/test_b.py::test_needs_new_import",
    ]
    raw_summary = "\n".join(
        [
            "PASSED tests/test_a.py::test_one",
            "PASSED tests/test_a.py::test_two[0.0]",
            "FAILED tests/test_a.py::test_two[-1] - AssertionError: bad",
            "FAILED tests/test_a.py::test_three - AssertionError: expected",
            "PASSED tests/test_a.py::test_one_more",
            "FAILED tests/test_a.py::test_inline_import - ImportError: cannot import name 'x'",
            "ERROR tests/test_b.py",
        ]
    )
    outcomes = tool.parse_outcomes(raw_summary)
    import_errors = tool.parse_import_errors(raw_summary)
    pass_on_base, could_not_import, not_reported = tool.classify(
        selected, outcomes, import_errors
    )
    assert pass_on_base == ["tests/test_a.py::test_one", "tests/test_a.py::test_two[0.0]"]
    assert could_not_import == [
        "tests/test_a.py::test_inline_import",
        "tests/test_b.py::test_needs_new_import",
    ]
    assert not_reported == ["tests/test_a.py::test_skipped"]


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _scratch_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "work")
    _git(root, "config", "user.email", "check@example.invalid")
    _git(root, "config", "user.name", "check")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "lib.py").write_text("def limit(x):\n    return x\n", encoding="utf-8")
    (root / "tests" / "test_lib.py").write_text(
        "from lib import limit\n\ndef test_old():\n    assert limit(1) == 1\n", encoding="utf-8"
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "tag", "base")
    # The change: negative input is now refused. One new test needs it, one does not.
    (root / "lib.py").write_text(
        "def limit(x):\n    if x < 0:\n        raise ValueError(x)\n    return x\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_lib.py").write_text(
        "import pytest\nfrom lib import limit\n\n"
        "def test_old():\n    assert limit(1) == 1\n\n"
        "def test_refuses_negative():\n    with pytest.raises(ValueError):\n        limit(-1)\n\n"
        "def test_proves_nothing():\n    assert limit(2) == 2\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_fresh.py").write_text(
        "def test_in_a_new_uncommitted_file():\n    assert True\n", encoding="utf-8"
    )
    return root


def test_check_runs_changed_tests_on_base_source_with_head_tests(tmp_path: Path) -> None:
    root = _scratch_repo(tmp_path)
    seen: dict[str, object] = {}

    def fake_runner(tree: Path, node_ids: Sequence[str]) -> str:
        # The tree must hold the base source and the HEAD (working tree) tests.
        seen["lib"] = (tree / "lib.py").read_text(encoding="utf-8")
        seen["tests"] = (tree / "tests" / "test_lib.py").read_text(encoding="utf-8")
        seen["fresh"] = (tree / "tests" / "test_fresh.py").is_file()
        seen["nodes"] = list(node_ids)
        seen["tree"] = tree
        return "\n".join(
            [
                "FAILED tests/test_lib.py::test_refuses_negative - Failed: DID NOT RAISE",
                "PASSED tests/test_lib.py::test_proves_nothing",
                "PASSED tests/test_fresh.py::test_in_a_new_uncommitted_file",
            ]
        )

    selected, pass_on_base, could_not_import, not_reported = tool.check(
        root, "base", runner=fake_runner
    )
    assert "raise ValueError" not in str(seen["lib"])
    assert "test_refuses_negative" in str(seen["tests"])
    assert seen["fresh"] is True
    assert seen["nodes"] == selected
    assert sorted(selected) == [
        "tests/test_fresh.py::test_in_a_new_uncommitted_file",
        "tests/test_lib.py::test_proves_nothing",
        "tests/test_lib.py::test_refuses_negative",
    ]
    assert pass_on_base == [
        "tests/test_fresh.py::test_in_a_new_uncommitted_file",
        "tests/test_lib.py::test_proves_nothing",
    ]
    assert could_not_import == []
    assert not_reported == []
    assert not Path(str(seen["tree"])).exists()  # the temporary worktree is removed
    listed = subprocess.run(
        ["git", "-C", str(root), "worktree", "list"], capture_output=True, text=True, check=True
    )
    assert len(listed.stdout.strip().splitlines()) == 1


def test_real_pytest_run_on_a_scratch_repository(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _scratch_repo(tmp_path)
    assert tool.main(["--base", "base", "--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "PASSES ON BASE: tests/test_lib.py::test_proves_nothing" in out
    assert "PASSES ON BASE: tests/test_lib.py::test_refuses_negative" not in out
    assert "3 new or changed test(s), 1 fail on base, 2 case(s) pass on base" in out
    # Without the tests that prove nothing, the check is clean; import errors on base are
    # reported separately rather than counted as failures.
    (root / "tests" / "test_fresh.py").unlink()
    text = (root / "tests" / "test_lib.py").read_text(encoding="utf-8")
    (root / "tests" / "test_lib.py").write_text(
        text.split("def test_proves_nothing")[0], encoding="utf-8"
    )
    (root / "new_mod.py").write_text("NEW_CONST = 7\n", encoding="utf-8")
    (root / "tests" / "test_new_mod.py").write_text(
        "from new_mod import NEW_CONST\n\ndef test_uses_new_const():\n    assert NEW_CONST == 7\n",
        encoding="utf-8",
    )
    assert tool.main(["--base", "base", "--root", str(root)]) == 0
    clean_out = capsys.readouterr().out
    assert "COULD NOT IMPORT ON BASE: tests/test_new_mod.py::test_uses_new_const" in clean_out
    assert (
        "2 new or changed test(s), 1 fail on base, 0 case(s) pass on base, "
        "1 could not import on base, 0 without a result"
    ) in clean_out
    (root / "tests" / "test_new_mod.py").unlink()
    # No change to any test: nothing to run.
    _git(root, "checkout", "--", "tests")
    assert tool.main(["--base", "HEAD", "--root", str(root)]) == 0
    assert "no new or changed tests" in capsys.readouterr().out
