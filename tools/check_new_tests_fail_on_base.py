"""List new or changed tests that already pass on the base commit's source.

A test written for a fix or a guard must fail without it. This script takes the
tests added or changed since ``--base``, runs them against the base version of
everything outside ``tests/``, and lists each one that passes there: such a test
does not test the change.

    PYTHONPATH=. ./venv/bin/python tools/check_new_tests_fail_on_base.py --base main

How: a temporary git worktree is created at the base commit, the files under
``tests/`` that differ at HEAD are copied over it, and pytest runs only the new
or changed test functions there. Exit 0 when none of them passes on base, 1 when
at least one does, 2 when nothing could be run. A test whose body was only tidied
is listed too; say so in the review instead of silencing the script. Tests of
code under ``tests/`` (such as test helpers or fixtures under ``tests/``) cannot
be checked this way because all changed ``tests/`` files are copied onto base.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Callable, Optional, Sequence

TESTS_DIR = "tests"
TEST_FILE_RE = re.compile(r"(^|/)(test_[^/]*|[^/]*_test)\.py$")
SUMMARY_RE = re.compile(r"^(PASSED|FAILED|ERROR|XPASS|XFAIL) (.+?)(?: - (.*))?$")
IMPORT_ERROR_RE = re.compile(r"^(?:ImportError|ModuleNotFoundError)\b")
NOT_PASSING = ("FAILED", "ERROR", "XFAIL")

Runner = Callable[[Path, Sequence[str]], str]


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def collect_test_functions(source: str) -> dict[str, str]:
    """Map ``name`` or ``Class::name`` to a dump of each test function's code."""
    found: dict[str, str] = {}

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test"):
                    found[prefix + node.name] = ast.dump(node)
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                visit(node.body, f"{prefix}{node.name}::")

    visit(ast.parse(source).body, "")
    return found


def new_or_changed_tests(old_source: Optional[str], new_source: str) -> list[str]:
    """Test functions of ``new_source`` that are absent from, or differ in, ``old_source``.

    Comments and blank lines do not count as a change; decorators, arguments and the
    body do. A change to a helper or fixture is not traced to the tests that use it.
    """
    old = collect_test_functions(old_source) if old_source is not None else {}
    return [
        name for name, dump in collect_test_functions(new_source).items() if old.get(name) != dump
    ]


def parse_outcomes(pytest_output: str) -> dict[str, str]:
    """Read the ``-rA`` short summary: node id (with parameters) to outcome."""
    outcomes: dict[str, str] = {}
    for line in pytest_output.splitlines():
        match = SUMMARY_RE.match(line.strip())
        if match:
            outcomes[match.group(2)] = match.group(1)
    return outcomes


def parse_import_errors(pytest_output: str) -> set[str]:
    """Return node/file targets whose ``-rA`` short summary reports an import error."""
    targets: set[str] = set()
    for line in pytest_output.splitlines():
        match = SUMMARY_RE.match(line.strip())
        if match and match.group(1) in ("FAILED", "ERROR"):
            reason = (match.group(3) or "").strip()
            if IMPORT_ERROR_RE.match(reason):
                targets.add(match.group(2))
    return targets


def classify(
    selected: Sequence[str],
    outcomes: dict[str, str],
    import_errors: Collection[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Split results into ``(pass_on_base, could_not_import, not_reported)``.

    ``pass_on_base`` holds every reported case of a selected test that passed.
    ``could_not_import`` holds selected tests whose file could not be imported/collected
    on base or whose execution failed with ``ImportError``/``ModuleNotFoundError``.
    ``not_reported`` holds selected tests with no outcome at all (skipped or
    deselected on base), which therefore prove nothing either way.
    """
    pass_on_base: list[str] = []
    could_not_import: list[str] = []
    not_reported: list[str] = []
    for node in selected:
        cases = {k: v for k, v in outcomes.items() if k == node or k.startswith(node + "[")}
        if not cases:
            # A file that cannot be imported on base is reported once, as an error.
            if outcomes.get(node.split("::")[0]) in NOT_PASSING:
                could_not_import.append(node)
                continue
            not_reported.append(node)
            continue
        passing = sorted(k for k, v in cases.items() if v not in NOT_PASSING)
        pass_on_base.extend(passing)
        if not passing and all(k in import_errors for k in cases):
            could_not_import.append(node)
    return pass_on_base, could_not_import, not_reported


def changed_test_paths(root: Path, base: str) -> tuple[list[str], list[str]]:
    """Paths under ``tests/`` that differ from ``base``: ``(present_now, deleted)``."""
    raw = _git(root, "diff", "--name-status", "-z", "--no-renames", base, "--", TESTS_DIR)
    parts = [part for part in raw.split("\0") if part]
    present = [path for status, path in zip(parts[::2], parts[1::2]) if status != "D"]
    deleted = [path for status, path in zip(parts[::2], parts[1::2]) if status == "D"]
    untracked = _git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", TESTS_DIR)
    present += [path for path in untracked.split("\0") if path]
    return sorted(set(present)), deleted


def select_tests(root: Path, base: str, paths: Sequence[str]) -> list[str]:
    """Pytest node ids of the new or changed test functions in ``paths``."""
    selected: list[str] = []
    for path in paths:
        if not TEST_FILE_RE.search(path):
            continue
        shown = subprocess.run(
            ["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True, text=True
        )
        old_source = shown.stdout if shown.returncode == 0 else None
        new_source = (root / path).read_text(encoding="utf-8")
        selected += [f"{path}::{name}" for name in new_or_changed_tests(old_source, new_source)]
    return selected


def run_pytest(tree: Path, node_ids: Sequence[str]) -> str:
    """Run the selected tests in ``tree`` and return pytest's text output.

    One pytest process per test file: a file that cannot be imported on base makes
    pytest refuse the whole command line, which would hide the other files' results.
    """
    env = dict(os.environ, PYTHONPATH=str(tree), PYTHONDONTWRITEBYTECODE="1")
    by_file: dict[str, list[str]] = {}
    for node in node_ids:
        by_file.setdefault(node.split("::")[0], []).append(node)
    output = []
    for nodes in by_file.values():
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-rA", "-q", "-p", "no:cacheprovider", *nodes],
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
        )
        output.append(done.stdout + done.stderr)
    return "\n".join(output)


def check(
    root: Path, base: str, runner: Runner = run_pytest
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return ``(selected, pass_on_base, could_not_import, not_reported)`` since ``base``."""
    base_commit = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
    present, deleted = changed_test_paths(root, base_commit)
    selected = select_tests(root, base_commit, present)
    if not selected:
        return [], [], [], []
    scratch = Path(tempfile.mkdtemp(prefix="tests-on-base-"))
    tree = scratch / "tree"
    try:
        _git(root, "worktree", "add", "--detach", "--quiet", str(tree), base_commit)
        for path in present:
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, tree / path)
        for path in deleted:
            (tree / path).unlink(missing_ok=True)
        raw_output = runner(tree, selected)
        outcomes = parse_outcomes(raw_output)
        import_errors = parse_import_errors(raw_output)
    finally:
        subprocess.run(
            ["git", "-C", str(root), "worktree", "remove", "--force", str(tree)],
            capture_output=True,
        )
        shutil.rmtree(scratch, ignore_errors=True)
    pass_on_base, could_not_import, not_reported = classify(selected, outcomes, import_errors)
    return selected, pass_on_base, could_not_import, not_reported


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--base", required=True, help="commit or branch the change started from")
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = parser.parse_args(argv)
    selected, pass_on_base, could_not_import, not_reported = check(
        Path(args.root).resolve(), args.base
    )
    if not selected:
        print(f"check_new_tests_fail_on_base: no new or changed tests since {args.base}")
        return 0
    for node in pass_on_base:
        print(f"PASSES ON BASE: {node}")
    for node in could_not_import:
        print(f"COULD NOT IMPORT ON BASE: {node}")
    for node in not_reported:
        print(f"NO RESULT ON BASE (skipped or not collected): {node}")
    failing = (
        len(selected)
        - len({node.split("[")[0] for node in pass_on_base})
        - len(could_not_import)
        - len(not_reported)
    )
    print(
        f"check_new_tests_fail_on_base: base {args.base}: {len(selected)} new or changed "
        f"test(s), {failing} fail on base, {len(pass_on_base)} case(s) pass on base, "
        f"{len(could_not_import)} could not import on base, "
        f"{len(not_reported)} without a result"
    )
    if pass_on_base:
        return 1
    return 2 if len(not_reported) == len(selected) else 0


if __name__ == "__main__":
    raise SystemExit(main())
