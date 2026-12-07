"""The v3_ppo fast subset: list parsing, the CPU-time guard, and a live run of the hooks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.helpers import v3_ppo_fast as fast

ROOT = Path(__file__).resolve().parents[1]
CHEAP_TEST = (
    "tests/test_v3_ppo_checkpoint_eval.py"
    "::test_combine_matchups_computes_exact_float64_time_averaged_length"
)


def test_long_list_parsing_ignores_comments_and_blank_lines() -> None:
    text = (
        "# header\n\ntests/test_v3_ppo_a.py::test_x  # 80 CPU s\n"
        "  tests/test_v3_ppo_b.py::test_y\n"
    )
    assert fast.parse_long_list(text) == {
        "tests/test_v3_ppo_a.py::test_x",
        "tests/test_v3_ppo_b.py::test_y",
    }
    assert fast.load_long_list(Path("/nonexistent/list.txt")) == frozenset()


def test_guard_lists_only_unlisted_v3_ppo_tests_over_the_limit() -> None:
    cpu = {
        "tests/test_v3_ppo_a.py::test_listed": 400.0,
        "tests/test_v3_ppo_a.py::test_quick": 2.0,
        "tests/test_v3_ppo_a.py::test_new_and_heavy": 31.0,
        "tests/test_v3_ppo_a.py::test_cases[0]": 20.0,  # parameter cases add up
        "tests/test_v3_ppo_a.py::test_cases[1]": 20.0,
        "tests/test_other.py::test_heavy_but_not_v3_ppo": 500.0,
    }
    listed = {"tests/test_v3_ppo_a.py::test_listed"}
    assert fast.over_limit(cpu, listed, 30.0) == [
        ("tests/test_v3_ppo_a.py::test_cases", 40.0),
        ("tests/test_v3_ppo_a.py::test_new_and_heavy", 31.0),
    ]
    assert fast.over_limit(cpu, listed, 45.0) == []
    assert fast.over_limit(cpu, (), 45.0) == [("tests/test_v3_ppo_a.py::test_listed", 400.0)]


def test_every_listed_long_test_exists() -> None:
    listed = fast.load_long_list()
    assert fast.stale_entries(listed, ROOT) == []
    assert fast.stale_entries({"tests/test_v3_ppo_unit.py::test_no_such_test"}, ROOT) == [
        "tests/test_v3_ppo_unit.py::test_no_such_test"
    ]
    assert fast.stale_entries({"tests/test_other.py::test_x"}, ROOT) == [
        "tests/test_other.py::test_x"
    ]
    assert fast.base_nodeid(CHEAP_TEST) not in listed  # used below as the cheap example


def _run_cheap_test(**extra_env: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in (fast.GUARD_ENV, fast.LIMIT_ENV)}
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", CHEAP_TEST],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_conftest_guard_fails_the_run_only_when_asked_and_over_the_limit() -> None:
    # A limit below zero puts every test over it, without needing a heavy test.
    over = _run_cheap_test(**{fast.GUARD_ENV: "1", fast.LIMIT_ENV: "-1"})
    assert over.returncode == 1, over.stdout + over.stderr
    assert "v3_ppo tests over the fast CPU limit" in over.stdout
    assert fast.base_nodeid(CHEAP_TEST) in over.stdout.split("over the fast CPU limit")[1]
    listed_only = _run_cheap_test(**{fast.LIMIT_ENV: "-1"})
    assert listed_only.returncode == 0, listed_only.stdout + listed_only.stderr
    assert "v3_ppo tests over the fast CPU limit" in listed_only.stdout
    normal = _run_cheap_test(**{fast.GUARD_ENV: "1"})
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert "over the fast CPU limit" not in normal.stdout
