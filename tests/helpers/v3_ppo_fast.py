"""The fast subset of the `tests/test_v3_ppo_*.py` files and its CPU-time guard.

`tests/v3_ppo_long_tests.txt` lists the tests that cost more than a few CPU seconds.
`tests/conftest.py` gives them the `v3_ppo_long` marker, so

    make test-v3-fast

runs the rest (`-m "not slow and not v3_ppo_long"`). The same conftest measures the
CPU seconds of every v3_ppo test, lists unlisted ones above `FAST_CPU_LIMIT_SECONDS`
at the end of the run, and with `V3_PPO_FAST_GUARD=1` (set by the make target) turns
that listing into a failed run. CPU time (this process plus the children it waited
for) is used instead of wall time so a busy machine does not trip the guard.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Iterable, Mapping

V3_PPO_PREFIX = "tests/test_v3_ppo_"
LONG_LIST_PATH = Path(__file__).resolve().parents[1] / "v3_ppo_long_tests.txt"
FAST_CPU_LIMIT_SECONDS = 30.0
GUARD_ENV = "V3_PPO_FAST_GUARD"
LIMIT_ENV = "V3_PPO_FAST_CPU_LIMIT"  # optional override of the limit, in CPU seconds


def cpu_limit() -> float:
    return float(os.environ.get(LIMIT_ENV, FAST_CPU_LIMIT_SECONDS))


def cpu_seconds() -> float:
    """CPU seconds used so far by this process and by finished child processes."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def base_nodeid(nodeid: str) -> str:
    """Node id without the parameter suffix: `file::test[case]` -> `file::test`."""
    return nodeid.split("[", 1)[0]


def is_v3_ppo_test(nodeid: str) -> bool:
    return nodeid.startswith(V3_PPO_PREFIX)


def parse_long_list(text: str) -> frozenset[str]:
    """Node ids from the list file; blank lines and `#` comments are ignored."""
    lines = (line.split("#", 1)[0].strip() for line in text.splitlines())
    return frozenset(line for line in lines if line)


def load_long_list(path: Path = LONG_LIST_PATH) -> frozenset[str]:
    return parse_long_list(path.read_text(encoding="utf-8")) if path.is_file() else frozenset()


def over_limit(
    cpu_by_nodeid: Mapping[str, float],
    long_tests: Iterable[str],
    limit: float,
) -> list[tuple[str, float]]:
    """Unlisted v3_ppo tests above the limit, slowest first, parameter cases summed."""
    listed = set(long_tests)
    totals: dict[str, float] = {}
    for nodeid, seconds in cpu_by_nodeid.items():
        base = base_nodeid(nodeid)
        if is_v3_ppo_test(base) and base not in listed:
            totals[base] = totals.get(base, 0.0) + seconds
    offenders = [(nodeid, seconds) for nodeid, seconds in totals.items() if seconds > limit]
    return sorted(offenders, key=lambda row: (-row[1], row[0]))


def stale_entries(long_tests: Iterable[str], root: Path) -> list[str]:
    """Listed ids that are not a top-level test function of a v3_ppo test file."""
    stale: list[str] = []
    functions: dict[str, set[str]] = {}
    for nodeid in sorted(long_tests):
        file_name, _, test_name = nodeid.partition("::")
        if not is_v3_ppo_test(file_name) or not (root / file_name).is_file():
            stale.append(nodeid)
            continue
        if file_name not in functions:
            tree = ast.parse((root / file_name).read_text(encoding="utf-8"))
            functions[file_name] = {
                node.name for node in tree.body if isinstance(node, ast.FunctionDef)
            }
        if test_name not in functions[file_name]:
            stale.append(nodeid)
    return stale
