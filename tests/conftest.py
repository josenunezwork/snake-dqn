"""Pytest configuration and shared fixtures."""

import os
import tempfile
from typing import Iterator

import pytest


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    yield db_path
    # Cleanup
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def setup_config():
    """Ensure config and device are initialized for every test.

    Shared across test_curriculum, test_enemy_features, test_kill_attribution,
    test_per_action_danger, test_relative_actions, test_speed_boost.
    """
    import torch

    from src.core import game_config
    from src.core.device_manager import DeviceManager
    from src.core.game_config import initialize_config

    # Capture and restore the global config singleton so a test that initializes a
    # non-default config here cannot leak it into a later test that reads the global
    # without going through this fixture.
    prev_config = game_config._current_config
    initialize_config()
    DeviceManager.override_device(torch.device("cpu"))
    yield
    DeviceManager.reset_for_testing()
    game_config._current_config = prev_config


def make_test_snake(sid, pos, direction=(1, 0), segments=None):
    """Helper to create a snake at a known position.

    Shared across test_enemy_features, test_kill_attribution.
    Use via: ``from tests.conftest import make_test_snake``.
    """
    from src.game.snake import Snake

    snake = Snake(sid, (255, 0, 0), pos, 10, 800, 600)
    snake.direction = direction
    if segments is not None:
        snake.segments = list(segments)
        snake.length = len(segments)
    return snake


@pytest.fixture(autouse=True)
def _restore_torch_intraop_threads():
    """Undo torch.set_num_threads calls made by research harness helpers under test.

    Several research runners pin torch to 2 intra-op threads when configured; without this,
    that process-global setting leaks into later tests (e.g. the web app's 1-thread pin check).
    """
    import torch

    before = torch.get_num_threads()
    yield
    if torch.get_num_threads() != before:
        torch.set_num_threads(before)


@pytest.fixture(scope="module", autouse=True)
def _restore_module_game_config():
    """Restore config after module-scoped research fixtures finish."""
    from src.core import game_config

    before = game_config._current_config
    try:
        yield
    finally:
        game_config._current_config = before


@pytest.fixture(autouse=True)
def _restore_game_config(_restore_module_game_config):
    """Keep research helpers' configuration changes local to the invoking test."""
    from src.core import game_config

    before = game_config._current_config
    try:
        yield
    finally:
        game_config._current_config = before


def pytest_collection_finish(session: pytest.Session) -> None:
    """Collection imports every test module in every xdist worker."""
    from tests.openmp_runtime import assert_single_libomp

    assert_single_libomp()


@pytest.fixture(autouse=True)
def _single_openmp_runtime() -> "Iterator[None]":
    """Check lazy imports too, before and after each test's fixture lifetime."""
    from tests.openmp_runtime import assert_single_libomp

    assert_single_libomp()
    yield
    assert_single_libomp()


@pytest.fixture(autouse=True)
def _bind_saved_snakes_dir(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind SNAKE_CKPT_DIR to the resolved saved_snakes directory for checkpoint-gated tests."""
    from tests.checkpoint_paths import (
        ENV_CKPT_DIR,
        REPO_ROOT,
        resolve_saved_snakes_dir,
        use_saved_checkpoints,
    )

    module = getattr(request.node, "module", None)
    if module is not None and (
        hasattr(module, "has_saved_checkpoints") or hasattr(module, "saved_checkpoint_path")
    ):
        use_saved_checkpoints(monkeypatch)
        return
    if not os.environ.get(ENV_CKPT_DIR, "").strip():
        worktree_saved = REPO_ROOT / "saved_snakes"
        resolved = resolve_saved_snakes_dir()
        if resolved != worktree_saved and resolved.is_dir():
            monkeypatch.setenv(ENV_CKPT_DIR, str(resolved))


# --- Fast subset of tests/test_v3_ppo_*.py and its CPU-time guard -----------------
# See tests/helpers/v3_ppo_fast.py. Nothing here changes which tests the default
# gate (`-m "not slow"`) runs.

_V3_PPO_CPU_SECONDS: dict[str, float] = {}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    from tests.helpers import v3_ppo_fast

    long_tests = v3_ppo_fast.load_long_list()
    # Unregistered when these tests run over an older tree (tools/check_new_tests_fail_on_base).
    if not any(line.startswith("v3_ppo_long") for line in config.getini("markers")):
        return
    for item in items:
        if v3_ppo_fast.base_nodeid(item.nodeid) in long_tests:
            item.add_marker(pytest.mark.v3_ppo_long)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    from tests.helpers import v3_ppo_fast

    if not v3_ppo_fast.is_v3_ppo_test(item.nodeid):
        yield
        return
    start = v3_ppo_fast.cpu_seconds()
    yield
    # Carried on the report, so it also reaches the controller under pytest-xdist.
    item.user_properties.append(("v3_ppo_cpu_seconds", v3_ppo_fast.cpu_seconds() - start))


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when == "call":
        for name, value in report.user_properties:
            if name == "v3_ppo_cpu_seconds":
                _V3_PPO_CPU_SECONDS[report.nodeid] = float(value)


def _v3_ppo_over_limit() -> list[tuple[str, float]]:
    from tests.helpers import v3_ppo_fast

    return v3_ppo_fast.over_limit(
        _V3_PPO_CPU_SECONDS, v3_ppo_fast.load_long_list(), v3_ppo_fast.cpu_limit()
    )


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    from tests.helpers import v3_ppo_fast

    offenders = _v3_ppo_over_limit()
    if not offenders:
        return
    terminalreporter.section("v3_ppo tests over the fast CPU limit")
    for nodeid, seconds in offenders:
        terminalreporter.write_line(f"{seconds:7.1f} CPU s  {nodeid}")
    terminalreporter.write_line(
        f"Add them to tests/v3_ppo_long_tests.txt or make them cheaper "
        f"(limit {v3_ppo_fast.cpu_limit():.0f} CPU s; "
        f"{v3_ppo_fast.GUARD_ENV}=1 makes this a failure)."
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    from tests.helpers import v3_ppo_fast

    if os.environ.get(v3_ppo_fast.GUARD_ENV) == "1" and exitstatus == 0 and _v3_ppo_over_limit():
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
