"""Pytest configuration and shared fixtures."""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import pytest

# Isolate CPython bytecode, Numba cache, and TorchInductor cache per worker process
# outside the repository tree so xdist workers never collide on in-tree __pycache__.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
_PROCESS_CACHE_ROOT = Path(tempfile.mkdtemp(prefix=f"snake-pytest-{os.getpid()}-")).resolve()
_PROCESS_PYCACHE_DIR = _PROCESS_CACHE_ROOT / "pycache"
_PROCESS_NUMBA_CACHE_DIR = _PROCESS_CACHE_ROOT / "numba_cache"
_PROCESS_INDUCTOR_CACHE_DIR = _PROCESS_CACHE_ROOT / "inductor_cache"
for _cache_dir in (_PROCESS_PYCACHE_DIR, _PROCESS_NUMBA_CACHE_DIR, _PROCESS_INDUCTOR_CACHE_DIR):
    _cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
sys.pycache_prefix = str(_PROCESS_PYCACHE_DIR)
os.environ["PYTHONPYCACHEPREFIX"] = str(_PROCESS_PYCACHE_DIR)
os.environ["NUMBA_CACHE_DIR"] = str(_PROCESS_NUMBA_CACHE_DIR)
os.environ["NUMBA_CACHE_LOCATOR_CLASSES"] = "UserProvidedCacheLocator"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_PROCESS_INDUCTOR_CACHE_DIR))
atexit.register(shutil.rmtree, _PROCESS_CACHE_ROOT, True)

for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

# Initialize Numba with a 2-thread ceiling (for 2-thread parity tests) while keeping
# active threads and NUMBA_NUM_THREADS env var pinned to 1, and guard reload_config()
# against raising RuntimeError when NUMBA_NUM_THREADS is mutated after pool launch.
if os.environ.get("NUMBA_NUM_THREADS") in (None, "", "1"):
    os.environ["NUMBA_NUM_THREADS"] = "2"
import numba  # noqa: E402
import numba.core.config as _nb_cfg  # noqa: E402
from numba.np.ufunc import parallel as _nb_parallel  # noqa: E402

numba.set_num_threads(1)
os.environ["NUMBA_NUM_THREADS"] = "1"

_orig_nb_process_environ = _nb_cfg._env_reloader.process_environ


def _safe_nb_process_environ(environ):
    if getattr(_nb_parallel, "_is_initialized", False) and hasattr(_nb_cfg, "NUMBA_NUM_THREADS"):
        pinned = str(_nb_cfg.NUMBA_NUM_THREADS)
        if environ.get("NUMBA_NUM_THREADS") != pinned:
            environ = dict(environ)
            environ["NUMBA_NUM_THREADS"] = pinned
    return _orig_nb_process_environ(environ)


_nb_cfg._env_reloader.process_environ = _safe_nb_process_environ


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
    """Undo torch/numba thread and cache mutations made by research helpers under test.

    Several research runners pin torch to 2 intra-op threads or mutate thread env vars;
    without this, process-global settings leak into later tests on the same xdist worker.
    """
    import torch

    before_torch = torch.get_num_threads()
    before_numba = numba.get_num_threads()
    thread_keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    before_env = {k: os.environ.get(k) for k in thread_keys}
    yield
    if torch.get_num_threads() != before_torch:
        torch.set_num_threads(before_torch)
    if numba.get_num_threads() != before_numba:
        numba.set_num_threads(before_numba)
    for k, val in before_env.items():
        if val is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = val
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["NUMBA_CACHE_LOCATOR_CLASSES"] = "UserProvidedCacheLocator"
    cur_nb_cache = os.environ.get("NUMBA_CACHE_DIR")
    if not cur_nb_cache or not Path(cur_nb_cache).is_dir():
        os.environ["NUMBA_CACHE_DIR"] = str(_PROCESS_NUMBA_CACHE_DIR)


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
