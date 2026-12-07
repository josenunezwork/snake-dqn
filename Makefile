# snake-dqn — common tasks. Override the interpreter with `make PY=python test`.
PY ?= ./venv/bin/python
PYTEST_WORKERS ?= 2
SRC := src web/backend
BOUND_BLACK_EXCLUDE := ^/(research/|docs/research/|docs/experiments/|tests/fixtures/|saved_snakes/|src/evaluation/safety_veto.*\.py$$|src/evaluation/strict_promotion\.py$$|src/scripts/tournament_eval\.py$$)
BOUND_ISORT_SKIP_GLOBS := --skip-glob 'src/evaluation/safety_veto*.py' --skip-glob 'src/evaluation/strict_promotion.py' --skip-glob 'src/scripts/tournament_eval.py' --skip-glob 'research/*' --skip-glob 'tests/fixtures/*'

.PHONY: help install install-dev test test-fast test-v3-fast test-web lint format web build-web clean

help:
	@echo "make install      install runtime deps"
	@echo "make install-dev  install dev deps + pre-commit hooks"
	@echo "make test         run the full Python test suite"
	@echo "make test-fast    run tests in parallel, skip slow"
	@echo "make test-v3-fast fast subset of the v3_ppo tests, one thread, CPU-time guard"
	@echo "make test-web     run the frontend unit tests (vitest)"
	@echo "make lint         black --check + isort --check + flake8"
	@echo "make format       auto-format (isort + black)"
	@echo "make build-web    build the React frontend"
	@echo "make web          build + serve the web app on :8000"
	@echo "make clean        remove project caches and generated builds"

install:
	$(PY) -m pip install -r requirements.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pre_commit install

test:
	$(PY) -m pytest -q -n $(PYTEST_WORKERS)

test-fast:
	$(PY) -m pytest -q -n $(PYTEST_WORKERS) -m "not slow"

# Skips the tests listed in tests/v3_ppo_long_tests.txt and fails if an unlisted
# v3_ppo test uses more than 30 CPU seconds (tests/helpers/v3_ppo_fast.py).
test-v3-fast:
	nice -n 15 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
		VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 \
		PYTORCH_NUM_THREADS=1 V3_PPO_FAST_GUARD=1 \
		$(PY) -m pytest -q -m "not slow and not v3_ppo_long" tests/test_v3_ppo_*.py

test-web:
	cd web/frontend && npm ci && npm test

lint:
	$(PY) -m black --check --line-length 100 --extend-exclude '$(BOUND_BLACK_EXCLUDE)' $(SRC)
	$(PY) -m isort --profile black --check-only $(BOUND_ISORT_SKIP_GLOBS) $(SRC)
	$(PY) -m flake8 $(SRC) web/serve.py conftest.py scripts tools/ops tools/repo_lint \
		tools/check_new_tests_fail_on_base.py tests
	$(PY) -m tools.repo_lint

format:
	$(PY) -m isort --profile black $(BOUND_ISORT_SKIP_GLOBS) $(SRC)
	$(PY) -m black --line-length 100 --extend-exclude '$(BOUND_BLACK_EXCLUDE)' $(SRC)

build-web:
	cd web/frontend && npm install && npm run build

web: build-web
	$(PY) web/serve.py

clean:
	find src tests web/backend -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf __pycache__ web/__pycache__ .pytest_cache .mypy_cache build snake_dqn.egg-info \
		web/frontend/dist web/frontend/.vite web/frontend/node_modules/.vite node_modules/.vite
