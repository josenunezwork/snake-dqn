# AGENTS.md

Rules for every agent (Claude, Codex, `agy`) working in this repository. This file holds only what a check cannot decide. Mechanical rules are code: run the repository lint before every commit and fix what it reports.

```bash
PYTHONPATH=. ./venv/bin/python -m tools.repo_lint   # compares your work against main
```

It refuses: an edit to any file whose sha256 is recorded in the repo (add a sibling erratum or status file instead); an edit to a frozen path without a `Frozen-Path-OK: <glob> <reason>` commit trailer; held-out seed namespaces outside the known guards; new `/Users/` paths in tests; missing type hints in `research/game_v3/` and `research/v3_ppo/`; scripts that call `colab` themselves; private notes in this public repo; broken paths in this file. The rules and their lists are in `tools/repo_lint/rules.py`; CI runs them (`.github/workflows/ci.yml`, job `repo-rules`).

## Where things are

- **Current state, what is running, what is served:** [docs/STATUS.md](docs/STATUS.md). It wins over this file on facts. **What was learned:** [docs/FINDINGS.md](docs/FINDINGS.md).
- **Live code:** the top section of [research/INDEX.md](research/INDEX.md): `research/game_v3/` (the game), `research/v3_ppo/` (its trainer), `research/arena_ppo/` (old-game test bed). The other folders under `research/` are finished experiments: evidence, not instructions.
- **Product code** (`src/`, `web/`, `configs/`): read [docs/PRODUCT_CODE_GUIDE.md](docs/PRODUCT_CODE_GUIDE.md) first, and check [docs/REGISTERED_ITEMS.md](docs/REGISTERED_ITEMS.md) before changing a constant, bar, seed namespace or cap there.
- **Colab:** `tools/ops/dispatch.sh` is the only dispatch path ([tools/ops/README.md](tools/ops/README.md), [docs/colab-cli.md](docs/colab-cli.md)). Preflight and failure triage: [docs/IMPLEMENTER_CHECKLIST.md](docs/IMPLEMENTER_CHECKLIST.md).
- **Release and confirmation contracts:** [SUCCESS_CONTRACT.md](docs/research/final_run_20261019/SUCCESS_CONTRACT.md), [DESIGN_V2_SHADOW.md](docs/research/final_run_20261019/DESIGN_V2_SHADOW.md), [P7_STATISTICS.md](docs/research/final_run_20261019/P7_STATISTICS.md). Decisions are logged in [CAMPAIGN_LOG.md](docs/research/final_run_20261019/CAMPAIGN_LOG.md).
- **History:** [docs/STATUS_ARCHIVE.md](docs/STATUS_ARCHIVE.md), [docs/research/history/INDEX.md](docs/research/history/INDEX.md), [docs/history/AGENTS_superseded_2026-11-09.md](docs/history/AGENTS_superseded_2026-11-09.md).

## Owner rules (standing)

1. **Goal.** Train the strongest possible slither.io-style agent. Mac serving bars (frame rate, update time, strict gate, serving qualification) gate a **release** only, not what is trained; a large teacher distilled to a Mac-size student is allowed.
2. **Two lanes.** *Exploration* is the default (screens, smokes, pilots, speed work): no pre-registration, at most one quick review and only if the run costs more than about 10 units or touches shared code; results may be acted on at once but are not release evidence. *Confirmation* is only for runs that decide a release or the strict gate: bars fixed before data, fresh held-out worlds, paired statistics, verified stop, one independent Fable/Opus judge for registrations and amendments.
3. **A kill rule closes only the recipe it tested.** A different recipe may be tried after an advisor design note. Served agents stay as they are until a release.
4. **Always kept, in both lanes.** Held-out or test data is never used for training, tuning or checkpoint selection. Report measurements honestly and claim only commands you ran, with exact counts. Verify stops and clean up runtimes. New GPU code gets an `L4` shake-out before registered hardware. Runs longer than about 1 hour checkpoint and resume.
5. **What needs the owner's word.** Release and serving changes. Nothing else: do not ask the owner about operational steps, keep Colab slots busy from a ready queue, and run independent work in parallel. All Colab use is pre-approved and units never block; wall-time and unit caps in exploration are runaway guards the operator may raise and log. Only science, integrity, safety and release rules block.

## Who writes and reviews code

- **Implementer:** Carbon (`agy`, Gemini 4 Carbon) while `~/.claude/bin/argon_quota.sh` shows both Gemini meters above 10%; otherwise a Claude Opus agent. Each works in its own git worktree with local commits only: no push, no merge to `main`, no edits to sibling worktrees. Never use the Sol persona. "Argon" in older text means the `agy` lane.
- **Reviewer:** one fresh Opus agent (or a fresh `agy` run, or Astra) that did not write the change; never the author run. Only BLOCKER and MAJOR findings block. No repeated delta reviews of small mechanical fixes: if tests pass, ship. In exploration, skip review when no reviewer is available.
- **Coordinator:** steers, dispatches Colab jobs and writes docs; it neither writes nor reviews product code. Output from Carbon (records, summaries, commands) needs an independent claim-by-claim check before it is relied on.

## Colab

- Dispatch only through `tools/ops/dispatch.sh`; never run `colab new/stop/exec/upload/download/auth/drivemount` yourself, buy units, or use Drive in a CLI runtime. Implementers prepare the packet and run `--dry-run`; the operator dispatches.
- The dispatcher validates the manifest and the account caps; do not copy their values into prose (`tools/ops/dispatch.py::require_resume_policy`, `research/colab_cli/accounting.py::ACCOUNT_TYPE_CAPS`). A CLI exit code is not job success: read telemetry and the terminal receipt.
- **Resume by default.** Every package exports deterministic, idempotent units and resumes from a Mac-verified ledger; a run longer than about 1 hour also checkpoints inside each unit so an interruption loses at most about 45 minutes, with a test showing resumed equals uninterrupted. Evidence is create-only: payload, then `.sha256`, then `.complete` last; never rewrite a completed file or a receipt.
- **Retries.** After a verified stop with no outputs and a known mechanical cause (transport timeout, upload cap, allocation refused), retry automatically with a fresh identity up to the package limit and report afterwards. Never retry by hand inside a session, and never let the outcome decide whether to retry.
- **Owner's 2× rule.** Initial caps, reserves and timeouts default to twice the forecast. Never double measured rates, `N`, snapshot cadence or the retry limit, never raise a cap to get past a science bar, and never edit a dispatched manifest.
- **Canaries.** Unchanged transport tree and job package (only parameters or seeds differ): dispatch the main run directly. No code change between a passing smoke and its pilot.
- **Right tool first.** Before sizing a job decide whether it is CPU- or GPU-bound and compare units per result and wall time across the Mac and Colab machine types; state the unit cost when a large GPU is used only for its CPUs.

## On this Mac

- Use `./venv/bin/python` (in a worktree: the main checkout's `venv`). Prefix Python and pytest with `nice -n 15` and thread caps of 1 (the variables are listed in `tools/sandbox/admission.py::environment`). At most 2 processes; targeted tests, not the full suite; leave no background process behind.
- The served Watch app runs in tmux session `snake-web` on port 8000. Never start a second server on that port, and never create, attach to or kill tmux sessions.

## Changing code

- Smallest diff that does the job. A refactor or cleanup must not change behaviour: lookup paths, fallbacks, tie-break order and log schemas stay the same.
- A new option leaves the default path byte-identical, and a test proves it. A bug fix or guard comes with a test that fails without it.
- Never loosen an assertion, tolerance or failure count to make a test or preflight pass, and never change a registered value to make a run fit.
- Style is whatever `make lint` and the pre-commit hooks accept; Google-style docstrings.
