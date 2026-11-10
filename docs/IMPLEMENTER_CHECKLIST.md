# Implementer & Reviewer Checklist (`docs/IMPLEMENTER_CHECKLIST.md`)

Walk this checklist whenever authoring or reviewing changes in `snake-dqn`. See [STATUS.md](STATUS.md) for current release state and [REGISTERED_ITEMS.md](REGISTERED_ITEMS.md) for active frozen items.

## 1. Before You Edit

- [ ] **Check [REGISTERED_ITEMS.md](REGISTERED_ITEMS.md):** Verify no constant, estimator (e.g. `percentile95`, `replay_window_p95`), rollback bar, seed namespace, unit cap, or timeout you touch is registered/frozen. Never change a registered value to make a test or run fit.
- [ ] **Respect frozen & SHA-256-bound paths:** Do not edit `docs/research/**`, `docs/experiments/**`, `tests/fixtures/**`, `saved_snakes/**`, `research/gpu_sim_spike/**` (14 SHA-pinned files), `research/colab_cli/**` (qualified Git tree), `tools/ops/**` (unless explicitly scoped + ops-reviewed), `src/evaluation/safety_veto*.py`, `src/evaluation/strict_promotion.py`, `src/scripts/tournament_eval.py`, `research/watch_replay/{engine.py,run.py}`, or `research/watch6_l1_confirm/**`. Never edit a SHA-256-bound governance/research doc; add a sibling erratum or status file instead.
- [ ] **Create-only immutable evidence:** Write exported payloads via temp file + `fsync` + atomic rename/link, then write `.sha256`, then write `.complete` **last**. Never rewrite, truncate, or touch a `.complete`-marked file or an existing receipt.
- [ ] **Held-out & contaminated namespaces:** Never open, read, train on, tune on, or select checkpoints from held-out, sealed, or contaminated namespaces (`t34-gpu-sitl-selectivity-20261109-v1`, `t34-gpu-sitl-screen-20261109-v1`, `t34-openstop-gate-20261104-v1`, `t34-hero-probe-20261103-v1`; `t34-hero-probe-20261103-v1` is design-contaminated and is never a gate). Listing namespace strings in seed-disjointness guards is fine. Releases require the confirmation lane and owner sign-off.

## 2. Scope Discipline

- [ ] **Minimal diff:** Fix only what was requested in your own git worktree and branch (local commits only; never `git push`, merge to `main`, or edit sibling worktrees).
- [ ] **Behaviour-preserving cleanups:** A refactor, formatting pass, or cleanup must never alter runtime behaviour (such as checkpoint/artifact lookup paths, environment fallbacks, tie-break order, or log/telemetry schemas).
- [ ] **Never weaken guards:** Do not relax assertions, tolerances, tripwires, or failure counts to make a test or preflight pass.

## 3. Tests

- [ ] **Fail-before / pass-after proof:** Every bug fix or behavioural guard includes a targeted test that fails without the fix and passes with it.
- [ ] **Hermetic & portable:** Never write tests that depend on this Mac's `/Users/...` absolute paths or unversioned local state (`snake-dqn-artifacts`, downloaded checkpoints, `~/.config/colab-cli`). Use `monkeypatch` and `tmp_path` for unit tests, and `@pytest.mark.skipif` when checking optional real artifacts or `mps`/`cuda` backends.

## 4. Honest Reports & Independent Review

- [ ] **Report only what ran:** Claim only commands and test suites actually executed in your current session, with exact `passed / skipped / failed` counts, file paths, and commit SHAs.
- [ ] **Independent review:** An author run never reviews its own build. Reviews are performed by Astra or a separate fresh Carbon (`agy`) session (never Claude).

## 5. Mac Hygiene

- [ ] **Thread caps + `nice`:** Prefix every Python, pytest, Numba, or PyTorch command with all `7` thread caps and `nice -n 15`:
  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_THREAD_LIMIT=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
  nice -n 15 /Users/josenunez/Projects/ml/snake-dqn/venv/bin/python -m pytest -q <targets>
  ```
- [ ] **Process cap (`<= 2`):** Run at most `2` concurrent processes (never `-n auto` during active host work; avoid heavy CPU suites while a governed Mac timing panel, strict gate, or serving qualification is running).
- [ ] **Clean exit:** Terminate all background child processes before replying and verify none remain.
- [ ] **Hands off live services:** Never start a server on port `8000` (`web/serve.py`) and never create, attach to, or kill `tmux` sessions.

## 6. GPU / Colab Preflight & Dispatch

### Before any dispatch (Mac, `0` units)
- [ ] **Run the real entrypoint on `mps`, not only `cpu`:** Catches `cpu`/`cuda` tensor mixes before Colab. Policy, runtime, and simulator must stay on one device across init and checkpoint resume.
- [ ] **Test the manifest, not only the code:** `required_exports` must list relative **payload paths only** (never `.sha256` or `.complete` sidecars; validate with `research.colab_cli.schema.validate_manifest` / `validate_export_inventory`), and resume paths must never rewrite a `.complete`-marked file.
- [ ] **Verify per-phase wall time against the limit:** Have implementer and reviewer check per-phase wall-time bounds against `timeout_minutes`. If the upper estimate is within `~25%` of the limit, cut runtime first (reuse built worlds across phases, compile native CUDA extensions for the active GPU's capability only while still checking declared `TORCH_CUDA_ARCH_LIST`, and pre-load lazy extensions before timed loops) instead of hoping. Registered numbers, time limits, and unit caps are **never** changed to make a run fit.
- [ ] **Emit per-phase `START` / `END` stamps:** Log wall-clock start, end, and elapsed seconds per phase so any timeout identifies where time went.

### First live run of new GPU code
- [ ] **L4 shake-out first (`prepare --mode shakeout`):** Require a **`PASS` receipt** on L4 (`~0.2–0.8` u, dev namespaces only, non-evidence) before any registered `H100`/`A100` attempt; CUDA lazy-init (`torch.cuda` init/`set_device` before `reset_peak_memory_stats`) and native `.cu` paths never run on the Mac.
- [ ] **Re-qualify after edits & pin pilot to smoke:** Any code change after a shake-out requires a **new** L4 shake-out `PASS`. **No code change** is allowed between a passing registered smoke and its pilot (the pilot pins the smoke's commit).
- [ ] **Generous dev wall cap (`30 min`, not `15 min`):** Session setup and slow control calls alone can take `5+ min` on dev/shake-out runs; registered limits are never altered.
- [ ] **Supervisor dispatch only:** Dispatch exclusively via `tools/ops/dispatch.sh` after a `--dry-run` check (never call `colab new/exec/stop/upload/download` directly). GPU preference jobs try `H100` first with `A100` fallback.

### When a run fails
- [ ] **Inspect `receipt.json` before blaming code:** Check `failure_class` and slow `cli_calls` first. `UPLOAD_CAP`, `RPC_EXEC_POLL_TIMEOUT`, allocation errors with no endpoint, and a missing `hardware.json` mean no project code ran — retry with no code change.
- [ ] **Never burst-retry a slow provider:** Check Mac/broker health once (`colab usage` time, ping), then space retries `30–45 min` apart and stop at the first run that clears staging.
- [ ] **Reconcile `503` no-stock leftovers:** After an `H100`/`A100` `503`, retire any leftover `A100` pending record with `tools/ops/reconcile_gpu_pending.py` before the next attempt, using a fresh packet, job name, and output directory per attempt.
