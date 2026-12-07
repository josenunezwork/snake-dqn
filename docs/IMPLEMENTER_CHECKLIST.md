# Implementer and reviewer checklist: GPU and Colab work

General rules are in [AGENTS.md](../AGENTS.md) and are checked by `python -m tools.repo_lint` (frozen and hash-bound files, held-out namespaces, hermetic tests, type hints). Registered values: [REGISTERED_ITEMS.md](REGISTERED_ITEMS.md). This page keeps only what must be checked by a person or a run before and after a Colab dispatch.

## Local test command

```bash
PYTHON="${SNAKE_DQN_PYTHON:-./venv/bin/python}"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 OMP_THREAD_LIMIT=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
nice -n 15 "$PYTHON" -m pytest -q <targets>
```

In a git worktree without `./venv`, point `SNAKE_DQN_PYTHON` at the main checkout's `venv/bin/python`. Run `make test-fast` only when no governed Mac timing, strict-gate or qualification work is running.

## Before any dispatch (on the Mac, 0 units)

- [ ] **Run the real entrypoint on `mps`, not only `cpu`.** This catches `cpu`/`cuda` tensor mixes before Colab. Policy, runtime and simulator must stay on one device across init and checkpoint resume.
- [ ] **Test the manifest, not only the code.** `tools/ops/dispatch.sh --dry-run` validates it (`research/colab_cli/schema.py::validate_manifest`); `required_exports` lists payload paths only, never `.sha256` or `.complete` sidecars.
- [ ] **Check each phase's wall time against `timeout_minutes`.** Within about 25% of the limit: cut runtime first (reuse built worlds across phases, compile native CUDA extensions only for the active GPU, pre-load lazy extensions before timed loops).
- [ ] **Log `START`/`END` stamps per phase** with elapsed seconds, so a timeout shows where the time went.
- [ ] **Give dev and shake-out runs a 30-minute wall cap, not 15.** Session setup and slow control calls alone can take more than 5 minutes.

## New native-CUDA or `gpu_sitl` code

- [ ] **`L4` shake-out first** (`prepare --mode shakeout`): a `PASS` receipt on `L4` (about 0.2–0.8 units, dev namespaces only, not evidence) before the code runs on registered hardware. CUDA lazy-init and native `.cu` paths never run on the Mac, so only this run exercises them.
- [ ] **Any later edit needs a new shake-out `PASS`.** No code change between a passing smoke and its pilot: the pilot pins the smoke's commit.

## When a run fails

- [ ] **Read `receipt.json` before blaming code.** Check `failure_class` and slow `cli_calls` first. `UPLOAD_CAP`, `RPC_EXEC_POLL_TIMEOUT`, an allocation error with no endpoint, or a missing `hardware.json` mean no project code ran: retry with no code change.
- [ ] **Slow control plane.** When Colab staging or RPC calls time out repeatedly while the Mac and broker are healthy, space retries 30–45 minutes apart and stop at the first run that clears staging.
- [ ] **After an `H100`/`A100` `503` (operator).** Retire any leftover `A100` pending record with `tools/ops/reconcile_gpu_pending.py` before the next attempt, and use a fresh packet, job name and output directory per attempt.
