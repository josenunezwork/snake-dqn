# Served panel operator handoff — 2026-10-30

This is a mechanics repair and prospective enrollment for the existing bare and
W1/K1 contention diagnostics. All prior INVALID attempts remain INVALID. The
fixed scored manifests, 24 fps, 200 warmup / 2,400 measured ticks, seeds/order,
11.688 ms update p95, zero absolute overruns, shared background limits and
INVALID-before-FAIL rules are unchanged. This has no release authority.

## Diagnosis

`host-desktop-13/observation.json` was INVALID after 20.18 seconds, not a qualified
120-second observation. Its last interval classified Codex renderer PID 19017
as `agent_workload` at 21.57585% CPU. The panel correctly refused that receipt.
It also binds commit `2c748fcb` and the removed `snake-dqn-served-argon` worktree.
Copying the receipt or changing its labels cannot qualify a different checkout.
The `_03` registry prospectively enrolled that renderer; it did not salvage 13.

Today `_03` also refuses before observation because ChatGPT/Codex updated from
26.1021.31345 / 21828 to 26.1027.30824 / 22943; Chrome updated from
156.0.8078.48 to 156.0.8078.76. The sibling sealed `_20261030` registry renews
only the existing exact executable roles, paths, bundle IDs, vendors and use
declaration. Enrollment verified each executable's codesign, previous designated
requirement and vendor, then froze current plist versions, hashes and signing
evidence. No application discovery, recursive helper enrollment or new exemption
was added. The older registry bytes are preserved. Updates during an attempt
still invalidate it; a future update requires another prospective enrollment.

Original fixed attempts rejected foreign heavy non-system load. Classified 07
rejected an unrelated `ps` process at 28%; 08 rejected unenrolled Outlook at
26.21%. Those were operational refusals, not timing FAILs. The current policy
admits verified ordinary desktop apps while preserving the unknown/workload
>=20% rule and shared background >150% for >60 continuous observed seconds.

## Automatic observation and tiny smoke

`run_served_panel.sh` enforces the existing CPU/nice/thread/caffeinate launcher
environment and invokes `served_panel_operator.py`. Each invocation uses a fresh
output directory, records the operator declaration and clean execution source,
collects 120 seconds of actual host observation, then passes its original sealed
receipt to the real `served_tick_probe` entrypoint. The first refusal stops the
command. There is no automatic retry or reuse of a receipt from another run.

The operator must personally verify the permitted-use declaration represented by
`--ordinary-desktop-use`: admitted GUI apps are only doing ordinary mail,
browsing and remote-chat presentation, without deliberate in-process compute.
Software signatures cannot establish what JavaScript/WebAssembly/WebGPU or an
embedded engine is doing. No screenshot, bespoke JSON or human timing observation
is required. Local supervisors, CLI agents, tests, builds and unknown heavy
processes remain ordinary workload. Use a natural window where they qualify;
do not stop useful work or its safety monitoring to manufacture a result.

Smoke executes one warmup and three measured ticks per bare arm on one seed, both
observer controls, the real Hub/WebSocket client and a prewarmed exact H300 W1/K1
worker. The paired W0/W1 worker smoke uses 72 measured ticks (three seconds) and
requires at least one consumed warm reply as well as the cold prewarm reply.
It retains the same lease, host monitor, source and observation checks,
exports immutable raw/cell/smoke triplets, validates host replay, client exposure,
worker reply evidence and state/action/DTO parity. The unchanged scored reducer
must refuse the shortened manifest. `SMOKE_OK_NOT_TIMING` is plumbing evidence;
it is neither a timing PASS nor a valid shortened scientific panel.

The existing `run_tick_probe.sh --smoke` remains a functional diagnostic that
reports read-only host admission without requiring a quiet host. Its bare mode
now also runs the real production Hub/WebSocket cell; its W1/K1 mode uses the
real exact worker. Both retain before/after source hashes and elapsed time.
These commands can diagnose gameplay/client mechanics when a genuine host
refusal prevents the guarded smoke from reaching gameplay. They cannot produce
a qualifying host observation or authorize a scored panel.

## Commands

Run from any terminal after independent review, on AC with lid open. This
worktree needs ignored symlinks `venv` and `saved_snakes` to the primary checkout;
these were installed for verification without changing checkpoint bytes.
Each command below is one shell line. Change the output suffix before a new
mechanical attempt; every previous output remains immutable.

Read-only preflight (no output creation; `--output` only supplies the future path):

```bash
/Users/josenunez/Projects/ml/snake-dqn-argon-served-panel/research/bl_served_search/run_served_panel.sh --mode control --check --output /Users/josenunez/Projects/ml/snake-dqn-artifacts/t34-sol/astra-served-panel/operator-control-01
```

Tiny smoke, including its fresh host observation (forecast 3–5 minutes):

```bash
/Users/josenunez/Projects/ml/snake-dqn-argon-served-panel/research/bl_served_search/run_served_panel.sh --mode smoke --ordinary-desktop-use --output /Users/josenunez/Projects/ml/snake-dqn-artifacts/t34-sol/astra-served-panel/operator-smoke-01
```

Bare control, all original 12 cells (forecast 45–60 minutes plus ~2 minutes observation):

```bash
/Users/josenunez/Projects/ml/snake-dqn-argon-served-panel/research/bl_served_search/run_served_panel.sh --mode control --ordinary-desktop-use --output /Users/josenunez/Projects/ml/snake-dqn-artifacts/t34-sol/astra-served-panel/operator-control-01
```

W1/K1 contention, all original six paired cells (forecast 20–35 minutes plus ~2 minutes observation):

```bash
/Users/josenunez/Projects/ml/snake-dqn-argon-served-panel/research/bl_served_search/run_served_panel.sh --mode contention --ordinary-desktop-use --output /Users/josenunez/Projects/ml/snake-dqn-artifacts/t34-sol/astra-served-panel/operator-contention-01
```

Run sequentially; do not run other tests/builds while observing or measuring.
The nominal paced exposure is 21.7 minutes bare and 10.8 minutes contention,
before process startup, model loading, parity, prewarming and exports. These
forecasts are not measured full-panel runtimes. Budget one <=2-hour Mac session
for control followed by contention. Existing per-panel 7,200-second runaway caps
are unchanged; if the first attempt consumes the session, do not start the second.
A host INVALID must be diagnosed before any fresh attempt. A valid bare FAIL is
a result, not authorization to repeat it. Follow the existing campaign decision
for whether contention remains informative after that result.

Each command exits nonzero at the first guard/refusal or a completed timing FAIL.
Inspect `operator-receipt.json` and the child `report.json`; a zero process exit
alone is not scientific qualification. Smoke has `smoke.json` instead of a scored
`report.json`. No search actions are applied by the contention instrument.

## Remaining boundaries

Ordinary desktop use can still exceed the background ceiling. A qualifying host
can still fail timing. Point/delta sampling cannot exclude every short-lived
process or concealed in-process workload. Timing qualification, long-body
finalist confirmation, delivered-value evaluation and release remain separate.
An external independent reviewer must check these changes before scored use.

The implementation's first guarded smoke stopped correctly at a live background
ceiling violation: host elapsed 62.56 seconds, 35 CPU intervals, with FileProvider
averaging about 126% of one core and two Storage Management services averaging
about 73% and 64%. This is actual system interference; no process was stopped or
reclassified. Do not treat the functional smoke as a substitute for the missing
successful 120-second observation. The artifact SUMMARY records final verification.
