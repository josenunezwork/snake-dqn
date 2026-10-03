# v9 DEV sweep (`apex-veto-v9-dev-v1`)

- Pre-declaration: [protocol.md](protocol.md) (unchanged since the run; its sha256 is bound in
  every shard intent).
- Harness: [sweep.py](sweep.py); latency micro-benchmark: [bench_latency.py](bench_latency.py),
  [latency.json](latency.json).
- **Result (2026-10-03, run from commit `0ac0879`): `SELECTED` = K8S (lambda 8, k 8, soft).**
  Pooled delta vs the released v8(8): K8S +18.3, K4H +9.2, K8H −24.3, K16H −181.2; replay 3/3
  identical. Write-up: [docs/research/apex_veto_v9_dev_sweep_2026-10-03.md](../../docs/research/apex_veto_v9_dev_sweep_2026-10-03.md).
- Summary: `snake-dqn-artifacts/apex-veto-v9-dev-sweep-20261003/run-v1/merged/summary.json`
  (sha256 `1a8c483edbcb7b82f3781fdc4a80e852bd83f249ff8c1a0f485307446c8eed6c`).
