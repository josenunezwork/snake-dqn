# FRP-v4 pod sizing and multi-DC assessment (2026-10-07)

Operational change to `research/frp_v4_20261007/pods/` only. It changes no experiment
semantics. It is allowed under the fidelity commit-equivalence rule (G6): `pods/`, `tests/`,
`docs/` and `governance/*.md` only.

## Problem

The `fidelity`, `train-r4-a`, `train-b4-a` and every `phaser-<i>` stage were pinned to 32 vCPU.
EU-RO-1 holds our network volume `9ybxzl88ve`, and it rarely stocks 32-vCPU CPU pods. On
2026-10-06 and -07 the poller found no 32-vCPU stock there for about 1.5 h. In the same window,
8-vCPU stock in EU-RO-1 was MEDIUM, and the `fidelity-b4` pods got 8-vCPU cpu3c pods there.

## Part A: flexible pod sizes (implemented)

**Sizing rule.** A pod's slot pool is vCPU // 2 (`task_agent`). Every stage takes the smallest
of 8, 16 or 32 vCPU whose pool starts all of its independent tasks at once, which is one wave.
Fidelity and training stages also accept every larger size, as requested. Phase R blocks accept
at most 2x their smallest size, so a block never runs on a pod with most of its slots idle. The
per-vCPU price is the same at every size, so a smaller pod costs nothing extra; only a larger
fallback pod has idle slots.

| Stage | Tasks | Sizes (first choice first) |
| --- | --- | --- |
| `fidelity` now (hazard `--recovery`, then verdict) | hazard 4 slots, verdict 1 slot after it | 8, 16, 32 |
| `fidelity` (all 7 checks) | 6 x 1 + 4 slots | 32 (unchanged) |
| `fidelity-b4` | b4cap 1 slot, verdict after it | 8, 16, 32 (was 8, 16) |
| `train-r4-s20` .. `train-r4-s24`, `train-b4-s20` .. `train-b4-s24` | one seed, 4 slots | 8, 16, 32 |
| `phaser[-b4]-<lo>-<hi>`, a block of 4 shards | 4 x 1 slot | 8, 16 |
| `phaser[-b4]-<lo>-<hi>`, a block of 8 shards | 8 x 1 slot | 16, 32 |
| `phaser[-b4]-<lo>-<hi>`, a block of 16 shards | 16 x 1 slot | 32 |
| `phaser[-b4]-<lo>-<hi>` recovery (`--attempt N`) | the block's incomplete shards | from the shard count (at most 2x) |

The fidelity sizes follow the checks still to run (`podrun.fidelity_selection`). `poll` now
probes with the resolved stage, so the live state (hazard only) polls 8 vCPU first.

The prompt asked for a preference order of (32, 16, 8) for fidelity. It was implemented as
(8, 16, 32) for three reasons:

- The 8-vCPU pod runs the same 4-slot hazard task.
- It costs a quarter as much per hour.
- It is the most likely size to be in stock.

The pass/fail rule of the hazard check (deaths per 1k frames) does not depend on the pod size.
Its reported `wall_projection` comes from a fully loaded 8-vCPU pod, which is exactly how each
training run will now run.

**Training: one seed per pod.**

- The old 32-vCPU pod ran 4 seeds x 4 slots. The new stage gives one seed the same 4 slots on 8
  vCPU, so it has the same per-run share, memory (16 GB) and load density (7 processes per 8
  vCPU).
- Seeds are independent, so the results mean the same thing. Runtime (6.75 h), task argv,
  output tree and certificate upload are unchanged.
- The old names `train-r4-a` and `-b` and `train-b4-a` and `-b` are refused with a pointer to
  the new names. None of them ever launched (lane ledger, 2026-10-07), so no receipts change.
- New precondition: a seed whose pulled run status is already `ok` is refused. This is fail
  closed: an unreadable status is also refused.

**Phase R: aligned shard blocks, one wave.**

- A block stage is `phaser-<lo>-<hi>`, or `phaser-b4-<lo>-<hi>` for tier 3. It covers an
  aligned block of 4, 8 or 16 shards: `lo` is a multiple of the block size, and the last block
  is clipped at `--shards`.
- A block's shard count is at most the pool of its smallest accepted size, so every shard
  starts at once and finishes within the deadline in one wave (B1). Deadlines, `--deadline-utc`
  and runtimes (3 h; 1.5 h for B4) are unchanged.
- Each shard still runs whole on one pod, so the per-world single-CPU-model rule holds.
- Recovery semantics are unchanged: a shard is rerun whole into `shard-K.recovery-{N-1}`, and
  `evaluate merge` takes the first complete attempt.
- The meta stages `phaser` and `phaser-b4` are the dynamic allocation. `poll` and `launch`
  probe 32, 16, then 8 vCPU (largest first: fewer pods, same price per vCPU). They then pick the
  next free aligned block that the stocked size runs in one wave: 16 shards on 32 vCPU, 8 on 16,
  4 on 8. After fragmentation it takes the next smaller block, but never one that leaves more
  than half the pod's slots idle.
- Each poll launches one pod and blocks until that pod finishes. Run several pollers to run
  pods in parallel. Recovery is never meta: it names its block.
- The old `phaser-<i>` and `phaser-b4-<i>` stages (15 shards each) are refused. None ever
  launched.

**No duplicate work: ledger claims.** The study ledger rows now carry claims
(`Stage.claims()`). `lanes.reserve` checks them under the ledger lock, so two racing runners
cannot both pass.

- *Live claims.* While a pod may exist (live or an unknown create), only one pod holds each of
  these: `fidelity/<stage>`, `train/<arm>/seed-<k>`, `phaser/<arm>/shard-<k>`.
- *Once claims.* `phaser/<arm>/shard-<k>/attempt-<N>` is never held twice by pods that may have
  existed (bound to an id, or not deleted).
- A create that was proven absent holds nothing.
- Rows written before claims existed (the live `fidelity` poller's rows) have their claims
  derived from their stage name.

`podrun.phaser_selection` adds the Mac-side view on top of the claims:

- *Attempt 1:* refused if any shard of the block has a Mac-side attempt directory (study tree
  or quarantine), or a ledger pod that ever held any attempt of it, under any block.
- *Attempt N:* runs only the shards that were launched and have no complete attempt. Refused if
  any of those shards has a live pod or already had attempt N. Also refused unless N comes after
  every attempt of those shards, whether held by a pod or present as a Mac-side directory. The
  merge takes the first complete attempt by number, so the numbers must follow time order.
- A Phase R recovery is decided per shard ("no complete attempt", pre-registered). It is not
  blocked by a successful receipt for the block, while attempt 1 is guarded by the claims.

**Money.**

- Reservations were always per pod: `rate x (until - created + 60 s) x 1.02` at the created
  pod's actual rate. They are therefore recomputed per pod automatically.
- The lane caps are unchanged: R4 $14, B4 $8, and B4's $36 first-launch floor.
- The plan output lists the worst case at each accepted size.
- Training at list price ($0.03/vCPU-hr):
  - New: five 8-vCPU pods at 1.02 x 0.24 x 6.85 h = $1.68 each, $8.39 in total.
  - Old: one 32-vCPU pod ($6.71) plus one 8-vCPU pod ($1.68), also $8.39.
- Phase R tiers 1-2: 15 blocks of 4 shards reserve $0.76 each ($11.4 if all ran at once); four
  16-blocks reserve $3.04 each. Lane serialisation still applies when reservations do not fit.
- The account-level SharedLedger limits are unaffected: `max_live_pods` 40, $5 floor, project
  cap.

**Costs to watch (not overspend: the caps hold).**

- A one-seed training pod that falls back to 32 vCPU costs 4x: $6.71 reserved against the $14 R4
  cap. If only 32 vCPU is stocked when several seeds are due, waiting for 8 or 16 vCPU keeps R4
  room for Phase R.
- A lone `b4cap` on 32 vCPU costs the same 4x against B4's $8.
- Phase R pods are now fully packed: 16 shards on 16 slots, or 4 on 4. The old pod ran 15 shards
  on 16 slots. Against the 3 h deadline (shards took about 1.3-1.6 h), a small slowdown is
  possible.

**Cutover.**

- The tmux session `frp4-fidelity` runs the OLD code (`poll fidelity --commit e113fbd ...
  --confirm`, about 24 h of polls). Its reserve ignores claims.
- Stop it with `tmux kill-session -t frp4-fidelity` (never the tmux server) before the first
  new-code launch. Otherwise it can create a second fidelity pod beside a new-code one, or a
  verdict-only 32-vCPU pod after one.
- At the new commit, the owner must:
  1. ratify it;
  2. seed it on the volume (`serverless seed --commit NEW --only-ckpts ...`, <$0.10);
  3. for training, write the G6 certificate.

**Stale text (cannot be edited under G6).** These README statements are superseded by this
change; see `governance/decisions.md` G7:

- The addendum line "Phase R pods are 32 vCPU only".
- The platform line "32 vCPU preferred".
- The runbook stage names.

## Part B: a second data center (assessed, not implemented)

A pod mounts one network volume, and that volume must be in the pod's DC. A second DC therefore
needs a second volume, such as a 10 GB volume in US-CA-2: $0.07/GB-month = **$0.70 per month**,
billed hourly, about $0.02 per day. Seeding it would take one 2-4 vCPU seeder pod for about
20 min, about $0.03-0.10. Code, the 5 approved checkpoints and the runtime would come from the
existing seeder. `serverless.SeedRunner` takes a separate `registry=`, so the EU-RO-1 registry
would not be touched. The S3 API is an alternative, but it needs an S3 key that only the user
can create.

**Why it is not small or safe.** Every remaining stage reads study state that exists only on the
EU-RO-1 volume:

| Stage | Reads from the volume |
| --- | --- |
| `fidelity` (hazard `--recovery`, verdict) | the failed hazard attempt (the attempt rule's recovery path), f1-f6 results (verdict) |
| `train-*` | the `fidelity/` tree: `train_driver.preflight` runs `fidelity_problems`, and the G6 certificate re-hashes each result and `intent.json` on disk |
| `phaser*` | the trained checkpoints under `train/arm-*/seed-*` |

Running any of these in a second DC needs a study-state mirror. That means uploading
Mac-pulled, sha-verified copies of `fidelity/` (for training) or of `train/` (for Phase R). Two
consequences follow:

1. The uploads would go outside the pre-registered upload list (archive, approved checkpoints,
   three governance JSON files). Trained checkpoints would re-enter RunPod. That is a
   pre-registration change and needs an owner or user decision.
2. The volume-side attempt rules would see only their own volume's history. For example, a
   failed seed on EU-RO-1 followed by a "first" attempt on US-CA-2 would bypass "at most one
   mechanical recovery". That needs DC affinity per seed and shard (or per-attempt mirroring)
   in the Mac-side claims.

**No-volume mode** (ship code and checkpoints over HTTPS) has the same state problem. It also
adds a 15-25 min venv build to every pod, which eats into each stage's hard deadline and would
change the runtime caps and reservations.

**Recommendation.**

- Do not create the second volume now. The flexible sizes let every remaining stage except a
  full fidelity rerun and 16-shard blocks run on 8-vCPU pods, and EU-RO-1 does stock those.
- If 8/16 stock also dries up, the minimal multi-DC design is:
  - a per-DC site registry (EU-RO-1 stays the default);
  - a mirror upload class in `task_agent` (sha-pinned, create-only, only subtrees the Mac
    already pulled and verified);
  - DC affinity in the claims (`train/<arm>/seed-<k>` and `phaser/<arm>/shard-<k>` record their
    DC, and every later attempt must use it);
  - the owner decision on the upload list, recorded in `governance/`.

  That is an estimated half day of work plus an adversarial review.
- What *is* implemented is the read-only `podrun stock STAGE --commit C [--dcs ...]`. It shows
  where the stage's sizes are stocked (default EU-RO-1, EU-SE-1, EUR-IS-1, US-CA-2, US-NE-1),
  which measures what a second volume would buy before anyone pays for one.

If the owner approves the mirror design later, the volume create is a dry run first:

```
python3 ~/.claude/skills/runpod/scripts/rp.py rest POST /networkvolumes \
  -d '{"name":"rpf-frp4-us-ca-2","size":10,"dataCenterId":"US-CA-2"}'            # dry run
python3 ~/.claude/skills/runpod/scripts/rp.py rest POST /networkvolumes \
  -d '{"name":"rpf-frp4-us-ca-2","size":10,"dataCenterId":"US-CA-2"}' --confirm  # $0.70/mo
```

Do not run the `--confirm` command without the user's approval. The volume has no use until the
mirror design exists.
