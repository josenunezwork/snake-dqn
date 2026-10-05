#!/usr/bin/env python3
"""Reference records of real FRP-v3 Phase R units, written exactly as frp-v3's
``evaluate._run_shard_body`` writes them (same run_unit call, same entry update, same
create-only writer and record names). Runs the READ-ONLY frp-v3 worktree's code
(PYTHONDONTWRITEBYTECODE=1). Holds ONE shared CPU slot (pool 3) and waits for it.

usage: frp_v3_ref_units.py REPO OUT UNIT_ID [UNIT_ID ...]
"""
import os
import sys

THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
}
os.environ.update(THREAD_ENV)  # evaluate.py does this as __main__ before numpy/torch load
repo, out_dir, unit_ids = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, repo)

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from research.apex_safety_20260926 import dev_screen as ds  # noqa: E402
from research.frp_v3_20261005 import analysis, common, evaluate, spec  # noqa: E402

assert evaluate.THREAD_ENV == {k: v for k, v in THREAD_ENV.items()}, evaluate.THREAD_ENV
assert Path(evaluate.__file__).resolve().is_relative_to(Path(repo).resolve()), evaluate.__file__
units = {u.unit_id: u for u in evaluate.build_units(None)}
digest = evaluate.plan_digest(list(units.values()))
mine = [units[i] for i in unit_ids]
for u in mine:
    if u.hero != analysis.INCUMBENT:
        raise SystemExit(f"{u.unit_id}: only incumbent units are playable before training")
out = Path(out_dir)
out.mkdir(parents=True)  # create-only
(out / "records").mkdir()
state = common.guard_state()
refusal = common.require_guard_ok(state)
if refusal:
    raise SystemExit(f"refusing to start: {refusal}")
t_wait = time.monotonic()
slots = common.acquire_slots(1, 5 * 3600.0)  # wait for a shared slot (pool 3)
waited = time.monotonic() - t_wait
try:
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    common.configure_torch(2)
    if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise SystemExit("deployment config bytes differ from the pinned config")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
    if profile.digest != spec.PROFILE_DIGEST:
        raise SystemExit("profile digest differs")
    champion = (str(spec.CHECKPOINT_DIR / spec.PARENT[0]), spec.PARENT[1])
    needed = {sha: str(spec.CHECKPOINT_DIR / name) for name, sha in ds.POOL}
    needed[champion[1]] = champion[0]
    snapshots = evaluate.snapshot(needed, out)
    lookup = ds.agent_lookup(snapshots)
    walls = {}
    for unit in mine:
        rows = {
            (r["mix"], int(r["world_seed"])): r
            for r in common.design_rows(evaluate.seed_bank(unit.seed, False))
        }
        sha = champion[1]
        entries, wall = evaluate.run_unit(
            unit, ("checkpoint", snapshots[sha]), rows, lookup, profile
        )
        for entry in entries:
            entry.update({"hero_sha256": sha, "unit_wall_seconds": wall})
            common.write_new_json(out / "records" / evaluate.record_name(entry), entry)
        walls[unit.unit_id] = wall
        print(json.dumps({"unit": unit.unit_id, "wall_seconds": round(wall, 1)}), flush=True)
finally:
    common.release_slots(slots)
common.write_new_json(
    out / "reference.json",
    {
        "what": "frp-v3 Phase R reference records (evaluate._run_shard_body per-unit path)",
        "code_repo": repo,
        "git": common.git_state(),
        "package": common.package_hashes(),
        "plan_digest": digest,
        "units": unit_ids,
        "unit_walls": walls,
        "slot_wait_seconds": round(waited, 1),
        "guard_at_start": state,
        "thread_env": THREAD_ENV,
        "created_utc": common.utc_now(),
    },
)
print(json.dumps({"done": unit_ids, "out": str(out)}))
