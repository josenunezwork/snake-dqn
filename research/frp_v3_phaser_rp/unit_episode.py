"""Worker side of the ``frp-v3-phase-r-v1`` wrapper: play ONE frp-v3 Phase R unit.

Called by ``research.runpod_fanout.episode`` (on a serverless worker from the job commit's git
archive, or on this Mac through the runner's local backend) as
``run_unit_episode(spec, ckpt_dir)``. It does exactly what frp-v3's
``evaluate._run_shard_body`` does for one unit, with frp-v3's own functions:

1. the thread environment of a frp-v3 shard (``evaluate.THREAD_ENV``, set before numpy/torch
   load) and ``common.configure_torch(2)``;
2. the unit is recomputed from frp-v3's plan (``evaluate.build_units``) and its roster rows
   from ``common.design_rows(evaluate.seed_bank(seed))``; the episode must equal
   :func:`research.frp_v3_phaser_rp.jobs.episode_for_unit` of it exactly (plan digest, worlds,
   rosters, indices, horizon, prefix, control, tier), else it refuses;
3. the pinned deployment config and the promotion-v2-watch-rect profile digest are checked,
   every checkpoint is sha256-verified, ``dev_screen.agent_lookup`` maps the rosters;
4. ``evaluate.run_unit(unit, ("checkpoint", hero), rows, lookup, profile)`` plays it
   (``run_simd_eval(vector61=True, hero_safety_veto="v8", lambda 8, rowwise)``, the frame
   observer with the exact H5000 prefix), and every entry gets
   ``{"hero_sha256", "unit_wall_seconds"}`` as the shard body adds them.

The returned bundle carries those entries (``common.json_safe``, i.e. what the shard's
create-only writer serializes), their frp-v3 record names and the pairing fields the runner
checks. The intake writes each entry with frp-v3's ``common.write_new_json``: the bytes equal
a Mac shard's record of the same unit up to timing keys (any key containing ``seconds``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping

# == research.frp_v3_20261005.evaluate.THREAD_ENV (asserted below and by a test)
THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
}


class UnitRefused(RuntimeError):
    """The episode is not a playable frp-v3 unit here (nothing was played)."""


def run_unit_episode(spec_ep: Mapping[str, Any], ckpt_dir: Path) -> Dict[str, Any]:
    os.environ.update(THREAD_ENV)  # a frp-v3 shard's env (before numpy/torch are loaded)
    from research.apex_safety_20260926 import dev_screen as ds
    from research.frp_v3_20261005 import analysis, common, evaluate, spec
    from research.frp_v3_phaser_rp import jobs

    if dict(evaluate.THREAD_ENV) != THREAD_ENV:
        raise UnitRefused("frp-v3's shard thread env differs from this adapter's")
    try:
        unit, rows = jobs.resolve_episode_unit(spec_ep)
    except jobs.EpisodeMismatch as exc:
        raise UnitRefused(str(exc)) from exc
    hero_sha = str(spec_ep["unit"]["hero_sha256"])
    if unit.hero == analysis.INCUMBENT and hero_sha != spec.PARENT[1]:
        raise UnitRefused("the incumbent's checkpoint must be champion_a5")
    needed = {hero_sha}
    for world in unit.worlds:
        for slot in rows[(unit.mix, int(world))]["slots"]:
            needed.add(str(slot["member_sha256"]))
    snapshots: Dict[str, str] = {}
    scripted = {sha for sha, agent in ds.agent_lookup({}).items() if agent[0] == "scripted"}
    for sha in sorted(needed - scripted):
        path = Path(ckpt_dir) / f"{sha}.pth"
        if not path.is_file() or common.sha256_file(path) != sha:
            raise UnitRefused(f"checkpoint {sha[:12]} missing or not matching its sha256")
        snapshots[sha] = str(path)

    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    common.configure_torch(2)
    if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise UnitRefused("deployment config bytes differ from the pinned config")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
    if profile.digest != spec.PROFILE_DIGEST:
        raise UnitRefused("profile digest differs from the pinned promotion-v2 digest")
    lookup = ds.agent_lookup(snapshots)
    entries, wall = evaluate.run_unit(
        unit, ("checkpoint", snapshots[hero_sha]), rows, lookup, profile
    )
    for entry in entries:  # exactly evaluate._run_shard_body's update
        entry.update({"hero_sha256": hero_sha, "unit_wall_seconds": wall})
    entries = common.json_safe(entries)
    return {
        "schema": jobs.BUNDLE_SCHEMA,
        "arm": spec_ep["arm"],
        "mix": spec_ep["mix"],
        "world_seed": int(spec_ep["world_seed"]),
        "world_index": int(spec_ep["world_index"]),
        "roster_member_sha256s": list(spec_ep["roster_member_sha256s"]),
        "unit": dict(spec_ep["unit"]),
        "record_names": [evaluate.record_name(e) for e in entries],
        "entries": entries,
        "wall_seconds": wall,
        "frp_v3": {
            "study": spec.STUDY_ID,
            "record_schema": evaluate.RECORD_SCHEMA,
            "plan_digest": spec_ep["unit"]["plan_digest"],
            "decision_rule_sha256": spec.decision_rule_sha256(),
            "package": common.package_hashes(),
            "profile_digest": profile.digest,
            "thread_env": dict(THREAD_ENV),
            "engine": {
                "engine": "simd",
                "vector61_forward": spec.VECTOR61_FORWARD,
                "veto": spec.VETO,
                "veto_lambda": spec.VETO_LAMBDA,
                "both_arms_vetoed": True,
            },
        },
    }
