"""Length-aware static re-analysis of census self-death windows (Tier-0, read-only).

For every self death of one census arm and every decision in its saved window (up to 120
decisions, the fatal one last): for EACH masked-legal action (all 6, boost included), step the
hero once (exact own-move model, other snakes frozen as walls) and compute the tail-aware
reachable count with limit = body length L (uncapped; -1 = the move dies immediately). The
160-capped view used for "blind" is the window's stored v2/v8 counts (last_veto["counts"]).
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

WT = Path("/Users/josenunez/.codex/worktrees/census-frp3/snake-dqn")
sys.path.insert(0, str(WT)); sys.path.insert(0, str(WT / "research/trap_horizon_20261001"))
import diagnose as base  # noqa: E402

ROOT = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts/death-census-frp3-20261006/run-v1")
META = {"boost_cost_frames": 3, "grid_height": 83, "grid_width": 145, "mechanics_version": 2,
        "min_boost_length": 5, "segment_size": 10, "trail_food": True}
CAP = 160


def unpack(path):
    with np.load(path) as z:
        packed = {k: z[k] for k in z.files}
    return base.unpack_window(packed)


def one(args):
    arm, wpath, cause = args
    snaps = unpack(wpath)
    rows = []
    for t, snap in enumerate(snaps):
        world, state = base.world_and_state(snap, META)
        L = int(state.length)
        mask = snap["mask"]
        res = []
        for a in range(6):
            if not bool(mask[a]):
                res.append(None); continue
            nxt, how = base.step_hero(world, state, a)
            if nxt is None:
                res.append(-1); continue
            res.append(int(base.tail_aware_count(world, nxt, max(L, 1))))
        rows.append({"t": t, "L": L, "final": int(snap["final"]), "base": int(snap["base"]),
                     "counts": res})
    return {"arm": arm, "file": str(wpath), "cause": cause, "rows": rows}


def jobs(arm):
    out = []
    for sh in sorted((ROOT / arm).glob("shard-*")):
        for d in sorted((sh / "deaths").glob("*.json")):
            rec = json.loads(d.read_text())
            if rec.get("cause") != "self":
                continue
            w = sh / "windows" / (d.stem + ".npz")
            if w.exists():
                out.append((arm, str(w), "self"))
    return out


if __name__ == "__main__":
    arm = sys.argv[1] if len(sys.argv) > 1 else "frp3"
    js = jobs(arm)
    t0 = time.time()
    with Pool(2) as p:
        res = p.map(one, js, chunksize=1)
    out = Path(sys.argv[2])
    out.write_text(json.dumps(res))
    print(len(js), "windows", round(time.time() - t0, 1), "s")
