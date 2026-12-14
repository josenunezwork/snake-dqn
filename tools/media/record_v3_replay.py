"""Record a game-v3 CPU rollout as a replay file for the web app's v3 viewer.

Live v3 serving does not fit the Mac's real-time budget (r3dqs needs about 48 ms
per 24-snake tick on one CPU thread against 41.67 ms at 24 fps), so the web app
plays precomputed rollouts instead. Each seat is played by a light checkpoint or
a scripted bot. The file is a visualisation only and records no evaluation result.

Format (``schema`` ``v3-web-replay/1``, gzipped JSON): a header with the arena
geometry and one entry per seat, then one frame per recorded tick. Bodies are
delta-encoded from the simulator's ring buffer: a seat's frame entry is either
``None`` (no new points), ``[0, seg_count, x0, y0, ...]`` (append these new points
at the head end, keep the newest ``seg_count``) or ``[1, seg_count, ...]`` (replace
the whole body, tail first). Points are world units x ``POS_SCALE``, rounded. Food
is sent as added and removed flat cell indices of the 1x grid.

Example:
    PYTHONPATH=. nice -n 15 ./venv/bin/python -m tools.media.record_v3_replay \
        --field ladder --seed 11 --out ../snake-dqn-artifacts/v3-web-replays/ladder-s11.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.game_v3.config import FP_ONE
from research.game_v3.obs import LearnerIndex, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim

SCHEMA = "v3-web-replay/1"
POS_SCALE = 10  # stored coordinate = round(world units * POS_SCALE)

ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts/big-lever/exp/argon-20261026")


@dataclass(frozen=True)
class Rung:
    """One checkpoint on the v3 ladder."""

    key: str
    label: str
    run: str
    path: Path


LADDER: tuple[Rung, ...] = (
    Rung(
        "plateau",
        "plateau (1.5B steps)",
        "rwac5-a-005:u7868",
        ARTIFACTS / "v3-ppo-train-a100-rwac5-a-005/output/exports/checkpoints/light_u0007868.pt",
    ),
    Rung(
        "g1",
        "g1: lower entropy + lr",
        "g1a-002:u9075",
        ARTIFACTS / "v3-ppo-train-a100-g1a-002/output/exports/checkpoints/light_u0009075.pt",
    ),
    Rung(
        "run3",
        "run 3: second step down",
        "schc1t01-039:u12075",
        ARTIFACTS / "v3-ppo-train-a100-schc1t01-039/output/exports/checkpoints/light_u0012075.pt",
    ),
    Rung(
        "r3dqs",
        "r3dqs: death penalty",
        "r3dqs1t01-034:u13684",
        ARTIFACTS / "v3-ppo-train-l4-r3dqs1t01-034/output/exports/checkpoints/light_u0013684.pt",
    ),
    Rung(
        "mdp1b",
        "mdp1b: M net + death penalty",
        "mdp1b1t01-015:u6344",
        ARTIFACTS / "v3-ppo-train-l4-mdp1b1t01-015/output/exports/checkpoints/light_u0006344.pt",
    ),
    Rung(
        "mfx2a",
        "mfx2a: M net, mixed-field combat (best)",
        "mfx2a1t03-005:u7434",
        ARTIFACTS / "v3-ppo-train-l4-mfx2a1t03-005/output/exports/checkpoints/light_u0007434.pt",
    ),
)
RUNGS = {r.key: r for r in LADDER}
SCRIPTED_LABELS = {"cut_off": "scripted: cut-off", "head_evader": "scripted: head evader"}

# Seat counts per group, 24 seats in all.
FIELDS: dict[str, dict[str, int]] = {
    "selfplay": {"mfx2a": 24},
    "ladder": {
        "mfx2a": 5,
        "mdp1b": 4,
        "r3dqs": 4,
        "run3": 3,
        "g1": 3,
        "plateau": 1,
        "cut_off": 2,
        "head_evader": 2,
    },
}


def seat_groups(field: dict[str, int], n: int, seed: int) -> list[str]:
    """Expand a field into a shuffled per-seat group list of length ``n``."""
    groups = [g for g, k in field.items() for _ in range(k)]
    if len(groups) != n:
        raise ValueError(f"field has {len(groups)} seats, world has {n}")
    random.Random(seed).shuffle(groups)
    return groups


def body_points(sim: GameV3Sim, i: int, count: int | None = None) -> np.ndarray:
    """Return the newest ``count`` ring points of seat ``i`` (tail first), world units."""
    cnt = int(sim.seg_count[0, i]) if count is None else count
    if cnt <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    max_len = int(sim.ring_pos.shape[2])
    ptr = int(sim.head_ptr[0, i])
    idxs = (ptr - np.arange(cnt)[::-1]) % max_len
    return sim.ring_pos[0, i].numpy()[idxs].astype(np.float64) / FP_ONE


def _q(points: np.ndarray) -> list[int]:
    return np.rint(points * POS_SCALE).astype(np.int64).reshape(-1).tolist()


def _food_cells(sim: GameV3Sim) -> tuple[np.ndarray, np.ndarray]:
    amb = np.flatnonzero(sim.ambient_grid[0].numpy().reshape(-1))
    cor = np.flatnonzero(sim.corpse_grid[0].numpy().reshape(-1))
    return amb, cor


class FrameEncoder:
    """Turn successive simulator states into delta-encoded replay frames."""

    def __init__(self, sim: GameV3Sim) -> None:
        self.sim = sim
        self.n = int(sim.N)
        self.max_len = int(sim.ring_pos.shape[2])
        self.prev_alive = np.zeros(self.n, dtype=bool)
        self.prev_ptr = np.zeros(self.n, dtype=np.int64)
        self.prev_life = np.full(self.n, -1, dtype=np.int64)
        self.prev_amb = np.zeros(0, dtype=np.int64)
        self.prev_cor = np.zeros(0, dtype=np.int64)

    def frame(
        self,
        tick: int,
        died: np.ndarray | None = None,
        killer: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Encode the current state relative to the previous call."""
        sim = self.sim
        alive = sim.alive[0].numpy().astype(bool)
        ptr = sim.head_ptr[0].numpy().astype(np.int64)
        seg = sim.seg_count[0].numpy().astype(np.int64)
        life = sim.life_start[0].numpy().astype(np.int64)
        died_v = np.zeros(self.n, dtype=bool) if died is None else died
        bodies: list[list[int] | None] = []
        for i in range(self.n):
            if not alive[i]:
                bodies.append(None)
                continue
            fresh = (not self.prev_alive[i]) or died_v[i] or life[i] != self.prev_life[i]
            new = int((ptr[i] - self.prev_ptr[i]) % self.max_len)
            if fresh or new > int(seg[i]):
                bodies.append([1, int(seg[i]), *_q(body_points(sim, i))])
            elif new == 0:
                bodies.append(None)
            else:
                bodies.append([0, int(seg[i]), *_q(body_points(sim, i, new))])
        amb, cor = _food_cells(sim)
        events = []
        if died is not None and killer is not None:
            for v in np.flatnonzero(died):
                events.append([int(killer[v]), int(v)])
        out = {
            "t": tick,
            "b": bodies,
            "L": sim.length[0].numpy().astype(np.int64).tolist(),
            "a": int(sum(1 << i for i in range(self.n) if alive[i])),
            "x": int(sum(1 << i for i in range(self.n) if bool(sim.boosting[0, i]))),
            "e": events,
            "fa": np.setdiff1d(amb, self.prev_amb, assume_unique=True).tolist(),
            "fr": np.setdiff1d(self.prev_amb, amb, assume_unique=True).tolist(),
            "ca": np.setdiff1d(cor, self.prev_cor, assume_unique=True).tolist(),
            "cr": np.setdiff1d(self.prev_cor, cor, assume_unique=True).tolist(),
        }
        self.prev_alive, self.prev_ptr, self.prev_life = alive, ptr, life
        self.prev_amb, self.prev_cor = amb, cor
        return out


def decode_bodies(frames: Sequence[dict[str, Any]], n: int) -> list[list[list[int]]]:
    """Reference decoder (mirrors the frontend): flat point lists per seat after each frame."""
    bodies: list[list[int]] = [[] for _ in range(n)]
    out = []
    for fr in frames:
        for i in range(n):
            if not (fr["a"] >> i) & 1:
                bodies[i] = []
                continue
            ent = fr["b"][i]
            if ent is None:
                continue
            reset, seg, pts = ent[0], ent[1], ent[2:]
            cur = list(pts) if reset else bodies[i] + list(pts)
            bodies[i] = cur[-2 * seg :] if seg > 0 else []
        out.append([list(b) for b in bodies])
    return out


class FieldActor:
    """Pick actions for a world whose seats are split across policies and scripted bots."""

    def __init__(
        self, sim: GameV3Sim, groups: list[str], temperature: float, seed: int, ckpts: dict
    ) -> None:
        from research.v3_ppo.arena_eval_policies import load_eval_policy

        self.sim = sim
        self.temperature = temperature
        n = int(sim.N)
        g_t = np.array(groups)
        self.neural: list[tuple[Any, LearnerIndex, Any, torch.Tensor, torch.Generator]] = []
        for k, key in enumerate(sorted({g for g in groups if g in RUNGS})):
            pol = load_eval_policy(str(ckpts[key]), device="cpu")
            mask = torch.from_numpy(g_t == key).view(1, n)
            idx = LearnerIndex(sim, mask)
            obs = allocate_obs_batch(sim, idx, obs_config=pol.obs_layout.obs_config)
            seats = torch.nonzero(mask.view(-1), as_tuple=False).squeeze(1)
            gen = torch.Generator().manual_seed(seed * 1000 + k)
            self.neural.append((pol, idx, obs, seats, gen))
        self.scripted = {
            g: torch.from_numpy(g_t == g).view(1, n) for g in sorted(set(groups)) if g not in RUNGS
        }

    def act(self) -> torch.Tensor:
        """Return ``(1, N)`` actions for the current state."""
        from research.v3_ppo.arena_eval_match import act_policy_chunked
        from research.v3_ppo.scripted_opponents import scripted_multi_opponent_actions

        n = int(self.sim.N)
        flat = torch.full((n,), 2, dtype=torch.long)
        for pol, idx, obs, seats, gen in self.neural:
            build_obs(self.sim, learner_index=idx, out=obs)
            acts = act_policy_chunked(
                pol,
                obs.raster_s1,
                obs.raster_s4,
                obs.raster_s16,
                obs.scalars,
                obs.action_mask,
                temperature=self.temperature,
                generator=gen,
            )
            flat.index_copy_(0, seats, acts)
        return scripted_multi_opponent_actions(self.sim, self.scripted, flat.view(1, n))


def header(
    sim: GameV3Sim, field: str, groups: list[str], seed: int, warmup: int, temperature: float
) -> dict[str, Any]:
    """Build the replay header: geometry, seats and group legend."""
    cfg = sim.cfg
    present = list(dict.fromkeys(g for g in [*RUNGS, *SCRIPTED_LABELS] if g in groups))
    return {
        "schema": SCHEMA,
        "field": field,
        "seed": seed,
        "warmup_ticks": warmup,
        "temperature": temperature,
        "fps": 24,
        "pos_scale": POS_SCALE,
        "arena_radius": float(cfg.arena_radius),
        "cell_size": float(cfg.cell_size),
        "half_grid": int(sim.half_grid),
        "grid_w": int(sim.ambient_grid.shape[-1]),
        "radius": {
            "base": float(cfg.base_body_radius),
            "scale": float(cfg.body_radius_scale),
            "length_scale": float(cfg.body_radius_length_scale),
            "max": float(cfg.max_body_radius),
        },
        "groups": [
            {
                "id": g,
                "label": RUNGS[g].label if g in RUNGS else SCRIPTED_LABELS[g],
                "checkpoint": RUNGS[g].run if g in RUNGS else None,
                "kind": "neural" if g in RUNGS else "scripted",
                "rank": [*RUNGS, *SCRIPTED_LABELS].index(g),
            }
            for g in present
        ],
        "seats": groups,
    }


def record(
    field: str,
    seed: int,
    warmup: int,
    ticks: int,
    temperature: float = 1.0,
    ckpts: dict | None = None,
) -> dict[str, Any]:
    """Play ``warmup + ticks`` ticks and return the replay document."""
    torch.manual_seed(seed)
    ckpts = ckpts or {k: r.path for k, r in RUNGS.items()}
    from research.v3_ppo.arena_eval_policies import load_eval_policy

    first = next((g for g in FIELDS[field] if g in RUNGS), None)
    cfg = load_eval_policy(str(ckpts[first]), device="cpu").ckpt_config.game_config
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[seed])
    groups = seat_groups(FIELDS[field], int(sim.N), seed)
    actor = FieldActor(sim, groups, temperature, seed, ckpts)
    kills0 = np.zeros(sim.N, dtype=np.int64)
    deaths0 = np.zeros(sim.N, dtype=np.int64)
    enc = FrameEncoder(sim)
    frames: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for t in range(warmup + ticks):
            info = sim.step(actor.act(), truncate=False)
            died = info.died[0].numpy().astype(bool)
            killer = info.killer_id[0].numpy().astype(np.int64)
            if t < warmup:
                deaths0 += died
                for v in np.flatnonzero(died):
                    if killer[v] >= 0:
                        kills0[killer[v]] += 1
                if t == warmup - 1:
                    enc.frame(t)  # prime delta state; first recorded frame is still full
                    enc.prev_alive[:] = False
                    enc.prev_amb = np.zeros(0, dtype=np.int64)
                    enc.prev_cor = np.zeros(0, dtype=np.int64)
            else:
                frames.append(enc.frame(t, died, killer))
            if t % 500 == 0:
                el = time.perf_counter() - t0
                print(
                    f"tick {t}/{warmup + ticks}  {el:.0f}s  {1000 * el / (t + 1):.1f} ms/tick",
                    flush=True,
                )
    doc = header(sim, field, groups, seed, warmup, temperature)
    doc["kills0"] = kills0.tolist()
    doc["deaths0"] = deaths0.tolist()
    doc["ticks"] = len(frames)
    doc["frames"] = frames
    return doc


def write(doc: dict[str, Any], out: Path) -> None:
    """Write create-only: payload to a temp name, then rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    tmp = out.with_name(out.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(doc, fh, separators=(",", ":"))
    tmp.rename(out)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", choices=sorted(FIELDS), required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--warmup", type=int, default=3000, help="ticks played before recording")
    ap.add_argument("--ticks", type=int, default=3600, help="ticks recorded (24 per second)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    doc = record(args.field, args.seed, args.warmup, args.ticks, args.temperature)
    write(doc, Path(args.out))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB, {doc['ticks']} frames)")


if __name__ == "__main__":
    main()
