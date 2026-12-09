"""Render a game-v3 self-play rollout of a trained PPO policy to an animated GIF.

Every seat in one world is played by the same LIGHT checkpoint on the CPU, and
frames are drawn with Pillow. Used to make the README media; it is a
visualisation only and records no evaluation result.

Example:
    PYTHONPATH=. ./venv/bin/python -m tools.media.render_v3 \
        --checkpoint path/to/light_u0012075.pt --out docs/media/v3_arena.gif
"""

from __future__ import annotations

import argparse
import colorsys
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from research.game_v3.config import FP_ONE
from research.game_v3.obs import LearnerIndex, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval_match import act_policy_chunked
from research.v3_ppo.arena_eval_policies import load_eval_policy

BG = (13, 17, 23)
ARENA = (22, 27, 34)
RIM = (48, 54, 61)
FOOD = (88, 166, 255)
CORPSE = (255, 196, 0)


def _palette(n: int) -> list[tuple[int, int, int]]:
    cols = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hls_to_rgb(h, 0.62, 0.75)
        cols.append((int(r * 255), int(g * 255), int(b * 255)))
    return cols


def _body_points(sim: GameV3Sim, e: int, i: int) -> np.ndarray:
    cnt = int(sim.seg_count[e, i])
    if cnt <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    max_len = int(sim.ring_pos.shape[2])
    ptr = int(sim.head_ptr[e, i])
    idxs = (ptr - np.arange(cnt)) % max_len
    pts = sim.ring_pos[e, i].numpy()[idxs].astype(np.float64) / FP_ONE
    return pts


def _radius(cfg, length: int) -> float:
    w = cfg.base_body_radius + cfg.body_radius_scale * math.log2(
        1.0 + length / cfg.body_radius_length_scale
    )
    return min(cfg.max_body_radius, w)


class Renderer:
    """Draw one world of a ``GameV3Sim`` into a Pillow image."""

    def __init__(self, sim: GameV3Sim, size: int, follow: bool, view: float) -> None:
        self.sim = sim
        self.cfg = sim.cfg
        self.size = size
        self.follow = follow
        self.view = view
        self.cols = _palette(sim.N)
        self.half = self.cfg.half_grid * self.cfg.cell_size
        self.center = np.array([0.0, 0.0])
        self.font = ImageFont.load_default()
        self.hero = -1

    def _origin_guess(self) -> np.ndarray:
        # Positions are in cell units with the arena centre at the origin.
        return np.array([0.0, 0.0])

    def frame(self, tick: int, label: str) -> Image.Image:
        sim, cfg, S = self.sim, self.cfg, self.size
        org = self._origin_guess()
        lengths = sim.length[0].numpy()
        alive = sim.alive[0].numpy()
        if self.follow:
            if self.hero < 0 or not alive[self.hero]:
                self.hero = int(np.argmax(np.where(alive, lengths, -1)))
            hp = sim.head_pos[0, self.hero].numpy().astype(np.float64) / FP_ONE
            self.center = 0.9 * self.center + 0.1 * hp if tick else hp
            span = self.view
            c = self.center
        else:
            span = 2 * cfg.arena_radius + 24
            c = org
        scale = S / span
        ss = 2  # supersample for smooth circles
        img = Image.new("RGB", (S * ss, S * ss), BG)
        d = ImageDraw.Draw(img)

        def to_px(p: np.ndarray) -> tuple[float, float]:
            return ((p[0] - c[0]) * scale + S / 2) * ss, ((p[1] - c[1]) * scale + S / 2) * ss

        R = cfg.arena_radius * scale * ss
        ox, oy = to_px(org)
        d.ellipse([ox - R, oy - R, ox + R, oy + R], fill=ARENA, outline=RIM, width=3 * ss)

        # Food: ambient pellets and corpse mass on the 1x grid.
        amb = sim.ambient_grid[0].numpy()
        cor = sim.corpse_grid[0].numpy()
        fr = max(0.6, 0.45 * scale) * ss
        for grid, col in ((amb, FOOD), (cor, CORPSE)):
            ys, xs = np.nonzero(grid)
            for x, y in zip(xs, ys):
                px, py = to_px((np.array([x, y]) - self.cfg.half_grid + 0.5) * cfg.cell_size)
                if -4 <= px <= S * ss + 4 and -4 <= py <= S * ss + 4:
                    d.ellipse([px - fr, py - fr, px + fr, py + fr], fill=col)

        order = np.argsort(lengths)
        for i in order:
            if not alive[i]:
                continue
            pts = _body_points(sim, 0, int(i))
            if len(pts) == 0:
                continue
            step = max(1, len(pts) // 600)
            pts = pts[::step]
            r = _radius(cfg, int(lengths[i])) * scale * ss
            col = self.cols[i]
            dark = tuple(int(v * 0.55) for v in col)
            for p in pts[::-1]:
                px, py = to_px(p)
                d.ellipse([px - r - ss, py - r - ss, px + r + ss, py + r + ss], fill=dark)
            for p in pts[::-1]:
                px, py = to_px(p)
                d.ellipse([px - r, py - r, px + r, py + r], fill=col)
            hx, hy = to_px(pts[0])
            hr = r * 1.15
            outline = (255, 255, 255) if (self.follow and i == self.hero) else dark
            d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=col, outline=outline, width=ss)
            if sim.boosting[0, i]:
                d.ellipse(
                    [hx - hr * 1.8, hy - hr * 1.8, hx + hr * 1.8, hy + hr * 1.8],
                    outline=(255, 255, 255),
                    width=ss,
                )

        img = img.resize((S, S), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        # Leaderboard and caption.
        top = np.argsort(-np.where(alive, lengths, -1))[:5]
        d.rectangle([6, 6, 150, 20 + 14 * len(top)], fill=(0, 0, 0))
        d.text((12, 9), "length", fill=(200, 200, 200), font=self.font)
        for k, i in enumerate(top):
            d.rectangle([12, 25 + 14 * k, 20, 33 + 14 * k], fill=self.cols[i])
            d.text(
                (26, 23 + 14 * k), f"{int(lengths[i]):>5d}", fill=(230, 230, 230), font=self.font
            )
        d.text((10, S - 18), f"{label}   tick {tick}", fill=(200, 200, 200), font=self.font)
        return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=600, help="ticks played before recording")
    ap.add_argument("--ticks", type=int, default=600, help="ticks recorded")
    ap.add_argument("--every", type=int, default=2, help="record one frame every N ticks")
    ap.add_argument("--size", type=int, default=560)
    ap.add_argument("--follow", action="store_true", help="camera follows the longest snake")
    ap.add_argument("--view", type=float, default=160.0, help="view width when following")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--label", default="game v3 · 24 snakes · PPO self-play")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    pol = load_eval_policy(args.checkpoint, device="cpu")
    cfg = pol.ckpt_config.game_config
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[args.seed])
    mask = torch.ones((1, sim.N), dtype=torch.bool)
    idx = LearnerIndex(sim, mask)
    obs = allocate_obs_batch(sim, idx, obs_config=pol.obs_layout.obs_config)
    gen = torch.Generator().manual_seed(args.seed)
    rend = Renderer(sim, args.size, args.follow, args.view)

    frames: list[Image.Image] = []
    total = args.warmup + args.ticks
    with torch.no_grad():
        for t in range(total):
            build_obs(sim, learner_index=idx, out=obs)
            acts = act_policy_chunked(
                pol,
                obs.raster_s1,
                obs.raster_s4,
                obs.raster_s16,
                obs.scalars,
                obs.action_mask,
                temperature=args.temperature,
                generator=gen,
            )
            sim.step(acts.view(1, sim.N), truncate=False)
            if t >= args.warmup and (t - args.warmup) % args.every == 0:
                frames.append(rend.frame(t, args.label))
            if t % 100 == 0:
                print(f"tick {t}/{total} frames {len(frames)}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    pal[0].save(
        out,
        save_all=True,
        append_images=pal[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
