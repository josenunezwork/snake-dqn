"""Render a recorded Watch replay session (``*.watch.gz``) to an animated GIF.

Draws the 6-snake grid arena and, beside it, the hero network's Q-values for
its six actions on each decision. Visualisation only.

Example:
    ./venv/bin/python -m tools.media.render_watch \
        --replay ../snake-dqn-artifacts/watch-replay-bank-live-132-l1os-installed/000000.watch.gz \
        --out docs/media/watch_b8.gif --start 3600 --frames 300 --every 3
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (13, 17, 23)
BOARD = (22, 27, 34)
WALL = (48, 54, 61)
FOOD = (88, 166, 255)
TEXT = (220, 220, 220)
DIM = (140, 148, 158)


def load_frames(path: Path, start: int, count: int, every: int) -> list[dict]:
    want = set(range(start, start + count * every, every))
    out = []
    with gzip.open(path, "rt") as fh:
        for n, line in enumerate(fh):
            if n == 0 or not line.strip():
                continue
            if (n - 1) in want:
                out.append(json.loads(line))
            if n - 1 >= start + count * every:
                break
    return out


def draw(fr: dict, scale: float, font: ImageFont.ImageFont) -> Image.Image:
    ar = fr["arena"]
    W, H, seg = ar["width"], ar["height"], ar["segment"]
    bw, bh = int(W * scale), int(H * scale)
    panel = 230
    img = Image.new("RGB", (bw + panel, bh + 40), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, bw - 1, bh - 1], fill=BOARD, outline=WALL, width=2)
    s = seg * scale
    for x, y in fr["food"]:
        cx, cy = (x + seg / 2) * scale, (y + seg / 2) * scale
        d.ellipse([cx - s * 0.22, cy - s * 0.22, cx + s * 0.22, cy + s * 0.22], fill=FOOD)
    hero = None
    for sn in fr["snakes"]:
        if not sn["alive"]:
            continue
        col = tuple(sn["color"])
        if sn.get("is_hero"):
            hero = sn
        dark = tuple(int(c * 0.6) for c in col)
        for k, (x, y) in enumerate(reversed(sn["segments"])):
            x0, y0 = x * scale, y * scale
            d.rectangle(
                [x0 + 0.5, y0 + 0.5, x0 + s - 0.5, y0 + s - 0.5], fill=col if k % 2 else dark
            )
        hx, hy = sn["head"]
        d.rectangle(
            [hx * scale - 1, hy * scale - 1, hx * scale + s + 1, hy * scale + s + 1],
            fill=col,
            outline=(255, 255, 255) if sn.get("is_hero") else None,
        )

    # Side panel: hero Q-values.
    px = bw + 14
    d.text((px, 8), "Hero network (B8, dueling CNN)", fill=TEXT, font=font)
    insp = fr.get("inspector") or {}
    q = insp.get("q_values") or []
    labels = insp.get("action_labels") or []
    chosen = insp.get("executed_action", insp.get("chosen"))
    if q:
        lo, hi = min(q), max(q)
        rng = max(hi - lo, 1e-6)
        d.text((px, 28), "Q-value per action", fill=DIM, font=font)
        for i, (lab, v) in enumerate(zip(labels, q)):
            y = 48 + i * 24
            frac = 0.15 + 0.85 * (v - lo) / rng
            col = (63, 185, 80) if i == chosen else (88, 96, 105)
            d.rectangle([px + 60, y, px + 60 + int(130 * frac), y + 14], fill=col)
            d.text((px, y + 1), lab, fill=TEXT if i == chosen else DIM, font=font)
            d.text((px + 64, y + 1), f"{v:.2f}", fill=(255, 255, 255), font=font)
    ev = (fr.get("events") or {}).get("hero_decision") or {}
    if ev and ev.get("bare") is not None and ev.get("chosen") != ev.get("bare"):
        d.text((px, 200), "lookahead override!", fill=(255, 166, 87), font=font)
    if hero:
        d.text((px, 220), f"hero length {hero['length']}", fill=TEXT, font=font)
    ranked = sorted((sn for sn in fr["snakes"] if sn["alive"]), key=lambda z: -z["length"])
    for k, sn in enumerate(ranked[:6]):
        y = 244 + k * 15
        d.rectangle([px, y + 2, px + 8, y + 10], fill=tuple(sn["color"]))
        tag = " (hero)" if sn.get("is_hero") else ""
        d.text((px + 14, y), f"{sn['length']:>5d}{tag}", fill=TEXT, font=font)
    d.text(
        (8, bh + 12),
        f"Recorded Watch session · 6 snakes · frame {fr['frame']}",
        fill=DIM,
        font=font,
    )
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=3600)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    font = ImageFont.load_default()
    frames = load_frames(Path(args.replay), args.start, args.frames, args.every)
    imgs = [
        draw(f, args.scale, font).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        out,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(imgs)} frames)")


if __name__ == "__main__":
    main()
