"""Draw the README result charts (light and dark PNGs) from numbers in docs/FINDINGS.md.

Example:
    ./venv/bin/python -m tools.media.make_charts --out docs/media
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": dict(
        bg="#ffffff",
        fg="#191919",
        dim="#666666",
        grid="#e6e6e6",
        blue="#257de0",
        orange="#f47230",
        neutral="#a3a3a3",
    ),
    "dark": dict(
        bg="#0d1117",
        fg="#efefef",
        dim="#9c9c9c",
        grid="#2a2f36",
        blue="#338ced",
        orange="#e76624",
        neutral="#6b6b6b",
    ),
}

# FINDINGS.md, "Fixed-opponent test v2 and the new best policy" (2026-12-06):
# window share of mass over 6,000 ticks, 48 worlds, T=1.0, 95% world-bootstrap ranges.
ANCHOR = [
    ("plateau policy (1.5B steps)", 47.42, None, None),
    ("g1: lower entropy bonus + lr", 49.87, 48.89, 50.74),
    ("medium network", 50.66, 49.79, 51.62),
    ("run 3: second step down", 51.49, 50.63, 52.34),
]

# FINDINGS.md section 0 and rows f-m4-b8 / f-train01: change in mass vs the agent
# each attempt started from or was compared to.
PATCHING = [
    ("New recipe trained end to end (B8)", 138.67, None),
    ("PPO fine-tune of B8, 100.7M steps", 8.09, None),
    ("Gentler PPO schedule", -13.0, None),
    ("Static-league self-play", -80.8, None),
    ("Distil B8 onto search labels", -84.5, (-88.0, -81.0)),
]


def _style(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["dim"], length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def anchor_chart(t, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150, facecolor=t["bg"])
    _style(ax, t)
    ys = list(range(len(ANCHOR)))
    for y, (lab, v, lo, hi) in zip(ys, ANCHOR):
        best = y == len(ANCHOR) - 1
        col = t["blue"] if best else t["neutral"]
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
        ax.plot([v], [y], "o", color=col, markersize=9, markeredgecolor=t["bg"], markeredgewidth=2)
        ax.text(v, y + 0.28, f"{v:.1f}%", color=t["fg"], ha="center", fontsize=9)
    ax.axvline(50, color=t["dim"], linewidth=1, linestyle=(0, (3, 3)))
    ax.text(50.05, -0.75, "even share", color=t["dim"], fontsize=8)
    ax.set_yticks(ys, [a[0] for a in ANCHOR], color=t["fg"], fontsize=9)
    ax.set_ylim(-0.9, len(ANCHOR) - 0.4)
    ax.set_xlim(46.5, 53)
    ax.set_xlabel("share of total mass held by the tested policy (%)", color=t["dim"], fontsize=9)
    fig.suptitle(
        "Game v3: lowering the entropy bonus and learning rate broke the plateau",
        color=t["fg"],
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.text(
        0.01,
        0.01,
        "8 of 24 seats vs frozen reference policies + scripted bots · "
        "48 worlds × 6,000 ticks · bars = 95% bootstrap range",
        color=t["dim"],
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)


def patching_chart(t, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150, facecolor=t["bg"])
    _style(ax, t)
    labels = [p[0] for p in PATCHING][::-1]
    vals = [p[1] for p in PATCHING][::-1]
    rngs = [p[2] for p in PATCHING][::-1]
    cols = [t["blue"] if v > 0 else t["orange"] for v in vals]
    ys = list(range(len(vals)))
    ax.barh(ys, vals, color=cols, height=0.55, edgecolor=t["bg"], linewidth=2)
    for y, v, r in zip(ys, vals, rngs):
        txt = f"{v:+.0f}" if r is None else f"{r[0]:+.0f} to {r[1]:+.0f}"
        ax.text(
            v + (4 if v >= 0 else -4),
            y,
            txt,
            va="center",
            ha="left" if v >= 0 else "right",
            color=t["fg"],
            fontsize=9,
        )
    ax.axvline(0, color=t["dim"], linewidth=1)
    ax.axvline(40, color=t["dim"], linewidth=1, linestyle=(0, (3, 3)))
    ax.text(42, len(vals) - 1.45, "+40 bar for a fine-tune", color=t["dim"], fontsize=8)
    ax.set_yticks(ys, labels, color=t["fg"], fontsize=9)
    ax.set_xlim(-150, 175)
    ax.set_xlabel(
        "change in mass over 5,000 frames (B8: vs the agent it replaced; others: vs B8)",
        color=t["dim"],
        fontsize=9,
    )
    fig.suptitle(
        "Grid game: a better recipe from scratch won; patching a trained net did not",
        color=t["fg"],
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/media")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in THEMES.items():
        anchor_chart(t, out / f"v3_anchor_{name}.png")
        patching_chart(t, out / f"recipe_vs_patching_{name}.png")
    print("charts written to", out)


if __name__ == "__main__":
    main()
