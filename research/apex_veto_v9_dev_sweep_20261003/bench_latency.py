#!/usr/bin/env python3
"""Per-decision latency micro-benchmark: v8(8) vs the v9 sweep arms (no episode is played).

Constructed, seeded states on the deployment arena (1450 x 830 px, 10 px cells = 145 x 83,
mechanics v2): a hero of length L in {100, 300, 600, 900} and five opponents (lengths 5..300)
drawn as run-and-turn self-avoiding bodies, half of them with their heads placed 3..25 cells
from the hero's head (so the hazard map and the head layer are exercised). Each state gets a
random Q row and mask. Every arm's live hook decides every state (``apply``, as
``AISnake.update`` calls it); the wall time of each call is recorded with
``time.perf_counter``. Reports p50 / p90 / p99 / max in ms per arm and per hero length.

Usage::

    OMP_NUM_THREADS=1 ./venv/bin/python research/apex_veto_v9_dev_sweep_20261003/bench_latency.py \
        --states 400 --json-out /tmp/v9_latency.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SS = 10
BOARD = (145, 83)
HERO_LENGTHS = (100, 300, 600, 900)
DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def body(rng: random.Random, head: Tuple[int, int], n: int, occupied: set) -> List[tuple]:
    """A head-first self-avoiding run-and-turn body of at most ``n`` cells."""
    cells = [head]
    occupied.add(head)
    heading = rng.choice(DIRS)
    run = rng.randint(3, 30)
    while len(cells) < n:
        if run <= 0:
            i = DIRS.index(heading)
            heading = DIRS[(i + rng.choice((1, 3))) % 4]
            run = rng.randint(3, 30)
        x, y = cells[-1]
        options = [heading] + [d for d in DIRS if d != heading]
        for d in options:
            nxt = (x + d[0], y + d[1])
            if 0 <= nxt[0] < BOARD[0] and 0 <= nxt[1] < BOARD[1] and nxt not in occupied:
                heading = d
                break
        else:
            break
        cells.append(nxt)
        occupied.add(nxt)
        run -= 1
    return cells


def make(cells: Sequence[tuple], sid: int, length: int | None = None):
    from src.game.snake import Snake

    head = cells[0]
    snake = Snake(sid, (255, 0, 0), (head[0] * SS, head[1] * SS), SS, BOARD[0] * SS, BOARD[1] * SS)
    snake.segments = [(x * SS, y * SS) for x, y in cells]
    snake.length = len(cells) if length is None else int(length)
    if len(cells) > 1:
        snake.direction = (cells[0][0] - cells[1][0], cells[0][1] - cells[1][1])
    else:
        snake.direction = (1, 0)
    snake.is_alive = True
    return snake


def states(count: int, seed: int) -> List[Tuple[int, Any, list, list, list, int]]:
    import torch

    rng = random.Random(seed)
    out = []
    while len(out) < count:
        length = HERO_LENGTHS[len(out) % len(HERO_LENGTHS)]
        occupied: set = set()
        hx, hy = rng.randrange(20, BOARD[0] - 20), rng.randrange(15, BOARD[1] - 15)
        hero_cells = body(rng, (hx, hy), length, occupied)
        if len(hero_cells) < length // 2:
            continue
        hero = make(hero_cells, 0, length)
        hero.boost_frames = rng.randrange(3)
        roster = [hero]
        for sid in range(1, 6):
            for _ in range(50):
                if rng.random() < 0.5:
                    r = rng.randint(3, 25)
                    cell = (hx + rng.randint(-r, r), hy + rng.randint(-r, r))
                else:
                    cell = (rng.randrange(BOARD[0]), rng.randrange(BOARD[1]))
                if 0 <= cell[0] < BOARD[0] and 0 <= cell[1] < BOARD[1] and cell not in occupied:
                    break
            else:
                continue
            roster.append(make(body(rng, cell, rng.randint(5, 300), occupied), sid))
        q = [rng.uniform(-1, 1) for _ in range(6)]
        mask = [rng.random() < 0.85 for _ in range(6)]
        if not any(mask):
            continue
        masked = torch.tensor([v if m else -1e9 for v, m in zip(q, mask)])
        base = int(torch.argmax(masked))
        out.append((length, hero, roster, masked.tolist(), mask, base))
    return out


def arms() -> Dict[str, Any]:
    """Each sweep arm's veto as served (no reference diagnostic)."""
    from research.apex_veto_v9_dev_sweep_20261003 import sweep

    return {arm: sweep.make_veto(arm, with_reference=False) for arm in sweep.SWEEP_ARMS}


def percentile(values: Sequence[float], p: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(p / 100 * (len(ordered) - 1)))))
    return ordered[index]


def summarize(times: Sequence[float]) -> Dict[str, float]:
    ms = [t * 1e3 for t in times]
    return {
        "n": len(ms),
        "mean_ms": statistics.fmean(ms),
        "p50_ms": percentile(ms, 50),
        "p90_ms": percentile(ms, 90),
        "p99_ms": percentile(ms, 99),
        "max_ms": max(ms),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--states", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--repeats", type=int, default=1, help="passes over the states")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    import torch

    from research.apex_safety_20260926 import dev_screen
    from src.core.config_loader import load_and_initialize_config

    torch.set_num_threads(1)
    load_and_initialize_config(str(dev_screen.DEFAULT_CONFIG))
    built = states(args.states, args.seed)
    vetoes = arms()
    result: Dict[str, Any] = {
        "states": len(built),
        "seed": args.seed,
        "repeats": args.repeats,
        "threads": 1,
        "machine": f"{platform.system()}-{platform.machine()}",
        "arms": {},
    }
    for name, veto in vetoes.items():
        times: List[float] = []
        by_length: Dict[int, List[float]] = {}
        for _ in range(args.repeats):
            for length, hero, roster, q, mask, base in built:
                started = time.perf_counter()
                veto.apply(hero, roster, q, mask, base)
                spent = time.perf_counter() - started
                times.append(spent)
                by_length.setdefault(length, []).append(spent)
        row = summarize(times)
        row["by_hero_length"] = {str(k): summarize(v) for k, v in sorted(by_length.items())}
        record = veto.diagnostics_record()
        for key in ("no_spacious", "rescue_switches", "spacious_tightened", "hazard_cells_max"):
            if key in record:
                row[key] = record[key]
        result["arms"][name] = row
        print(
            f"{name:>6}: p50 {row['p50_ms']:.2f} ms  p90 {row['p90_ms']:.2f}  "
            f"p99 {row['p99_ms']:.2f}  max {row['max_ms']:.2f}  (n={row['n']})",
            flush=True,
        )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
