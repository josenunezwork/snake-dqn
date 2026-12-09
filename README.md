# snake-dqn

**Deep reinforcement learning for a multiplayer, slither.io-style snake arena,
from a GPU simulator to a playable web app.**

<p align="center">
  <img src="docs/media/v3_follow.gif" width="420" alt="Game v3: camera following the longest snake; 24 snakes all controlled by the same PPO policy">
  <img src="docs/media/v3_arena.gif" width="420" alt="Game v3: the whole circular arena with 24 PPO snakes">
</p>
<p align="center"><sub>
  <b>Game v3</b>: 24 snakes, continuous steering, boost, circular arena. Every snake here is
  the same trained policy (“run 3”, ~1M parameters, 2.4 billion agent steps of self-play PPO).
  Left: the camera follows the longest snake. Right: the whole arena. Rendered with
  <a href="tools/media/render_v3.py"><code>tools/media/render_v3.py</code></a>.
</sub></p>

The project trains agents that eat, grow, cut each other off and avoid trapping
themselves, then measures them honestly against fixed opponents. It has two
generations:

| | **Grid game (served today)** | **Game v3 (current research)** |
|---|---|---|
| World | 145 × 83 grid, 6 snakes, 4-way turns + boost | circle of radius 600, 24 snakes, 5 turn rates × boost |
| Agent | **B8**: dueling CNN, 1.64M params, heading-aligned grids + 60 scalar features | PPO actor-critic, heading-aligned 3-scale raster (64², 32², 32² × 13 channels), 1M or 5M params |
| Training | imitation, then DQN-family RL vs a 50/25/25 scripted / frozen / self mix | from-scratch self-play PPO on a GPU simulator, opponent league |
| Where it runs | live in the browser on a laptop CPU | Colab A100 / L4 / G4 GPUs |

## The web app

<p align="center">
  <img src="docs/media/web/watch_inspector.gif" width="900" alt="The snake-dqn web app in Watch mode: B8 hero (red) at length ~1,000 with the Inspector panel showing live Q-values and the chosen move">
</p>
<p align="center"><sub>
  The web app in <b>Watch</b> mode, recorded from the real UI
  (<a href="docs/media/web/watch_inspector.mp4">full-quality MP4</a>). The red hero is B8
  around length 1,000, late in a 6,000-frame game. The <b>Inspector</b> shows its Q-value
  for each of six moves, its confidence and its free-space check every frame.
</sub></p>

<table>
  <tr>
    <td width="50%"><img src="docs/media/web/watch_network.png" alt="Network panel: dueling split of value and advantages, and live activations of inputs, hidden units and Q outputs"></td>
    <td width="50%"><img src="docs/media/web/play_end.png" alt="Play mode: a human run against five B8 snakes ends; game-over card with score, name entry and leaderboard"></td>
  </tr>
  <tr>
    <td><sub><b>Network</b>: the dueling split V(s) + A(s,a) and live activations of
    its 60 scalar inputs, 256 hidden units and 6 Q-values
    (<a href="docs/media/web/watch_network.gif">clip</a>).</sub></td>
    <td><sub><b>Play</b>: you steer against 1–11 live B8 snakes, then submit to a
    per-field leaderboard. (Here a scripted test player lasted 7 seconds.)</sub></td>
  </tr>
</table>

The server is FastAPI, which streams frames over a WebSocket to a React + canvas client.
The browser never runs the model.

<details>
<summary><b>More: offline renders of the same recorded game</b> (Q-value panel, and the whole 6,000 steps as a 12-second timelapse)</summary>
<p align="center"><img src="docs/media/watch_realtime.gif" width="860" alt="Recorded Watch session rendered offline: B8 hero with its Q-values per action"></p>
<p align="center"><sub>The red hero is B8 with an exact 300-step lookahead that overrides it only when it
sees a trap (14 times in this 6,000-move game). Green is the action taken.</sub></p>
<p align="center"><img src="docs/media/watch_timelapse.gif" width="860" alt="Timelapse of a full 6,000-frame Watch game; the hero grows past length 1,200 without dying"></p>
</details>

## Results

**1. A better recipe from scratch beat every attempt to patch a trained network.**
B8 (pure "stay alive and grow" reward, long discount 0.998, heading-aligned inputs,
mixed opponents) beat the previously served agent by **+138.7 mass over 5,000
frames, positive for 5 of 5 training seeds, over 5,760 fresh-world episodes**. More than
fifteen later attempts to improve B8 by fine-tuning or distillation all failed:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/recipe_vs_patching_dark.png">
  <img src="docs/media/recipe_vs_patching_light.png" width="760" alt="Bar chart: B8 recipe +139; PPO fine-tune +8; gentler PPO -13; static league -81; distilling search labels -81 to -88">
</picture>

The reason, found by measuring: the decisions that matter (escaping a pocket of your
own body) are about **0.1% of moves** with a median value gap of **0.45**, so any
training signal strong enough to change them also changes thousands of ordinary
moves. That finding is why the current work trains new networks from scratch.

**2. Search fixes what the network can't see, and the gain is real.** A 300-step
exact lookahead on top of B8 raised hero mass by **+258.7 per world** and cut deaths
by **56%** over 14,400-frame games, winning 4 of 4 blocks. It is too slow
to run live (480 ms per move against a 41.7 ms frame budget), so Watch serves 132
games recorded on Colab and the browser replays them.

**3. Game v3: from-scratch PPO, then the plateau broke.** The small network stopped
improving after ~400M steps. Lowering the entropy bonus (0.01 → 0.001 → 0.0003) and
learning rate (3e-4 → 1e-4 → 3e-5) broke it. On the fixed-opponent test (each policy
holds 8 of 24 seats against frozen reference networks and scripted bots):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/v3_anchor_dark.png">
  <img src="docs/media/v3_anchor_light.png" width="760" alt="Dot plot: plateau 47.4%, g1 49.9%, medium 50.7%, run 3 51.5% share of mass">
</picture>

At this point the measuring stick is the bottleneck: run 3 and g1 are within each
other's 95% range on a harder pool, and resolving 1-point gaps needs about 10× the
worlds. Every number above, including the failures, is recorded with its command and
data location in [docs/FINDINGS.md](docs/FINDINGS.md).

## How it works

<p align="center"><img src="docs/media/pipeline.svg" width="860" alt="Pipeline: GPU simulator, PPO trainer, evaluation, Colab ops, Mac serving"></p>

**GPU simulator** ([`research/game_v3`](research/game_v3/README.md)). Every rule is
batched tensor code over `worlds × snakes`, in integer fixed-point so results do not
depend on floating-point order. A separate plain-NumPy implementation is the oracle:
CUDA matched CPU **bitwise** over 1,000 ticks × 32 worlds (2,862 deaths) on an A100.
Alone it runs **218,000 agent-steps/s**; with observations for every snake, 73,000.

**Trainer** ([`research/v3_ppo`](research/v3_ppo/README.md)). PPO where, by default, every
seat in every world is a learner. Observations are ego-centric and heading-aligned at three
zoom levels (own body, enemy bodies sized by length, food, corpses, wall, and the last
two frames of enemy heads), plus 8 scalars and an action mask. Compiled, a 1M-parameter
network trains at **22k learner-steps/s on an A100** (12.5k for 5M). Runs checkpoint
and resume bit-for-bit, because Colab sessions are pre-emptible.

**Evaluation.** Self-play scores lie (a policy can look great against itself), so
every candidate plays against a **fixed pool** of frozen networks and hand-written
tactic bots (ambusher, wall pincher, corpse vulture...), on paired world seeds with
bootstrap ranges. A held-out seed bank is never used for tuning. Releases follow a
pre-registered protocol with pass bars fixed before data.

**Ops.** Training runs on Google Colab through a CLI dispatcher
([`tools/ops`](tools/ops/README.md)) that validates every manifest, enforces per-GPU
quotas, refills slots from a queue, and writes create-only evidence
(`payload → .sha256 → .complete`), so no result can be silently rewritten.

**Web app** ([`web/`](web/README.md)). FastAPI streams server-side games over a
WebSocket to a React canvas client. In **Play** you steer against 1–11 B8 snakes;
in **Watch** you see the recorded hero with live panels for its Q-values,
dueling split, ego raster and decision trace. The browser only draws; game state,
inference and the leaderboard stay on the server.

## By the numbers

| | |
|---|---|
| Project length | June 2026 → today, ~3,900 commits |
| Tests | 11,500+ test functions (pytest + vitest), CI lint rules in [`tools/repo_lint`](tools/repo_lint) |
| Best policy's training | 2.37B agent steps (run 3 lineage, A100 + L4) |
| Simulator speed | 218k agent-steps/s (A100, 256 worlds × 24 snakes) |
| Serving | 24 fps Watch on a Mac CPU, 0/120 frame overruns in qualification |
| Recorded lessons | 54 research lineages, every verdict linked to its data ([history](docs/research/history/INDEX.md)) |

## Quick start

```bash
python3 -m venv venv
make install            # runtime deps
make install-dev        # dev deps + pre-commit hooks
make web                # build the frontend and serve at http://localhost:8000
```

Render the media in this README yourself:

```bash
PYTHONPATH=. ./venv/bin/python -m tools.media.render_v3 --checkpoint <light_*.pt> --out v3.gif --follow
./venv/bin/python -m tools.media.render_watch --replay <session.watch.gz> --out watch.gif
./venv/bin/python -m tools.media.make_charts --out docs/media
./venv/bin/python -m tools.media.capture_web --wait-frame 2500   # needs the web-capture server (.claude/launch.json, port 8018)
```

Tests and lint:

```bash
make test-fast          # pytest, skips slow tests
make test-web           # frontend vitest
make lint               # black, isort, flake8
make test-v3-fast       # game v3 trainer
```

## What is served (operator notes)

Releases are explicit and need the owner's OK; no command in this repository
replaces the served checkpoint silently.

- **Watch** plays the 132-session `exact-stop-l1-os` replay bank
  (`watch-replay-bank-live-132-l1os-installed`, labelled "Recorded assisted hero"),
  with live bare `b8-s3` as the automatic fallback.
- **Play** runs live bare `b8-s3` (checkpoint SHA prefix `3e649783`) with
  "Classic B8" as the default field and an opt-in "Mixed" field
  (`frp3-s12 + v8` opponents).

Rollback is a server restart with an explicit selection:

```bash
SNAKE_WATCH_SOURCE=live ./venv/bin/python web/serve.py                                     # live bare b8-s3 Watch (mixed roster)
SNAKE_WATCH_SOURCE=live SNAKE_SERVE_WATCH_ROSTER=all_b8 ./venv/bin/python web/serve.py     # all-B8 live Watch roster
SNAKE_SERVE_PLAY_ROSTER=all_b8 ./venv/bin/python web/serve.py                              # force Classic B8 in Play
SNAKE_WATCH_SOURCE=live SNAKE_SERVE_CHECKPOINT=frp3-s12 ./venv/bin/python web/serve.py     # frp3-s12 + v8
```

Release records, rollback banks and monitoring thresholds:
[docs/STATUS.md](docs/STATUS.md) and
[docs/STATUS_ARCHIVE.md](docs/STATUS_ARCHIVE.md#current-served-setup-watch--play).

## Where things are

| What | Where |
|---|---|
| Current state, what is running | [docs/STATUS.md](docs/STATUS.md) |
| What was learned, in plain language | [docs/FINDINGS.md](docs/FINDINGS.md) |
| Project map | [docs/INDEX.md](docs/INDEX.md) |
| Live code (game v3, its trainer) | [research/INDEX.md](research/INDEX.md) |
| Research lineage history (54 lineages) | [docs/research/history/INDEX.md](docs/research/history/INDEX.md) |
| Web app | [web/README.md](web/README.md) |
| Grid-game algorithm and simulator contract | [docs/ml_algorithm.md](docs/ml_algorithm.md), [docs/simd_env_spec.md](docs/simd_env_spec.md) |
| Working rules for contributors and agents | [AGENTS.md](AGENTS.md) |

## License

MIT
