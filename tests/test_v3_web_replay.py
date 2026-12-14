"""Game-v3 web replays: encoder round trip, bank loading and the API routes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.sim import GameV3Sim
from tools.media.record_v3_replay import (
    FIELDS,
    LADDER,
    POS_SCALE,
    RUNGS,
    SCRIPTED_LABELS,
    FieldActor,
    FrameEncoder,
    body_points,
    decode_bodies,
    header,
    seat_groups,
)
from web.backend import v3_replay


def _scripted_rollout(ticks: int, seed: int = 3) -> tuple[GameV3Sim, list, list, list]:
    cfg = GameV3Config(arena_radius=120.0)
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[seed])
    groups = seat_groups({"cut_off": sim.N // 2, "head_evader": sim.N - sim.N // 2}, sim.N, seed)
    actor = FieldActor(sim, groups, 1.0, seed, ckpts={})
    enc = FrameEncoder(sim)
    frames, truth = [], []
    for t in range(ticks):
        info = sim.step(actor.act(), truncate=False)
        frames.append(enc.frame(t, info.died[0].numpy(), info.killer_id[0].numpy()))
        truth.append(
            [
                (
                    np.rint(body_points(sim, i) * POS_SCALE).astype(np.int64).reshape(-1).tolist()
                    if bool(sim.alive[0, i])
                    else []
                )
                for i in range(sim.N)
            ]
        )
    return sim, groups, frames, truth


def test_encoder_round_trip_matches_simulator_bodies() -> None:
    torch.manual_seed(0)
    sim, _groups, frames, truth = _scripted_rollout(400)
    decoded = decode_bodies(frames, sim.N)
    for t, (got, want) in enumerate(zip(decoded, truth)):
        assert got == want, f"body mismatch at tick {t}"
    # The small arena makes the scripted bots die, so respawn resets are exercised.
    assert sum(len(f["e"]) for f in frames) > 0
    assert any(ent is not None and ent[0] == 1 for f in frames[1:] for ent in f["b"])


def test_food_deltas_rebuild_food_sets() -> None:
    sim, _groups, frames, _truth = _scripted_rollout(60)
    amb: set[int] = set()
    for f in frames:
        amb |= set(f["fa"])
        amb -= set(f["fr"])
    want = set(np.flatnonzero(sim.ambient_grid[0].numpy().reshape(-1)).tolist())
    assert amb == want


def _write_bank(tmp_path: Path) -> Path:
    sim, groups, frames, _ = _scripted_rollout(30)
    doc = header(sim, "ladder", groups, 3, 0, 1.0)
    doc.update(kills0=[0] * sim.N, deaths0=[0] * sim.N, ticks=len(frames), frames=frames)
    with gzip.open(tmp_path / "ladder-s3.json.gz", "wt") as fh:
        json.dump(doc, fh)
    (tmp_path / "notes.txt").write_text("ignored")
    (tmp_path / "broken.json.gz").write_bytes(b"not gzip")
    return tmp_path


def test_bank_lists_valid_replays_only(tmp_path: Path) -> None:
    bank = v3_replay.ReplayBank(_write_bank(tmp_path))
    items = bank.list()
    assert [i["id"] for i in items] == ["ladder-s3"]
    assert items[0]["field"] == "ladder"
    assert items[0]["ticks"] == 30
    assert bank.path("ladder-s3") == tmp_path / "ladder-s3.json.gz"
    with pytest.raises(KeyError):
        bank.path("../etc/passwd")
    with pytest.raises(KeyError):
        bank.path("broken")


def test_ladder_steps_are_paired_and_ordered() -> None:
    lad = v3_replay.ladder()
    keys = [r["key"] for r in lad["rungs"]]
    assert keys == ["plateau", "g1", "run3", "r3dqs", "mdp1b", "mfx2a"]
    for step in lad["steps"]:
        assert step["lo"] < step["delta"] < step["hi"]
        assert step["lo"] > 0  # every rung beat its comparator
        assert step["unit"] in {"pp", "share/seat"}
    assert [s["unit"] for s in lad["steps"][:-1]] == ["pp"] * 4
    assert lad["steps"][-1]["to"] == "mfx2a"
    assert lad["steps"][-1]["unit"] == "share/seat"


def test_recorder_rungs_and_fields() -> None:
    assert [r.key for r in LADDER] == ["plateau", "g1", "run3", "r3dqs", "mdp1b", "mfx2a"]
    assert [r.key for r in LADDER if "(best)" in r.label] == ["mfx2a"]
    assert FIELDS["selfplay"] == {"mfx2a": 24}
    assert FIELDS["ladder"] == {
        "mfx2a": 5,
        "mdp1b": 4,
        "r3dqs": 4,
        "run3": 3,
        "g1": 3,
        "plateau": 1,
        "cut_off": 2,
        "head_evader": 2,
    }
    for field in FIELDS.values():
        assert sum(field.values()) == 24
        assert set(field) <= set(RUNGS) | set(SCRIPTED_LABELS)


def test_api_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from web.backend.app import app

    monkeypatch.setattr(v3_replay, "BANK", v3_replay.ReplayBank(_write_bank(tmp_path)))
    client = TestClient(app)
    listing = client.get("/api/v3/replays").json()
    assert [i["id"] for i in listing["replays"]] == ["ladder-s3"]
    r = client.get("/api/v3/replays/ladder-s3")
    assert r.status_code == 200
    assert r.json()["schema"] == "v3-web-replay/1"
    assert client.get("/api/v3/replays/nope").status_code == 404
    assert client.get("/api/v3/ladder").json()["rungs"][-1]["key"] == "mfx2a"
