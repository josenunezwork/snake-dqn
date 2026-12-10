"""Tests for the v3 intruder evaluation (``research/v3_ppo/intruder_eval.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.intruder_eval import evaluate_intruder, top1_role
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint


def test_top1_role_strict_and_alive_only() -> None:
    length = torch.tensor([[5, 9, 3], [7, 7, 1], [4, 2, 8]])
    alive = torch.tensor([[True, True, True], [True, True, True], [True, True, False]])
    role = torch.tensor([[0, 1, 2], [0, 1, 2], [2, 1, 0]])
    # world 0: slot 1 heaviest -> role 1; world 1: tie -> -1; world 2: slot 2 dead -> slot 0, role 2
    assert top1_role(length, alive, role).tolist() == [1, -1, 2]


@pytest.fixture(scope="module")
def tiny_pols(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out: Path = tmp_path_factory.mktemp("ie")
    a, _ = _make_tiny_light_checkpoint(out, name="a", seed=1, num_snakes=6, arena_radius=80.0)
    b, _ = _make_tiny_light_checkpoint(out, name="b", seed=2, num_snakes=6, arena_radius=80.0)
    return load_eval_policy(a, label="cand"), load_eval_policy(b, label="ref")


def test_intruder_deterministic_and_consistent(tiny_pols) -> None:  # type: ignore[no-untyped-def]
    cand, ref = tiny_pols
    kw = {
        "num_envs": 3,
        "learner_slots": 2,
        "burnin_ticks": 10,
        "window_ticks": 30,
        "top1_hold_ticks": 5,
        "seed": 7,
        "bootstrap_samples": 50,
    }
    r1 = evaluate_intruder(cand, [ref], ["cut_off"], [2, 2], **kw)
    r2 = evaluate_intruder(cand, [ref], ["cut_off"], [2, 2], **kw)
    assert r1["per_world"] == r2["per_world"]
    roles = r1["roles"]
    assert [r["kind"] for r in roles] == ["candidate", "reference_policy", "scripted"]
    assert [r["seats_total"] for r in roles] == [6, 6, 6]
    assert abs(sum(r["mass_share"] for r in roles) - 1.0) < 1e-5
    assert sum(r["acted_steps"] for r in roles) <= 3 * 6 * 30
    # hostile kills never exceed deaths of other roles
    tot_d = sum(r["deaths"] for r in roles)
    assert sum(r["kills"] for r in roles) <= tot_d
    for r in roles:
        assert 0.0 <= r["worlds_reaching_top1"] <= 1.0
        assert r["restricted_mean_ticks_to_top1"] <= 40
    assert r1["headline"]["mass_share"] == roles[0]["mass_share"]


def test_intruder_rejects_bad_seat_counts(tiny_pols) -> None:  # type: ignore[no-untyped-def]
    cand, ref = tiny_pols
    with pytest.raises(ValueError):
        evaluate_intruder(cand, [ref], ["cut_off"], [2, 1], num_envs=1, learner_slots=2)
    with pytest.raises(ValueError):
        evaluate_intruder(cand, [ref], ["not_a_bot"], [2, 2], num_envs=1, learner_slots=2)
