"""Pure-function tests for the E0 sight premise probe (research/train_smarter_e0_20261007)."""

import numpy as np

from research.train_smarter_e0_20261007 import e0
from research.trap_horizon_20261001 import diagnose as base


def _world(blocked=()):
    return base.StaticWorld(width=20, height=12, blocked=frozenset(blocked), food=frozenset())


def _straight(length=6, head=(10, 5)):
    body = tuple((head[0] - i, head[1]) for i in range(length))
    return base.HeroState(body=body, length=length, direction=1)  # heading right


def test_rule_block_is_the_memo_rule_verbatim():
    readme = (e0.REPO / "research" / "train_smarter_e0_20261007" / "README.md").read_text()
    memo = (e0.REPO / "docs" / "research" / "train_smarter_memo_2026-10-07.md").read_text()
    rule = memo.split("```\nCounting unit:")[1].split("```")[0]
    assert ("```\nCounting unit:" + rule + "```") in readme


def test_tail_reachable_open_board_and_sealed_head():
    state = _straight()
    assert e0.tail_reachable(_world(), state) == 1
    head = state.body[0]
    seal = {(head[0] + 1, head[1]), (head[0], head[1] + 1), (head[0], head[1] - 1)}
    assert e0.tail_reachable(_world(seal), state) == 0


def test_own_free_caps_at_two_and_counts_pocket():
    state = _straight()
    assert e0.own_free(_world(), state) == 2.0
    head = state.body[0]
    pocket = {(head[0] + 2, head[1]), (head[0] + 1, head[1] + 1), (head[0] + 1, head[1] - 1)}
    pocket |= {(head[0], head[1] + 1), (head[0], head[1] - 1)}
    # only the cell in front of the head is free: 1 cell / L
    assert abs(e0.own_free(_world(pocket), state) - 1 / state.length) < 1e-12


def test_action_counts_and_closure():
    state = _straight()
    mask = [True, True, True, False, False, False]
    counts = e0.action_counts(_world(), state, mask)
    assert counts[3:] == [e0.NO_COUNT] * 3
    assert all(c >= state.length for c in counts[:3])
    assert not e0.closed(counts, mask, state.length)
    assert e0.closed([-1, 2, 3, e0.NO_COUNT, e0.NO_COUNT, e0.NO_COUNT], mask, 6)
    feats = e0.s_features(_world(), state, counts)
    assert feats.shape == (6,) and np.allclose(feats[1:4], 1.0)


def test_weighted_auc_matches_brute_force():
    rng = np.random.default_rng(1)
    score = np.round(rng.normal(size=400), 1)  # ties
    y = (rng.random(400) < 0.3).astype(int)
    w = rng.integers(0, 3, 400).astype(float)
    pos, neg = score[y == 1], score[y == 0]
    W = w[y == 1][:, None] * w[y == 0][None, :]
    gt = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    assert abs(e0.WeightedAuc(score, y)(w) - (gt * W).sum() / W.sum()) < 1e-12


def test_label_rules():
    episodes = [
        {"mix": "frozen", "world_seed": 1, "died": True, "death_cause": "self", "death_frame": 500},
        {"mix": "frozen", "world_seed": 2, "died": True, "death_cause": "wall", "death_frame": 500},
        {"mix": "frozen", "world_seed": 3, "died": False, "death_cause": None, "death_frame": None},
    ]
    data = {
        "mix": np.asarray(["frozen"] * 6),
        "world_seed": np.asarray([1, 1, 2, 2, 3, 3]),
        "frame": np.asarray([150, 225, 225, 175, 100, 9700]),
    }
    lab = e0.label(data, episodes)
    assert lab["y"].tolist() == [0, 1, 0, 0, 0, 0]
    assert lab["keep"].tolist() == [True, True, False, True, True, False]


def test_decide():
    row = {"events": 50, "lower90": 0.03, "upper90": 0.05}
    assert e0.decide({"a": row, "b": row})["status"] == "GO-S"
    low = {"events": 50, "lower90": -0.01, "upper90": 0.01}
    assert e0.decide({"a": low, "b": low})["status"] == "NO-S"
    few = {"events": 39, "lower90": 0.03, "upper90": 0.05}
    assert e0.decide({"a": row, "b": few})["status"] == "UNDECIDED"
    assert e0.decide({"a": row, "b": low})["status"] == "UNDECIDED"
