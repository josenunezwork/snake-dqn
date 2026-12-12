"""Tests for the v3 intruder evaluation (``research/v3_ppo/intruder_eval.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from research.v3_ppo.arena_eval import write_eval_policy_bundle
from research.v3_ppo.arena_eval_policies import load_eval_policy, load_eval_policy_bundle
from research.v3_ppo.intruder_eval import evaluate_intruder, top1_role
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint
from tests.test_v3_ppo_leader_context import _make_light_ckpt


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


# ------------------------------------------------- mixed net sizes and obs layouts (12-11)


def _field_kw() -> dict[str, int]:
    return {
        "num_envs": 2,
        "learner_slots": 2,
        "burnin_ticks": 4,
        "window_ticks": 12,
        "top1_hold_ticks": 3,
        "seed": 11,
        "bootstrap_samples": 20,
    }


@pytest.fixture(scope="module")
def mixed_ckpts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out: Path = tmp_path_factory.mktemp("ie_mixed")
    return {
        "L": _make_light_ckpt(out, "cand_l", net_size="L", seed=31)[0],
        "M": _make_light_ckpt(out, "ref_m", net_size="M", seed=32)[0],
        "S": _make_light_ckpt(out, "ref_s", net_size="S", seed=33)[0],
        "LC": _make_light_ckpt(out, "cand_lc", net_size="S", seed=34, obs_leader_context=True)[0],
    }


def _record_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, torch.Tensor]]:
    """Wrap ``act_policy_chunked`` in ``intruder_eval`` to record (label, scalars) per call."""
    import research.v3_ppo.intruder_eval as ie

    calls: list[tuple[str, torch.Tensor]] = []
    real = ie.act_policy_chunked

    def spy(pol, r1, r4, r16, sc, am, **kw):  # type: ignore[no-untyped-def]
        calls.append((pol.label, sc.clone()))
        return real(pol, r1, r4, r16, sc, am, **kw)

    monkeypatch.setattr(ie, "act_policy_chunked", spy)
    return calls


def test_intruder_l_candidate_with_m_references_from_staged_bundle(
    mixed_ckpts: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An L candidate and M/S references load at their own sizes from one weights-only bundle
    (as an intruder packet stages them) and play one intruder field."""
    bundle = tmp_path / "policies_bundle.eval.pt"
    write_eval_policy_bundle(
        [mixed_ckpts["L"], mixed_ckpts["M"], mixed_ckpts["S"]], bundle, weights_only=True
    )
    cand, ref_m, ref_s = load_eval_policy_bundle(
        bundle, device="cpu", labels=["cand_l", "ref_m", "ref_s"]
    )
    assert (cand.net_size, ref_m.net_size, ref_s.net_size) == ("L", "M", "S")
    n_par = [sum(p.numel() for p in pol.model.parameters()) for pol in (cand, ref_m, ref_s)]
    assert n_par[0] > 3 * n_par[1] > 3 * n_par[2]
    assert cand.model.cfg.trunk_dim == 2 * ref_m.model.cfg.trunk_dim
    # The staged L policy is the checkpoint's policy exactly (lossless weights-only bundle).
    direct = load_eval_policy(mixed_ckpts["L"], device="cpu", label="direct")
    sd_b, sd_d = cand.model.state_dict(), direct.model.state_dict()
    assert all(torch.equal(sd_b[k], sd_d[k]) for k in sd_b if not k.startswith("value_head."))

    calls = _record_calls(monkeypatch)
    r1 = evaluate_intruder(cand, [ref_m, ref_s], ["cut_off"], [1, 2, 1], **_field_kw())
    assert {lb for lb, _ in calls} == {"cand_l", "ref_m", "ref_s"}
    r2 = evaluate_intruder(cand, [ref_m, ref_s], ["cut_off"], [1, 2, 1], **_field_kw())
    assert r1["per_world"] == r2["per_world"]
    roles = r1["roles"]
    assert [r["kind"] for r in roles] == [
        "candidate",
        "reference_policy",
        "reference_policy",
        "scripted",
    ]
    assert [r["seats_total"] for r in roles] == [4, 2, 4, 2]
    assert abs(sum(r["mass_share"] for r in roles) - 1.0) < 1e-5
    assert r1["candidate_checkpoint_sha256"] == cand.source_checkpoint_sha256


def test_intruder_leader_context_candidate_gets_arena_wide_scalars(
    mixed_ckpts: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 16-scalar leader-context candidate among 8-scalar references: each policy gets its own
    layout, and the candidate's leader-context scalars are those of the whole arena."""
    from research.game_v3.obs import SCALAR_ALIVE_FRAC, ObsConfig, allocate_obs_batch, build_obs
    from research.game_v3.sim import GameV3Sim
    from research.v3_ppo.anchor_eval import build_anchor_seat_assignment
    from research.v3_ppo.arena_eval_common import validate_compatible_policies
    from research.v3_ppo.eval import derive_world_seeds
    from research.v3_ppo.intruder_eval import _INTRUDER_WORLD_SEED_STREAM

    cand = load_eval_policy(mixed_ckpts["LC"], device="cpu", label="cand_lc")
    ref_m = load_eval_policy(mixed_ckpts["M"], device="cpu", label="ref_m")
    ref_s = load_eval_policy(mixed_ckpts["S"], device="cpu", label="ref_s")
    assert cand.obs_layout.leader_context and cand.obs_layout.scalar_dim == 16
    assert ref_m.obs_layout.scalar_dim == ref_s.obs_layout.scalar_dim == 8

    calls = _record_calls(monkeypatch)
    kw = _field_kw()
    res = evaluate_intruder(cand, [ref_m, ref_s], ["cut_off"], [1, 2, 1], **kw)
    dims: dict[str, set[int]] = {}
    for lb, sc in calls:
        dims.setdefault(lb, set()).add(int(sc.shape[1]))
    assert dims == {"cand_lc": {16}, "ref_m": {8}, "ref_s": {8}}
    assert res["roles"][0]["kind"] == "candidate"

    # Rebuild tick 0 independently: full-arena leader-context obs at the candidate's seats.
    e_cnt, seed = kw["num_envs"], kw["seed"]
    game_cfg = validate_compatible_policies([cand, ref_m, ref_s])
    sim = GameV3Sim(
        game_cfg,
        num_envs=e_cnt,
        device="cpu",
        seeds=derive_world_seeds(seed, e_cnt, stream_id=_INTRUDER_WORLD_SEED_STREAM),
    )
    role = build_anchor_seat_assignment(
        e_cnt, sim.N, kw["learner_slots"], 3, seed=seed, opponent_seat_counts=[1, 2, 1]
    )
    full = allocate_obs_batch(sim, obs_config=ObsConfig(leader_context=True))
    build_obs(sim, out=full)
    cand_rows = torch.nonzero(role.reshape(-1) == 0, as_tuple=False).squeeze(1)
    expect = full.scalars.flatten(0, 1).index_select(0, cand_rows)
    first = next(sc for lb, sc in calls if lb == "cand_lc")
    assert torch.equal(first, expect)
    # Alive fraction counts every seat (references and scripted bots too): all alive at tick 0.
    assert torch.all(first[:, SCALAR_ALIVE_FRAC] == 1.0)


def test_trunk_bf16_bundle_is_exact_under_bf16_autocast(
    mixed_ckpts: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``trunk_bf16`` staging roughly halves the bundle, keeps norms/heads float32, gives the
    float32 checkpoint's outputs bit for bit under bf16 autocast, and refuses other eval."""
    from research.game_v3.obs import allocate_obs_batch, build_obs
    from research.game_v3.sim import GameV3Sim
    from research.v3_ppo.arena_eval_bundle import (
        _unpack_and_verify_eval_policy_bundle,
        autocast_bf16_exact_keys,
    )
    from research.v3_ppo.net import EgoMultiScaleNet

    src = mixed_ckpts["L"]
    b32, b16 = tmp_path / "f32.eval.pt", tmp_path / "bf16.eval.pt"
    write_eval_policy_bundle([src], b32, weights_only=True)
    write_eval_policy_bundle([src], b16, weights_only=True, trunk_bf16=True)
    assert b16.stat().st_size < 0.6 * b32.stat().st_size

    _, (sd32,), _, _ = _unpack_and_verify_eval_policy_bundle(b32)
    _, (sd16,), _, _ = _unpack_and_verify_eval_policy_bundle(b16)
    pol = load_eval_policy(src, device="cpu", label="l")
    keys = autocast_bf16_exact_keys(pol.model)
    assert {k for k, v in sd16.items() if v.dtype == torch.bfloat16} == set(keys)
    assert all(v.dtype == torch.float32 for v in sd32.values())
    assert not any(k.startswith(("policy_head.", "value_head.")) or "norm" in k for k in keys)

    net32 = pol.model
    net16 = EgoMultiScaleNet(net32.cfg)
    net16.load_state_dict({**net32.state_dict(), **sd16})
    net16.eval()

    sim = GameV3Sim(pol.ckpt_config.game_config, num_envs=2, device="cpu", seeds=[5, 6])
    obs = allocate_obs_batch(sim, obs_config=pol.obs_layout.obs_config)
    build_obs(sim, out=obs)
    args = [t.flatten(0, 1) for t in (obs.raster_s1, obs.raster_s4, obs.raster_s16, obs.scalars)]
    am = obs.action_mask.flatten(0, 1)

    def run(net: EgoMultiScaleNet) -> torch.Tensor:
        with torch.no_grad():
            return net(*args, action_mask=am).policy_logits

    assert not torch.equal(run(net32), run(net16))  # the staged weights really are rounded
    monkeypatch.setattr(
        EgoMultiScaleNet,
        "_autocast_ctx",
        lambda self, dev: torch.autocast("cpu", dtype=torch.bfloat16),
    )
    assert torch.equal(run(net32), run(net16))

    with pytest.raises(ValueError, match="trunk_bf16"):
        load_eval_policy_bundle(b16, device="cpu")
    with pytest.raises(ValueError, match="weights-only"):
        write_eval_policy_bundle([src], tmp_path / "x.eval.pt", weights_only=False, trunk_bf16=True)
