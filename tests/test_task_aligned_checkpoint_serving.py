"""New synthetic qualification only; no historical checkpoint, simulator or optimizer execution.

Run only in a separately admitted qualification. Production code never imports
research; the contract comparison here reads already imported pure source facts.
"""

from __future__ import annotations

import copy

import pytest
import torch

from src.model.inference_agent import InferenceAgent
from src.model.raster_network import RasterDuelingNetwork
from src.model.task_aligned_network import (
    INPUT_CONTRACT,
    REQUIRED_SOURCE_CONFIG,
    SOURCE_PARENT_SHA256,
    TASK_ALIGNED_SCHEMA,
    TASK_CONTRACT,
    TaskAlignedRasterNetwork,
    validate_task_aligned_checkpoint,
)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def native_blob() -> dict:
    """Synthetic full-state envelope; never instantiate or step an optimizer."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6102)
        model = RasterDuelingNetwork().eval()
    state = copy.deepcopy(model.state_dict())
    moments = {
        index: {
            "step": torch.tensor(35613.0),
            "exp_avg": torch.zeros_like(tensor),
            "exp_avg_sq": torch.zeros_like(tensor),
        }
        for index, tensor in enumerate(state.values())
    }
    config = copy.deepcopy(REQUIRED_SOURCE_CONFIG)
    return {
        "schema": TASK_ALIGNED_SCHEMA,
        "parent": {
            "seed": 2026096102,
            "sha256": SOURCE_PARENT_SHA256,
            "mark": 4608,
            "agent_steps": 1175746,
            "path": "synthetic-parent.pth",
            "network_state_digest": "a" * 64,
            "optimizer_state_digest": "b" * 64,
            "report_sha256": "c" * 64,
        },
        "input_contract": copy.deepcopy(INPUT_CONTRACT),
        "q_scale": 0.1,
        "dqn_state_dict": state,
        "optimizer_state_dict": {
            "state": moments,
            "param_groups": [
                {"params": list(range(30)), "lr": 0.0005, "eps": 0.00015, "amsgrad": False}
            ],
        },
        "update_counter": 35613,
        "agent_steps": 9100984,
        "action_collapse_streak": 0,
        "action_collapse_evidence_samples": 0,
        "action_collapse_raw_action_mode": None,
        "parent_config": config,
        "task_contract": copy.deepcopy(TASK_CONTRACT),
        "runtime_seed": 9001,
        "planned_rollouts": 31005,
        "completed_rollouts": 31005,
        "per_profile": {
            "solo": {"rollouts": 6201, "hero_transitions": 1586569},
            "s2": {"rollouts": 12402, "hero_transitions": 3171139},
            "s6": {"rollouts": 12402, "hero_transitions": 3167530},
        },
        "runtime_episode_counts": {p: [2] * 16 for p in ("solo", "s2", "s6")},
        "counters": {
            "native_frames": 7925238,
            "hero_transitions": 7925238,
            "opponent_transitions": 19008789,
            "model_forwards": 558090,
            "model_forward_rows": 16370640,
            "checkpoint_loads": 1,
            "checkpoint_files_hashed": 1,
            "optimizer_updates": 31005,
            "sampled_transition_draws": 7925238,
            "completed_rollouts": 31005,
            "preview_calls": 31005,
            "episode_starts": 8332,
        },
        "restorable_environment_state": False,
        "resume_semantics": "full-learner-state-fresh-runtime-not-exact-resume",
        "promotion_eligible": False,
    }


@pytest.fixture(scope="module")
def agent(native_blob: dict) -> InferenceAgent:
    return InferenceAgent.from_checkpoint_blob(native_blob, device=CPU)


def observations(rows: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(23)
    return {
        key: torch.rand((rows, *shape), generator=generator)
        for key, shape in (
            ("tactical", (9, 31, 31)),
            ("strategic", (3, 25, 25)),
            ("scalars", (26,)),
        )
    }


def test_native_source_contract_is_exact_and_honest(native_blob: dict) -> None:
    from research.task_aligned_20260924 import adapter

    assert INPUT_CONTRACT == adapter.INPUT_CONTRACT
    assert TASK_CONTRACT == adapter.task_contract()
    result = validate_task_aligned_checkpoint(native_blob)
    source = result["task_aligned_serving"]
    assert source["source_task_contract"]["sim_train_mode"] is False
    assert source["source_task_contract"]["opponents_respawn"] is True
    assert source["source_config"] == native_blob["parent_config"]
    assert source["normalization"]["max_frames"] == 256
    assert source["file_byte_authentication"] == "required_from_caller"
    assert not {"runtime_contract", "effective_world", "run_provenance"} & result.keys()
    source["input_contract"]["kept_tactical_channels"].clear()
    assert native_blob["input_contract"] == INPUT_CONTRACT


def test_loader_preserves_every_weight_and_no_optimizer(
    agent: InferenceAgent, native_blob: dict
) -> None:
    assert type(agent.network) is TaskAlignedRasterNetwork
    assert agent.obs_spec == InferenceAgent._detect_obs_spec(native_blob) == "raster31v3"
    assert not agent.network.training and not hasattr(agent, "optimizer")
    for key, value in agent.network.state_dict().items():
        assert torch.equal(value, native_blob["dqn_state_dict"][key])


@pytest.mark.parametrize("rows", [1, 6, 32])
def test_forward_matches_literal_native_transform(agent: InferenceAgent, rows: int) -> None:
    inputs = observations(rows)
    original = {key: value.clone() for key, value in inputs.items()}
    tac, strat, scal = (torch.zeros_like(inputs[k]) for k in ("tactical", "strategic", "scalars"))
    tac[:, :6] = inputs["tactical"][:, :6]
    scal[:, [0, 1, 12, 13, 14]] = inputs["scalars"][:, [0, 1, 12, 13, 14]]
    with torch.no_grad():
        expected = RasterDuelingNetwork.forward(agent.network, tac, strat, scal) * 0.1
        actual = agent.network(inputs)
        positional = agent.network(inputs["tactical"], inputs["strategic"], inputs["scalars"])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(positional, expected, rtol=0, atol=0)
    for key, value in original.items():
        assert torch.equal(inputs[key], value)


def test_excluded_features_cannot_change_q_or_inspection(agent: InferenceAgent) -> None:
    inputs = observations(1)
    changed = {key: value.clone() for key, value in inputs.items()}
    changed["tactical"][:, 6:] += 19
    changed["strategic"] += 23
    excluded = [i for i in range(26) if i not in (0, 1, 12, 13, 14)]
    changed["scalars"][:, excluded] -= 17
    # Progress (scalar5) may differ under the deployed5000 versus source256
    # normalization. Its exclusion is Q/action invariance, not raw observation parity.
    changed["scalars"][:, 5] = 12345.0
    with torch.no_grad():
        before, acts_before = agent.network.forward_with_activations(inputs)
        after, acts_after = agent.network.forward_with_activations(changed)
        actual = agent.network(inputs)
        unrestricted = RasterDuelingNetwork.forward(
            agent.network,
            **{
                "obs": inputs["tactical"],
                "strategic": inputs["strategic"],
                "scalars": inputs["scalars"],
            },
        )
    assert not torch.allclose(unrestricted * 0.1, actual)
    torch.testing.assert_close(before, actual, rtol=0, atol=0)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    for key in acts_before:
        assert torch.equal(acts_before[key], acts_after[key])
    assert torch.count_nonzero(acts_before["input"][:, excluded]) == 0
    assert torch.equal(acts_before["output"], before.cpu())
    decomposed = (
        acts_before["value"]
        + acts_before["advantages"]
        - acts_before["advantages"].mean(1, keepdim=True)
    )
    torch.testing.assert_close(decomposed, before.cpu(), rtol=1e-5, atol=1e-6)


def test_public_agent_paths_and_masks(agent: InferenceAgent) -> None:
    inputs = observations(1)
    q = agent.q_values(inputs)
    inspected, _ = agent.activations(inputs)
    assert (q == inspected).all()
    for allowed in range(6):
        mask = [index == allowed for index in range(6)]
        assert agent.act(inputs, action_mask=mask) == allowed


@pytest.mark.parametrize(
    "mutation",
    [
        lambda b: b.update(schema="task-aligned-cz-full-state/v2"),
        lambda b: b.update(q_scale=1.0),
        lambda b: b["input_contract"].update(kept_strategic_channels=[0]),
        lambda b: b["task_contract"].update(sim_train_mode=True),
        lambda b: b["parent"].update(seed=2026096101),
        lambda b: b.update(completed_rollouts=31000),
        lambda b: b["parent_config"].update(max_length=400),
        lambda b: b.update(obs_spec="raster31v3"),
        lambda b: b["parent_config"].update(starvation_max=1200),
        lambda b: b["parent_config"].update(frame_rate=30),
        lambda b: b["parent_config"].update(max_capacity=800),
        lambda b: b["counters"].pop("model_forward_rows"),
        lambda b: b["counters"].update(hero_transitions=1),
    ],
)
def test_bad_metadata_rejected_before_network_construction(
    native_blob: dict, mutation, monkeypatch
) -> None:
    blob = copy.deepcopy(native_blob)
    mutation(blob)

    def forbidden(*args, **kwargs):
        raise AssertionError("bad metadata reached network allocation")

    monkeypatch.setattr(TaskAlignedRasterNetwork, "__init__", forbidden)
    with pytest.raises(ValueError, match="Task-aligned checkpoint"):
        InferenceAgent.from_checkpoint_blob(blob, device=CPU)


@pytest.mark.parametrize("corruption", ["shape", "dtype", "nonfinite", "adam_age"])
def test_invalid_tensor_structure_rejected(native_blob: dict, corruption: str) -> None:
    blob = copy.deepcopy(native_blob)
    key = next(iter(blob["dqn_state_dict"]))
    if corruption == "shape":
        blob["dqn_state_dict"][key] = blob["dqn_state_dict"][key][:1]
    elif corruption == "dtype":
        blob["dqn_state_dict"][key] = blob["dqn_state_dict"][key].double()
    elif corruption == "nonfinite":
        blob["dqn_state_dict"][key].view(-1)[0] = float("nan")
    else:
        blob["optimizer_state_dict"]["state"][0]["step"] = torch.tensor(1.0)
    with pytest.raises(ValueError, match="Task-aligned checkpoint"):
        InferenceAgent.from_checkpoint_blob(blob, device=CPU)
