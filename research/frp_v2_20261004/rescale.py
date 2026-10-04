#!/usr/bin/env python3
"""Write the FRP-v2 step-0 checkpoint: champion_a5 with its output heads scaled by 0.25.

``value_stream.2`` and ``advantage_stream.2`` (weights and biases) of the online and target
networks are multiplied by :data:`spec.HEAD_SCALE` (0.25). A power of two is exact in
binary floating point, so the dueling Q is exactly ``Q_champion / 4`` on every input (no
subnormals at these magnitudes), every greedy argmax is unchanged, and v7/v8's normalized
``Qn = (q - max) / max(|max - min|, 1e-6)`` is unchanged except for raw Q ranges below
``4e-6`` (where the ``1e-6`` floor binds differently after the x0.25; none of the 8,196 probe
rows comes close, the smallest range is 1.9, and F1 checks step-0 identity directly).
Paired with ``rewards.scale: 0.25`` in the arm configs, the step-0 network reproduces the
champion's decisions in the scaled reward units.

The learning dynamics are not A5's (disclosed in ``protocol.md`` and acknowledged in the
ratification): Adam normalizes gradient size, so the x0.25 heads move about LR per step,
about 4x faster relative to the Q scale than in A5; fewer TD errors fall in Huber's linear
regime; Adam's eps attenuates trunk steps more. Both arms share it.

The script verifies before writing (fail closed):

* the source hashes to the pinned champion sha256 and declares the 61/512/6/3/0.99 contract;
* every non-head tensor is unchanged and every head tensor equals ``0.25 * source``;
* on a fixed probe set (random, zero, one, extreme states) ``torch.equal(Q_new,
  0.25 * Q_old)`` and identical argmax rows, through both ``ApexNetwork`` and the eval
  loader (``tournament_eval.build_policy_from_checkpoint``).

The optimizer state of the source (Adam moments of the unscaled weights) is dropped, so the
file can only seed a weights-only resume. Output is create-only: ``<out-dir>/`` must not
exist; it receives the checkpoint, ``<name>.sha256`` and ``manifest.json``. The script holds
one shared CPU slot after the AC / lid / thermal check.

Usage::

    ./venv/bin/python -m research.frp_v2_20261004.rescale \\
        --out-dir /Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v2-20261004/step0
"""

from __future__ import annotations

import os

THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
if __name__ == "__main__":  # cap BLAS/OpenMP threads before numpy/torch load
    os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, Optional, Sequence  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/step0-rescale/v1"
STATE_KEYS = ("dqn_state_dict", "target_dqn_state_dict")
PROBE_SEED = 20261004
PROBE_RANDOM = 4096
SLOT_TIMEOUT_SECONDS = 600.0


def checkpoint_contract(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """The top-level 61/512/6/3/0.99 contract keys of a checkpoint (missing -> None)."""
    return {key: checkpoint.get(key) for key in spec.CONTRACT}


def contract_problems(checkpoint: Dict[str, Any]) -> list:
    problems = []
    for key, expected in spec.CONTRACT.items():
        value = checkpoint.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"{key}={value!r} (expected {expected})")
    return problems


def rescale_checkpoint(source: Dict[str, Any], factor: float = spec.HEAD_SCALE) -> Dict[str, Any]:
    """A deep copy of ``source`` with the head tensors of every state dict scaled."""
    out = copy.deepcopy(source)
    for key in STATE_KEYS:
        if key not in out:
            continue
        for name in spec.HEAD_KEYS:
            out[key][name] = out[key][name] * factor
    out.pop("optimizer_state_dict", None)
    return out


def probe_states(input_size: int):
    """A fixed probe set: N(0,1), U(-1,1), zeros, ones, +-4 extremes."""
    import torch

    generator = torch.Generator().manual_seed(PROBE_SEED)
    normal = torch.randn(PROBE_RANDOM, input_size, generator=generator)
    uniform = torch.rand(PROBE_RANDOM, input_size, generator=generator) * 2.0 - 1.0
    fixed = torch.stack(
        [
            torch.zeros(input_size),
            torch.ones(input_size),
            torch.full((input_size,), 4.0),
            torch.full((input_size,), -4.0),
        ]
    )
    return torch.cat([normal, uniform, fixed]).float()


def verify(source: Dict[str, Any], scaled: Dict[str, Any], factor: float) -> Dict[str, Any]:
    """Tensor-level and Q-level exactness checks (raises on any failure)."""
    import torch

    from src.model.apex_network import ApexNetwork

    tensors_checked = 0
    for key in STATE_KEYS:
        if key not in source:
            continue
        for name, value in source[key].items():
            expected = value * factor if name in spec.HEAD_KEYS else value
            if not torch.equal(scaled[key][name], expected):
                raise ValueError(f"{key}.{name} is not the expected (scaled) tensor")
            tensors_checked += 1
    dims = (spec.CONTRACT["input_size"], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"])
    old_net, new_net = ApexNetwork(*dims), ApexNetwork(*dims)
    old_net.load_state_dict(source["dqn_state_dict"])
    new_net.load_state_dict(scaled["dqn_state_dict"])
    old_net.eval()
    new_net.eval()
    states = probe_states(dims[0])
    with torch.no_grad():
        q_old = old_net(states)
        q_new = new_net(states)
        rowwise_equal = all(
            torch.equal(new_net(states[i : i + 1]), old_net(states[i : i + 1]) * factor)
            for i in range(0, states.shape[0], 97)
        )
    batched_equal = bool(torch.equal(q_new, q_old * factor))
    argmax_equal = bool(torch.equal(q_new.argmax(dim=1), q_old.argmax(dim=1)))
    if not (batched_equal and rowwise_equal and argmax_equal):
        raise ValueError(
            f"Q is not exactly {factor} x the source (batched={batched_equal}, "
            f"rowwise={rowwise_equal}, argmax={argmax_equal})"
        )
    return {
        "tensors_checked": tensors_checked,
        "probe_states": int(states.shape[0]),
        "probe_seed": PROBE_SEED,
        "q_batched_equal_scaled": batched_equal,
        "q_rowwise_equal_scaled": rowwise_equal,
        "argmax_identical": argmax_equal,
        "max_abs_q_source": float(q_old.abs().max()),
    }


def verify_eval_loader(path: Path, source: Dict[str, Any], factor: float) -> Dict[str, Any]:
    """The eval loader reads the written file to the same scaled network."""
    import torch

    from src.model.apex_network import ApexNetwork
    from src.scripts.tournament_eval import build_policy_from_checkpoint

    policy = build_policy_from_checkpoint(str(path))
    dims = (spec.CONTRACT["input_size"], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"])
    old_net = ApexNetwork(*dims)
    old_net.load_state_dict(source["dqn_state_dict"])
    old_net.eval()
    states = probe_states(dims[0])
    with torch.no_grad():
        equal = bool(torch.equal(policy.dqn(states), old_net(states) * factor))
    if not equal:
        raise ValueError("the eval loader does not reproduce 0.25 x the source Q")
    return {"eval_loader_q_equal_scaled": equal}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, default=spec.CHECKPOINT_DIR / spec.PARENT[0])
    parser.add_argument("--out-dir", type=Path, default=spec.STEP0_DIR)
    parser.add_argument("--name", default=spec.STEP0_NAME)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        return common.die(f"refusing: {out_dir} already exists (create-only)")
    source_sha = common.sha256_file(args.source)
    if source_sha != spec.PARENT[1]:  # cheap refusal before any slot is taken
        return common.die(f"source sha256 {source_sha} is not the pinned champion {spec.PARENT[1]}")
    with common.guarded_slots(1, SLOT_TIMEOUT_SECONDS):
        return write_step0(args.source, out_dir, args.name)


def write_step0(source_path: Path, out_dir: Path, name: str) -> int:
    """Rescale, verify and write the step-0 checkpoint (the caller holds a slot)."""
    import torch

    torch.set_num_threads(1)
    source_sha = common.sha256_file(source_path)
    if source_sha != spec.PARENT[1]:
        return common.die(f"source sha256 {source_sha} is not the pinned champion {spec.PARENT[1]}")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    problems = contract_problems(source)
    if problems:
        return common.die(f"source contract mismatch: {problems}")
    scaled = rescale_checkpoint(source, spec.HEAD_SCALE)
    scaled["frp_head_rescale"] = {
        "factor": spec.HEAD_SCALE,
        "head_keys": list(spec.HEAD_KEYS),
        "parent": {"name": spec.PARENT[0], "sha256": source_sha},
        "paired_reward_scale": spec.REWARD_SCALE,
        "optimizer_state_dropped": True,
    }
    checks = verify(source, scaled, spec.HEAD_SCALE)
    if contract_problems(scaled):
        return common.die("rescaled checkpoint lost its contract keys")
    out_dir.mkdir(parents=True)
    path = out_dir / name
    with path.open("xb") as stream:
        torch.save(scaled, stream)
    sha = common.sha256_file(path)
    with (out_dir / f"{name}.sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha}  {name}\n")
    checks.update(verify_eval_loader(path, source, spec.HEAD_SCALE))
    manifest = {
        "schema": SCHEMA,
        "created_utc": common.utc_now(),
        "git": common.git_state(),
        "source": {"path": str(Path(source_path).resolve()), "sha256": source_sha},
        "checkpoint": {"path": str(path), "sha256": sha},
        "factor": spec.HEAD_SCALE,
        "head_keys": list(spec.HEAD_KEYS),
        "contract": checkpoint_contract(scaled),
        "verification": checks,
    }
    common.write_new_json(out_dir / "manifest.json", manifest)
    print(f"step-0 checkpoint {path} sha256 {sha}: {checks}")
    return 0


def load_step0(step0_dir: Path = spec.STEP0_DIR) -> Dict[str, Any]:
    """The step-0 manifest, re-verified (checkpoint still hashes to the manifest sha)."""
    manifest = common.read_json(Path(step0_dir) / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    if common.sha256_file(path) != manifest["checkpoint"]["sha256"]:
        raise ValueError(f"step-0 checkpoint {path} no longer matches its manifest")
    if manifest["source"]["sha256"] != spec.PARENT[1] or manifest["factor"] != spec.HEAD_SCALE:
        raise ValueError("step-0 manifest is not the pinned champion x 0.25")
    return manifest


if __name__ == "__main__":
    raise SystemExit(main())
