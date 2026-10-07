"""FRP-v4 step 0: the served incumbent frp3-s12, read in place and re-verified (never rewritten).

frp3-s12 is FRP-v3 arm M3 seed 12 @60000 (``spec.STEP0_PROVENANCE``). It already carries
FRP-v2's 0.25 head / reward scale, so FRP-v4 resumes it as is (weights-only, fresh Adam, target
= online) for every seed and arm. This module only *verifies* it: the pinned sha256, the
learner contract stored in the checkpoint, and offers the probe states the fidelity checks use.
On a pod ``spec.CHECKPOINT_DIR`` is the agent's sha-verified copy of the volume's checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from research.frp_v4_20261007 import common, spec

PROBE_SEED = 20261004  # FRP-v2/v3's probe seed (same states: F2's Q comparison is like for like)
PROBE_RANDOM = 4096


def load_step0(checkpoint_dir: Optional[Path] = None) -> Dict[str, Any]:
    """``{"checkpoint": {"path", "sha256"}, "contract", "provenance"}``, re-verified (raises)."""
    import torch

    path = spec.step0_path(checkpoint_dir)
    if not path.is_file():
        raise FileNotFoundError(f"step-0 checkpoint {path} is missing")
    digest = common.sha256_file(path)
    if digest != spec.STEP0_SHA256:
        raise ValueError(f"step-0 checkpoint {path} hashes to {digest}, not {spec.STEP0_SHA256}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    contract = {}
    for key, expected in spec.CONTRACT.items():
        value = blob.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            raise ValueError(f"step-0 contract {key}={value!r} (expected {expected})")
        contract[key] = value
    if "dqn_state_dict" not in blob:
        raise ValueError("step-0 checkpoint has no dqn_state_dict")
    return {
        "checkpoint": {"path": str(path), "sha256": digest},
        "contract": contract,
        "provenance": dict(spec.STEP0_PROVENANCE),
        "rescale": "none (frp3-s12 already carries the 0.25 head / reward scale)",
    }


def probe_states(input_size: int):
    """A fixed probe set: N(0,1), U(-1,1), zeros, ones, +-4 extremes (FRP-v2/v3's probe)."""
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
