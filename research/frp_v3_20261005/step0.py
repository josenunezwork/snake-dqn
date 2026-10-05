"""FRP-v3 step 0: FRP-v2's rescaled champion, read in place and re-verified (never rewritten).

The step-0 checkpoint is ``champion_a5`` with ``value_stream.2`` and ``advantage_stream.2``
(weights and biases, online and target) multiplied by 0.25, written once by FRP-v2's
``rescale.py`` (Q exactly ``Q_champion / 4``, optimizer state dropped). FRP-v3 resumes every
seed from that exact file (weights-only, fresh Adam, target = online), so the parent is
identical across v2 and v3. This module only *verifies* it: the manifest, the pinned sha256
(:data:`spec.STEP0_SHA256`) and the pinned champion / factor, and offers the probe states the
fidelity checks use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from research.frp_v3_20261005 import common, spec

PROBE_SEED = 20261004  # FRP-v2's probe seed (same states: F2's Q comparison is like for like)
PROBE_RANDOM = 4096


def load_step0(step0_dir: Path = spec.STEP0_DIR) -> Dict[str, Any]:
    """The step-0 manifest, re-verified (the checkpoint still hashes to the pinned sha256)."""
    manifest = common.read_json(Path(step0_dir) / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    recorded = manifest["checkpoint"]["sha256"]
    if recorded != spec.STEP0_SHA256:
        raise ValueError(f"step-0 manifest sha256 {recorded} is not the pinned {spec.STEP0_SHA256}")
    if path.name != spec.STEP0_NAME or common.sha256_file(path) != recorded:
        raise ValueError(f"step-0 checkpoint {path} no longer matches its manifest")
    if manifest["source"]["sha256"] != spec.PARENT[1] or manifest["factor"] != spec.HEAD_SCALE:
        raise ValueError("step-0 manifest is not the pinned champion x 0.25")
    for key, expected in spec.CONTRACT.items():
        value = manifest.get("contract", {}).get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            raise ValueError(f"step-0 contract {key}={value!r} (expected {expected})")
    return manifest


def probe_states(input_size: int):
    """A fixed probe set: N(0,1), U(-1,1), zeros, ones, +-4 extremes (FRP-v2's probe)."""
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
