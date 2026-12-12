"""Checkpoint payloads and policy bundle formats for ``arena_eval``.

Covers structural validation of LIGHT checkpoints and weights-only eval bundles, the deterministic
weights-only (policy-only) ``.eval.pt`` writer, and the single-file multi-policy eval bundle
(``V3EPBV01`` magic, rot1 byte-plane zlib compression): record extraction, packing, writing, and
hash-verified unpacking. Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import sha256_file, verify_completed_artifact
from research.game_v3.config import NUM_TURN_LEVELS
from research.v3_ppo.arena_eval_common import (
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
)
from research.v3_ppo.checkpoint_io import V3_PPO_LIGHT_CHECKPOINT_SCHEMA, verify_light_checkpoint
from research.v3_ppo.config import (
    V3_PPO_NAMESPACE,
    ObsLayout,
    V3PPOConfig,
    extract_eval_policy_config_dict,
    extract_recipe_dict,
    obs_layout_from_ppo_config,
    recipe_overrides_from_default,
)
from research.v3_ppo.exports import write_create_only_artifact
from research.v3_ppo.net import EgoMultiScaleNet, EgoMultiScaleNetConfig

_EVAL_POLICY_BUNDLE_MAGIC = b"V3EPBV01"


_EVAL_POLICY_BUNDLE_COMPRESSION = "rot1_byteplane_zlib"


_VALUE_HEAD_PREFIX = "value_head."

# Heads run outside autocast (float32) in ``EgoMultiScaleNet.forward``/``act``.
_FP32_HEAD_PREFIXES: tuple[str, ...] = ("policy_head.", "value_head.")


def autocast_bf16_exact_keys(net: EgoMultiScaleNet) -> frozenset[str]:
    """State-dict keys whose float32 values CUDA bf16 autocast always rounds to bf16.

    These are the ``weight``/``bias`` of every ``Conv2d``/``Linear`` the trunk runs under
    ``EgoMultiScaleNet._autocast_ctx`` (stems, adapters, scalar stem, fusion and residual
    MLPs). Autocast casts all of their floating inputs to bf16 before the op, so staging these
    tensors as bf16 (upcast to float32 on load) gives the same bf16 operands, hence identical
    outputs, on a CUDA device that runs eval with bf16 autocast. Norm parameters and the
    float32 policy/value heads are excluded and stay float32.
    """
    keys: set[str] = set()
    for mod_name, mod in net.named_modules():
        if not isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        if prefix.startswith(_FP32_HEAD_PREFIXES):
            continue
        for p_name, p in mod.named_parameters(recurse=False):
            if p is not None:
                keys.add(prefix + p_name)
    return frozenset(keys)


_FORBIDDEN_POLICY_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "optimizer_state_dict",
        "grad_scaler_state_dict",
        "rng_state",
        "learner_mask",
        "episode_return_acc",
        "last_eval_metrics",
        "sim_state_dict",
    }
)


def _load_checkpoint_payload(path: Path) -> tuple[dict[str, Any], str, int]:
    """Load and structurally validate a LIGHT checkpoint or weights-only eval bundle."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {resolved}")
    sidecar = Path(f"{resolved}.sha256")
    complete = Path(f"{resolved}.complete")
    if sidecar.is_file() and complete.is_file():
        digest = verify_completed_artifact(resolved)
    else:
        digest = sha256_file(resolved)
    size_bytes = int(resolved.stat().st_size)

    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint {resolved} root payload must be dict, got {type(payload)}")

    schema = str(payload.get("schema", ""))
    if schema == V3_PPO_LIGHT_CHECKPOINT_SCHEMA:
        if sidecar.is_file() and complete.is_file():
            verify_light_checkpoint(resolved)
        else:
            for req in ("config", "model_state_dict"):
                if req not in payload:
                    raise ValueError(f"LIGHT checkpoint {resolved} missing key {req!r}")
    elif schema == V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA:
        for req in (
            "config",
            "model_state_dict",
            "source_checkpoint_path",
            "source_checkpoint_sha256",
            "source_checkpoint_size_bytes",
        ):
            if req not in payload:
                raise ValueError(f"Policy-only eval bundle {resolved} missing key {req!r}")
        forbidden_present = sorted(_FORBIDDEN_POLICY_ONLY_KEYS.intersection(payload.keys()))
        if forbidden_present:
            raise ValueError(
                f"Policy-only eval bundle {resolved} contains non-inference training state: "
                f"{forbidden_present}"
            )
        src_p_val = payload.get("source_checkpoint_path")
        src_sha_val = payload.get("source_checkpoint_sha256")
        src_sz_val = payload.get("source_checkpoint_size_bytes")
        if not isinstance(src_p_val, str) or not src_p_val.strip():
            raise ValueError(
                f"Policy-only eval bundle {resolved} requires non-empty source_checkpoint_path"
            )
        if not isinstance(src_sha_val, str) or not re.fullmatch(r"[0-9a-f]{64}", src_sha_val):
            raise ValueError(
                f"Policy-only eval bundle {resolved} requires 64-hex source_checkpoint_sha256, "
                f"got {src_sha_val!r}"
            )
        if isinstance(src_sz_val, bool) or not isinstance(src_sz_val, int) or src_sz_val < 1:
            raise ValueError(
                f"Policy-only eval bundle {resolved} requires int source_checkpoint_size_bytes >= "
                "1, "
                f"got {src_sz_val!r}"
            )
    else:
        raise ValueError(
            f"Unsupported checkpoint schema {schema!r} in {resolved}; expected "
            f"{V3_PPO_LIGHT_CHECKPOINT_SCHEMA!r} or {V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA!r}"
        )
    return payload, digest, size_bytes


def write_weights_only_eval_bundle(src_light_ckpt: Path, dst_path: Path) -> str:
    """Create a deterministic policy-only eval checkpoint preserving original provenance.

    Args:
        src_light_ckpt: LIGHT checkpoint or existing weights-only bundle to strip.
        dst_path: Create-only destination path.

    Returns:
        The sha256 of the written bundle.
    """
    payload, loaded_sha, loaded_size = _load_checkpoint_payload(src_light_ckpt)
    raw_cfg = payload["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Checkpoint {src_light_ckpt} 'config' must be a mapping")
    ckpt_cfg = V3PPOConfig.from_dict(raw_cfg)
    expected_layout = obs_layout_from_ppo_config(ckpt_cfg)
    if payload.get("obs_layout") is not None:
        parsed_layout = ObsLayout.from_dict(payload["obs_layout"])
        if parsed_layout != expected_layout:
            raise ValueError(
                f"Checkpoint {src_light_ckpt} obs_layout {parsed_layout.to_dict()} disagrees with "
                f"config layout {expected_layout.to_dict()}"
            )
    obs_layout_dict = expected_layout.to_dict()

    # Preserve ORIGINAL checkpoint provenance even when re-staging an existing policy-only file.
    src_ckpt_path = str(payload.get("source_checkpoint_path") or Path(src_light_ckpt).resolve())
    src_ckpt_sha = str(payload.get("source_checkpoint_sha256") or loaded_sha)
    src_ckpt_size = int(payload.get("source_checkpoint_size_bytes") or loaded_size)
    src_ckpt_schema = str(
        payload.get("source_checkpoint_schema")
        or payload.get("schema", V3_PPO_LIGHT_CHECKPOINT_SCHEMA)
    )

    # Validate model_state_dict against EgoMultiScaleNet and clone only inference weights/buffers
    # on CPU in canonical key order (preserving exact dtype and channels_last memory format).
    raw_sd = payload["model_state_dict"]
    if not isinstance(raw_sd, Mapping):
        raise ValueError(f"Checkpoint {src_light_ckpt} model_state_dict must be a mapping")
    ref_net = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            ckpt_cfg.net_size,
            in_channels=expected_layout.channels,
            scalar_dim=expected_layout.scalar_dim,
            use_channels_last=bool(ckpt_cfg.use_channels_last),
            use_bf16_autocast=False,
            fast_preprocess=bool(ckpt_cfg.fast_learner_ops),
        )
    )
    ref_sd = ref_net.state_dict()
    ref_keys = list(ref_sd.keys())
    missing_keys = sorted(set(ref_keys) - set(raw_sd.keys()))
    unexpected_keys = sorted(set(raw_sd.keys()) - set(ref_keys))
    if missing_keys or unexpected_keys:
        raise ValueError(
            f"Checkpoint {src_light_ckpt} model_state_dict mismatch vs "
            f"EgoMultiScaleNet({ckpt_cfg.net_size}): "
            f"missing={missing_keys}, unexpected={unexpected_keys}"
        )
    clean_state_dict: dict[str, torch.Tensor] = {}
    for key in ref_keys:
        val = raw_sd[key]
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"model_state_dict[{key!r}] must be a Tensor, got {type(val)!r}")
        if tuple(val.shape) != tuple(ref_sd[key].shape):
            raise ValueError(
                f"model_state_dict[{key!r}] shape {tuple(val.shape)} != "
                f"expected {tuple(ref_sd[key].shape)}"
            )
        clean_state_dict[key] = val.detach().cpu().clone(memory_format=torch.preserve_format)

    counters = payload.get("counters") if isinstance(payload.get("counters"), Mapping) else {}
    updates_completed = int(counters.get("updates_completed", payload.get("updates_completed", 0)))
    world_steps_collected = int(
        counters.get("world_steps_collected", payload.get("world_steps_collected", 0))
    )
    agent_steps_collected = int(
        counters.get("agent_steps_collected", payload.get("agent_steps_collected", 0))
    )
    learner_steps_collected = int(
        counters.get("learner_steps_collected", payload.get("learner_steps_collected", 0))
    )
    canonical_counters: dict[str, int] = {
        "updates_completed": updates_completed,
        "world_steps_collected": world_steps_collected,
        "agent_steps_collected": agent_steps_collected,
        "learner_steps_collected": learner_steps_collected,
    }
    eval_cfg_dict = extract_eval_policy_config_dict(ckpt_cfg)
    action_space_dict: dict[str, int] = {
        "num_actions": int(ckpt_cfg.game_config.num_actions),
        "num_turn_levels": int(NUM_TURN_LEVELS),
    }

    bundle: dict[str, Any] = {
        "schema": V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
        "namespace": str(payload.get("namespace", V3_PPO_NAMESPACE)),
        "source_checkpoint_path": src_ckpt_path,
        "source_checkpoint_sha256": src_ckpt_sha,
        "source_checkpoint_size_bytes": src_ckpt_size,
        "source_checkpoint_schema": src_ckpt_schema,
        "net_size": str(ckpt_cfg.net_size),
        "obs_layout": obs_layout_dict,
        "game_config": ckpt_cfg.game_config.to_dict(),
        "action_space": action_space_dict,
        "config": eval_cfg_dict,
        "training_recipe": extract_recipe_dict(ckpt_cfg),
        "recipe_overrides_from_default": recipe_overrides_from_default(ckpt_cfg),
        "recipe_change_history": [dict(x) for x in ckpt_cfg.recipe_change_history],
        "counters": canonical_counters,
        "updates_completed": updates_completed,
        "world_steps_collected": world_steps_collected,
        "agent_steps_collected": agent_steps_collected,
        "learner_steps_collected": learner_steps_collected,
        "model_state_dict": clean_state_dict,
    }
    buf = io.BytesIO()
    torch.save(bundle, buf)
    return write_create_only_artifact(dst_path, buf.getvalue())


write_policy_only_checkpoint = write_weights_only_eval_bundle


_BUNDLE_TORCH_DTYPES: dict[str, tuple[torch.dtype, np.dtype[Any] | None]] = {
    "float32": (torch.float32, np.dtype("<f4")),
    "float64": (torch.float64, np.dtype("<f8")),
    "float16": (torch.float16, np.dtype("<f2")),
    "bfloat16": (torch.bfloat16, None),
    "int64": (torch.int64, np.dtype("<i8")),
    "int32": (torch.int32, np.dtype("<i4")),
    "int16": (torch.int16, np.dtype("<i2")),
    "int8": (torch.int8, np.dtype("i1")),
    "uint8": (torch.uint8, np.dtype("u1")),
    "bool": (torch.bool, np.dtype("?")),
}


_TORCH_DTYPE_TO_BUNDLE_NAME: dict[torch.dtype, str] = {
    td: name for name, (td, _) in _BUNDLE_TORCH_DTYPES.items()
}


@dataclass(frozen=True)
class _PreparedPolicyBundleRecord:
    """In-memory validated policy metadata and byte-plane slices for bundle assembly."""

    namespace: str
    weights_only: bool
    source_checkpoint_path: str
    source_checkpoint_sha256: str
    source_checkpoint_size_bytes: int
    source_checkpoint_schema: str
    net_size: str
    obs_layout: dict[str, Any]
    game_config: dict[str, Any]
    action_space: dict[str, int]
    config: dict[str, Any]
    training_recipe: dict[str, Any]
    recipe_overrides_from_default: dict[str, Any]
    recipe_change_history: list[dict[str, Any]]
    counters: dict[str, int]
    policy_sha256: str
    tensors: list[dict[str, Any]]
    exp_chunks: list[bytes]
    mant_chunks: list[bytes]


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` to canonical deterministic ASCII JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _is_eval_policy_bundle_file(path: Path) -> bool:
    """Return True if ``path`` starts with the multi-policy eval bundle magic bytes."""
    try:
        with Path(path).open("rb") as fh:
            return fh.read(len(_EVAL_POLICY_BUNDLE_MAGIC)) == _EVAL_POLICY_BUNDLE_MAGIC
    except OSError:
        return False


def _policy_bundle_identity_doc(
    *,
    namespace: str,
    weights_only: bool,
    source_checkpoint_path: str,
    source_checkpoint_sha256: str,
    source_checkpoint_size_bytes: int,
    source_checkpoint_schema: str,
    net_size: str,
    obs_layout: Mapping[str, Any],
    game_config: Mapping[str, Any],
    action_space: Mapping[str, Any],
    config: Mapping[str, Any],
    training_recipe: Mapping[str, Any],
    recipe_overrides_from_default: Mapping[str, Any],
    recipe_change_history: Sequence[Mapping[str, Any]],
    counters: Mapping[str, Any],
    tensors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the canonical per-policy identity dict hashed into ``policy_sha256``."""
    return {
        "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
        "namespace": str(namespace),
        "weights_only": bool(weights_only),
        "source_checkpoint_path": str(source_checkpoint_path),
        "source_checkpoint_sha256": str(source_checkpoint_sha256),
        "source_checkpoint_size_bytes": int(source_checkpoint_size_bytes),
        "source_checkpoint_schema": str(source_checkpoint_schema),
        "net_size": str(net_size),
        "obs_layout": dict(obs_layout),
        "game_config": dict(game_config),
        "action_space": {str(k): int(v) for k, v in action_space.items()},
        "config": dict(config),
        "training_recipe": dict(training_recipe),
        "recipe_overrides_from_default": dict(recipe_overrides_from_default),
        "recipe_change_history": [dict(x) for x in recipe_change_history],
        "counters": {str(k): int(v) for k, v in counters.items()},
        "tensors": [
            {
                "name": str(t["name"]),
                "dtype": str(t["dtype"]),
                "shape": [int(d) for d in t["shape"]],
                "channels_last": bool(t["channels_last"]),
                "numel": int(t["numel"]),
                "encoding": str(t["encoding"]),
            }
            for t in tensors
        ],
    }


def _encode_tensor_for_bundle(
    name: str,
    tensor: torch.Tensor,
) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Encode CPU tensor into ``(meta, raw_le_bytes, exp_plane_bytes, mant_or_raw_bytes)``."""
    dtype_name = _TORCH_DTYPE_TO_BUNDLE_NAME.get(tensor.dtype)
    if dtype_name is None:
        raise ValueError(f"Unsupported tensor dtype {tensor.dtype} for {name!r}")
    shape = [int(d) for d in tensor.shape]
    numel = int(tensor.numel())
    is_cl = bool(tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last))
    if is_cl:
        flat_t = (
            tensor.detach()
            .cpu()
            .contiguous(memory_format=torch.channels_last)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(-1)
        )
    else:
        flat_t = tensor.detach().cpu().contiguous().reshape(-1)

    if dtype_name == "float32":
        arr_le = flat_t.numpy().astype("<f4", copy=False)
        raw_le_bytes = arr_le.tobytes()
        if numel == 0:
            exp_bytes = b""
            mant_bytes = b""
        else:
            u32 = arr_le.view("<u4")
            u32_rot = (u32 << np.uint32(1)) | (u32 >> np.uint32(31))
            planes = np.ascontiguousarray(
                u32_rot.astype("<u4", copy=False).view(np.uint8).reshape(numel, 4).T
            )
            exp_bytes = planes[3].tobytes()
            mant_bytes = planes[:3].tobytes()
        encoding = "rot1_byteplane"
    elif dtype_name == "bfloat16":
        u16_le = flat_t.view(torch.uint16).numpy().astype("<u2", copy=False)
        raw_le_bytes = u16_le.tobytes()
        exp_bytes = b""
        mant_bytes = raw_le_bytes
        encoding = "raw_le"
    else:
        _, np_dt = _BUNDLE_TORCH_DTYPES[dtype_name]
        assert np_dt is not None
        arr_le = flat_t.numpy().astype(np_dt, copy=False)
        raw_le_bytes = arr_le.tobytes()
        exp_bytes = b""
        mant_bytes = raw_le_bytes
        encoding = "raw_le"

    t_meta: dict[str, Any] = {
        "name": str(name),
        "dtype": dtype_name,
        "shape": shape,
        "channels_last": is_cl,
        "numel": numel,
        "encoding": encoding,
    }
    return t_meta, raw_le_bytes, exp_bytes, mant_bytes


def _decode_tensor_from_bundle(
    t_meta: Mapping[str, Any],
    exp_section: memoryview,
    mant_section: memoryview,
) -> tuple[torch.Tensor, bytes]:
    """Decode a bundle tensor slice back to an exact CPU tensor and its ``raw_le_bytes``."""
    dtype_name = str(t_meta["dtype"])
    if dtype_name not in _BUNDLE_TORCH_DTYPES:
        raise ValueError(f"Unsupported bundle tensor dtype {dtype_name!r}")
    shape = [int(d) for d in t_meta["shape"]]
    numel = int(t_meta["numel"])
    expected_numel = math.prod(shape) if shape else 1
    if numel != expected_numel:
        raise ValueError(
            f"Bundle tensor {t_meta.get('name')!r} numel={numel} != "
            f"prod(shape={shape})={expected_numel}"
        )
    is_cl = bool(t_meta["channels_last"])
    encoding = str(t_meta["encoding"])
    exp_off = int(t_meta["exp_offset"])
    exp_nb = int(t_meta["exp_nbytes"])
    mant_off = int(t_meta["mant_offset"])
    mant_nb = int(t_meta["mant_nbytes"])
    if exp_off < 0 or exp_nb < 0 or exp_off + exp_nb > len(exp_section):
        raise ValueError(f"Bundle tensor {t_meta.get('name')!r} exp slice out of bounds")
    if mant_off < 0 or mant_nb < 0 or mant_off + mant_nb > len(mant_section):
        raise ValueError(f"Bundle tensor {t_meta.get('name')!r} mant slice out of bounds")

    exp_mv = exp_section[exp_off : exp_off + exp_nb]
    mant_mv = mant_section[mant_off : mant_off + mant_nb]

    if dtype_name == "float32" and encoding == "rot1_byteplane":
        if exp_nb != numel or mant_nb != 3 * numel:
            raise ValueError(
                f"Bundle float32 tensor {t_meta.get('name')!r} invalid byteplane sizes "
                f"({exp_nb}, {mant_nb}) for numel={numel}"
            )
        if numel == 0:
            arr_le = np.empty((0,), dtype="<f4")
            raw_le_bytes = b""
        else:
            planes = np.empty((4, numel), dtype=np.uint8)
            planes[:3, :] = np.frombuffer(mant_mv, dtype=np.uint8).reshape(3, numel)
            planes[3, :] = np.frombuffer(exp_mv, dtype=np.uint8)
            u32_rot = np.ascontiguousarray(planes.T).view("<u4").reshape(-1)
            u32 = (u32_rot >> np.uint32(1)) | ((u32_rot & np.uint32(1)) << np.uint32(31))
            arr_le = u32.astype("<u4", copy=False).view("<f4")
            raw_le_bytes = arr_le.tobytes()
        native_f32 = arr_le.astype(np.float32, copy=True)
        flat_t = torch.from_numpy(native_f32)
    elif encoding == "raw_le":
        if exp_nb != 0:
            raise ValueError(f"Bundle raw_le tensor {t_meta.get('name')!r} must have exp_nbytes=0")
        raw_le_bytes = bytes(mant_mv)
        if dtype_name == "bfloat16":
            if mant_nb != 2 * numel:
                raise ValueError(f"Invalid bfloat16 byte count {mant_nb} for numel={numel}")
            u16_native = np.frombuffer(raw_le_bytes, dtype="<u2").astype(np.uint16, copy=True)
            flat_t = torch.from_numpy(u16_native).view(torch.bfloat16)
        else:
            torch_dt, np_dt = _BUNDLE_TORCH_DTYPES[dtype_name]
            assert np_dt is not None
            if mant_nb != numel * np_dt.itemsize:
                raise ValueError(f"Invalid {dtype_name} byte count {mant_nb} for numel={numel}")
            arr_native = np.frombuffer(raw_le_bytes, dtype=np_dt).astype(
                np_dt.newbyteorder("="), copy=True
            )
            flat_t = torch.from_numpy(arr_native).to(dtype=torch_dt)
    else:
        raise ValueError(
            f"Unsupported bundle tensor encoding {encoding!r} for dtype {dtype_name!r}"
        )

    if is_cl:
        if len(shape) != 4:
            raise ValueError(f"channels_last tensor {t_meta.get('name')!r} must be 4D, got {shape}")
        n_dim, c_dim, h_dim, w_dim = shape
        out_t = (
            flat_t.reshape(n_dim, h_dim, w_dim, c_dim)
            .permute(0, 3, 1, 2)
            .contiguous(memory_format=torch.channels_last)
        )
    else:
        out_t = flat_t.reshape(shape).contiguous()
    return out_t, raw_le_bytes


def extract_eval_policy_bundle_record(
    src_ckpt: Path,
    *,
    weights_only: bool = True,
    trunk_bf16: bool = False,
) -> _PreparedPolicyBundleRecord:
    """Validate one checkpoint and extract its canonical provenance and lossless byte-planes.

    ``trunk_bf16`` (opt-in, weights-only bundles only) stores the
    :func:`autocast_bf16_exact_keys` tensors as bf16, about halving the bundle. Such a policy
    loads only for CUDA eval with bf16 autocast, where its outputs equal the float32 policy's.
    """
    if trunk_bf16 and not weights_only:
        raise ValueError("trunk_bf16 staging requires a weights-only bundle")
    payload, loaded_sha, loaded_size = _load_checkpoint_payload(src_ckpt)
    raw_cfg = payload["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Checkpoint {src_ckpt} 'config' must be a mapping")
    ckpt_cfg = V3PPOConfig.from_dict(raw_cfg)
    expected_layout = obs_layout_from_ppo_config(ckpt_cfg)
    if payload.get("obs_layout") is not None:
        parsed_layout = ObsLayout.from_dict(payload["obs_layout"])
        if parsed_layout != expected_layout:
            raise ValueError(
                f"Checkpoint {src_ckpt} obs_layout {parsed_layout.to_dict()} disagrees with "
                f"config layout {expected_layout.to_dict()}"
            )
    obs_layout_dict = expected_layout.to_dict()

    src_ckpt_path = str(payload.get("source_checkpoint_path") or Path(src_ckpt).resolve())
    src_ckpt_sha = str(payload.get("source_checkpoint_sha256") or loaded_sha)
    src_ckpt_size = int(payload.get("source_checkpoint_size_bytes") or loaded_size)
    src_ckpt_schema = str(
        payload.get("source_checkpoint_schema")
        or payload.get("schema", V3_PPO_LIGHT_CHECKPOINT_SCHEMA)
    )

    raw_sd = payload["model_state_dict"]
    if not isinstance(raw_sd, Mapping):
        raise ValueError(f"Checkpoint {src_ckpt} model_state_dict must be a mapping")
    ref_net = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            ckpt_cfg.net_size,
            in_channels=expected_layout.channels,
            scalar_dim=expected_layout.scalar_dim,
            use_channels_last=bool(ckpt_cfg.use_channels_last),
            use_bf16_autocast=False,
            fast_preprocess=bool(ckpt_cfg.fast_learner_ops),
        )
    )
    ref_sd = ref_net.state_dict()
    ref_keys = list(ref_sd.keys())
    actor_keys = [k for k in ref_keys if not k.startswith(_VALUE_HEAD_PREFIX)]
    unexpected_keys = sorted(set(raw_sd.keys()) - set(ref_keys))
    required_keys = actor_keys if weights_only else ref_keys
    missing_keys = sorted(set(required_keys) - set(raw_sd.keys()))
    if missing_keys or unexpected_keys:
        raise ValueError(
            f"Checkpoint {src_ckpt} model_state_dict mismatch vs "
            f"EgoMultiScaleNet({ckpt_cfg.net_size}): "
            f"missing={missing_keys}, unexpected={unexpected_keys}"
        )

    keep_keys = actor_keys if weights_only else ref_keys
    bf16_keys = autocast_bf16_exact_keys(ref_net) if trunk_bf16 else frozenset()
    tensor_metas: list[dict[str, Any]] = []
    raw_le_list: list[bytes] = []
    exp_chunks: list[bytes] = []
    mant_chunks: list[bytes] = []
    for key in keep_keys:
        val = raw_sd[key]
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"model_state_dict[{key!r}] must be a Tensor, got {type(val)!r}")
        if tuple(val.shape) != tuple(ref_sd[key].shape):
            raise ValueError(
                f"model_state_dict[{key!r}] shape {tuple(val.shape)} != "
                f"expected {tuple(ref_sd[key].shape)}"
            )
        if key in bf16_keys:
            if val.dtype != torch.float32:
                raise ValueError(f"trunk_bf16 expects float32 {key!r}, got {val.dtype}")
            val = val.to(dtype=torch.bfloat16)
        t_meta, raw_le, exp_b, mant_b = _encode_tensor_for_bundle(key, val)
        tensor_metas.append(t_meta)
        raw_le_list.append(raw_le)
        exp_chunks.append(exp_b)
        mant_chunks.append(mant_b)

    counters = payload.get("counters") if isinstance(payload.get("counters"), Mapping) else {}
    updates_completed = int(counters.get("updates_completed", payload.get("updates_completed", 0)))
    world_steps_collected = int(
        counters.get("world_steps_collected", payload.get("world_steps_collected", 0))
    )
    agent_steps_collected = int(
        counters.get("agent_steps_collected", payload.get("agent_steps_collected", 0))
    )
    learner_steps_collected = int(
        counters.get("learner_steps_collected", payload.get("learner_steps_collected", 0))
    )
    canonical_counters: dict[str, int] = {
        "updates_completed": updates_completed,
        "world_steps_collected": world_steps_collected,
        "agent_steps_collected": agent_steps_collected,
        "learner_steps_collected": learner_steps_collected,
    }
    eval_cfg_dict = extract_eval_policy_config_dict(ckpt_cfg)
    action_space_dict: dict[str, int] = {
        "num_actions": int(ckpt_cfg.game_config.num_actions),
        "num_turn_levels": int(NUM_TURN_LEVELS),
    }
    namespace = str(payload.get("namespace", V3_PPO_NAMESPACE))
    training_recipe_dict = extract_recipe_dict(ckpt_cfg)
    recipe_overrides_dict = recipe_overrides_from_default(ckpt_cfg)
    recipe_history_list = [dict(x) for x in ckpt_cfg.recipe_change_history]

    id_doc = _policy_bundle_identity_doc(
        namespace=namespace,
        weights_only=bool(weights_only),
        source_checkpoint_path=src_ckpt_path,
        source_checkpoint_sha256=src_ckpt_sha,
        source_checkpoint_size_bytes=src_ckpt_size,
        source_checkpoint_schema=src_ckpt_schema,
        net_size=str(ckpt_cfg.net_size),
        obs_layout=obs_layout_dict,
        game_config=ckpt_cfg.game_config.to_dict(),
        action_space=action_space_dict,
        config=eval_cfg_dict,
        training_recipe=training_recipe_dict,
        recipe_overrides_from_default=recipe_overrides_dict,
        recipe_change_history=recipe_history_list,
        counters=canonical_counters,
        tensors=tensor_metas,
    )
    pol_hasher = hashlib.sha256()
    pol_hasher.update(_canonical_json_bytes(id_doc))
    for raw_le in raw_le_list:
        pol_hasher.update(raw_le)
    policy_sha256 = pol_hasher.hexdigest()

    return _PreparedPolicyBundleRecord(
        namespace=namespace,
        weights_only=bool(weights_only),
        source_checkpoint_path=src_ckpt_path,
        source_checkpoint_sha256=src_ckpt_sha,
        source_checkpoint_size_bytes=src_ckpt_size,
        source_checkpoint_schema=src_ckpt_schema,
        net_size=str(ckpt_cfg.net_size),
        obs_layout=obs_layout_dict,
        game_config=ckpt_cfg.game_config.to_dict(),
        action_space=action_space_dict,
        config=eval_cfg_dict,
        training_recipe=training_recipe_dict,
        recipe_overrides_from_default=recipe_overrides_dict,
        recipe_change_history=recipe_history_list,
        counters=canonical_counters,
        policy_sha256=policy_sha256,
        tensors=tensor_metas,
        exp_chunks=exp_chunks,
        mant_chunks=mant_chunks,
    )


def pack_eval_policy_bundle_records(
    records: Sequence[_PreparedPolicyBundleRecord],
    *,
    compress_level: int = 9,
) -> tuple[bytes, dict[str, Any]]:
    """Pack validated policy records into deterministic single-file bundle bytes and metadata."""
    if not records:
        raise ValueError("write_eval_policy_bundle requires at least 1 policy")
    if not (1 <= int(compress_level) <= 9):
        raise ValueError(f"compress_level must be in 1..9, got {compress_level}")

    namespace = records[0].namespace
    all_exp_parts: list[bytes] = []
    all_mant_parts: list[bytes] = []
    exp_cursor = 0
    mant_cursor = 0
    header_policies: list[dict[str, Any]] = []

    for pol_idx, rec in enumerate(records):
        if rec.namespace != namespace:
            raise ValueError(
                f"Bundle policy[{pol_idx}] namespace {rec.namespace!r} != {namespace!r}"
            )
        pol_tensors: list[dict[str, Any]] = []
        for t_meta, exp_b, mant_b in zip(rec.tensors, rec.exp_chunks, rec.mant_chunks):
            exp_nb = len(exp_b)
            mant_nb = len(mant_b)
            pol_tensors.append(
                {
                    **t_meta,
                    "exp_offset": exp_cursor,
                    "exp_nbytes": exp_nb,
                    "mant_offset": mant_cursor,
                    "mant_nbytes": mant_nb,
                }
            )
            exp_cursor += exp_nb
            mant_cursor += mant_nb
            all_exp_parts.append(exp_b)
            all_mant_parts.append(mant_b)

        header_policies.append(
            {
                "policy_index": int(pol_idx),
                "policy_sha256": rec.policy_sha256,
                "weights_only": bool(rec.weights_only),
                "source_checkpoint_path": rec.source_checkpoint_path,
                "source_checkpoint_sha256": rec.source_checkpoint_sha256,
                "source_checkpoint_size_bytes": int(rec.source_checkpoint_size_bytes),
                "source_checkpoint_schema": rec.source_checkpoint_schema,
                "net_size": rec.net_size,
                "obs_layout": rec.obs_layout,
                "game_config": rec.game_config,
                "action_space": rec.action_space,
                "config": rec.config,
                "training_recipe": rec.training_recipe,
                "recipe_overrides_from_default": rec.recipe_overrides_from_default,
                "recipe_change_history": rec.recipe_change_history,
                "counters": rec.counters,
                "updates_completed": int(rec.counters["updates_completed"]),
                "world_steps_collected": int(rec.counters["world_steps_collected"]),
                "agent_steps_collected": int(rec.counters["agent_steps_collected"]),
                "learner_steps_collected": int(rec.counters["learner_steps_collected"]),
                "tensors": pol_tensors,
            }
        )

    exp_blob = b"".join(all_exp_parts)
    mant_blob = b"".join(all_mant_parts)
    uncompressed_blob = exp_blob + mant_blob
    uncompressed_sha = hashlib.sha256(uncompressed_blob).hexdigest()
    compressed_blob = zlib.compress(uncompressed_blob, level=int(compress_level))
    compressed_sha = hashlib.sha256(compressed_blob).hexdigest()

    header_dict: dict[str, Any] = {
        "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
        "namespace": namespace,
        "compression": _EVAL_POLICY_BUNDLE_COMPRESSION,
        "num_policies": len(header_policies),
        "exp_section_nbytes": len(exp_blob),
        "mant_section_nbytes": len(mant_blob),
        "uncompressed_nbytes": len(uncompressed_blob),
        "uncompressed_sha256": uncompressed_sha,
        "compressed_nbytes": len(compressed_blob),
        "compressed_sha256": compressed_sha,
        "policies": header_policies,
    }
    header_bytes = _canonical_json_bytes(header_dict)
    bundle_bytes = (
        _EVAL_POLICY_BUNDLE_MAGIC
        + struct.pack("<Q", len(header_bytes))
        + header_bytes
        + compressed_blob
    )
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    summary = {
        "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
        "sha256": bundle_sha,
        "size_bytes": len(bundle_bytes),
        "header_nbytes": len(header_bytes),
        "uncompressed_nbytes": len(uncompressed_blob),
        "compressed_nbytes": len(compressed_blob),
        "num_policies": len(header_policies),
        "policies": [
            {
                "policy_index": int(p["policy_index"]),
                "policy_sha256": str(p["policy_sha256"]),
                "source_checkpoint_path": str(p["source_checkpoint_path"]),
                "source_checkpoint_sha256": str(p["source_checkpoint_sha256"]),
                "source_checkpoint_size_bytes": int(p["source_checkpoint_size_bytes"]),
                "weights_only": bool(p["weights_only"]),
                "net_size": str(p["net_size"]),
            }
            for p in header_policies
        ],
    }
    return bundle_bytes, summary


def write_eval_policy_bundle(
    checkpoint_paths: Sequence[str | Path],
    dst_path: str | Path,
    *,
    weights_only: bool = True,
    compress_level: int = 9,
    trunk_bf16: bool = False,
) -> dict[str, Any]:
    """Write a deterministic single-file multi-policy eval bundle and return its hash summary.

    ``trunk_bf16`` stages every policy's autocast-cast trunk tensors as bf16 (see
    :func:`extract_eval_policy_bundle_record`).
    """
    if not checkpoint_paths:
        raise ValueError("write_eval_policy_bundle requires at least 1 checkpoint path")
    records = [
        extract_eval_policy_bundle_record(
            Path(p), weights_only=weights_only, **({"trunk_bf16": True} if trunk_bf16 else {})
        )
        for p in checkpoint_paths
    ]
    bundle_bytes, summary = pack_eval_policy_bundle_records(records, compress_level=compress_level)
    written_sha = write_create_only_artifact(Path(dst_path), bundle_bytes)
    assert written_sha == summary["sha256"]
    return summary


def _unpack_and_verify_eval_policy_bundle(
    bundle_path: Path,
    *,
    expected_bundle_sha256: str | None = None,
    expected_policies: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, torch.Tensor]], str, int]:
    """Read, decompress, and verify bundle + per-policy SHA-256 hashes on CPU."""
    resolved = Path(bundle_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Eval policy bundle not found: {resolved}")
    sidecar = Path(f"{resolved}.sha256")
    complete = Path(f"{resolved}.complete")
    if sidecar.is_file() and complete.is_file():
        bundle_sha = verify_completed_artifact(resolved)
    else:
        bundle_sha = sha256_file(resolved)
    if expected_bundle_sha256 is not None and bundle_sha != str(expected_bundle_sha256):
        raise ValueError(
            f"Eval policy bundle {resolved} sha256 mismatch: {bundle_sha} != "
            f"{expected_bundle_sha256}"
        )

    raw_bytes = resolved.read_bytes()
    bundle_size = len(raw_bytes)
    prefix_len = len(_EVAL_POLICY_BUNDLE_MAGIC) + 8
    if (
        bundle_size < prefix_len
        or raw_bytes[: len(_EVAL_POLICY_BUNDLE_MAGIC)] != _EVAL_POLICY_BUNDLE_MAGIC
    ):
        raise ValueError(f"File {resolved} is not a valid {V3_EVAL_POLICY_BUNDLE_SCHEMA} bundle")
    (header_len,) = struct.unpack("<Q", raw_bytes[len(_EVAL_POLICY_BUNDLE_MAGIC) : prefix_len])
    header_end = prefix_len + int(header_len)
    if header_len < 2 or header_end > bundle_size:
        raise ValueError(f"Eval policy bundle {resolved} has invalid header length {header_len}")

    header = json.loads(raw_bytes[prefix_len:header_end].decode("utf-8"))
    if not isinstance(header, dict) or header.get("schema") != V3_EVAL_POLICY_BUNDLE_SCHEMA:
        raise ValueError(
            f"Eval policy bundle {resolved} schema mismatch: "
            f"{header.get('schema') if isinstance(header, dict) else type(header)!r}"
        )
    if header.get("namespace") != V3_PPO_NAMESPACE:
        raise ValueError(
            f"Foreign eval policy bundle namespace {header.get('namespace')!r} != "
            f"{V3_PPO_NAMESPACE!r}"
        )
    if header.get("compression") != _EVAL_POLICY_BUNDLE_COMPRESSION:
        raise ValueError(
            f"Unsupported eval policy bundle compression {header.get('compression')!r}"
        )

    compressed = raw_bytes[header_end:]
    if len(compressed) != int(header.get("compressed_nbytes", -1)):
        raise ValueError(f"Eval policy bundle {resolved} compressed byte length mismatch")
    if hashlib.sha256(compressed).hexdigest() != str(header.get("compressed_sha256", "")):
        raise ValueError(f"Eval policy bundle {resolved} compressed payload sha256 mismatch")

    uncompressed = zlib.decompress(compressed)
    if len(uncompressed) != int(header.get("uncompressed_nbytes", -1)):
        raise ValueError(f"Eval policy bundle {resolved} uncompressed byte length mismatch")
    if hashlib.sha256(uncompressed).hexdigest() != str(header.get("uncompressed_sha256", "")):
        raise ValueError(f"Eval policy bundle {resolved} uncompressed payload sha256 mismatch")

    exp_nbytes = int(header.get("exp_section_nbytes", -1))
    mant_nbytes = int(header.get("mant_section_nbytes", -1))
    if exp_nbytes < 0 or mant_nbytes < 0 or exp_nbytes + mant_nbytes != len(uncompressed):
        raise ValueError(f"Eval policy bundle {resolved} invalid exp/mant section sizes")
    mv = memoryview(uncompressed)
    exp_section = mv[:exp_nbytes]
    mant_section = mv[exp_nbytes:]

    raw_policies = header.get("policies")
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError(f"Eval policy bundle {resolved} must contain at least 1 policy")
    if len(raw_policies) != int(header.get("num_policies", -1)):
        raise ValueError(f"Eval policy bundle {resolved} num_policies mismatch")
    if expected_policies is not None and len(expected_policies) != len(raw_policies):
        raise ValueError(
            f"Eval policy bundle {resolved} policy count {len(raw_policies)} != "
            f"ledger policy count {len(expected_policies)}"
        )

    state_dicts: list[dict[str, torch.Tensor]] = []
    for idx, pol_rec in enumerate(raw_policies):
        if not isinstance(pol_rec, Mapping):
            raise ValueError(f"Eval policy bundle {resolved} policy[{idx}] must be a mapping")
        if int(pol_rec.get("policy_index", -1)) != idx:
            raise ValueError(f"Eval policy bundle {resolved} policy[{idx}] index mismatch")
        forbidden = sorted(_FORBIDDEN_POLICY_ONLY_KEYS.intersection(pol_rec.keys()))
        if forbidden:
            raise ValueError(
                f"Eval policy bundle {resolved} policy[{idx}] contains forbidden state: {forbidden}"
            )
        src_p = pol_rec.get("source_checkpoint_path")
        src_sha = pol_rec.get("source_checkpoint_sha256")
        src_sz = pol_rec.get("source_checkpoint_size_bytes")
        pol_sha = pol_rec.get("policy_sha256")
        if not isinstance(src_p, str) or not src_p.strip():
            raise ValueError(
                f"Eval policy bundle {resolved} policy[{idx}] invalid source_checkpoint_path"
            )
        if not isinstance(src_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", src_sha):
            raise ValueError(
                f"Eval policy bundle {resolved} policy[{idx}] invalid source_checkpoint_sha256"
            )
        if not isinstance(pol_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", pol_sha):
            raise ValueError(f"Eval policy bundle {resolved} policy[{idx}] invalid policy_sha256")
        if isinstance(src_sz, bool) or not isinstance(src_sz, int) or src_sz < 1:
            raise ValueError(
                f"Eval policy bundle {resolved} policy[{idx}] invalid source_checkpoint_size_bytes"
            )

        tensors_meta = pol_rec.get("tensors")
        if not isinstance(tensors_meta, list) or not tensors_meta:
            raise ValueError(f"Eval policy bundle {resolved} policy[{idx}] missing tensors")

        id_doc = _policy_bundle_identity_doc(
            namespace=str(header["namespace"]),
            weights_only=bool(pol_rec["weights_only"]),
            source_checkpoint_path=src_p,
            source_checkpoint_sha256=src_sha,
            source_checkpoint_size_bytes=src_sz,
            source_checkpoint_schema=str(pol_rec["source_checkpoint_schema"]),
            net_size=str(pol_rec["net_size"]),
            obs_layout=pol_rec["obs_layout"],
            game_config=pol_rec["game_config"],
            action_space=pol_rec["action_space"],
            config=pol_rec["config"],
            training_recipe=pol_rec["training_recipe"],
            recipe_overrides_from_default=pol_rec["recipe_overrides_from_default"],
            recipe_change_history=pol_rec["recipe_change_history"],
            counters=pol_rec["counters"],
            tensors=tensors_meta,
        )
        hasher = hashlib.sha256()
        hasher.update(_canonical_json_bytes(id_doc))
        sd: dict[str, torch.Tensor] = {}
        for t_meta in tensors_meta:
            t_name = str(t_meta["name"])
            tensor, raw_le = _decode_tensor_from_bundle(t_meta, exp_section, mant_section)
            hasher.update(raw_le)
            sd[t_name] = tensor
        computed_pol_sha = hasher.hexdigest()
        if computed_pol_sha != pol_sha:
            raise ValueError(
                f"Eval policy bundle {resolved} policy[{idx}] sha256 mismatch: "
                f"{computed_pol_sha} != {pol_sha}"
            )

        if expected_policies is not None:
            exp_entry = expected_policies[idx]
            if (
                exp_entry.get("policy_sha256") is not None
                and str(exp_entry["policy_sha256"]) != pol_sha
            ):
                raise ValueError(
                    f"Ledger policy[{idx}] policy_sha256 mismatch: "
                    f"{pol_sha} != {exp_entry['policy_sha256']}"
                )
            if str(exp_entry.get("source_checkpoint_sha256", "")) != src_sha:
                raise ValueError(
                    f"Ledger policy[{idx}] source_checkpoint_sha256 mismatch: "
                    f"{src_sha} != {exp_entry.get('source_checkpoint_sha256')}"
                )
            if (
                exp_entry.get("source_checkpoint_path") is not None
                and str(exp_entry["source_checkpoint_path"]) != src_p
            ):
                raise ValueError(
                    f"Ledger policy[{idx}] source_checkpoint_path mismatch: "
                    f"{src_p!r} != {exp_entry['source_checkpoint_path']!r}"
                )

        state_dicts.append(sd)

    return header, state_dicts, bundle_sha, bundle_size
