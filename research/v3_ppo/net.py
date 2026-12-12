"""Ego multi-scale CNN actor-critic (`S` ~1M, `M` ~5M, `L` ~18M params) for Game V3.1 PPO."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from research.game_v3.config import NUM_ACTIONS, NUM_TURN_LEVELS
from research.game_v3.obs import NUM_RASTER_CHANNELS, NUM_SCALAR_FEATURES
from research.v3_ppo.config import NetSize, ObsLayout, get_net_preset

MASK_FILL_VALUE: float = -1.0e9


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithmic transform ``sign(x) * ln(1 + |x|)``."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse symmetric logarithmic transform ``sign(x) * (exp(|x|) - 1)``."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


def two_hot_encode(targets: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    """Encode scalar targets in symlog space as two-hot distributions over ``bin_centers``."""
    centers = bin_centers.to(device=targets.device, dtype=torch.float32)
    z = torch.clamp(symlog(targets.float()), min=centers[0], max=centers[-1])
    num_bins = int(centers.numel())
    step = (centers[-1] - centers[0]) / float(num_bins - 1)
    scaled = (z - centers[0]) / step
    low_idx = torch.floor(scaled).to(torch.long).clamp(0, num_bins - 1)
    high_idx = (low_idx + 1).clamp(0, num_bins - 1)
    high_weight = (scaled - low_idx.to(scaled.dtype)).clamp(0.0, 1.0)
    low_weight = 1.0 - high_weight

    dist = torch.zeros((*targets.shape, num_bins), dtype=torch.float32, device=targets.device)
    dist.scatter_add_(-1, low_idx.unsqueeze(-1), low_weight.unsqueeze(-1))
    dist.scatter_add_(-1, high_idx.unsqueeze(-1), high_weight.unsqueeze(-1))
    return dist


def symlog_two_hot_value(value_logits: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    """Decode scalar value expectation from categorical two-hot ``value_logits``."""
    probs = F.softmax(value_logits.float(), dim=-1)
    expected_symlog = torch.sum(probs * bin_centers.to(probs.dtype), dim=-1)
    return symexp(expected_symlog)


def symlog_two_hot_loss(
    value_logits: torch.Tensor,
    targets: torch.Tensor,
    bin_centers: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    fast: bool = True,
) -> torch.Tensor:
    """Compute cross-entropy loss between ``value_logits`` and two-hot encoded ``targets``.

    When ``fast=True`` (default), gathers the two adjacent bin log-probabilities directly
    instead of materializing a dense ``(*B, 255)`` two-hot tensor via ``scatter_add_``
    (float32 rounding-level equivalent, ``~1e-7..1e-6``, to the dense reference path).
    """
    log_probs = F.log_softmax(value_logits.float(), dim=-1)
    if fast:
        centers = (
            bin_centers
            if (bin_centers.device == targets.device and bin_centers.dtype == torch.float32)
            else bin_centers.to(device=targets.device, dtype=torch.float32)
        )
        z = torch.clamp(symlog(targets.float()), min=centers[0], max=centers[-1])
        num_bins = int(centers.numel())
        step = (centers[-1] - centers[0]) / float(num_bins - 1)
        scaled = (z - centers[0]) / step
        low_idx = torch.floor(scaled).to(torch.long).clamp(0, num_bins - 1)
        high_idx = (low_idx + 1).clamp(0, num_bins - 1)
        high_weight = (scaled - low_idx.to(scaled.dtype)).clamp(0.0, 1.0)
        low_weight = 1.0 - high_weight
        lp_low = log_probs.gather(-1, low_idx.unsqueeze(-1)).squeeze(-1)
        lp_high = log_probs.gather(-1, high_idx.unsqueeze(-1)).squeeze(-1)
        per_item = -(low_weight * lp_low + high_weight * lp_high)
    else:
        target_dist = two_hot_encode(targets, bin_centers)
        per_item = -torch.sum(target_dist * log_probs, dim=-1)
    if mask is None:
        return per_item.mean()
    mask_f = mask.to(per_item.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (per_item * mask_f).sum() / denom


def _group_count(channels: int) -> int:
    """Pick largest divisor of ``channels`` in ``{16, 8, 4, 2, 1}`` for GroupNorm."""
    for g in (16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ConvResBlock(nn.Module):
    """Two-layer ``3x3`` Conv + GroupNorm + SiLU residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.silu(x + out)


class GroupedLayerNorm(nn.Module):
    """LayerNorm applied separately to ``groups`` equal contiguous slices of the last dim.

    Holds one elementwise affine ``weight``/``bias`` over the full ``dim`` (same parameter names
    and shapes as :class:`torch.nn.LayerNorm`). Group 0 of a widened trunk therefore sees exactly
    the statistics of the narrower parent's ``LayerNorm``, which makes widening exact.
    """

    def __init__(self, dim: int, groups: int, eps: float = 1e-5) -> None:
        super().__init__()
        if groups < 1 or dim % groups != 0:
            raise ValueError(f"GroupedLayerNorm dim={dim} is not divisible by groups={groups}")
        self.dim = int(dim)
        self.groups = int(groups)
        self.group_dim = self.dim // self.groups
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = F.layer_norm(
            x.reshape(*lead, self.groups, self.group_dim), (self.group_dim,), eps=self.eps
        )
        return h.reshape(*lead, self.dim) * self.weight + self.bias


def _trunk_norm(dim: int, groups: int) -> nn.Module:
    """Return plain ``nn.LayerNorm`` for ``groups == 1`` (`S`/`M`), else ``GroupedLayerNorm``."""
    if int(groups) == 1:
        return nn.LayerNorm(dim)
    return GroupedLayerNorm(dim, int(groups))


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm two-layer residual MLP block."""

    def __init__(self, dim: int, norm_groups: int = 1) -> None:
        super().__init__()
        self.norm1 = _trunk_norm(dim, norm_groups)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = _trunk_norm(dim, norm_groups)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class CheckpointChannelMismatchError(ValueError, RuntimeError):
    """Raised when loading a checkpoint with incompatible input channels without an adapter."""


class _ScaleStem64(nn.Module):
    """Downsampling residual conv stem for ``C x 64 x 64`` fine ego raster -> ``(c_out, 4, 4)``."""

    EXPECTED_HW: int = 64

    def __init__(
        self,
        in_ch: int,
        c1: int,
        c2: int,
        c3: int,
        c_out: int,
        *,
        base_in_ch: int = NUM_RASTER_CHANNELS,
        out_groups: int | None = None,
    ) -> None:
        super().__init__()
        if in_ch < base_in_ch:
            slot_in_ch = in_ch
            extra_ch = 0
        else:
            slot_in_ch = base_in_ch
            extra_ch = in_ch - base_in_ch
        self.base_in_ch: int = slot_in_ch
        self.extra_in_ch: int = extra_ch
        out_g = _group_count(c_out) if out_groups is None else int(out_groups)
        self.net = nn.Sequential(
            nn.Conv2d(slot_in_ch, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 64 -> 32
            nn.GroupNorm(_group_count(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 32 -> 16
            nn.GroupNorm(_group_count(c2), c2),
            nn.SiLU(),
            ConvResBlock(c2),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.GroupNorm(_group_count(c3), c3),
            nn.SiLU(),
            ConvResBlock(c3),
            nn.Conv2d(c3, c_out, kernel_size=3, stride=2, padding=1, bias=False),  # 8 -> 4
            nn.GroupNorm(out_g, c_out),
            nn.SiLU(),
        )
        self.input_adapter: nn.Conv2d | None = (
            nn.Conv2d(extra_ch, c1, kernel_size=3, stride=2, padding=1, bias=False)
            if extra_ch > 0
            else None
        )

    def forward(self, x: torch.Tensor, x_extra: torch.Tensor | None = None) -> torch.Tensor:
        if self.input_adapter is None:
            return self.net(x)
        if x_extra is None:
            x_base = x[:, : self.base_in_ch]
            x_ext = x[:, self.base_in_ch :]
        else:
            x_base = x
            x_ext = x_extra
        h = self.net[0](x_base) + self.input_adapter(x_ext)
        return self.net[1:](h)


class _ScaleStem32(nn.Module):
    """Downsampling residual conv stem for ``C x 32 x 32`` ego rasters -> ``(c_out, 4, 4)``."""

    EXPECTED_HW: int = 32

    def __init__(
        self,
        in_ch: int,
        c1: int,
        c3: int,
        c_out: int,
        *,
        base_in_ch: int = NUM_RASTER_CHANNELS,
        out_groups: int | None = None,
    ) -> None:
        super().__init__()
        if in_ch < base_in_ch:
            slot_in_ch = in_ch
            extra_ch = 0
        else:
            slot_in_ch = base_in_ch
            extra_ch = in_ch - base_in_ch
        self.base_in_ch: int = slot_in_ch
        self.extra_in_ch: int = extra_ch
        out_g = _group_count(c_out) if out_groups is None else int(out_groups)
        self.net = nn.Sequential(
            nn.Conv2d(slot_in_ch, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 32 -> 16
            nn.GroupNorm(_group_count(c1), c1),
            nn.SiLU(),
            ConvResBlock(c1),
            nn.Conv2d(c1, c3, kernel_size=3, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.GroupNorm(_group_count(c3), c3),
            nn.SiLU(),
            ConvResBlock(c3),
            nn.Conv2d(c3, c_out, kernel_size=3, stride=2, padding=1, bias=False),  # 8 -> 4
            nn.GroupNorm(out_g, c_out),
            nn.SiLU(),
        )
        self.input_adapter: nn.Conv2d | None = (
            nn.Conv2d(extra_ch, c1, kernel_size=3, stride=2, padding=1, bias=False)
            if extra_ch > 0
            else None
        )

    def forward(self, x: torch.Tensor, x_extra: torch.Tensor | None = None) -> torch.Tensor:
        if self.input_adapter is None:
            return self.net(x)
        if x_extra is None:
            x_base = x[:, : self.base_in_ch]
            x_ext = x[:, self.base_in_ch :]
        else:
            x_base = x
            x_ext = x_extra
        h = self.net[0](x_base) + self.input_adapter(x_ext)
        return self.net[1:](h)


@dataclass(frozen=True)
class EgoMultiScaleNetConfig:
    """Architecture hyperparameters for ``EgoMultiScaleNet`` (`S` ~1.0M, `M` ~4.9M, `L` ~17.8M)."""

    size: NetSize = "S"
    in_channels: int = NUM_RASTER_CHANNELS
    scalar_dim: int = NUM_SCALAR_FEATURES
    num_actions: int = NUM_ACTIONS
    s1_c1: int = 32
    s1_c2: int = 48
    s32_c1: int = 32
    stage8_ch: int = 64
    stem_out_ch: int = 48
    scalar_embed_dim: int = 64
    trunk_dim: int = 160
    trunk_blocks: int = 1
    head_dim: int = 128
    num_value_bins: int = 255
    value_symlog_min: float = -20.0
    value_symlog_max: float = 20.0
    use_channels_last: bool = True
    use_bf16_autocast: bool = True
    fast_preprocess: bool = True
    stem_out_groups: int | None = None
    trunk_norm_groups: int = 1

    @classmethod
    def from_size(
        cls,
        size: NetSize,
        *,
        in_channels: int = NUM_RASTER_CHANNELS,
        scalar_dim: int = NUM_SCALAR_FEATURES,
        use_channels_last: bool = True,
        use_bf16_autocast: bool = True,
        fast_preprocess: bool = True,
    ) -> EgoMultiScaleNetConfig:
        """Construct calibrated preset from :data:`research.v3_ppo.config.NET_PRESETS`."""
        preset = get_net_preset(size)
        return cls(
            size=preset.name,
            in_channels=int(in_channels),
            scalar_dim=int(scalar_dim),
            s1_c1=preset.s1_c1,
            s1_c2=preset.s1_c2,
            s32_c1=preset.s32_c1,
            stage8_ch=preset.stage8_ch,
            stem_out_ch=preset.stem_out_ch,
            scalar_embed_dim=preset.scalar_embed_dim,
            trunk_dim=preset.trunk_dim,
            trunk_blocks=preset.trunk_blocks,
            head_dim=preset.head_dim,
            use_channels_last=use_channels_last,
            use_bf16_autocast=use_bf16_autocast,
            fast_preprocess=fast_preprocess,
            stem_out_groups=preset.stem_out_groups,
            trunk_norm_groups=preset.trunk_norm_groups,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize architecture config to plain dictionary."""
        return asdict(self)


@dataclass
class PolicyForwardOutput:
    """Outputs of ``EgoMultiScaleNet.forward``."""

    policy_logits: torch.Tensor  # (B, 10) float32 masked logits
    value_logits: torch.Tensor  # (B, 255) float32 categorical logits
    value: torch.Tensor  # (B,) float32 decoded scalar value
    next_hidden: torch.Tensor | None = None


@dataclass
class ActOutput:
    """Sampled or greedy action outputs from ``EgoMultiScaleNet.act``."""

    actions: torch.Tensor  # (B,) int64 in 0..9
    log_probs: torch.Tensor  # (B,) float32
    values: torch.Tensor  # (B,) float32
    next_hidden: torch.Tensor | None = None


@dataclass
class EvalActionsOutput:
    """PPO learner re-evaluation outputs from ``EgoMultiScaleNet.evaluate_actions``."""

    log_probs: torch.Tensor  # (B,) float32
    entropy: torch.Tensor  # (B,) float32
    values: torch.Tensor  # (B,) float32
    value_logits: torch.Tensor  # (B, 255) float32


class EgoMultiScaleNet(nn.Module):
    """Three-scale ego raster + scalar actor-critic for Game V3.1.

    Accepts ``uint8`` rasters directly from ``Uint8RolloutBuffer`` and converts them to
    floating-point ``[0, 1]`` inside ``forward`` under the active autocast context so the
    rollout buffer stays compact and no second ``build_obs`` is ever needed during PPO epochs.

    Policies default to feed-forward (`recurrent_core = None`, since observations carry
    ``t-1`` enemy heads); ``apply_recurrent_core`` provides a drop-in seam between feature
    fusion and policy/value heads for recurrent cores (GRU/LSTM).
    """

    STEM_RASTER_SIZES: tuple[int, int, int] = (
        _ScaleStem64.EXPECTED_HW,
        _ScaleStem32.EXPECTED_HW,
        _ScaleStem32.EXPECTED_HW,
    )
    bin_centers: torch.Tensor

    def __init__(self, cfg: EgoMultiScaleNetConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.stem_s1 = _ScaleStem64(
            cfg.in_channels,
            cfg.s1_c1,
            cfg.s1_c2,
            cfg.stage8_ch,
            cfg.stem_out_ch,
            out_groups=cfg.stem_out_groups,
        )
        self.stem_s4 = _ScaleStem32(
            cfg.in_channels,
            cfg.s32_c1,
            cfg.stage8_ch,
            cfg.stem_out_ch,
            out_groups=cfg.stem_out_groups,
        )
        self.stem_s16 = _ScaleStem32(
            cfg.in_channels,
            cfg.s32_c1,
            cfg.stage8_ch,
            cfg.stem_out_ch,
            out_groups=cfg.stem_out_groups,
        )

        base_scalar_dim = min(int(cfg.scalar_dim), NUM_SCALAR_FEATURES)
        extra_scalar_dim = int(cfg.scalar_dim) - base_scalar_dim
        self.base_scalar_dim: int = base_scalar_dim
        self.scalar_stem = nn.Sequential(
            nn.Linear(base_scalar_dim, cfg.scalar_embed_dim),
            nn.LayerNorm(cfg.scalar_embed_dim),
            nn.SiLU(),
        )
        # Zero-init adapter for opt-in extra scalars (e.g. leader context), added to the
        # first scalar Linear before LayerNorm; absent (no parameters) for 8-scalar nets.
        self.scalar_adapter: nn.Linear | None = (
            nn.Linear(extra_scalar_dim, cfg.scalar_embed_dim, bias=False)
            if extra_scalar_dim > 0
            else None
        )

        spatial_flat_dim = 3 * (cfg.stem_out_ch * 4 * 4)
        fusion_in_dim = spatial_flat_dim + cfg.scalar_embed_dim
        fusion_layers: list[nn.Module] = [
            nn.Linear(fusion_in_dim, cfg.trunk_dim),
            _trunk_norm(cfg.trunk_dim, cfg.trunk_norm_groups),
            nn.SiLU(),
        ]
        for _ in range(cfg.trunk_blocks):
            fusion_layers.append(ResidualMLPBlock(cfg.trunk_dim, cfg.trunk_norm_groups))
        self.fusion = nn.Sequential(*fusion_layers)

        # Optional recurrence seam: replace `self.recurrent_core` with a module taking
        # `(features, hidden_state, episode_starts) -> (features, next_hidden_state)`.
        self.recurrent_core: nn.Module | None = None

        self.policy_head = nn.Sequential(
            nn.Linear(cfg.trunk_dim, cfg.head_dim),
            nn.LayerNorm(cfg.head_dim),
            nn.SiLU(),
            nn.Linear(cfg.head_dim, cfg.num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(cfg.trunk_dim, cfg.head_dim),
            nn.LayerNorm(cfg.head_dim),
            nn.SiLU(),
            nn.Linear(cfg.head_dim, cfg.num_value_bins),
        )

        centers = torch.linspace(
            cfg.value_symlog_min,
            cfg.value_symlog_max,
            cfg.num_value_bins,
            dtype=torch.float32,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

        self._compiled_encode_trunk: (
            Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None
        ) = None
        self.compile_backend: str | None = None
        self.compiled_trunk_calls: int = 0

        self._init_weights()
        if cfg.use_channels_last:
            self.stem_s1.to(memory_format=torch.channels_last)
            self.stem_s4.to(memory_format=torch.channels_last)
            self.stem_s16.to(memory_format=torch.channels_last)

    @property
    def is_compiled(self) -> bool:
        """Return ``True`` when ``compile_execution_paths`` has compiled the shared trunk."""
        return self._compiled_encode_trunk is not None

    def compile_execution_paths(
        self,
        *,
        backend: str | None = None,
        dynamic: bool | None = None,
    ) -> EgoMultiScaleNet:
        """Compile the shared trunk invoked by ``forward``, ``act``, and ``evaluate_actions``.

        Wrapping ``EgoMultiScaleNet`` directly with ``torch.compile(net)`` only compiles
        ``forward`` (`OptimizedModule.__call__`), leaving rollout (``act``) and PPO learner
        updates (``evaluate_actions``) uncompiled. Compiling ``_encode_trunk_eager`` compiles
        the multi-scale CNN + scalar stem + fusion MLP executed on all three paths while
        preserving clean ``state_dict()`` parameter names and ``torch.Generator`` sampling.
        """
        if not hasattr(torch, "compile"):
            return self
        dev = next(self.parameters()).device
        eff_backend = backend or (
            "inductor" if (dev.type == "cuda" or sys.platform != "darwin") else "aot_eager"
        )
        compile_kwargs: dict[str, Any] = {"backend": eff_backend}
        if dynamic is not None:
            compile_kwargs["dynamic"] = bool(dynamic)
        self._compiled_encode_trunk = torch.compile(  # type: ignore[assignment]
            self._encode_trunk_eager,
            **compile_kwargs,
        )
        self.compile_backend = eff_backend
        return self

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=2.0**0.5)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        final_policy = self.policy_head[-1]
        assert isinstance(final_policy, nn.Linear)
        nn.init.orthogonal_(final_policy.weight, gain=0.01)
        nn.init.zeros_(final_policy.bias)

        final_value = self.value_head[-1]
        assert isinstance(final_value, nn.Linear)
        nn.init.zeros_(final_value.weight)
        nn.init.zeros_(final_value.bias)

        # Zero-initialize optional extra-channel input adapters so warm-starting from a
        # 13-channel checkpoint preserves bit-identical policy logits and values at step 0.
        for stem in (self.stem_s1, self.stem_s4, self.stem_s16):
            if stem.input_adapter is not None:
                nn.init.zeros_(stem.input_adapter.weight)
        if self.scalar_adapter is not None:
            nn.init.zeros_(self.scalar_adapter.weight)

    SCALAR_ADAPTER_KEY: str = "scalar_adapter.weight"

    @property
    def has_scalar_adapter(self) -> bool:
        """Return ``True`` when the scalar stem carries an extra-scalar zero-init adapter."""
        return self.scalar_adapter is not None

    @property
    def has_input_adapter(self) -> bool:
        """Return ``True`` when the stems carry an extra-channel zero-init input adapter."""
        return self.stem_s1.input_adapter is not None

    @staticmethod
    def input_adapter_parameter_keys() -> tuple[str, str, str]:
        """Return ``state_dict`` keys of the three multi-scale extra-channel input adapters."""
        return (
            "stem_s1.input_adapter.weight",
            "stem_s4.input_adapter.weight",
            "stem_s16.input_adapter.weight",
        )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Load ``state_dict``, raising a clear error on unadapted input-channel mismatches."""
        adapter_keys = set(self.input_adapter_parameter_keys())
        src_has_adapter = any(k in state_dict for k in adapter_keys)
        if strict:
            if self.has_input_adapter and not src_has_adapter:
                src_w = state_dict.get("stem_s1.net.0.weight")
                src_ch = (
                    int(src_w.shape[1]) if isinstance(src_w, torch.Tensor) else NUM_RASTER_CHANNELS
                )
                raise CheckpointChannelMismatchError(
                    f"Cannot load {src_ch}-channel checkpoint into {self.cfg.in_channels}-channel "
                    "EgoMultiScaleNet via strict load_state_dict: missing input adapter weights "
                    f"{sorted(adapter_keys)}. Use load_checkpoint_state_dict(..., "
                    "allow_input_adapter=True) or enable obs_warm_start_adapter=True."
                )
            if not self.has_input_adapter and src_has_adapter:
                ext_w = state_dict.get("stem_s1.input_adapter.weight")
                ext_ch = int(ext_w.shape[1]) if isinstance(ext_w, torch.Tensor) else 0
                raise CheckpointChannelMismatchError(
                    f"Cannot load {NUM_RASTER_CHANNELS + ext_ch}-channel adapted checkpoint into "
                    f"{self.cfg.in_channels}-channel EgoMultiScaleNet."
                )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def load_checkpoint_state_dict(
        self,
        state_dict: Mapping[str, Any],
        *,
        allow_input_adapter: bool = False,
    ) -> dict[str, Any]:
        """Load checkpoint weights, optionally zero-initializing extra-channel input adapters.

        Old 13-channel checkpoints may be loaded into a network with ``in_channels > 13`` ONLY
        when ``allow_input_adapter=True``; all other channel/shape mismatches raise a clear
        :class:`CheckpointChannelMismatchError` (both ``ValueError`` and ``RuntimeError``).
        """
        target_sd = self.state_dict()
        sc_key = self.SCALAR_ADAPTER_KEY
        adapted_scalars = False
        if self.has_scalar_adapter and sc_key not in state_dict:
            if not allow_input_adapter:
                raise CheckpointChannelMismatchError(
                    f"Cannot load {self.base_scalar_dim}-scalar checkpoint into "
                    f"{self.cfg.scalar_dim}-scalar EgoMultiScaleNet without explicit "
                    "scalar-adapter warm-start (pass allow_input_adapter=True / "
                    "obs_warm_start_adapter=True)."
                )
            state_dict = {**state_dict, sc_key: torch.zeros_like(target_sd[sc_key])}
            adapted_scalars = True
        elif not self.has_scalar_adapter and sc_key in state_dict:
            raise CheckpointChannelMismatchError(
                f"Cannot load checkpoint with extra-scalar adapter into "
                f"{self.cfg.scalar_dim}-scalar EgoMultiScaleNet."
            )
        adapter_keys = set(self.input_adapter_parameter_keys())
        src_has_adapter = any(k in state_dict for k in adapter_keys)

        if self.has_input_adapter and not src_has_adapter:
            src_w = state_dict.get("stem_s1.net.0.weight")
            src_ch = int(src_w.shape[1]) if isinstance(src_w, torch.Tensor) else NUM_RASTER_CHANNELS
            if not allow_input_adapter:
                raise CheckpointChannelMismatchError(
                    f"Cannot load {src_ch}-channel checkpoint into {self.cfg.in_channels}-channel "
                    "EgoMultiScaleNet without explicit input-adapter warm-start "
                    "(pass allow_input_adapter=True / obs_warm_start_adapter=True)."
                )
            expected_base_keys = set(target_sd.keys()) - adapter_keys
            missing_base = sorted(expected_base_keys - set(state_dict.keys()))
            unexpected = sorted(set(state_dict.keys()) - expected_base_keys)
            if missing_base or unexpected:
                raise CheckpointChannelMismatchError(
                    f"Cannot warm-start {self.cfg.in_channels}-channel EgoMultiScaleNet from "
                    f"checkpoint: missing={missing_base}, unexpected={unexpected}"
                )
            for k in sorted(expected_base_keys):
                got_shape = tuple(state_dict[k].shape)
                exp_shape = tuple(target_sd[k].shape)
                if got_shape != exp_shape:
                    raise CheckpointChannelMismatchError(
                        f"Checkpoint parameter {k!r} shape {got_shape} != expected {exp_shape}"
                    )
            merged_sd: dict[str, Any] = {k: v for k, v in state_dict.items()}
            for k in sorted(adapter_keys):
                merged_sd[k] = torch.zeros_like(target_sd[k])
            super().load_state_dict(merged_sd, strict=True)
            if self.cfg.use_channels_last:
                self.stem_s1.to(memory_format=torch.channels_last)
                self.stem_s4.to(memory_format=torch.channels_last)
                self.stem_s16.to(memory_format=torch.channels_last)
            return {
                "adapted_input_channels": True,
                "source_in_channels": src_ch,
                "target_in_channels": int(self.cfg.in_channels),
                **self._scalar_adapt_info(adapted_scalars),
            }

        if not self.has_input_adapter and src_has_adapter:
            ext_w = state_dict.get("stem_s1.input_adapter.weight")
            ext_ch = int(ext_w.shape[1]) if isinstance(ext_w, torch.Tensor) else 0
            raise CheckpointChannelMismatchError(
                f"Cannot adapt {NUM_RASTER_CHANNELS + ext_ch}-channel checkpoint down to "
                f"{self.cfg.in_channels}-channel EgoMultiScaleNet; input adapter only upgrades "
                f"{NUM_RASTER_CHANNELS}-channel checkpoints into "
                f">{NUM_RASTER_CHANNELS}-channel nets."
            )

        for k, exp_tensor in target_sd.items():
            if k in state_dict and tuple(state_dict[k].shape) != tuple(exp_tensor.shape):
                raise CheckpointChannelMismatchError(
                    f"Checkpoint parameter {k!r} shape {tuple(state_dict[k].shape)} != "
                    f"expected {tuple(exp_tensor.shape)}"
                )
        self.load_state_dict(state_dict, strict=True)
        if self.cfg.use_channels_last:
            self.stem_s1.to(memory_format=torch.channels_last)
            self.stem_s4.to(memory_format=torch.channels_last)
            self.stem_s16.to(memory_format=torch.channels_last)
        return {
            "adapted_input_channels": False,
            "source_in_channels": int(self.cfg.in_channels),
            "target_in_channels": int(self.cfg.in_channels),
            **self._scalar_adapt_info(adapted_scalars),
        }

    def _scalar_adapt_info(self, adapted_scalars: bool) -> dict[str, Any]:
        """Extra ``load_checkpoint_state_dict`` keys, present only on extra-scalar nets."""
        if not self.has_scalar_adapter:
            return {}
        return {
            "adapted_scalars": bool(adapted_scalars),
            "source_scalar_dim": (
                self.base_scalar_dim if adapted_scalars else int(self.cfg.scalar_dim)
            ),
            "target_scalar_dim": int(self.cfg.scalar_dim),
        }

    def parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _autocast_ctx(self, device: torch.device) -> Any:
        if device.type == "cuda" and self.cfg.use_bf16_autocast:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        return nullcontext()

    def _prepare_raster_tensor(
        self,
        x: torch.Tensor,
        *,
        expected_ch: int,
        expected_hw: int,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != expected_ch or x.shape[2:] != (expected_hw, expected_hw):
            raise ValueError(
                f"Expected raster shape (B, {expected_ch}, {expected_hw}, {expected_hw}), "
                f"got {tuple(x.shape)}"
            )
        use_cl = self.cfg.use_channels_last and x.device.type != "mps"
        if x.dtype == torch.uint8:
            if torch.is_autocast_enabled():
                target_dtype = (
                    torch.get_autocast_dtype(x.device.type)
                    if hasattr(torch, "get_autocast_dtype")
                    else torch.get_autocast_gpu_dtype()
                )
            else:
                target_dtype = self.scalar_stem[0].weight.dtype  # type: ignore[union-attr]
            if self.cfg.fast_preprocess:
                mem_fmt = torch.channels_last if use_cl else torch.preserve_format
                out = x.to(dtype=target_dtype, memory_format=mem_fmt)
                out.mul_(1.0 / 255.0)
                return out
            if use_cl and not x.is_contiguous(memory_format=torch.channels_last):
                x = x.contiguous(memory_format=torch.channels_last)
            return x.to(dtype=target_dtype) * (1.0 / 255.0)

        if use_cl and not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        if not torch.is_floating_point(x):
            x = x.float()
        return x

    def _prepare_raster(self, x: torch.Tensor, *, expected_hw: int) -> torch.Tensor:
        return self._prepare_raster_tensor(
            x, expected_ch=self.cfg.in_channels, expected_hw=expected_hw
        )

    def _encode_scale_stem(
        self,
        stem: _ScaleStem64 | _ScaleStem32,
        raster: torch.Tensor,
        *,
        expected_hw: int,
    ) -> torch.Tensor:
        if (
            raster.ndim != 4
            or raster.shape[1] != self.cfg.in_channels
            or raster.shape[2:] != (expected_hw, expected_hw)
        ):
            raise ValueError(
                f"Expected raster shape (B, {self.cfg.in_channels}, {expected_hw}, {expected_hw}), "
                f"got {tuple(raster.shape)}"
            )
        if stem.input_adapter is None:
            return stem(
                self._prepare_raster_tensor(
                    raster, expected_ch=self.cfg.in_channels, expected_hw=expected_hw
                )
            )
        base_ch = stem.base_in_ch
        ext_ch = stem.extra_in_ch
        x_base = self._prepare_raster_tensor(
            raster[:, :base_ch], expected_ch=base_ch, expected_hw=expected_hw
        )
        x_ext = self._prepare_raster_tensor(
            raster[:, base_ch:], expected_ch=ext_ch, expected_hw=expected_hw
        )
        return stem(x_base, x_ext)

    def apply_recurrent_core(
        self,
        features: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
        episode_starts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pass fused features through optional recurrent core (identity when unset)."""
        if self.recurrent_core is None:
            return features, hidden_state
        return self.recurrent_core(features, hidden_state, episode_starts)

    @staticmethod
    def mask_policy_logits(
        raw_logits: torch.Tensor,
        action_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply simulator ``action_mask`` to 10-action logits in float32.

        Returns ``(masked_logits, safe_mask)`` where ``safe_mask`` guarantees at least
        normal steering actions ``0..4`` remain legal if a degenerate all-False row is given.
        """
        logits_f32 = raw_logits.float()
        if action_mask is None:
            safe_mask = torch.ones_like(logits_f32, dtype=torch.bool)
            return logits_f32, safe_mask

        if action_mask.shape != logits_f32.shape:
            raise ValueError(
                f"action_mask shape {tuple(action_mask.shape)} != "
                f"logits shape {tuple(logits_f32.shape)}"
            )
        mask_bool = action_mask.to(dtype=torch.bool)
        has_any = mask_bool.any(dim=-1, keepdim=True)
        fallback = torch.zeros_like(mask_bool)
        fallback[..., :NUM_TURN_LEVELS] = True
        safe_mask = torch.where(has_any, mask_bool, fallback)
        return logits_f32.masked_fill(~safe_mask, MASK_FILL_VALUE), safe_mask

    def validate_obs_layout(self, layout: ObsLayout) -> None:
        """Raise ``ValueError`` if ``layout`` does not match this network's input stems/heads."""
        if layout.raster_sizes != self.STEM_RASTER_SIZES:
            raise ValueError(
                f"Observation raster sizes {layout.raster_sizes} from GameV3Config do not match "
                f"EgoMultiScaleNet stem input sizes {self.STEM_RASTER_SIZES}"
            )
        if layout.channels != self.cfg.in_channels:
            raise ValueError(
                f"Observation channel count {layout.channels} != "
                f"EgoMultiScaleNet in_channels {self.cfg.in_channels}"
            )
        if layout.scalar_dim != self.cfg.scalar_dim:
            raise ValueError(
                f"Observation scalar_dim {layout.scalar_dim} != "
                f"EgoMultiScaleNet scalar_dim {self.cfg.scalar_dim}"
            )
        if layout.num_actions != self.cfg.num_actions:
            raise ValueError(
                f"Observation num_actions {layout.num_actions} != "
                f"EgoMultiScaleNet num_actions {self.cfg.num_actions}"
            )

    def _encode_trunk_eager(
        self,
        raster_s1: torch.Tensor,
        raster_s4: torch.Tensor,
        raster_s16: torch.Tensor,
        scalars: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
        episode_starts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Eager implementation of multi-scale raster + scalar trunk encoding."""
        s1_hw, s4_hw, s16_hw = self.STEM_RASTER_SIZES
        f1 = (
            self._encode_scale_stem(self.stem_s1, raster_s1, expected_hw=s1_hw)
            .contiguous()
            .flatten(1)
        )
        f4 = (
            self._encode_scale_stem(self.stem_s4, raster_s4, expected_hw=s4_hw)
            .contiguous()
            .flatten(1)
        )
        f16 = (
            self._encode_scale_stem(self.stem_s16, raster_s16, expected_hw=s16_hw)
            .contiguous()
            .flatten(1)
        )
        if self.scalar_adapter is None:
            fs = self.scalar_stem(scalars.to(dtype=f1.dtype))
        else:
            sc = scalars.to(dtype=f1.dtype)
            base = self.base_scalar_dim
            h_sc = self.scalar_stem[0](sc[:, :base].contiguous()) + self.scalar_adapter(
                sc[:, base:].contiguous()
            )
            fs = self.scalar_stem[1:](h_sc)

        fused = self.fusion(torch.cat((f1, f4, f16, fs), dim=-1))
        return self.apply_recurrent_core(
            fused,
            hidden_state=hidden_state,
            episode_starts=episode_starts,
        )

    def encode_trunk(
        self,
        raster_s1: torch.Tensor,
        raster_s4: torch.Tensor,
        raster_s16: torch.Tensor,
        scalars: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
        episode_starts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode 3 multi-scale uint8/float rasters + 8 scalars into fused trunk features."""
        if self._compiled_encode_trunk is not None:
            self.compiled_trunk_calls += 1
            return self._compiled_encode_trunk(
                raster_s1,
                raster_s4,
                raster_s16,
                scalars,
                hidden_state=hidden_state,
                episode_starts=episode_starts,
            )
        return self._encode_trunk_eager(
            raster_s1,
            raster_s4,
            raster_s16,
            scalars,
            hidden_state=hidden_state,
            episode_starts=episode_starts,
        )

    def forward(
        self,
        raster_s1: torch.Tensor,
        raster_s4: torch.Tensor,
        raster_s16: torch.Tensor,
        scalars: torch.Tensor,
        *,
        action_mask: torch.Tensor | None = None,
        hidden_state: torch.Tensor | None = None,
        episode_starts: torch.Tensor | None = None,
    ) -> PolicyForwardOutput:
        """Run multi-scale trunk (under autocast) and policy/value heads (in float32)."""
        dev = raster_s1.device
        with self._autocast_ctx(dev):
            trunk, next_hidden = self.encode_trunk(
                raster_s1,
                raster_s4,
                raster_s16,
                scalars,
                hidden_state=hidden_state,
                episode_starts=episode_starts,
            )

        fp32_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=False)
            if dev.type == "cuda"
            else nullcontext()
        )
        with fp32_ctx:
            trunk_f32 = trunk.float()
            raw_policy_logits = self.policy_head(trunk_f32)
            policy_logits, _ = self.mask_policy_logits(raw_policy_logits, action_mask)
            value_logits = self.value_head(trunk_f32).float()
            value = symlog_two_hot_value(value_logits, self.bin_centers)

        return PolicyForwardOutput(
            policy_logits=policy_logits,
            value_logits=value_logits,
            value=value,
            next_hidden=next_hidden,
        )

    @torch.no_grad()
    def act(
        self,
        raster_s1: torch.Tensor,
        raster_s4: torch.Tensor,
        raster_s16: torch.Tensor,
        scalars: torch.Tensor,
        *,
        action_mask: torch.Tensor,
        greedy: bool = False,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        hidden_state: torch.Tensor | None = None,
        episode_starts: torch.Tensor | None = None,
        compute_values: bool = True,
    ) -> ActOutput:
        """Sample or select greedy legal actions with exact zero probability on masked boost."""
        if (
            isinstance(temperature, bool)
            or not math.isfinite(float(temperature))
            or float(temperature) < 0.0
        ):
            raise ValueError(f"temperature must be finite and >= 0.0, got {temperature!r}")
        eff_temp = float(temperature)
        eff_greedy = bool(greedy) or eff_temp == 0.0

        dev = raster_s1.device
        with self._autocast_ctx(dev):
            trunk, next_hidden = self.encode_trunk(
                raster_s1,
                raster_s4,
                raster_s16,
                scalars,
                hidden_state=hidden_state,
                episode_starts=episode_starts,
            )

        fp32_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=False)
            if dev.type == "cuda"
            else nullcontext()
        )
        with fp32_ctx:
            trunk_f32 = trunk.float()
            raw_logits = self.policy_head(trunk_f32)
            masked_logits, safe_mask = self.mask_policy_logits(raw_logits, action_mask)
            if eff_greedy or eff_temp == 1.0:
                log_probs_all = F.log_softmax(masked_logits, dim=-1)
                probs = F.softmax(masked_logits, dim=-1).masked_fill(~safe_mask, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            else:
                shifted_logits = masked_logits - masked_logits.amax(dim=-1, keepdim=True)
                scaled_logits = (shifted_logits / eff_temp).masked_fill(~safe_mask, MASK_FILL_VALUE)
                log_probs_all = F.log_softmax(scaled_logits, dim=-1)
                probs = F.softmax(scaled_logits, dim=-1).masked_fill(~safe_mask, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            if eff_greedy:
                actions = masked_logits.argmax(dim=-1)
            elif generator is not None and generator.device.type == "cpu" and dev.type != "cpu":
                actions_cpu = torch.multinomial(
                    probs.detach().cpu(), num_samples=1, generator=generator
                )
                actions = actions_cpu.squeeze(-1).to(device=dev, dtype=torch.long)
            else:
                actions = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

            chosen_log_probs = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            if compute_values:
                value_logits = self.value_head(trunk_f32).float()
                values = symlog_two_hot_value(value_logits, self.bin_centers)
            else:
                values = chosen_log_probs.new_zeros(chosen_log_probs.shape)

        return ActOutput(
            actions=actions,
            log_probs=chosen_log_probs,
            values=values,
            next_hidden=next_hidden,
        )

    def evaluate_actions(
        self,
        raster_s1: torch.Tensor,
        raster_s4: torch.Tensor,
        raster_s16: torch.Tensor,
        scalars: torch.Tensor,
        actions: torch.Tensor,
        *,
        action_mask: torch.Tensor,
        compute_values: bool = True,
    ) -> EvalActionsOutput:
        """Evaluate ``actions`` under current policy/value heads for PPO minibatch updates."""
        dev = raster_s1.device
        with self._autocast_ctx(dev):
            trunk, _ = self.encode_trunk(raster_s1, raster_s4, raster_s16, scalars)

        fp32_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=False)
            if dev.type == "cuda"
            else nullcontext()
        )
        with fp32_ctx:
            trunk_f32 = trunk.float()
            raw_logits = self.policy_head(trunk_f32)
            masked_logits, safe_mask = self.mask_policy_logits(raw_logits, action_mask)
            log_probs_all = F.log_softmax(masked_logits, dim=-1)
            probs = (
                log_probs_all.exp()
                if self.cfg.fast_preprocess
                else F.softmax(masked_logits, dim=-1)
            )
            act_long = actions.to(dtype=torch.long)
            chosen_log_probs = log_probs_all.gather(-1, act_long.unsqueeze(-1)).squeeze(-1)
            entropy_terms = (probs * log_probs_all).masked_fill(~safe_mask, 0.0)
            entropy = -entropy_terms.sum(dim=-1)
            value_logits = self.value_head(trunk_f32).float()
            values = (
                symlog_two_hot_value(value_logits, self.bin_centers)
                if compute_values
                else value_logits[:, 0]
            )

        return EvalActionsOutput(
            log_probs=chosen_log_probs,
            entropy=entropy,
            values=values,
            value_logits=value_logits,
        )


def build_ego_multiscale_net(
    size: NetSize = "S",
    *,
    in_channels: int = NUM_RASTER_CHANNELS,
    scalar_dim: int = NUM_SCALAR_FEATURES,
    use_channels_last: bool = True,
    use_bf16_autocast: bool = True,
    fast_preprocess: bool = True,
) -> EgoMultiScaleNet:
    """Convenience constructor for ``EgoMultiScaleNet`` (`S`, `M` or `L`)."""
    net_cfg = EgoMultiScaleNetConfig.from_size(
        size,
        in_channels=in_channels,
        scalar_dim=scalar_dim,
        use_channels_last=use_channels_last,
        use_bf16_autocast=use_bf16_autocast,
        fast_preprocess=fast_preprocess,
    )
    return EgoMultiScaleNet(net_cfg)


_WIDEN_EQUAL_FIELDS: tuple[str, ...] = (
    "scalar_dim",
    "num_actions",
    "s1_c1",
    "s1_c2",
    "s32_c1",
    "stage8_ch",
    "scalar_embed_dim",
    "head_dim",
    "num_value_bins",
    "value_symlog_min",
    "value_symlog_max",
)


def _check_widenable(src_cfg: EgoMultiScaleNetConfig, dst_cfg: EgoMultiScaleNetConfig) -> None:
    """Raise ``ValueError`` unless ``dst_cfg`` is an exact function-preserving widening target."""
    for name in _WIDEN_EQUAL_FIELDS:
        if getattr(src_cfg, name) != getattr(dst_cfg, name):
            raise ValueError(
                f"Cannot widen {src_cfg.size} -> {dst_cfg.size}: {name} differs "
                f"({getattr(src_cfg, name)!r} vs {getattr(dst_cfg, name)!r})"
            )
    src_out_g = (
        _group_count(src_cfg.stem_out_ch)
        if src_cfg.stem_out_groups is None
        else int(src_cfg.stem_out_groups)
    )
    dst_out_g = (
        _group_count(dst_cfg.stem_out_ch)
        if dst_cfg.stem_out_groups is None
        else int(dst_cfg.stem_out_groups)
    )
    if (
        dst_cfg.stem_out_ch < src_cfg.stem_out_ch
        or src_cfg.stem_out_ch * dst_out_g != dst_cfg.stem_out_ch * src_out_g
    ):
        raise ValueError(
            f"Cannot widen {src_cfg.size} -> {dst_cfg.size}: stem output GroupNorm group size "
            f"must match ({src_cfg.stem_out_ch}/{src_out_g} vs {dst_cfg.stem_out_ch}/{dst_out_g})"
        )
    if (
        dst_cfg.trunk_dim < src_cfg.trunk_dim
        or src_cfg.trunk_dim * dst_cfg.trunk_norm_groups
        != dst_cfg.trunk_dim * src_cfg.trunk_norm_groups
    ):
        raise ValueError(
            f"Cannot widen {src_cfg.size} -> {dst_cfg.size}: trunk LayerNorm group size must "
            f"match ({src_cfg.trunk_dim}/{src_cfg.trunk_norm_groups} vs "
            f"{dst_cfg.trunk_dim}/{dst_cfg.trunk_norm_groups})"
        )
    if dst_cfg.trunk_blocks < src_cfg.trunk_blocks:
        raise ValueError(
            f"Cannot widen {src_cfg.size} -> {dst_cfg.size}: trunk_blocks "
            f"{dst_cfg.trunk_blocks} < {src_cfg.trunk_blocks}"
        )


def widen_state_dict(
    src_state_dict: Mapping[str, torch.Tensor],
    *,
    src_size: NetSize,
    dst_net: EgoMultiScaleNet,
) -> dict[str, torch.Tensor]:
    """Grow a smaller-preset checkpoint into ``dst_net`` with identical logits and value.

    ``dst_net``'s current (fresh) weights supply every new unit's incoming weights. Parent
    weights go into the leading slices; weights from new units into parent units are zeroed
    (so parent units never read new units); residual blocks beyond the parent's get a zero
    ``fc2`` and start as identity. Exactness under normalization relies on equal group sizes:
    stem-output GroupNorm groups and trunk ``GroupedLayerNorm`` groups of ``dst_net`` each match
    one parent group, so parent channels keep their statistics. Extra-channel input adapters
    absent from the parent are omitted (``load_checkpoint_state_dict(...,
    allow_input_adapter=True)`` zero-fills them).

    Args:
        src_state_dict: Parent ``model_state_dict`` (fp32 or bf16).
        src_size: Parent net preset (e.g. ``"M"``).
        dst_net: Freshly initialized larger net (e.g. ``L``).

    Returns:
        A state dict for ``dst_net.load_checkpoint_state_dict``.

    Raises:
        ValueError: The presets are not an exact widening pair or keys do not line up.
    """
    src_in_ch = int(src_state_dict["stem_s1.net.0.weight"].shape[1])
    adapter_w = src_state_dict.get("stem_s1.input_adapter.weight")
    if isinstance(adapter_w, torch.Tensor):
        src_in_ch += int(adapter_w.shape[1])
    src_cfg = EgoMultiScaleNetConfig.from_size(src_size, in_channels=src_in_ch)
    dst_cfg = dst_net.cfg
    _check_widenable(src_cfg, dst_cfg)

    d_s = int(src_cfg.trunk_dim)
    seg_s = int(src_cfg.stem_out_ch) * 16
    seg_d = int(dst_cfg.stem_out_ch) * 16
    adapter_keys = set(EgoMultiScaleNet.input_adapter_parameter_keys())
    first_new_block = 3 + int(src_cfg.trunk_blocks)
    out: dict[str, torch.Tensor] = {}
    used: set[str] = set()
    with torch.no_grad():
        for key, dst_param in dst_net.state_dict().items():
            dst_t = dst_param.detach().clone()
            if key in adapter_keys and key not in src_state_dict:
                continue
            if key not in src_state_dict:
                parts = key.split(".")
                if not (parts[0] == "fusion" and int(parts[1]) >= first_new_block):
                    raise ValueError(f"Parent checkpoint is missing {key!r}")
                if parts[2] == "fc2":
                    dst_t.zero_()
                out[key] = dst_t
                continue
            used.add(key)
            src_t = src_state_dict[key].detach().to(device=dst_t.device, dtype=dst_t.dtype)
            if key == "fusion.0.weight":
                dst_t[:d_s, :] = 0.0
                for seg in range(3):
                    dst_t[:d_s, seg * seg_d : seg * seg_d + seg_s] = src_t[
                        :, seg * seg_s : (seg + 1) * seg_s
                    ]
                dst_t[:d_s, 3 * seg_d :] = src_t[:, 3 * seg_s :]
            elif tuple(src_t.shape) == tuple(dst_t.shape):
                dst_t.copy_(src_t)
            elif src_t.ndim == 1:
                dst_t[: src_t.shape[0]] = src_t
            elif src_t.ndim == 2:
                o_s, i_s = int(src_t.shape[0]), int(src_t.shape[1])
                dst_t[:o_s, :] = 0.0
                dst_t[:o_s, :i_s] = src_t
            elif src_t.ndim == 4 and tuple(src_t.shape[1:]) == tuple(dst_t.shape[1:]):
                dst_t[: src_t.shape[0]] = src_t
            else:
                raise ValueError(
                    f"Cannot widen {key!r} from {tuple(src_t.shape)} to {tuple(dst_t.shape)}"
                )
            out[key] = dst_t
    unused = sorted(set(src_state_dict.keys()) - used)
    if unused:
        raise ValueError(f"Parent checkpoint keys not present in {dst_cfg.size}: {unused}")
    return out
