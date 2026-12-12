"""Mixed-seat opponent league (frozen historical pool + scripted bots + PFSP) for Game V3.1 PPO.

Runtime & synchronization profile:
  - ``league_reassign_mode="periodic"`` runs with zero per-tick host synchronizations during
    rollouts. ``league_historical_per_world=False`` (default) preserves per-seat historical pool
    sampling; ``league_historical_per_world=True`` assigns one historical pool member per world on
    ``resample_worlds`` for contiguous forward slices and unconfounded co-world learner PFSP rates.
  - ``league_reassign_mode="respawn"`` updates seat RNG draws and scripted bot masks on device
    without ``_rebuild_device_caches()`` calls. When ``len(pool) > 1``,
    ``_refresh_respawn_hist_groups_if_needed`` performs one compact ``(2 + P)``-int64
    ``.cpu().tolist()`` header transfer per tick after respawn checks so eager ``model.act`` only
    dispatches active pool members, and with mixed historical ``ObsConfig`` layouts (`13`-ch +
    `15`-ch) reuses per-layout ``LearnerIndex`` / ``ObservationBatch`` buffers unless a respawning
    seat switches between distinct ``ObsConfig`` layouts.
  - Respawn-mode parity scope: device-side respawn matches CPU mask reassignment bit-for-bit on
    CPU/CUDA (`float64` CDF) with a single ``ObsConfig`` and uncompiled ``fp32`` actors; MPS uses a
    ``float32`` CDF, mixed ``ObsConfig`` pools order ``opp_gen`` draws by
    ``(obs_config, member_id)``, and ``bf16`` / ``torch.compile`` may reorder floating-point
    reductions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.game_v3.obs import (
    NUM_RASTER_CHANNELS_WITH_TTV,
    NUM_SCALAR_FEATURES,
    LearnerIndex,
    ObsConfig,
    ObservationBatch,
    allocate_obs_batch,
    build_obs,
)
from research.game_v3.rng import rng_u63_np, rng_u63_torch
from research.game_v3.sim import GameV3Sim, StepInfo
from research.v3_ppo.config import (
    DEFAULT_OBS_LAYOUT,
    VALID_NET_SIZES,
    LeaguePoolEviction,
    LeagueReassignMode,
    LeagueSamplingMode,
    NetSize,
    ObsLayout,
    OpponentPolicy,
    V3PPOConfig,
    default_actor_chunk_learners,
    game_config_dict_without_world_size,
    obs_layout_from_game_config,
    obs_layout_from_ppo_config,
)
from research.v3_ppo.eval import preserve_rng_state
from research.v3_ppo.net import EgoMultiScaleNet, EgoMultiScaleNetConfig
from research.v3_ppo.scripted_opponents import scripted_multi_opponent_actions

LEAGUE_SEAT_STREAM_ID: int = 7101
LEAGUE_RESERVOIR_STREAM_ID: int = 7102
LEAGUE_SAMPLE_STREAM_ID: int = 7103
LEAGUE_ACT_GEN_SALT: int = 7104
PFSP_EMA_ALPHA: float = 0.15
# Net control-window mass rate scale (mass/acted-tick): 0.10 mass/tick = 100 mass/1k ticks = 1 logit
PFSP_RATE_SCALE: float = 0.10


def _pfsp_learner_win_share(learner_rate: float, member_rate: float) -> float:
    """Map control-window net mass rate gap ``learner_rate - member_rate`` into ``(0, 1)``."""
    logit = float(np.clip((learner_rate - member_rate) / PFSP_RATE_SCALE, -20.0, 20.0))
    return float(1.0 / (1.0 + math.exp(-logit)))


def _initial_seat_anchors(sim: GameV3Sim, index: LearnerIndex) -> torch.Tensor:
    """Initialize control-window anchor lengths from ``sim.length`` (or ``start_length``)."""
    start_l = float(sim.cfg.start_length)
    cur_l = sim.length[index.env_idx, index.slot_idx].to(torch.float32)
    cur_alive = sim.alive[index.env_idx, index.slot_idx]
    return torch.where(cur_alive, cur_l, torch.full_like(cur_l, start_l))


@dataclass(frozen=True)
class LeagueSeatLayout:
    """Disjoint per-world boolean masks partitioning ``(E, N)`` into learner/historical/scripted."""

    learner_mask: torch.Tensor
    historical_mask: torch.Tensor
    scripted_mask: torch.Tensor
    learner_slots: int
    historical_slots: int
    scripted_slots: int


def build_league_seat_layout(
    *,
    seed: int,
    num_envs: int,
    num_snakes: int,
    learner_slots: int,
    historical_slots: int,
    scripted_slots: int,
    device: torch.device,
) -> LeagueSeatLayout:
    """Deterministically partition ``(E, N)`` seats per world using SplitMix64 permutations."""
    e_cnt = int(num_envs)
    n_cnt = int(num_snakes)
    k_cnt = int(learner_slots)
    h_cnt = int(historical_slots)
    s_cnt = int(scripted_slots)
    if k_cnt < 1 or h_cnt < 0 or s_cnt < 0 or (k_cnt + h_cnt + s_cnt) != n_cnt:
        raise ValueError(
            f"Invalid league seat counts: learner={k_cnt}, historical={h_cnt}, "
            f"scripted={s_cnt} must sum to num_snakes={n_cnt} with learner >= 1"
        )

    learner_np = np.zeros((e_cnt, n_cnt), dtype=bool)
    hist_np = np.zeros((e_cnt, n_cnt), dtype=bool)
    script_np = np.zeros((e_cnt, n_cnt), dtype=bool)
    slots = np.arange(n_cnt, dtype=np.int64)
    for env_i in range(e_cnt):
        draws = rng_u63_np(int(seed), LEAGUE_SEAT_STREAM_ID, env_i, slots)
        perm = np.argsort(draws, kind="mergesort")
        learner_np[env_i, perm[:k_cnt]] = True
        if h_cnt > 0:
            hist_np[env_i, perm[k_cnt : k_cnt + h_cnt]] = True
        if s_cnt > 0:
            script_np[env_i, perm[k_cnt + h_cnt :]] = True

    return LeagueSeatLayout(
        learner_mask=torch.as_tensor(learner_np, dtype=torch.bool, device=device),
        historical_mask=torch.as_tensor(hist_np, dtype=torch.bool, device=device),
        scripted_mask=torch.as_tensor(script_np, dtype=torch.bool, device=device),
        learner_slots=k_cnt,
        historical_slots=h_cnt,
        scripted_slots=s_cnt,
    )


@dataclass
class HistoricalPoolMember:
    """Frozen neural opponent policy in the historical pool plus control-window PFSP stats."""

    member_id: int
    label: str
    origin: str  # "staged" | "self_snapshot"
    net_size: NetSize
    actor_chunk_learners: int
    source_sha256: str
    updates_completed: int
    model: EgoMultiScaleNet
    obs_layout: ObsLayout = DEFAULT_OBS_LAYOUT
    win_rate_ema: float = 0.5
    rollouts_observed: int = 0
    seat_ticks: int = 0
    member_net_mass: float = 0.0
    member_mass_gained: float = 0.0
    member_mass_lost: float = 0.0
    learner_net_mass: float = 0.0
    member_kills: int = 0
    member_deaths: int = 0

    def summary_dict(self, *, sample_prob: float) -> dict[str, Any]:
        """Return compact JSON-serializable telemetry dictionary for logs and result summaries."""
        if self.seat_ticks > 0:
            inv_ticks = 1.0 / float(self.seat_ticks)
            m_rate = float(self.member_net_mass) * inv_ticks
            l_rate = float(self.learner_net_mass) * inv_ticks
            cum_win_share = _pfsp_learner_win_share(l_rate, m_rate)
            net_per_1k = 1000.0 * m_rate
        else:
            cum_win_share = 0.5
            net_per_1k = 0.0
        return {
            "member_id": int(self.member_id),
            "label": str(self.label),
            "origin": str(self.origin),
            "net_size": str(self.net_size),
            "updates_completed": int(self.updates_completed),
            "source_sha256": str(self.source_sha256[:16]),
            "sample_prob": round(float(sample_prob), 4),
            "learner_win_ema": round(float(self.win_rate_ema), 4),
            "cum_learner_win_share": round(float(cum_win_share), 4),
            "net_mass": round(float(self.member_net_mass), 2),
            "mass_gained": round(float(self.member_mass_gained), 2),
            "mass_lost": round(float(self.member_mass_lost), 2),
            "net_mass_per_1k": round(float(net_per_1k), 2),
            "rollouts": int(self.rollouts_observed),
            "seat_ticks": int(self.seat_ticks),
            "kills": int(self.member_kills),
            "deaths": int(self.member_deaths),
        }


@dataclass
class _HistObsGroup:
    """Active historical ``ObsConfig`` batch and its per-member sub-slices."""

    obs_config: ObsConfig
    learner_index: LearnerIndex
    obs_batch: ObservationBatch
    members: list[tuple[int, torch.Tensor, tuple[int, int] | None]]
    hist_flat_rows: torch.Tensor | None


def _freeze_model(model: EgoMultiScaleNet) -> EgoMultiScaleNet:
    """Place ``model`` permanently in ``eval()`` mode with gradients disabled."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _clone_actor_model(
    src_model: EgoMultiScaleNet,
    *,
    cfg: V3PPOConfig,
    device: torch.device,
) -> tuple[EgoMultiScaleNet, str]:
    """Clone actor weights from ``src_model`` into a fresh frozen ``EgoMultiScaleNet``."""
    with preserve_rng_state():
        net_cfg = EgoMultiScaleNetConfig.from_size(
            cfg.net_size,
            in_channels=src_model.cfg.in_channels,
            scalar_dim=src_model.cfg.scalar_dim,
            use_channels_last=bool(cfg.use_channels_last),
            use_bf16_autocast=(bool(cfg.amp) and device.type == "cuda"),
            fast_preprocess=bool(cfg.fast_learner_ops),
        )
        cloned = EgoMultiScaleNet(net_cfg).to(device)
    src_sd = src_model.state_dict()
    cloned_sd = cloned.state_dict()
    hasher = hashlib.sha256()
    with torch.no_grad():
        for key in cloned_sd.keys():
            tensor_src = src_sd[key].detach()
            cloned_sd[key].copy_(tensor_src)
            if not key.startswith("value_head."):
                hasher.update(key.encode("utf-8"))
                hasher.update(
                    tensor_src.to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
                )
    cloned.load_state_dict(cloned_sd, strict=True)
    _freeze_model(cloned)
    if bool(cfg.compile_model) and hasattr(torch, "compile"):
        cloned.compile_execution_paths(dynamic=True)
    return cloned, hasher.hexdigest()


def _extract_actor_cpu_state_dict(
    model: EgoMultiScaleNet,
    *,
    compact_bf16: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract CPU actor-only tensors (excluding ``value_head.*``), optionally in ``bfloat16``."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.startswith("value_head."):
            continue
        if compact_bf16 and v.is_floating_point():
            out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().clone()
        else:
            out[k] = v.detach().cpu().clone()
    return out


def _infer_actor_in_channels(actor_sd: Mapping[str, torch.Tensor], fallback: int) -> int:
    """Infer raster input channel count from ``stem_s1`` weights in ``actor_sd``."""
    base_w = actor_sd.get("stem_s1.net.0.weight")
    if not isinstance(base_w, torch.Tensor) or base_w.ndim != 4:
        return int(fallback)
    ch = int(base_w.shape[1])
    adap_w = actor_sd.get("stem_s1.input_adapter.weight")
    if isinstance(adap_w, torch.Tensor) and adap_w.ndim == 4:
        ch += int(adap_w.shape[1])
    return ch


def _build_frozen_actor_from_cpu_state(
    actor_sd: Mapping[str, torch.Tensor],
    *,
    net_size: NetSize,
    cfg: V3PPOConfig,
    device: torch.device,
) -> EgoMultiScaleNet:
    """Reconstruct a frozen ``EgoMultiScaleNet`` from an ``fp32`` or ``bf16`` actor state dict."""
    in_ch = _infer_actor_in_channels(actor_sd, obs_layout_from_ppo_config(cfg).channels)
    sc_adap_w = actor_sd.get(EgoMultiScaleNet.SCALAR_ADAPTER_KEY)
    sc_dim = NUM_SCALAR_FEATURES + (
        int(sc_adap_w.shape[1])
        if isinstance(sc_adap_w, torch.Tensor) and sc_adap_w.ndim == 2
        else 0
    )
    with preserve_rng_state():
        net_cfg = EgoMultiScaleNetConfig.from_size(
            net_size,
            in_channels=in_ch,
            scalar_dim=sc_dim,
            use_channels_last=bool(cfg.use_channels_last),
            use_bf16_autocast=(bool(cfg.amp) and device.type == "cuda"),
            fast_preprocess=bool(cfg.fast_learner_ops),
        )
        model = EgoMultiScaleNet(net_cfg).to(device)
    full_sd = model.state_dict()
    with torch.no_grad():
        for key, tensor_val in actor_sd.items():
            if key in full_sd:
                full_sd[key].copy_(tensor_val.to(device=device, dtype=full_sd[key].dtype))
    model.load_state_dict(full_sd, strict=True)
    _freeze_model(model)
    if bool(cfg.compile_model) and hasattr(torch, "compile"):
        model.compile_execution_paths(dynamic=True)
    return model


def load_historical_pool_members(
    *,
    cfg: V3PPOConfig,
    obs_layout: ObsLayout,
    device: torch.device,
    bundle_path: Path | None = None,
    expected_bundle_sha256: str | None = None,
    expected_entries: Sequence[Mapping[str, Any]] | None = None,
    checkpoint_paths: Sequence[Path | str] | None = None,
    labels: Sequence[str] | None = None,
) -> list[HistoricalPoolMember]:
    """Load and validate frozen historical pool policies from a staged bundle or ``.pt`` paths."""
    if bundle_path is None and not checkpoint_paths:
        return []

    # Lazy import avoids circular import between `arena_eval` and `trainer`.
    from research.v3_ppo.arena_eval import (
        load_eval_policy,
        load_eval_policy_bundle,
        resolve_unique_labels,
    )

    loaded_policies = []
    if bundle_path is not None:
        eff_labels: list[str | None] | None = None
        if expected_entries is not None:
            eff_labels = [
                str(e["label"]) if e.get("label") is not None else None for e in expected_entries
            ]
        elif labels is not None:
            eff_labels = [str(lbl) for lbl in labels]
        loaded_policies.extend(
            load_eval_policy_bundle(
                bundle_path,
                device=device,
                labels=eff_labels,
                expected_bundle_sha256=expected_bundle_sha256,
                expected_policies=expected_entries,
                amp=bool(cfg.amp),
                use_channels_last=bool(cfg.use_channels_last),
                fast_learner_ops=bool(cfg.fast_learner_ops),
                compile_model=False,
            )
        )

    if checkpoint_paths:
        resolved_paths = [Path(p).resolve() for p in checkpoint_paths]
        resolved_labels = resolve_unique_labels(resolved_paths, labels)
        for p_path, p_lbl in zip(resolved_paths, resolved_labels):
            loaded_policies.append(
                load_eval_policy(
                    p_path,
                    device=device,
                    label=p_lbl,
                    amp=bool(cfg.amp),
                    use_channels_last=bool(cfg.use_channels_last),
                    fast_learner_ops=bool(cfg.fast_learner_ops),
                    compile_model=False,
                )
            )

    # World size (arena radius, snakes per world) may differ: it does not change the
    # observation layout, which is checked separately below.
    expected_game_dict = game_config_dict_without_world_size(cfg.game_config)
    members: list[HistoricalPoolMember] = []
    for idx, pol in enumerate(loaded_policies):
        pol_game_dict = game_config_dict_without_world_size(pol.ckpt_config.game_config)
        if pol_game_dict != expected_game_dict:
            raise ValueError(
                f"Historical pool policy {pol.label!r} ({pol.source_checkpoint_path}) "
                f"game_config does not match current trainer game_config"
            )
        if pol.obs_layout.geometry_key() != obs_layout.geometry_key():
            raise ValueError(
                f"Historical pool policy {pol.label!r} obs_layout {pol.obs_layout.to_dict()} "
                f"geometry does not match trainer obs_layout {obs_layout.to_dict()}"
            )
        _freeze_model(pol.model)
        if bool(cfg.compile_model) and hasattr(torch, "compile"):
            pol.model.compile_execution_paths(dynamic=True)
        members.append(
            HistoricalPoolMember(
                member_id=idx,
                label=pol.label,
                origin="staged",
                net_size=pol.net_size,
                actor_chunk_learners=int(pol.actor_chunk_learners),
                source_sha256=str(pol.source_checkpoint_sha256),
                updates_completed=int(pol.updates_completed),
                model=pol.model,
                obs_layout=pol.obs_layout,
            )
        )
    return members


class LeagueManager:
    """Manages non-learner opponent seats, frozen historical pool, PFSP sampling, and stats."""

    def __init__(
        self,
        *,
        cfg: V3PPOConfig,
        sim: GameV3Sim,
        seat_layout: LeagueSeatLayout,
        obs_layout: ObsLayout | None = None,
        initial_members: Sequence[HistoricalPoolMember] = (),
    ) -> None:
        self.cfg = cfg
        self._sim_ref: GameV3Sim = sim
        self.device = sim.device
        self.seed = int(cfg.seed)
        self.num_envs = int(sim.E)
        self.num_snakes = int(sim.N)
        self.seat_layout = seat_layout
        self.obs_layout = (
            obs_layout if obs_layout is not None else obs_layout_from_ppo_config(cfg)
        )
        self.historical_slots = int(seat_layout.historical_slots)
        self.scripted_slots = int(seat_layout.scripted_slots)
        self.scripted_opponents: tuple[OpponentPolicy, ...] = cfg.resolved_league_scripted_opponents
        self.sampling_mode: LeagueSamplingMode = cfg.league_sampling
        self.pfsp_power: float = float(cfg.league_pfsp_power)
        self.max_pool_size: int = int(cfg.league_max_pool_size)
        self.eviction_mode: LeaguePoolEviction = cfg.league_pool_eviction
        self.reassign_mode: LeagueReassignMode = cfg.league_reassign_mode
        self.historical_per_world: bool = bool(cfg.league_historical_per_world)
        self.self_snapshot_every_updates: int = int(cfg.league_self_snapshot_every_updates)
        self.resample_every_updates: int = int(cfg.league_resample_every_updates)

        if len(initial_members) > self.max_pool_size:
            raise ValueError(
                f"Initial historical pool size ({len(initial_members)}) exceeds "
                f"league_max_pool_size ({self.max_pool_size})"
            )
        self._initial_staged_members: tuple[HistoricalPoolMember, ...] = tuple(initial_members)
        self.pool: list[HistoricalPoolMember] = list(initial_members)
        self._next_member_id: int = len(self.pool)
        self.stream_seen_count: int = len(self.pool)
        self._seeded_fallback_placeholder: bool = False
        self.resample_counter: int = 0

        self.opp_gen = torch.Generator(device=self.device)
        self.opp_gen.manual_seed(int(self.seed) + LEAGUE_ACT_GEN_SALT)

        self._learner_index = LearnerIndex(sim, seat_layout.learner_mask)
        self._learner_anchor_len: torch.Tensor = _initial_seat_anchors(sim, self._learner_index)

        self._seed_dev = torch.tensor(self.seed, dtype=torch.int64, device=self.device)
        self.hist_index: LearnerIndex | None = None
        self._hist_obs: ObservationBatch | None = None
        self._hist_anchor_len: torch.Tensor | None = None
        self._hist_actions_buf: torch.Tensor | None = None
        if self.historical_slots > 0:
            self.hist_index = LearnerIndex(sim, seat_layout.historical_mask)
            self._hist_obs = allocate_obs_batch(
                sim, self.hist_index, obs_config=self.obs_layout.obs_config
            )
            self._hist_anchor_len = _initial_seat_anchors(sim, self.hist_index)
            self._hist_actions_buf = torch.empty(
                (self.hist_index.count,), dtype=torch.long, device=self.device
            )
            hist_mask_cpu = seat_layout.historical_mask.detach().cpu().numpy()
            self._hist_slots_by_world = np.stack(
                [np.nonzero(hist_mask_cpu[e])[0].astype(np.int64) for e in range(self.num_envs)],
                axis=0,
            )
            self._hist_env_grid = np.arange(self.num_envs, dtype=np.int64)[:, None]
            hist_sub_grid = np.arange(self.historical_slots, dtype=np.int64)[None, :]
            self._hist_env_grid_dev = torch.as_tensor(
                np.broadcast_to(self._hist_env_grid, (self.num_envs, self.historical_slots)).copy(),
                dtype=torch.long,
                device=self.device,
            )
            self._hist_slots_by_world_dev = torch.as_tensor(
                self._hist_slots_by_world, dtype=torch.long, device=self.device
            )
            self._hist_seat_keys_dev = torch.as_tensor(
                self._hist_env_grid * 1009 + hist_sub_grid,
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self._hist_slots_by_world = np.zeros((self.num_envs, 0), dtype=np.int64)
            self._hist_env_grid = np.zeros((self.num_envs, 0), dtype=np.int64)
            self._hist_env_grid_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.long, device=self.device
            )
            self._hist_slots_by_world_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.long, device=self.device
            )
            self._hist_seat_keys_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.int64, device=self.device
            )

        if self.scripted_slots > 0:
            script_mask_cpu = seat_layout.scripted_mask.detach().cpu().numpy()
            self._script_slots_by_world = np.stack(
                [np.nonzero(script_mask_cpu[e])[0].astype(np.int64) for e in range(self.num_envs)],
                axis=0,
            )
            self._script_env_grid = np.arange(self.num_envs, dtype=np.int64)[:, None]
            script_sub_grid = np.arange(self.scripted_slots, dtype=np.int64)[None, :]
            self._script_env_grid_dev = torch.as_tensor(
                np.broadcast_to(self._script_env_grid, (self.num_envs, self.scripted_slots)).copy(),
                dtype=torch.long,
                device=self.device,
            )
            self._script_slots_by_world_dev = torch.as_tensor(
                self._script_slots_by_world, dtype=torch.long, device=self.device
            )
            self._script_seat_keys_dev = torch.as_tensor(
                self._script_env_grid * 1009 + script_sub_grid,
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self._script_slots_by_world = np.zeros((self.num_envs, 0), dtype=np.int64)
            self._script_env_grid = np.zeros((self.num_envs, 0), dtype=np.int64)
            self._script_env_grid_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.long, device=self.device
            )
            self._script_slots_by_world_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.long, device=self.device
            )
            self._script_seat_keys_dev = torch.empty(
                (self.num_envs, 0), dtype=torch.int64, device=self.device
            )

        self._world_hist_pool_idx_cpu = np.zeros(
            (self.num_envs, self.historical_slots), dtype=np.int64
        )
        self._world_script_bot_idx_cpu = np.zeros(
            (self.num_envs, self.scripted_slots), dtype=np.int64
        )
        self._hist_reassign_count_cpu = np.zeros(
            (self.num_envs, self.historical_slots), dtype=np.int64
        )
        self._script_reassign_count_cpu = np.zeros(
            (self.num_envs, self.scripted_slots), dtype=np.int64
        )
        self._seat_reassignments_cpu: int = 0
        self._device_seats_dirty: bool = False
        self._hist_pool_idx_dev = torch.zeros(
            (self.num_envs, self.historical_slots), dtype=torch.long, device=self.device
        )
        self._script_bot_idx_dev = torch.zeros(
            (self.num_envs, self.scripted_slots), dtype=torch.long, device=self.device
        )
        self._hist_reassign_count_dev = torch.zeros(
            (self.num_envs, self.historical_slots), dtype=torch.long, device=self.device
        )
        self._script_reassign_count_dev = torch.zeros(
            (self.num_envs, self.scripted_slots), dtype=torch.long, device=self.device
        )
        self._seat_reassignments_delta_dev = torch.zeros(
            (), dtype=torch.long, device=self.device
        )
        self._script_bot_en_dev = torch.full(
            (self.num_envs, self.num_snakes), -1, dtype=torch.long, device=self.device
        )
        self._respawn_hist_changed_dev: torch.Tensor | None = None
        self._respawn_obs_cfg_changed_dev: torch.Tensor | None = None
        self._pool_obs_cfg_cache_key: tuple[ObsConfig, ...] | None = None
        self._pool_obs_cfg_id_dev: torch.Tensor | None = None
        self._pool_obs_cfg_unique_count: int = 0
        self._pool_cdf_cache_key: tuple[Any, ...] | None = None
        self._pool_cdf_dev: torch.Tensor | None = None
        self._flat_pool_idx_dev: torch.Tensor | None = None
        self._active_hist_groups: list[
            tuple[int, torch.Tensor, tuple[int, int] | None]
        ] = []
        self._active_hist_obs_groups: list[_HistObsGroup] = []
        self._script_role_masks_dev: dict[OpponentPolicy, torch.Tensor] = {}

        # Per-rollout GPU accumulators (flushed once at rollout end; zero per-tick stat host syncs)
        self._rollout_acc_ticks: torch.Tensor | None = None
        self._rollout_acc_member_net_mass: torch.Tensor | None = None
        self._rollout_acc_member_gain: torch.Tensor | None = None
        self._rollout_acc_member_loss: torch.Tensor | None = None
        self._rollout_acc_learner_net_mass: torch.Tensor | None = None
        self._rollout_acc_kills: torch.Tensor | None = None
        self._rollout_acc_deaths: torch.Tensor | None = None

        if self.pool or self.scripted_slots > 0:
            self.resample_worlds(sim=sim)

    def _refresh_script_role_masks_from_cpu(self) -> None:
        """Rebuild cached ``_script_role_masks_dev`` from synced ``_world_script_bot_idx_cpu``."""
        self._script_role_masks_dev.clear()
        if self.scripted_slots > 0 and self.scripted_opponents:
            for b_idx, bot_name in enumerate(self.scripted_opponents):
                if bool(np.any(self._world_script_bot_idx_cpu == b_idx)):
                    self._script_role_masks_dev[bot_name] = self._script_bot_en_dev == b_idx

    def _sync_device_seats_to_cpu(self) -> None:
        """Flush device-resident respawn seat updates back to CPU mirrors and refresh role masks."""
        if not self._device_seats_dirty:
            return
        if self.historical_slots > 0:
            self._world_hist_pool_idx_cpu = (
                self._hist_pool_idx_dev.detach().cpu().numpy().astype(np.int64, copy=True)
            )
            self._hist_reassign_count_cpu = (
                self._hist_reassign_count_dev.detach().cpu().numpy().astype(np.int64, copy=True)
            )
        if self.scripted_slots > 0:
            self._world_script_bot_idx_cpu = (
                self._script_bot_idx_dev.detach().cpu().numpy().astype(np.int64, copy=True)
            )
            self._script_reassign_count_cpu = (
                self._script_reassign_count_dev.detach().cpu().numpy().astype(np.int64, copy=True)
            )
            self._refresh_script_role_masks_from_cpu()
        self._seat_reassignments_cpu += int(
            self._seat_reassignments_delta_dev.detach().cpu().item()
        )
        self._seat_reassignments_delta_dev.zero_()
        self._device_seats_dirty = False

    @property
    def _world_hist_pool_idx(self) -> np.ndarray:
        self._sync_device_seats_to_cpu()
        return self._world_hist_pool_idx_cpu

    @_world_hist_pool_idx.setter
    def _world_hist_pool_idx(self, value: np.ndarray) -> None:
        self._sync_device_seats_to_cpu()
        self._world_hist_pool_idx_cpu = np.asarray(value, dtype=np.int64)

    @property
    def _world_script_bot_idx(self) -> np.ndarray:
        self._sync_device_seats_to_cpu()
        return self._world_script_bot_idx_cpu

    @_world_script_bot_idx.setter
    def _world_script_bot_idx(self, value: np.ndarray) -> None:
        self._sync_device_seats_to_cpu()
        self._world_script_bot_idx_cpu = np.asarray(value, dtype=np.int64)

    @property
    def _hist_reassign_count(self) -> np.ndarray:
        self._sync_device_seats_to_cpu()
        return self._hist_reassign_count_cpu

    @_hist_reassign_count.setter
    def _hist_reassign_count(self, value: np.ndarray) -> None:
        self._sync_device_seats_to_cpu()
        self._hist_reassign_count_cpu = np.asarray(value, dtype=np.int64)

    @property
    def _script_reassign_count(self) -> np.ndarray:
        self._sync_device_seats_to_cpu()
        return self._script_reassign_count_cpu

    @_script_reassign_count.setter
    def _script_reassign_count(self, value: np.ndarray) -> None:
        self._sync_device_seats_to_cpu()
        self._script_reassign_count_cpu = np.asarray(value, dtype=np.int64)

    @property
    def seat_reassignments(self) -> int:
        self._sync_device_seats_to_cpu()
        return self._seat_reassignments_cpu

    @seat_reassignments.setter
    def seat_reassignments(self, value: int) -> None:
        self._sync_device_seats_to_cpu()
        self._seat_reassignments_cpu = int(value)

    def _get_pool_cdf_dev(self) -> torch.Tensor:
        """Return cached device CDF tensor for historical pool PFSP/uniform sampling."""
        key = (
            self.sampling_mode,
            self.pfsp_power,
            tuple(m.win_rate_ema for m in self.pool),
        )
        if self._pool_cdf_dev is None or self._pool_cdf_cache_key != key:
            probs = self.sampling_probabilities()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            cdf_dtype = torch.float32 if self.device.type == "mps" else torch.float64
            self._pool_cdf_dev = torch.as_tensor(cdf, dtype=cdf_dtype, device=self.device)
            self._pool_cdf_cache_key = key
        return self._pool_cdf_dev

    def _get_pool_obs_cfg_id_dev(self) -> tuple[torch.Tensor, int]:
        """Return cached ``(pool_obs_cfg_id_dev, num_unique_obs_cfgs)`` for ``self.pool``."""
        key = tuple(m.obs_layout.obs_config for m in self.pool)
        if self._pool_obs_cfg_id_dev is None or self._pool_obs_cfg_cache_key != key:
            unique_map: dict[ObsConfig, int] = {}
            ids: list[int] = []
            for oc in key:
                gid = unique_map.get(oc)
                if gid is None:
                    gid = len(unique_map)
                    unique_map[oc] = gid
                ids.append(gid)
            self._pool_obs_cfg_id_dev = torch.tensor(ids, dtype=torch.long, device=self.device)
            self._pool_obs_cfg_unique_count = len(unique_map)
            self._pool_obs_cfg_cache_key = key
        return self._pool_obs_cfg_id_dev, self._pool_obs_cfg_unique_count

    def bind_sim(self, sim: GameV3Sim) -> None:
        """Update bound ``GameV3Sim`` reference (e.g. after LIGHT checkpoint reinitialization)."""
        self._sim_ref = sim

    def on_sim_reinitialized(self, sim: GameV3Sim) -> None:
        """Reset control-window anchors and resample seats after fresh LIGHT world creation."""
        self._sim_ref = sim
        self._learner_anchor_len = _initial_seat_anchors(sim, self._learner_index)
        if self.hist_index is not None:
            self._hist_anchor_len = _initial_seat_anchors(sim, self.hist_index)
        if self.pool or self.scripted_slots > 0:
            self.resample_worlds(sim=sim)

    def on_worlds_reset(
        self,
        world_indices: Sequence[int] | np.ndarray,
        sim: GameV3Sim,
    ) -> None:
        """Reset learner/opponent anchors and reassign opponent policies on ``world_indices``."""
        self._sim_ref = sim
        envs = np.asarray(world_indices, dtype=np.int64).reshape(-1)
        if envs.size == 0:
            return
        self._snap_anchors_for_worlds(envs, sim=sim, include_learners=True)
        self.resample_worlds(envs, sim=sim)

    def _snap_anchors_for_worlds(
        self,
        envs: np.ndarray,
        *,
        sim: GameV3Sim,
        include_learners: bool,
    ) -> None:
        """Snap control-window anchor lengths to current ``sim.length`` for ``envs``."""
        if envs.size == 0:
            return
        world_mask_np = np.zeros((self.num_envs,), dtype=bool)
        world_mask_np[envs] = True
        world_mask_dev = torch.as_tensor(world_mask_np, dtype=torch.bool, device=self.device)
        if include_learners:
            fresh_l = _initial_seat_anchors(sim, self._learner_index)
            in_reset_l = world_mask_dev[self._learner_index.env_idx]
            self._learner_anchor_len = torch.where(in_reset_l, fresh_l, self._learner_anchor_len)
        if self.hist_index is not None and self._hist_anchor_len is not None:
            fresh_h = _initial_seat_anchors(sim, self.hist_index)
            in_reset_h = world_mask_dev[self.hist_index.env_idx]
            self._hist_anchor_len = torch.where(in_reset_h, fresh_h, self._hist_anchor_len)

    def _snap_hist_anchors_for_seat_mask(
        self,
        seat_mask_eh: np.ndarray,
        *,
        sim: GameV3Sim,
    ) -> None:
        """Snap historical control-window anchors to ``sim.length`` on boolean ``(E, H)`` mask."""
        if self.hist_index is None or self._hist_anchor_len is None or not bool(seat_mask_eh.any()):
            return
        fresh_h = _initial_seat_anchors(sim, self.hist_index)
        flat_mask_dev = torch.as_tensor(
            seat_mask_eh.reshape(-1), dtype=torch.bool, device=self.device
        )
        self._hist_anchor_len = torch.where(flat_mask_dev, fresh_h, self._hist_anchor_len)

    def ensure_non_empty_pool(
        self,
        raw_model: EgoMultiScaleNet,
        *,
        updates_completed: int,
    ) -> None:
        """Seed historical pool with a frozen initial learner copy if no checkpoints were staged."""
        if self.historical_slots <= 0 or self.pool:
            return
        cloned, sha = _clone_actor_model(raw_model, cfg=self.cfg, device=self.device)
        member = HistoricalPoolMember(
            member_id=self._next_member_id,
            label=f"self_init:u{int(updates_completed)}",
            origin="self_snapshot",
            net_size=self.cfg.net_size,
            actor_chunk_learners=default_actor_chunk_learners(self.cfg.net_size),
            source_sha256=sha,
            updates_completed=int(updates_completed),
            model=cloned,
            obs_layout=self.obs_layout,
        )
        self._next_member_id += 1
        self.stream_seen_count += 1
        self.pool.append(member)
        self._seeded_fallback_placeholder = True
        self.resample_worlds(sim=self._sim_ref)

    def sampling_probabilities(self) -> np.ndarray:
        """Compute historical pool sampling probabilities under ``uniform`` or ``pfsp``."""
        p_cnt = len(self.pool)
        if p_cnt == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.sampling_mode == "uniform" or p_cnt == 1:
            return np.full((p_cnt,), 1.0 / float(p_cnt), dtype=np.float64)

        win_rates = np.array([m.win_rate_ema for m in self.pool], dtype=np.float64)
        scores = np.clip(1.0 - win_rates, 0.05, 1.0)
        weights = np.power(scores, self.pfsp_power)
        total_w = float(weights.sum())
        if not np.isfinite(total_w) or total_w <= 0.0:
            return np.full((p_cnt,), 1.0 / float(p_cnt), dtype=np.float64)
        return weights / total_w

    def resample_worlds(
        self,
        world_indices: Sequence[int] | np.ndarray | None = None,
        *,
        sim: GameV3Sim | None = None,
    ) -> None:
        """Deterministically sample historical pool & scripted bots for ``world_indices``."""
        if world_indices is None:
            envs = np.arange(self.num_envs, dtype=np.int64)
        else:
            envs = np.asarray(world_indices, dtype=np.int64).reshape(-1)
        if envs.size == 0:
            return

        eff_sim = self._sim_ref if sim is None else sim
        self._sim_ref = eff_sim

        self._sync_device_seats_to_cpu()
        self.resample_counter += 1
        salt_base = int(self.resample_counter) * 1_000_003

        if self.historical_slots > 0 and self.pool:
            probs = self.sampling_probabilities()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            scale = float(1 << 63)
            if self.reassign_mode == "periodic" and self.historical_per_world:
                # Opt-in: assign one historical pool member per world so co-world historical seats
                # form contiguous batches and PFSP co-world learner rates stay unconfounded.
                draws_w = rng_u63_np(
                    self.seed,
                    LEAGUE_SAMPLE_STREAM_ID,
                    salt_base + envs,
                    0,
                )
                u_w = draws_w.astype(np.float64) / scale
                chosen_w = np.clip(
                    np.searchsorted(cdf, u_w, side="right"), 0, len(self.pool) - 1
                )
                self._world_hist_pool_idx_cpu[envs, :] = chosen_w[:, None]
            else:
                h_slots = np.arange(self.historical_slots, dtype=np.int64)[None, :]
                draws_eh = rng_u63_np(
                    self.seed,
                    LEAGUE_SAMPLE_STREAM_ID,
                    (salt_base + envs)[:, None],
                    h_slots,
                )
                u_eh = draws_eh.astype(np.float64) / scale
                chosen_eh = np.clip(
                    np.searchsorted(cdf, u_eh, side="right"), 0, len(self.pool) - 1
                )
                self._world_hist_pool_idx_cpu[envs, :] = chosen_eh
            self._hist_reassign_count_cpu[envs, :] += 1
            self._seat_reassignments_cpu += int(envs.size * self.historical_slots)
            # Any policy taking control of an existing snake starts its control window at the
            # snake's CURRENT length so it never inherits credit/blame for prior body growth.
            self._snap_anchors_for_worlds(envs, sim=eff_sim, include_learners=False)

        if self.scripted_slots > 0 and self.scripted_opponents:
            n_bots = len(self.scripted_opponents)
            s_slots = np.arange(self.scripted_slots, dtype=np.int64)[None, :]
            base_reps = self.scripted_slots // n_bots
            rem = self.scripted_slots % n_bots
            base_row = np.tile(np.arange(n_bots, dtype=np.int64), base_reps)
            if rem > 0:
                rem_draws = rng_u63_np(
                    self.seed,
                    LEAGUE_SAMPLE_STREAM_ID + 10,
                    (salt_base + envs)[:, None],
                    np.arange(rem, dtype=np.int64)[None, :],
                )
                rem_items = (rem_draws % n_bots).astype(np.int64)
                items_mat = np.concatenate(
                    (np.broadcast_to(base_row[None, :], (envs.size, base_row.size)), rem_items),
                    axis=1,
                )
            else:
                items_mat = np.broadcast_to(base_row[None, :], (envs.size, self.scripted_slots))
            perm_draws = rng_u63_np(
                self.seed,
                LEAGUE_SAMPLE_STREAM_ID + 20,
                (salt_base + envs)[:, None],
                s_slots,
            )
            order = np.argsort(perm_draws, axis=1, kind="mergesort")
            self._world_script_bot_idx_cpu[envs, :] = np.take_along_axis(items_mat, order, axis=1)
            self._script_reassign_count_cpu[envs, :] += 1
            self._seat_reassignments_cpu += int(envs.size * self.scripted_slots)

        self._rebuild_device_caches()

    def _reassign_hist_seats_mask(self, mask_eh: np.ndarray) -> bool:
        """Deterministically sample historical pool members for ``True`` seats in ``mask_eh``."""
        if self.historical_slots <= 0 or not self.pool:
            return False
        resp_e, resp_h = np.nonzero(mask_eh)
        if resp_e.size == 0:
            return False
        self._hist_reassign_count[resp_e, resp_h] += 1
        counts = self._hist_reassign_count[resp_e, resp_h]
        seat_keys = resp_e.astype(np.int64) * 1009 + resp_h.astype(np.int64)
        draws = rng_u63_np(self.seed, counts, LEAGUE_SAMPLE_STREAM_ID + 100, seat_keys)
        probs = self.sampling_probabilities()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        u = draws.astype(np.float64) / float(1 << 63)
        chosen = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(self.pool) - 1)
        self._world_hist_pool_idx[resp_e, resp_h] = chosen
        self.seat_reassignments += int(resp_e.size)
        return True

    def _reassign_script_seats_mask(self, mask_es: np.ndarray) -> bool:
        """Deterministically sample scripted bots for ``True`` seats in ``mask_es``."""
        if self.scripted_slots <= 0 or not self.scripted_opponents:
            return False
        resp_se, resp_ss = np.nonzero(mask_es)
        if resp_se.size == 0:
            return False
        self._script_reassign_count[resp_se, resp_ss] += 1
        s_counts = self._script_reassign_count[resp_se, resp_ss]
        s_keys = resp_se.astype(np.int64) * 1009 + resp_ss.astype(np.int64)
        s_draws = rng_u63_np(self.seed, s_counts, LEAGUE_SAMPLE_STREAM_ID + 110, s_keys)
        n_bots = len(self.scripted_opponents)
        self._world_script_bot_idx[resp_se, resp_ss] = (s_draws % n_bots).astype(np.int64)
        self.seat_reassignments += int(resp_se.size)
        return True

    def _maybe_reassign_respawned_seats(self, life_start_es: torch.Tensor) -> None:
        """Reassign historical/scripted seats on device without per-tick host syncs or rebuilds."""
        has_hist = self.historical_slots > 0 and bool(self.pool)
        has_script = self.scripted_slots > 0 and bool(self.scripted_opponents)
        if not has_hist and not has_script:
            return

        if has_hist:
            hist_resp = life_start_es[self._hist_env_grid_dev, self._hist_slots_by_world_dev]
            resp_i64 = hist_resp.to(torch.int64)
            new_h_counts = self._hist_reassign_count_dev + resp_i64
            if len(self.pool) == 1:
                chosen_h = torch.zeros_like(self._hist_pool_idx_dev)
            else:
                h_draws = rng_u63_torch(
                    self._seed_dev,
                    new_h_counts,
                    LEAGUE_SAMPLE_STREAM_ID + 100,
                    self._hist_seat_keys_dev,
                )
                cdf_dev = self._get_pool_cdf_dev()
                u_h = h_draws.to(cdf_dev.dtype) * (1.0 / float(1 << 63))
                chosen_h = (
                    torch.searchsorted(cdf_dev, u_h.reshape(-1), right=True)
                    .clamp(0, len(self.pool) - 1)
                    .view(self.num_envs, self.historical_slots)
                )
                hist_member_changed = hist_resp & (chosen_h != self._hist_pool_idx_dev)
                resp_any = hist_member_changed.any()
                if self._respawn_hist_changed_dev is None:
                    self._respawn_hist_changed_dev = resp_any
                else:
                    self._respawn_hist_changed_dev = self._respawn_hist_changed_dev | resp_any
                cfg_ids_dev, n_unique_cfgs = self._get_pool_obs_cfg_id_dev()
                if n_unique_cfgs > 1:
                    cfg_changed = hist_member_changed & (
                        cfg_ids_dev[chosen_h] != cfg_ids_dev[self._hist_pool_idx_dev]
                    )
                    cfg_any = cfg_changed.any()
                    if self._respawn_obs_cfg_changed_dev is None:
                        self._respawn_obs_cfg_changed_dev = cfg_any
                    else:
                        self._respawn_obs_cfg_changed_dev = (
                            self._respawn_obs_cfg_changed_dev | cfg_any
                        )
            self._hist_reassign_count_dev = new_h_counts
            self._hist_pool_idx_dev = torch.where(hist_resp, chosen_h, self._hist_pool_idx_dev)
            self._flat_pool_idx_dev = self._hist_pool_idx_dev.reshape(-1)
            self._seat_reassignments_delta_dev = (
                self._seat_reassignments_delta_dev + resp_i64.sum()
            )
            self._device_seats_dirty = True

        if has_script:
            script_resp = life_start_es[
                self._script_env_grid_dev, self._script_slots_by_world_dev
            ]
            s_resp_i64 = script_resp.to(torch.int64)
            new_s_counts = self._script_reassign_count_dev + s_resp_i64
            s_draws = rng_u63_torch(
                self._seed_dev,
                new_s_counts,
                LEAGUE_SAMPLE_STREAM_ID + 110,
                self._script_seat_keys_dev,
            )
            chosen_s = torch.remainder(s_draws, len(self.scripted_opponents))
            self._script_reassign_count_dev = new_s_counts
            self._script_bot_idx_dev = torch.where(
                script_resp, chosen_s, self._script_bot_idx_dev
            )
            self._script_bot_en_dev[
                self._script_env_grid_dev, self._script_slots_by_world_dev
            ] = self._script_bot_idx_dev
            self._seat_reassignments_delta_dev = (
                self._seat_reassignments_delta_dev + s_resp_i64.sum()
            )
            self._device_seats_dirty = True

    def _rebuild_hist_obs_groups_from_cpu(self, flat_idx: np.ndarray) -> None:
        """Group active historical seats by ``ObsConfig`` using host ``flat_idx``."""
        self._active_hist_obs_groups.clear()
        if self.historical_slots <= 0 or not self._active_hist_groups:
            return
        assert self.hist_index is not None
        unique_cfgs = list(
            dict.fromkeys(
                self.pool[p_idx].obs_layout.obs_config
                for p_idx, _, _ in self._active_hist_groups
            )
        )
        if len(unique_cfgs) == 1:
            only_cfg = unique_cfgs[0]
            if (
                self._hist_obs is None
                or self._hist_obs._obs_config != only_cfg
                or self._hist_obs._learner_index is not self.hist_index
            ):
                self._hist_obs = allocate_obs_batch(
                    self._sim_ref, self.hist_index, obs_config=only_cfg
                )
            self._active_hist_obs_groups.append(
                _HistObsGroup(
                    obs_config=only_cfg,
                    learner_index=self.hist_index,
                    obs_batch=self._hist_obs,
                    members=list(self._active_hist_groups),
                    hist_flat_rows=None,
                )
            )
            return

        # Multiple active ObsConfigs: partition M_hist seats so total resident rows == M_hist.
        self._hist_obs = None
        for grp_cfg in unique_cfgs:
            grp_p_list = [
                p_idx
                for p_idx, _, _ in self._active_hist_groups
                if self.pool[p_idx].obs_layout.obs_config == grp_cfg
            ]
            in_grp_np = np.isin(flat_idx, grp_p_list)
            flat_rows_np = np.nonzero(in_grp_np)[0].astype(np.int64)
            grp_mask_np = np.zeros((self.num_envs, self.num_snakes), dtype=bool)
            grp_mask_np[self._hist_env_grid, self._hist_slots_by_world] = in_grp_np.reshape(
                self.num_envs, self.historical_slots
            )
            grp_mask_dev = torch.as_tensor(grp_mask_np, dtype=torch.bool, device=self.device)
            grp_idx = LearnerIndex(self._sim_ref, grp_mask_dev)
            grp_obs = allocate_obs_batch(self._sim_ref, grp_idx, obs_config=grp_cfg)
            grp_pool_np = flat_idx[flat_rows_np]
            grp_members: list[tuple[int, torch.Tensor, tuple[int, int] | None]] = []
            for p_idx in grp_p_list:
                sub_rows = np.nonzero(grp_pool_np == p_idx)[0]
                if sub_rows.size > 0:
                    r0 = int(sub_rows[0])
                    r1 = int(sub_rows[-1]) + 1
                    sub_contig: tuple[int, int] | None = (
                        (r0, r1) if (r1 - r0 == int(sub_rows.size)) else None
                    )
                    grp_members.append(
                        (
                            p_idx,
                            torch.as_tensor(sub_rows, dtype=torch.long, device=self.device),
                            sub_contig,
                        )
                    )
            self._active_hist_obs_groups.append(
                _HistObsGroup(
                    obs_config=grp_cfg,
                    learner_index=grp_idx,
                    obs_batch=grp_obs,
                    members=grp_members,
                    hist_flat_rows=torch.as_tensor(
                        flat_rows_np, dtype=torch.long, device=self.device
                    ),
                )
            )

    def _rebuild_hist_obs_groups_from_device(
        self,
        counts_list: Sequence[int],
        *,
        obs_cfg_changed: bool = True,
    ) -> None:
        """Group active historical seats by ``ObsConfig`` on device after respawn changes."""
        if (
            self.historical_slots <= 0
            or not self._active_hist_groups
            or self._flat_pool_idx_dev is None
        ):
            self._active_hist_obs_groups.clear()
            return
        assert self.hist_index is not None
        unique_cfgs = list(
            dict.fromkeys(
                self.pool[p_idx].obs_layout.obs_config
                for p_idx, _, _ in self._active_hist_groups
            )
        )
        if len(unique_cfgs) == 1:
            self._active_hist_obs_groups.clear()
            only_cfg = unique_cfgs[0]
            if (
                self._hist_obs is None
                or self._hist_obs._obs_config != only_cfg
                or self._hist_obs._learner_index is not self.hist_index
            ):
                self._hist_obs = allocate_obs_batch(
                    self._sim_ref, self.hist_index, obs_config=only_cfg
                )
            self._active_hist_obs_groups.append(
                _HistObsGroup(
                    obs_config=only_cfg,
                    learner_index=self.hist_index,
                    obs_batch=self._hist_obs,
                    members=list(self._active_hist_groups),
                    hist_flat_rows=None,
                )
            )
            return

        prev_by_cfg = {g.obs_config: g for g in self._active_hist_obs_groups}
        can_reuse_layout_partitions = (
            not obs_cfg_changed
            and len(prev_by_cfg) == len(unique_cfgs)
            and set(prev_by_cfg.keys()) == set(unique_cfgs)
            and all(g.hist_flat_rows is not None for g in prev_by_cfg.values())
        )
        if can_reuse_layout_partitions:
            reused_groups: list[_HistObsGroup] = []
            for grp_cfg in unique_cfgs:
                prev_grp = prev_by_cfg[grp_cfg]
                assert prev_grp.hist_flat_rows is not None
                grp_entries = [
                    (p_idx, r_idx)
                    for p_idx, r_idx, _ in self._active_hist_groups
                    if self.pool[p_idx].obs_layout.obs_config == grp_cfg
                ]
                grp_members_reused: list[tuple[int, torch.Tensor, tuple[int, int] | None]] = []
                if len(grp_entries) == 1:
                    only_p = grp_entries[0][0]
                    g_cnt = prev_grp.learner_index.count
                    grp_members_reused.append(
                        (
                            only_p,
                            torch.arange(g_cnt, dtype=torch.long, device=self.device),
                            (0, g_cnt),
                        )
                    )
                else:
                    grp_flat_pool = self._flat_pool_idx_dev.index_select(0, prev_grp.hist_flat_rows)
                    order_sub = torch.argsort(grp_flat_pool, stable=True)
                    off = 0
                    for p_idx, _ in grp_entries:
                        c_i = int(counts_list[p_idx])
                        grp_members_reused.append((p_idx, order_sub[off : off + c_i], None))
                        off += c_i
                reused_groups.append(
                    _HistObsGroup(
                        obs_config=grp_cfg,
                        learner_index=prev_grp.learner_index,
                        obs_batch=prev_grp.obs_batch,
                        members=grp_members_reused,
                        hist_flat_rows=prev_grp.hist_flat_rows,
                    )
                )
            self._active_hist_obs_groups = reused_groups
            return

        self._active_hist_obs_groups.clear()
        self._hist_obs = None
        m_hist = self.hist_index.count
        for grp_cfg in unique_cfgs:
            grp_entries = [
                (p_idx, r_idx)
                for p_idx, r_idx, _ in self._active_hist_groups
                if self.pool[p_idx].obs_layout.obs_config == grp_cfg
            ]
            in_grp_dev = torch.zeros((m_hist,), dtype=torch.bool, device=self.device)
            for _, r_idx in grp_entries:
                in_grp_dev[r_idx] = True
            flat_rows_dev = torch.nonzero(in_grp_dev, as_tuple=False).squeeze(1)
            grp_mask_en = torch.zeros(
                (self.num_envs, self.num_snakes), dtype=torch.bool, device=self.device
            )
            grp_mask_en[self._hist_env_grid_dev, self._hist_slots_by_world_dev] = (
                in_grp_dev.view(self.num_envs, self.historical_slots)
            )
            grp_idx = LearnerIndex(self._sim_ref, grp_mask_en)
            grp_obs = allocate_obs_batch(self._sim_ref, grp_idx, obs_config=grp_cfg)
            grp_members: list[tuple[int, torch.Tensor, tuple[int, int] | None]] = []
            if len(grp_entries) == 1:
                only_p = grp_entries[0][0]
                g_cnt = grp_idx.count
                grp_members.append(
                    (
                        only_p,
                        torch.arange(g_cnt, dtype=torch.long, device=self.device),
                        (0, g_cnt),
                    )
                )
            else:
                grp_flat_pool = self._flat_pool_idx_dev.index_select(0, flat_rows_dev)
                order_sub = torch.argsort(grp_flat_pool, stable=True)
                off = 0
                for p_idx, _ in grp_entries:
                    c_i = int(counts_list[p_idx])
                    grp_members.append((p_idx, order_sub[off : off + c_i], None))
                    off += c_i
            self._active_hist_obs_groups.append(
                _HistObsGroup(
                    obs_config=grp_cfg,
                    learner_index=grp_idx,
                    obs_batch=grp_obs,
                    members=grp_members,
                    hist_flat_rows=flat_rows_dev,
                )
            )

    def _refresh_respawn_hist_groups_if_needed(self) -> None:
        """Refresh ``_active_hist_groups`` on device if a respawn occurred since last forward."""
        if (
            self._respawn_hist_changed_dev is None
            or self._flat_pool_idx_dev is None
            or len(self.pool) <= 1
        ):
            self._respawn_hist_changed_dev = None
            self._respawn_obs_cfg_changed_dev = None
            return
        p_cnt = len(self.pool)
        counts_dev = torch.bincount(self._flat_pool_idx_dev, minlength=p_cnt)
        cfg_flag_dev = (
            self._respawn_obs_cfg_changed_dev.view(1).to(torch.int64)
            if self._respawn_obs_cfg_changed_dev is not None
            else torch.zeros((1,), dtype=torch.int64, device=self.device)
        )
        header_cpu = (
            torch.cat(
                (self._respawn_hist_changed_dev.view(1).to(torch.int64), cfg_flag_dev, counts_dev)
            )
            .detach()
            .cpu()
            .tolist()
        )
        self._respawn_hist_changed_dev = None
        self._respawn_obs_cfg_changed_dev = None
        if int(header_cpu[0]) == 0:
            return
        obs_cfg_changed = int(header_cpu[1]) != 0
        counts_list = [int(c) for c in header_cpu[2:]]
        active_members = [p_i for p_i, c in enumerate(counts_list) if c > 0]
        self._active_hist_groups.clear()
        if len(active_members) == 1:
            only_p = active_members[0]
            total_m = counts_list[only_p]
            self._active_hist_groups.append(
                (
                    only_p,
                    torch.arange(total_m, dtype=torch.long, device=self.device),
                    (0, total_m),
                )
            )
            self._rebuild_hist_obs_groups_from_device(
                counts_list, obs_cfg_changed=obs_cfg_changed
            )
            return
        order_dev = torch.argsort(self._flat_pool_idx_dev, stable=True)
        offset = 0
        for p_idx, cnt in enumerate(counts_list):
            if cnt > 0:
                self._active_hist_groups.append(
                    (p_idx, order_dev[offset : offset + cnt], None)
                )
                offset += cnt
        self._rebuild_hist_obs_groups_from_device(
            counts_list, obs_cfg_changed=obs_cfg_changed
        )

    def _rebuild_device_caches(self) -> None:
        """Precompute device index groups and shared-frame role masks for zero-sync inference."""
        self._sync_device_seats_to_cpu()
        self._pool_cdf_cache_key = None
        self._pool_obs_cfg_cache_key = None
        self._respawn_hist_changed_dev = None
        self._respawn_obs_cfg_changed_dev = None
        self._active_hist_groups.clear()
        self._active_hist_obs_groups.clear()
        if self.historical_slots > 0:
            self._hist_pool_idx_dev = torch.as_tensor(
                self._world_hist_pool_idx_cpu, dtype=torch.long, device=self.device
            )
            self._hist_reassign_count_dev = torch.as_tensor(
                self._hist_reassign_count_cpu, dtype=torch.long, device=self.device
            )
        if self.historical_slots > 0 and self.pool:
            flat_idx = self._world_hist_pool_idx_cpu.reshape(-1)
            self._flat_pool_idx_dev = self._hist_pool_idx_dev.reshape(-1)
            for p_idx in range(len(self.pool)):
                rows = np.nonzero(flat_idx == p_idx)[0]
                if rows.size > 0:
                    r0 = int(rows[0])
                    r1 = int(rows[-1]) + 1
                    contig: tuple[int, int] | None = (
                        (r0, r1) if (r1 - r0 == int(rows.size)) else None
                    )
                    self._active_hist_groups.append(
                        (
                            p_idx,
                            torch.as_tensor(rows, dtype=torch.long, device=self.device),
                            contig,
                        )
                    )
            self._rebuild_hist_obs_groups_from_cpu(flat_idx)
        else:
            self._flat_pool_idx_dev = None

        self._script_role_masks_dev.clear()
        self._script_bot_en_dev.fill_(-1)
        if self.scripted_slots > 0:
            self._script_bot_idx_dev = torch.as_tensor(
                self._world_script_bot_idx_cpu, dtype=torch.long, device=self.device
            )
            self._script_reassign_count_dev = torch.as_tensor(
                self._script_reassign_count_cpu, dtype=torch.long, device=self.device
            )
            if self.scripted_opponents:
                self._script_bot_en_dev[
                    self._script_env_grid_dev, self._script_slots_by_world_dev
                ] = self._script_bot_idx_dev
                self._refresh_script_role_masks_from_cpu()

    def add_self_snapshot(
        self,
        raw_model: EgoMultiScaleNet,
        *,
        updates_completed: int,
    ) -> HistoricalPoolMember:
        """Add a frozen actor copy of ``raw_model`` to the pool under FIFO or reservoir eviction."""
        cloned, sha = _clone_actor_model(raw_model, cfg=self.cfg, device=self.device)
        init_win = float(np.mean([m.win_rate_ema for m in self.pool])) if self.pool else 0.5
        member = HistoricalPoolMember(
            member_id=self._next_member_id,
            label=f"self:u{int(updates_completed)}",
            origin="self_snapshot",
            net_size=self.cfg.net_size,
            actor_chunk_learners=default_actor_chunk_learners(self.cfg.net_size),
            source_sha256=sha,
            updates_completed=int(updates_completed),
            model=cloned,
            obs_layout=self.obs_layout,
            win_rate_ema=init_win,
        )
        self._next_member_id += 1

        if self._seeded_fallback_placeholder and len(self.pool) == 1:
            self._seeded_fallback_placeholder = False
            self.pool[0] = member
            if self.reassign_mode == "periodic":
                self.resample_worlds(sim=self._sim_ref)
            else:
                self._snap_anchors_for_worlds(
                    np.arange(self.num_envs, dtype=np.int64),
                    sim=self._sim_ref,
                    include_learners=False,
                )
                self._rebuild_device_caches()
            return member

        prev_ids = [m.member_id for m in self.pool]
        self.stream_seen_count += 1
        if len(self.pool) < self.max_pool_size:
            self.pool.append(member)
        elif self.eviction_mode == "fifo":
            self.pool.pop(0)
            self.pool.append(member)
        else:
            draw = int(
                rng_u63_np(
                    self.seed,
                    LEAGUE_RESERVOIR_STREAM_ID,
                    self.stream_seen_count,
                    np.array([int(updates_completed)], dtype=np.int64),
                )[0]
            )
            slot = draw % self.stream_seen_count
            if slot < self.max_pool_size:
                self.pool[slot] = member

        if self.reassign_mode == "periodic":
            self.resample_worlds(sim=self._sim_ref)
        elif self.historical_slots > 0 and prev_ids:
            new_idx_by_id = {m.member_id: idx for idx, m in enumerate(self.pool)}
            remap = np.array([new_idx_by_id.get(old_id, -1) for old_id in prev_ids], dtype=np.int64)
            mapped_idx = remap[self._world_hist_pool_idx]
            evicted_mask = mapped_idx < 0
            self._world_hist_pool_idx = np.where(evicted_mask, 0, mapped_idx)
            if bool(evicted_mask.any()):
                self._reassign_hist_seats_mask(evicted_mask)
                self._snap_hist_anchors_for_seat_mask(evicted_mask, sim=self._sim_ref)
            self._rebuild_device_caches()
        return member

    def maybe_step_update_hooks(
        self,
        raw_model: EgoMultiScaleNet,
        *,
        updates_completed: int,
    ) -> HistoricalPoolMember | None:
        """Run periodic self-snapshot insertion and (in ``periodic`` mode) seat resampling."""
        added: HistoricalPoolMember | None = None
        if (
            self.historical_slots > 0
            and self.self_snapshot_every_updates > 0
            and int(updates_completed) > 0
            and int(updates_completed) % self.self_snapshot_every_updates == 0
        ):
            added = self.add_self_snapshot(raw_model, updates_completed=updates_completed)
        elif (
            self.reassign_mode == "periodic"
            and self.resample_every_updates > 0
            and int(updates_completed) > 0
            and int(updates_completed) % self.resample_every_updates == 0
        ):
            self.resample_worlds(sim=self._sim_ref)
        return added

    def begin_rollout_stats(self) -> None:
        """Zero per-rollout GPU stat accumulators before ``collect_rollout``."""
        p_cnt = len(self.pool)
        if self.historical_slots <= 0 or p_cnt == 0:
            self._rollout_acc_ticks = None
            return
        self._rollout_acc_ticks = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)
        self._rollout_acc_member_net_mass = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_member_gain = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_member_loss = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_learner_net_mass = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_kills = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)
        self._rollout_acc_deaths = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)

    def _act_historical_member(
        self,
        member: HistoricalPoolMember,
        sub_s1: torch.Tensor,
        sub_s4: torch.Tensor,
        sub_s16: torch.Tensor,
        sub_sc: torch.Tensor,
        sub_mk: torch.Tensor,
    ) -> torch.Tensor:
        """Run batched stochastic policy inference for ``member`` on ``sub_*`` observations."""
        n_rows = int(sub_s1.shape[0])
        chunk = max(1, min(n_rows, int(member.actor_chunk_learners)))
        if chunk == n_rows:
            return member.model.act(
                sub_s1,
                sub_s4,
                sub_s16,
                sub_sc,
                action_mask=sub_mk,
                greedy=False,
                generator=self.opp_gen,
                compute_values=False,
            ).actions
        sub_acts = torch.empty((n_rows,), dtype=torch.long, device=self.device)
        for start in range(0, n_rows, chunk):
            end = min(n_rows, start + chunk)
            sub_acts[start:end] = member.model.act(
                sub_s1[start:end],
                sub_s4[start:end],
                sub_s16[start:end],
                sub_sc[start:end],
                action_mask=sub_mk[start:end],
                greedy=False,
                generator=self.opp_gen,
                compute_values=False,
            ).actions
        return sub_acts

    @torch.no_grad()
    def fill_opponent_actions(
        self,
        sim: GameV3Sim,
        world_actions: torch.Tensor,
    ) -> int:
        """Populate non-learner seats of ``world_actions`` in-place; return obs builds executed."""
        self._sim_ref = sim
        obs_builds = 0
        if self.historical_slots > 0:
            if not self.pool:
                raise RuntimeError(
                    "LeagueManager has historical_slots > 0 but historical pool is empty"
                )
            assert self.hist_index is not None and self._hist_actions_buf is not None
            self._refresh_respawn_hist_groups_if_needed()
            assert bool(self._active_hist_obs_groups)
            hist_actions = self._hist_actions_buf
            for obs_grp in self._active_hist_obs_groups:
                obs_h = build_obs(
                    sim,
                    learner_index=obs_grp.learner_index,
                    out=obs_grp.obs_batch,
                    obs_config=obs_grp.obs_config,
                )
                obs_builds += 1
                grp_n = obs_grp.learner_index.count
                if len(obs_grp.members) == 1 and obs_grp.members[0][2] == (0, grp_n):
                    only_member = self.pool[obs_grp.members[0][0]]
                    grp_acts = self._act_historical_member(
                        only_member,
                        obs_h.raster_s1,
                        obs_h.raster_s4,
                        obs_h.raster_s16,
                        obs_h.scalars,
                        obs_h.action_mask,
                    )
                    if obs_grp.hist_flat_rows is None:
                        hist_actions = grp_acts
                    else:
                        hist_actions.index_copy_(0, obs_grp.hist_flat_rows, grp_acts)
                else:
                    for p_idx, row_idx, contig in obs_grp.members:
                        member = self.pool[p_idx]
                        if contig is not None:
                            r0, r1 = contig
                            acts = self._act_historical_member(
                                member,
                                obs_h.raster_s1[r0:r1],
                                obs_h.raster_s4[r0:r1],
                                obs_h.raster_s16[r0:r1],
                                obs_h.scalars[r0:r1],
                                obs_h.action_mask[r0:r1],
                            )
                            if obs_grp.hist_flat_rows is None:
                                hist_actions[r0:r1] = acts
                            else:
                                hist_actions.index_copy_(0, obs_grp.hist_flat_rows[r0:r1], acts)
                        else:
                            acts = self._act_historical_member(
                                member,
                                obs_h.raster_s1.index_select(0, row_idx),
                                obs_h.raster_s4.index_select(0, row_idx),
                                obs_h.raster_s16.index_select(0, row_idx),
                                obs_h.scalars.index_select(0, row_idx),
                                obs_h.action_mask.index_select(0, row_idx),
                            )
                            target_rows = (
                                row_idx
                                if obs_grp.hist_flat_rows is None
                                else obs_grp.hist_flat_rows.index_select(0, row_idx)
                            )
                            hist_actions.index_copy_(0, target_rows, acts)
            world_actions[self.hist_index.env_idx, self.hist_index.slot_idx] = hist_actions

        if self.scripted_slots > 0 and self.scripted_opponents:
            if self._device_seats_dirty:
                role_masks = {
                    bot_name: (self._script_bot_en_dev == b_idx)
                    for b_idx, bot_name in enumerate(self.scripted_opponents)
                }
            else:
                role_masks = self._script_role_masks_dev
            merged = scripted_multi_opponent_actions(sim, role_masks, world_actions)
            if merged is not world_actions:
                world_actions.copy_(merged)

        return obs_builds

    @torch.no_grad()
    def record_step_stats(
        self,
        *,
        info: StepInfo,
        acted_es: torch.Tensor,
        learner_index: LearnerIndex,
    ) -> None:
        """Credit members strictly for control-window mass deltas/deaths, then handle respawns."""
        start_len_f = float(self.cfg.game_config.start_length)
        post_len_f = info.length.to(torch.float32)
        prev_len_f = info.prev_length.to(torch.float32)

        l_env = learner_index.env_idx
        l_slot = learner_index.slot_idx
        l_post = post_len_f[l_env, l_slot]
        l_spawned = info.life_start[l_env, l_slot]

        if (
            self._rollout_acc_ticks is not None
            and self.hist_index is not None
            and self._flat_pool_idx_dev is not None
            and self._hist_anchor_len is not None
        ):
            assert self._rollout_acc_member_net_mass is not None
            assert self._rollout_acc_member_gain is not None
            assert self._rollout_acc_member_loss is not None
            assert self._rollout_acc_learner_net_mass is not None
            assert self._rollout_acc_kills is not None
            assert self._rollout_acc_deaths is not None

            k_slots = int(self.seat_layout.learner_slots)
            l_acted_b = acted_es[l_env, l_slot]
            l_died_b = l_acted_b & info.died[l_env, l_slot]
            l_surv_b = l_acted_b & (~info.died[l_env, l_slot])
            l_prev = prev_len_f[l_env, l_slot]
            l_surv_delta = l_post - l_prev
            l_death_loss = (l_prev - self._learner_anchor_len).clamp_min(0.0) + start_len_f
            zeros_l = torch.zeros_like(l_prev)
            l_delta = torch.where(
                l_surv_b, l_surv_delta, torch.where(l_died_b, -l_death_loss, zeros_l)
            )
            l_acted_cnt_w = l_acted_b.to(torch.float32).view(self.num_envs, k_slots).sum(dim=1)
            l_delta_sum_w = l_delta.view(self.num_envs, k_slots).sum(dim=1)
            learner_world_rate = torch.where(
                l_acted_cnt_w > 0.0,
                l_delta_sum_w / l_acted_cnt_w.clamp_min(1.0),
                torch.zeros_like(l_delta_sum_w),
            )

            h_env = self.hist_index.env_idx
            h_slot = self.hist_index.slot_idx
            h_acted_b = acted_es[h_env, h_slot]
            h_acted_f = h_acted_b.to(torch.float32)
            h_died_b = h_acted_b & info.died[h_env, h_slot]
            h_surv_b = h_acted_b & (~info.died[h_env, h_slot])
            h_prev = prev_len_f[h_env, h_slot]
            h_post = post_len_f[h_env, h_slot]
            h_surv_delta = h_post - h_prev
            zeros_h = torch.zeros_like(h_prev)
            h_gain = torch.where(h_surv_b, h_surv_delta.clamp_min(0.0), zeros_h)
            h_death_loss = (h_prev - self._hist_anchor_len).clamp_min(0.0) + start_len_f
            h_loss = torch.where(
                h_surv_b,
                (-h_surv_delta).clamp_min(0.0),
                torch.where(h_died_b, h_death_loss, zeros_h),
            )
            h_net = h_gain - h_loss
            h_co_learner = h_acted_f * learner_world_rate[h_env]
            h_kills = h_acted_f * info.kill_credit[h_env, h_slot].to(torch.float32)
            h_deaths = h_died_b.to(torch.float32)

            pool_idx = self._flat_pool_idx_dev
            self._rollout_acc_ticks.scatter_add_(0, pool_idx, h_acted_f)
            self._rollout_acc_member_net_mass.scatter_add_(0, pool_idx, h_net)
            self._rollout_acc_member_gain.scatter_add_(0, pool_idx, h_gain)
            self._rollout_acc_member_loss.scatter_add_(0, pool_idx, h_loss)
            self._rollout_acc_learner_net_mass.scatter_add_(0, pool_idx, h_co_learner)
            self._rollout_acc_kills.scatter_add_(0, pool_idx, h_kills)
            self._rollout_acc_deaths.scatter_add_(0, pool_idx, h_deaths)

            h_spawned = info.life_start[h_env, h_slot]
            self._hist_anchor_len = torch.where(h_spawned, h_post, self._hist_anchor_len)
        elif self.hist_index is not None and self._hist_anchor_len is not None:
            h_env = self.hist_index.env_idx
            h_slot = self.hist_index.slot_idx
            h_post = post_len_f[h_env, h_slot]
            h_spawned = info.life_start[h_env, h_slot]
            self._hist_anchor_len = torch.where(h_spawned, h_post, self._hist_anchor_len)

        self._learner_anchor_len = torch.where(l_spawned, l_post, self._learner_anchor_len)

        if self.reassign_mode == "respawn":
            self._maybe_reassign_respawned_seats(info.life_start)

    def finalize_rollout_stats(self) -> None:
        """Transfer compact ``(P, 7)`` rollout stats once to CPU and update PFSP EMAs."""
        self._sync_device_seats_to_cpu()
        if self._rollout_acc_ticks is None or not self.pool:
            return
        assert self._rollout_acc_member_net_mass is not None
        assert self._rollout_acc_member_gain is not None
        assert self._rollout_acc_member_loss is not None
        assert self._rollout_acc_learner_net_mass is not None
        assert self._rollout_acc_kills is not None
        assert self._rollout_acc_deaths is not None

        mat_cpu = (
            torch.stack(
                (
                    self._rollout_acc_ticks,
                    self._rollout_acc_member_net_mass,
                    self._rollout_acc_member_gain,
                    self._rollout_acc_member_loss,
                    self._rollout_acc_learner_net_mass,
                    self._rollout_acc_kills,
                    self._rollout_acc_deaths,
                ),
                dim=1,
            )
            .detach()
            .cpu()
            .numpy()
        )
        self._rollout_acc_ticks = None
        for idx, member in enumerate(self.pool):
            if idx >= mat_cpu.shape[0]:
                break
            ticks_f, m_net, m_gain, m_loss, l_net, kills_f, deaths_f = mat_cpu[idx]
            ticks_i = int(round(float(ticks_f)))
            if ticks_i <= 0:
                continue
            inv_ticks = 1.0 / float(ticks_i)
            m_rate = float(m_net) * inv_ticks
            l_rate = float(l_net) * inv_ticks
            win_share = _pfsp_learner_win_share(l_rate, m_rate)
            alpha = 0.25 if member.rollouts_observed == 0 else PFSP_EMA_ALPHA
            member.win_rate_ema = (1.0 - alpha) * member.win_rate_ema + alpha * win_share
            member.seat_ticks += ticks_i
            member.member_net_mass += float(m_net)
            member.member_mass_gained += float(m_gain)
            member.member_mass_lost += float(m_loss)
            member.learner_net_mass += float(l_net)
            member.member_kills += int(round(float(kills_f)))
            member.member_deaths += int(round(float(deaths_f)))
            member.rollouts_observed += 1
        self._pool_cdf_cache_key = None

    def stats_summary(self) -> dict[str, Any]:
        """Build structured summary of pool members, PFSP probabilities, and scripted roster."""
        probs = self.sampling_probabilities()
        members_out = [
            member.summary_dict(sample_prob=float(probs[idx]))
            for idx, member in enumerate(self.pool)
        ]
        return {
            "learner_slots": int(self.seat_layout.learner_slots),
            "historical_slots": int(self.historical_slots),
            "scripted_slots": int(self.scripted_slots),
            "sampling": str(self.sampling_mode),
            "pfsp_power": float(self.pfsp_power),
            "reassign_mode": str(self.reassign_mode),
            "pool_size": len(self.pool),
            "max_pool_size": int(self.max_pool_size),
            "eviction": str(self.eviction_mode),
            "self_snapshot_every_updates": int(self.self_snapshot_every_updates),
            "seat_reassignments": int(self.seat_reassignments),
            "scripted_opponents": list(self.scripted_opponents),
            "members": members_out,
        }

    def format_log_line(self, *, update: int) -> str:
        """Format a single-line ``V3_PPO_LEAGUE_STATS`` log entry for job logs."""
        summary = self.stats_summary()
        compact_members = [
            {
                "label": m["label"],
                "p": m["sample_prob"],
                "win_ema": m["learner_win_ema"],
                "net_mass": m["net_mass"],
                "net_1k": m["net_mass_per_1k"],
                "ticks": m["seat_ticks"],
                "k": m["kills"],
                "d": m["deaths"],
            }
            for m in summary["members"]
        ]
        seats_str = (
            f"{summary['learner_slots']}/{summary['historical_slots']}/{summary['scripted_slots']}"
        )
        pool_str = f"{summary['pool_size']}/{summary['max_pool_size']}"
        return (
            f"V3_PPO_LEAGUE_STATS update={int(update)} "
            f"seats={seats_str} sampling={summary['sampling']} "
            f"reassign={summary['reassign_mode']} pool_size={pool_str} "
            f"scripted={json.dumps(summary['scripted_opponents'])} "
            f"members={json.dumps(compact_members, separators=(',', ':'))}"
        )

    def export_self_snapshots(self, *, compact_bf16: bool = False) -> list[dict[str, Any]]:
        """Export frozen actor weights for ``self_snapshot`` pool members (bf16 for LIGHT)."""
        out: list[dict[str, Any]] = []
        for m in self.pool:
            if m.origin == "self_snapshot":
                out.append(
                    {
                        "member_id": int(m.member_id),
                        "label": str(m.label),
                        "net_size": str(m.net_size),
                        "actor_chunk_learners": int(m.actor_chunk_learners),
                        "source_sha256": str(m.source_sha256),
                        "updates_completed": int(m.updates_completed),
                        "actor_dtype": "bfloat16" if compact_bf16 else "float32",
                        "obs_layout": m.obs_layout.to_dict(),
                        "actor_state_dict": _extract_actor_cpu_state_dict(
                            m.model, compact_bf16=compact_bf16
                        ),
                    }
                )
        return out

    def state_dict(self) -> dict[str, Any]:
        """Serialize PFSP stats, ``opp_gen`` RNG state, seat assignments, and control anchors."""
        return {
            "version": 2,
            "resample_counter": int(self.resample_counter),
            "stream_seen_count": int(self.stream_seen_count),
            "next_member_id": int(self._next_member_id),
            "seeded_fallback_placeholder": bool(self._seeded_fallback_placeholder),
            "seat_reassignments": int(self.seat_reassignments),
            "opp_gen_state": self.opp_gen.get_state().detach().cpu().clone(),
            "world_hist_pool_idx": self._world_hist_pool_idx.tolist(),
            "world_script_bot_idx": self._world_script_bot_idx.tolist(),
            "hist_reassign_count": self._hist_reassign_count.tolist(),
            "script_reassign_count": self._script_reassign_count.tolist(),
            "hist_anchor_len": (
                self._hist_anchor_len.detach().cpu().clone()
                if self._hist_anchor_len is not None
                else None
            ),
            "learner_anchor_len": self._learner_anchor_len.detach().cpu().clone(),
            "member_stats": [
                {
                    "member_id": int(m.member_id),
                    "label": str(m.label),
                    "origin": str(m.origin),
                    "net_size": str(m.net_size),
                    "actor_chunk_learners": int(m.actor_chunk_learners),
                    "source_sha256": str(m.source_sha256),
                    "updates_completed": int(m.updates_completed),
                    "win_rate_ema": float(m.win_rate_ema),
                    "rollouts_observed": int(m.rollouts_observed),
                    "seat_ticks": int(m.seat_ticks),
                    "member_net_mass": float(m.member_net_mass),
                    "member_mass_gained": float(m.member_mass_gained),
                    "member_mass_lost": float(m.member_mass_lost),
                    "learner_net_mass": float(m.learner_net_mass),
                    "member_kills": int(m.member_kills),
                    "member_deaths": int(m.member_deaths),
                }
                for m in self.pool
            ],
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        self_snapshots: Sequence[Mapping[str, Any]] | None = None,
        exact_seats: bool = True,
        restore_rng: bool = True,
    ) -> None:
        """Restore PFSP stats, ``opp_gen``, pool roster, and (when ``exact_seats``) seat state."""
        if not isinstance(state, Mapping):
            return

        with preserve_rng_state():
            saved_list = state.get("member_stats")
            if self_snapshots is not None and isinstance(saved_list, list):
                staged_by_sha = {m.source_sha256: m for m in self._initial_staged_members}
                staged_by_lbl = {m.label: m for m in self._initial_staged_members}
                snap_by_id = {
                    int(s["member_id"]): s
                    for s in self_snapshots
                    if isinstance(s, Mapping) and "member_id" in s and "actor_state_dict" in s
                }
                snap_by_sha = {
                    str(s["source_sha256"]): s
                    for s in self_snapshots
                    if isinstance(s, Mapping) and s.get("source_sha256") and "actor_state_dict" in s
                }
                rebuilt_pool: list[HistoricalPoolMember] = []
                restored_snaps_only: list[HistoricalPoolMember] = []
                rebuilt_staged_shas: set[str] = set()
                can_rebuild_all = True
                for entry in saved_list:
                    if not isinstance(entry, Mapping):
                        can_rebuild_all = False
                        continue
                    origin = str(entry.get("origin", "staged"))
                    sha = str(entry.get("source_sha256", ""))
                    lbl = str(entry.get("label", ""))
                    m_id = int(entry.get("member_id", len(rebuilt_pool)))
                    if origin == "self_snapshot":
                        snap = snap_by_id.get(m_id) or snap_by_sha.get(sha)
                        if snap is None:
                            can_rebuild_all = False
                            continue
                        snap_net = str(snap.get("net_size", self.cfg.net_size))
                        net_sz: NetSize = "S"
                        if snap_net in VALID_NET_SIZES:
                            net_sz = snap_net  # type: ignore[assignment]
                        model_s = _build_frozen_actor_from_cpu_state(
                            snap["actor_state_dict"],
                            net_size=net_sz,
                            cfg=self.cfg,
                            device=self.device,
                        )
                        raw_snap_layout = snap.get("obs_layout")
                        if isinstance(raw_snap_layout, dict):
                            snap_layout = ObsLayout.from_dict(raw_snap_layout)
                        elif model_s.cfg.in_channels == self.obs_layout.channels:
                            snap_layout = self.obs_layout
                        else:
                            snap_layout = obs_layout_from_game_config(
                                self.cfg.game_config,
                                obs_config=ObsConfig(
                                    ttv_channels=(
                                        model_s.cfg.in_channels == NUM_RASTER_CHANNELS_WITH_TTV
                                    )
                                ),
                            )
                        if snap_layout.geometry_key() != self.obs_layout.geometry_key():
                            can_rebuild_all = False
                            continue
                        member_obj = HistoricalPoolMember(
                            member_id=m_id,
                            label=lbl,
                            origin="self_snapshot",
                            net_size=net_sz,
                            actor_chunk_learners=int(
                                entry.get(
                                    "actor_chunk_learners",
                                    default_actor_chunk_learners(net_sz),
                                )
                            ),
                            source_sha256=sha,
                            updates_completed=int(entry.get("updates_completed", 0)),
                            model=model_s,
                            obs_layout=snap_layout,
                        )
                        _apply_member_stat_entry(member_obj, entry)
                        restored_snaps_only.append(member_obj)
                    else:
                        base_m = staged_by_sha.get(sha) or staged_by_lbl.get(lbl)
                        if base_m is None:
                            can_rebuild_all = False
                            continue
                        rebuilt_staged_shas.add(base_m.source_sha256)
                        member_obj = HistoricalPoolMember(
                            member_id=m_id,
                            label=lbl or base_m.label,
                            origin="staged",
                            net_size=base_m.net_size,
                            actor_chunk_learners=base_m.actor_chunk_learners,
                            source_sha256=base_m.source_sha256,
                            updates_completed=base_m.updates_completed,
                            model=base_m.model,
                            obs_layout=base_m.obs_layout,
                        )
                        _apply_member_stat_entry(member_obj, entry)
                    rebuilt_pool.append(member_obj)
                all_init_shas = {m.source_sha256 for m in self._initial_staged_members}
                has_new_staged = bool(all_init_shas - rebuilt_staged_shas)
                if (
                    can_rebuild_all
                    and (exact_seats or not has_new_staged)
                    and len(rebuilt_pool) <= self.max_pool_size
                ):
                    self.pool = rebuilt_pool
                elif not exact_seats and restored_snaps_only:
                    by_sha = {
                        str(entry.get("source_sha256")): entry
                        for entry in saved_list
                        if isinstance(entry, Mapping) and entry.get("source_sha256")
                    }
                    by_label = {
                        str(entry.get("label")): entry
                        for entry in saved_list
                        if isinstance(entry, Mapping) and entry.get("label")
                    }
                    merged_pool: list[HistoricalPoolMember] = []
                    for base_m in self._initial_staged_members:
                        staged_copy = HistoricalPoolMember(
                            member_id=base_m.member_id,
                            label=base_m.label,
                            origin="staged",
                            net_size=base_m.net_size,
                            actor_chunk_learners=base_m.actor_chunk_learners,
                            source_sha256=base_m.source_sha256,
                            updates_completed=base_m.updates_completed,
                            model=base_m.model,
                            obs_layout=base_m.obs_layout,
                        )
                        match_s = by_sha.get(base_m.source_sha256) or by_label.get(base_m.label)
                        if match_s is not None:
                            _apply_member_stat_entry(staged_copy, match_s)
                        merged_pool.append(staged_copy)
                    rem_cap = max(0, self.max_pool_size - len(merged_pool))
                    if rem_cap > 0:
                        merged_pool.extend(restored_snaps_only[-rem_cap:])
                    self.pool = merged_pool
            elif isinstance(saved_list, list):
                by_sha = {
                    str(entry.get("source_sha256")): entry
                    for entry in saved_list
                    if isinstance(entry, Mapping) and entry.get("source_sha256")
                }
                by_label = {
                    str(entry.get("label")): entry
                    for entry in saved_list
                    if isinstance(entry, Mapping) and entry.get("label")
                }
                for member in self.pool:
                    match = by_sha.get(member.source_sha256) or by_label.get(member.label)
                    if match is not None:
                        _apply_member_stat_entry(member, match)

        self.resample_counter = int(state.get("resample_counter", self.resample_counter))
        self.stream_seen_count = max(
            len(self.pool), int(state.get("stream_seen_count", self.stream_seen_count))
        )
        self._next_member_id = max(
            len(self.pool),
            max((m.member_id + 1 for m in self.pool), default=0),
            int(state.get("next_member_id", self._next_member_id)),
        )
        if "seeded_fallback_placeholder" in state:
            self._seeded_fallback_placeholder = bool(state["seeded_fallback_placeholder"])
        if "seat_reassignments" in state:
            self.seat_reassignments = int(state["seat_reassignments"])

        opp_gen_state = state.get("opp_gen_state")
        if restore_rng and isinstance(opp_gen_state, torch.Tensor):
            self.opp_gen.set_state(opp_gen_state.to(device="cpu", dtype=torch.uint8))

        restored_exact_seats = False
        if exact_seats:
            hist_ok = self.historical_slots == 0
            raw_hist_idx = state.get("world_hist_pool_idx")
            if self.historical_slots > 0 and isinstance(raw_hist_idx, list) and self.pool:
                arr_h = np.asarray(raw_hist_idx, dtype=np.int64)
                if (
                    arr_h.shape == (self.num_envs, self.historical_slots)
                    and int(arr_h.min()) >= 0
                    and int(arr_h.max()) < len(self.pool)
                ):
                    self._world_hist_pool_idx = arr_h.copy()
                    raw_h_cnt = state.get("hist_reassign_count")
                    if isinstance(raw_h_cnt, list):
                        arr_hc = np.asarray(raw_h_cnt, dtype=np.int64)
                        if arr_hc.shape == arr_h.shape:
                            self._hist_reassign_count = arr_hc.copy()
                    hist_ok = True

            script_ok = self.scripted_slots == 0
            raw_script_idx = state.get("world_script_bot_idx")
            if (
                self.scripted_slots > 0
                and isinstance(raw_script_idx, list)
                and self.scripted_opponents
            ):
                arr_s = np.asarray(raw_script_idx, dtype=np.int64)
                if (
                    arr_s.shape == (self.num_envs, self.scripted_slots)
                    and int(arr_s.min()) >= 0
                    and int(arr_s.max()) < len(self.scripted_opponents)
                ):
                    self._world_script_bot_idx = arr_s.copy()
                    raw_s_cnt = state.get("script_reassign_count")
                    if isinstance(raw_s_cnt, list):
                        arr_sc = np.asarray(raw_s_cnt, dtype=np.int64)
                        if arr_sc.shape == arr_s.shape:
                            self._script_reassign_count = arr_sc.copy()
                    script_ok = True

            if hist_ok and script_ok:
                saved_h_anc = state.get("hist_anchor_len")
                if (
                    self._hist_anchor_len is not None
                    and isinstance(saved_h_anc, torch.Tensor)
                    and tuple(saved_h_anc.shape) == tuple(self._hist_anchor_len.shape)
                ):
                    self._hist_anchor_len = saved_h_anc.to(
                        device=self.device, dtype=torch.float32
                    ).clone()
                saved_l_anc = state.get("learner_anchor_len")
                if isinstance(saved_l_anc, torch.Tensor) and tuple(saved_l_anc.shape) == tuple(
                    self._learner_anchor_len.shape
                ):
                    self._learner_anchor_len = saved_l_anc.to(
                        device=self.device, dtype=torch.float32
                    ).clone()
                self._rebuild_device_caches()
                restored_exact_seats = True

        if not restored_exact_seats and (self.pool or self.scripted_slots > 0):
            self.resample_worlds(sim=self._sim_ref)


def _apply_member_stat_entry(member: HistoricalPoolMember, entry: Mapping[str, Any]) -> None:
    """Restore saved scalar PFSP and telemetry counters onto ``member``."""
    member.win_rate_ema = float(entry.get("win_rate_ema", member.win_rate_ema))
    member.rollouts_observed = int(entry.get("rollouts_observed", member.rollouts_observed))
    member.seat_ticks = int(entry.get("seat_ticks", member.seat_ticks))
    member.member_net_mass = float(entry.get("member_net_mass", member.member_net_mass))
    member.member_mass_gained = float(entry.get("member_mass_gained", member.member_mass_gained))
    member.member_mass_lost = float(entry.get("member_mass_lost", member.member_mass_lost))
    member.learner_net_mass = float(entry.get("learner_net_mass", member.learner_net_mass))
    member.member_kills = int(entry.get("member_kills", member.member_kills))
    member.member_deaths = int(entry.get("member_deaths", member.member_deaths))
