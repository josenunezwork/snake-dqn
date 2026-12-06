"""Mixed-seat opponent league (frozen historical pool + scripted bots + PFSP) for Game V3.1 PPO."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.game_v3.obs import LearnerIndex, ObservationBatch, allocate_obs_batch, build_obs
from research.game_v3.rng import rng_u63_np
from research.game_v3.sim import GameV3Sim, StepInfo
from research.v3_ppo.config import (
    LeaguePoolEviction,
    LeagueSamplingMode,
    NetSize,
    ObsLayout,
    OpponentPolicy,
    V3PPOConfig,
    default_actor_chunk_learners,
    obs_layout_from_game_config,
)
from research.v3_ppo.eval import scripted_opponent_actions
from research.v3_ppo.net import EgoMultiScaleNet, EgoMultiScaleNetConfig

LEAGUE_SEAT_STREAM_ID: int = 7101
LEAGUE_RESERVOIR_STREAM_ID: int = 7102
LEAGUE_SAMPLE_STREAM_ID: int = 7103
LEAGUE_ACT_GEN_SALT: int = 7104
PFSP_EMA_ALPHA: float = 0.15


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
    """Frozen neural opponent policy in the league historical pool plus running PFSP statistics."""

    member_id: int
    label: str
    origin: str  # "staged" | "self_snapshot"
    net_size: NetSize
    actor_chunk_learners: int
    source_sha256: str
    updates_completed: int
    model: EgoMultiScaleNet
    win_rate_ema: float = 0.5
    rollouts_observed: int = 0
    seat_ticks: int = 0
    learner_mass_sum: float = 0.0
    member_mass_sum: float = 0.0
    member_kills: int = 0
    member_deaths: int = 0

    def summary_dict(self, *, sample_prob: float) -> dict[str, Any]:
        """Return compact JSON-serializable telemetry dictionary for logs and result summaries."""
        denom = self.learner_mass_sum + self.member_mass_sum
        cum_win_share = (self.learner_mass_sum / denom) if denom > 0.0 else 0.5
        mean_len = (self.member_mass_sum / float(self.seat_ticks)) if self.seat_ticks > 0 else 0.0
        return {
            "member_id": int(self.member_id),
            "label": str(self.label),
            "origin": str(self.origin),
            "net_size": str(self.net_size),
            "updates_completed": int(self.updates_completed),
            "source_sha256": str(self.source_sha256[:16]),
            "sample_prob": round(float(sample_prob), 4),
            "learner_win_ema": round(float(self.win_rate_ema), 4),
            "cum_learner_mass_share": round(float(cum_win_share), 4),
            "mean_alive_length": round(float(mean_len), 2),
            "rollouts": int(self.rollouts_observed),
            "seat_ticks": int(self.seat_ticks),
            "kills": int(self.member_kills),
            "deaths": int(self.member_deaths),
        }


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
    net_cfg = EgoMultiScaleNetConfig.from_size(
        cfg.net_size,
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
    return cloned, hasher.hexdigest()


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

    expected_game_dict = cfg.game_config.to_dict()
    members: list[HistoricalPoolMember] = []
    for idx, pol in enumerate(loaded_policies):
        pol_game_dict = pol.ckpt_config.game_config.to_dict()
        if pol_game_dict != expected_game_dict:
            raise ValueError(
                f"Historical pool policy {pol.label!r} ({pol.source_checkpoint_path}) "
                f"game_config does not match current trainer game_config"
            )
        if pol.obs_layout != obs_layout:
            raise ValueError(
                f"Historical pool policy {pol.label!r} obs_layout {pol.obs_layout.to_dict()} "
                f"does not match trainer obs_layout {obs_layout.to_dict()}"
            )
        _freeze_model(pol.model)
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
        self.device = sim.device
        self.seed = int(cfg.seed)
        self.num_envs = int(sim.E)
        self.num_snakes = int(sim.N)
        self.seat_layout = seat_layout
        self.obs_layout = (
            obs_layout if obs_layout is not None else obs_layout_from_game_config(cfg.game_config)
        )
        self.historical_slots = int(seat_layout.historical_slots)
        self.scripted_slots = int(seat_layout.scripted_slots)
        self.scripted_opponents: tuple[OpponentPolicy, ...] = cfg.resolved_league_scripted_opponents
        self.sampling_mode: LeagueSamplingMode = cfg.league_sampling
        self.pfsp_power: float = float(cfg.league_pfsp_power)
        self.max_pool_size: int = int(cfg.league_max_pool_size)
        self.eviction_mode: LeaguePoolEviction = cfg.league_pool_eviction
        self.self_snapshot_every_updates: int = int(cfg.league_self_snapshot_every_updates)
        self.resample_every_updates: int = int(cfg.league_resample_every_updates)

        if len(initial_members) > self.max_pool_size:
            raise ValueError(
                f"Initial historical pool size ({len(initial_members)}) exceeds "
                f"league_max_pool_size ({self.max_pool_size})"
            )
        self.pool: list[HistoricalPoolMember] = list(initial_members)
        self._next_member_id: int = len(self.pool)
        self.stream_seen_count: int = len(self.pool)
        self._seeded_fallback_placeholder: bool = False
        self.resample_counter: int = 0

        self.opp_gen = torch.Generator(device=self.device)
        self.opp_gen.manual_seed(int(self.seed) + LEAGUE_ACT_GEN_SALT)

        self.hist_index: LearnerIndex | None = None
        self._hist_obs: ObservationBatch | None = None
        if self.historical_slots > 0:
            self.hist_index = LearnerIndex(sim, seat_layout.historical_mask)
            self._hist_obs = allocate_obs_batch(sim, self.hist_index)

        script_slots_list: list[np.ndarray] = []
        if self.scripted_slots > 0:
            script_mask_cpu = seat_layout.scripted_mask.detach().cpu().numpy()
            for env_i in range(self.num_envs):
                script_slots_list.append(np.nonzero(script_mask_cpu[env_i])[0].astype(np.int64))
            self._script_slots_by_world = np.stack(script_slots_list, axis=0)
        else:
            self._script_slots_by_world = np.zeros((self.num_envs, 0), dtype=np.int64)

        self._world_hist_pool_idx = np.zeros((self.num_envs, self.historical_slots), dtype=np.int64)
        self._world_script_bot_idx = np.zeros((self.num_envs, self.scripted_slots), dtype=np.int64)
        self._flat_pool_idx_dev: torch.Tensor | None = None
        self._active_hist_groups: list[tuple[int, torch.Tensor]] = []
        self._active_script_groups: list[tuple[OpponentPolicy, torch.Tensor, torch.Tensor]] = []

        # Per-rollout GPU accumulators (flushed once at rollout end; zero per-tick host syncs)
        self._rollout_acc_ticks: torch.Tensor | None = None
        self._rollout_acc_member_mass: torch.Tensor | None = None
        self._rollout_acc_learner_mass: torch.Tensor | None = None
        self._rollout_acc_kills: torch.Tensor | None = None
        self._rollout_acc_deaths: torch.Tensor | None = None

        if self.pool or self.scripted_slots > 0:
            self.resample_worlds()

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
        )
        self._next_member_id += 1
        self.stream_seen_count += 1
        self.pool.append(member)
        self._seeded_fallback_placeholder = True
        self.resample_worlds()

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
    ) -> None:
        """Deterministically sample historical pool & scripted bots for ``world_indices``."""
        if world_indices is None:
            envs = np.arange(self.num_envs, dtype=np.int64)
        else:
            envs = np.asarray(world_indices, dtype=np.int64).reshape(-1)
        if envs.size == 0:
            return

        self.resample_counter += 1
        salt_base = int(self.resample_counter) * 1_000_003

        if self.historical_slots > 0 and self.pool:
            probs = self.sampling_probabilities()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            h_slots = np.arange(self.historical_slots, dtype=np.int64)
            scale = float(1 << 63)
            for env_i in envs.tolist():
                draws = rng_u63_np(
                    self.seed,
                    LEAGUE_SAMPLE_STREAM_ID,
                    salt_base + int(env_i),
                    h_slots,
                )
                u = draws.astype(np.float64) / scale
                chosen = np.searchsorted(cdf, u, side="right")
                chosen = np.clip(chosen, 0, len(self.pool) - 1)
                self._world_hist_pool_idx[int(env_i), :] = chosen

        if self.scripted_slots > 0 and self.scripted_opponents:
            n_bots = len(self.scripted_opponents)
            s_slots = np.arange(self.scripted_slots, dtype=np.int64)
            base_reps = self.scripted_slots // n_bots
            rem = self.scripted_slots % n_bots
            for env_i in envs.tolist():
                items: list[int] = list(range(n_bots)) * base_reps
                if rem > 0:
                    rem_draws = rng_u63_np(
                        self.seed,
                        LEAGUE_SAMPLE_STREAM_ID + 10,
                        salt_base + int(env_i),
                        np.arange(rem, dtype=np.int64),
                    )
                    for d_val in rem_draws.tolist():
                        items.append(int(d_val) % n_bots)
                perm_draws = rng_u63_np(
                    self.seed,
                    LEAGUE_SAMPLE_STREAM_ID + 20,
                    salt_base + int(env_i),
                    s_slots,
                )
                order = np.argsort(perm_draws, kind="mergesort")
                arr = np.asarray(items, dtype=np.int64)[order]
                self._world_script_bot_idx[int(env_i), :] = arr

        self._rebuild_device_caches()

    def _rebuild_device_caches(self) -> None:
        """Precompute device index groups for zero-sync batched historical & scripted inference."""
        self._active_hist_groups.clear()
        if self.historical_slots > 0 and self.pool:
            flat_idx = self._world_hist_pool_idx.reshape(-1)
            self._flat_pool_idx_dev = torch.as_tensor(
                flat_idx, dtype=torch.long, device=self.device
            )
            for p_idx in range(len(self.pool)):
                rows = np.nonzero(flat_idx == p_idx)[0]
                if rows.size > 0:
                    self._active_hist_groups.append(
                        (p_idx, torch.as_tensor(rows, dtype=torch.long, device=self.device))
                    )
        else:
            self._flat_pool_idx_dev = None

        self._active_script_groups.clear()
        if self.scripted_slots > 0 and self.scripted_opponents:
            for b_idx, bot_name in enumerate(self.scripted_opponents):
                env_pos, sub_pos = np.nonzero(self._world_script_bot_idx == b_idx)
                if env_pos.size > 0:
                    slot_pos = self._script_slots_by_world[env_pos, sub_pos]
                    self._active_script_groups.append(
                        (
                            bot_name,
                            torch.as_tensor(env_pos, dtype=torch.long, device=self.device),
                            torch.as_tensor(slot_pos, dtype=torch.long, device=self.device),
                        )
                    )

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
            win_rate_ema=init_win,
        )
        self._next_member_id += 1

        if self._seeded_fallback_placeholder and len(self.pool) == 1:
            self._seeded_fallback_placeholder = False
            self.pool[0] = member
            self.resample_worlds()
            return member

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

        self.resample_worlds()
        return member

    def maybe_step_update_hooks(
        self,
        raw_model: EgoMultiScaleNet,
        *,
        updates_completed: int,
    ) -> HistoricalPoolMember | None:
        """Run periodic self-snapshot insertion and opponent seat resampling after an update."""
        added: HistoricalPoolMember | None = None
        if (
            self.historical_slots > 0
            and self.self_snapshot_every_updates > 0
            and int(updates_completed) > 0
            and int(updates_completed) % self.self_snapshot_every_updates == 0
        ):
            added = self.add_self_snapshot(raw_model, updates_completed=updates_completed)
        elif (
            self.resample_every_updates > 0
            and int(updates_completed) > 0
            and int(updates_completed) % self.resample_every_updates == 0
        ):
            self.resample_worlds()
        return added

    def begin_rollout_stats(self) -> None:
        """Zero per-rollout GPU stat accumulators before ``collect_rollout``."""
        p_cnt = len(self.pool)
        if self.historical_slots <= 0 or p_cnt == 0:
            self._rollout_acc_ticks = None
            return
        self._rollout_acc_ticks = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)
        self._rollout_acc_member_mass = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_learner_mass = torch.zeros(
            (p_cnt,), dtype=torch.float32, device=self.device
        )
        self._rollout_acc_kills = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)
        self._rollout_acc_deaths = torch.zeros((p_cnt,), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def fill_opponent_actions(
        self,
        sim: GameV3Sim,
        world_actions: torch.Tensor,
    ) -> int:
        """Populate non-learner seats of ``world_actions`` in-place; return obs builds executed."""
        obs_builds = 0
        if self.historical_slots > 0:
            if not self.pool:
                raise RuntimeError(
                    "LeagueManager has historical_slots > 0 but historical pool is empty"
                )
            assert self.hist_index is not None and self._hist_obs is not None
            obs_h = build_obs(sim, learner_index=self.hist_index, out=self._hist_obs)
            obs_builds = 1
            m_hist = self.hist_index.count
            hist_actions = torch.zeros((m_hist,), dtype=torch.long, device=self.device)
            for p_idx, row_idx in self._active_hist_groups:
                member = self.pool[p_idx]
                sub_s1 = obs_h.raster_s1.index_select(0, row_idx)
                sub_s4 = obs_h.raster_s4.index_select(0, row_idx)
                sub_s16 = obs_h.raster_s16.index_select(0, row_idx)
                sub_sc = obs_h.scalars.index_select(0, row_idx)
                sub_mk = obs_h.action_mask.index_select(0, row_idx)
                n_rows = int(row_idx.shape[0])
                chunk = max(1, min(n_rows, int(member.actor_chunk_learners)))
                if chunk == n_rows:
                    act_out = member.model.act(
                        sub_s1,
                        sub_s4,
                        sub_s16,
                        sub_sc,
                        action_mask=sub_mk,
                        greedy=False,
                        generator=self.opp_gen,
                        compute_values=False,
                    )
                    hist_actions.index_copy_(0, row_idx, act_out.actions)
                else:
                    sub_acts = torch.empty((n_rows,), dtype=torch.long, device=self.device)
                    for start in range(0, n_rows, chunk):
                        end = min(n_rows, start + chunk)
                        act_out = member.model.act(
                            sub_s1[start:end],
                            sub_s4[start:end],
                            sub_s16[start:end],
                            sub_sc[start:end],
                            action_mask=sub_mk[start:end],
                            greedy=False,
                            generator=self.opp_gen,
                            compute_values=False,
                        )
                        sub_acts[start:end] = act_out.actions
                    hist_actions.index_copy_(0, row_idx, sub_acts)
            world_actions[self.hist_index.env_idx, self.hist_index.slot_idx] = hist_actions

        if self.scripted_slots > 0:
            for bot_name, b_env_idx, b_slot_idx in self._active_script_groups:
                bot_acts = scripted_opponent_actions(sim, bot_name)
                world_actions[b_env_idx, b_slot_idx] = bot_acts[b_env_idx, b_slot_idx]

        return obs_builds

    @torch.no_grad()
    def record_step_stats(
        self,
        *,
        info: StepInfo,
        acted_es: torch.Tensor,
        learner_index: LearnerIndex,
    ) -> None:
        """Accumulate per-member mass share, kills, and deaths on GPU without host syncs."""
        if (
            self._rollout_acc_ticks is None
            or self.hist_index is None
            or self._flat_pool_idx_dev is None
        ):
            return
        assert self._rollout_acc_member_mass is not None
        assert self._rollout_acc_learner_mass is not None
        assert self._rollout_acc_kills is not None
        assert self._rollout_acc_deaths is not None

        post_len_f = info.length.to(torch.float32)
        k_slots = int(self.seat_layout.learner_slots)
        learner_world_mean = (
            post_len_f[learner_index.env_idx, learner_index.slot_idx]
            .view(self.num_envs, k_slots)
            .mean(dim=1)
        )
        h_env = self.hist_index.env_idx
        h_slot = self.hist_index.slot_idx
        h_acted_f = acted_es[h_env, h_slot].to(torch.float32)
        h_len = post_len_f[h_env, h_slot]
        h_co_learner = learner_world_mean[h_env]
        h_kills = h_acted_f * info.kill_credit[h_env, h_slot].to(torch.float32)
        h_deaths = (acted_es[h_env, h_slot] & info.died[h_env, h_slot]).to(torch.float32)
        ones = torch.ones_like(h_len)

        pool_idx = self._flat_pool_idx_dev
        self._rollout_acc_ticks.scatter_add_(0, pool_idx, ones)
        self._rollout_acc_member_mass.scatter_add_(0, pool_idx, h_len)
        self._rollout_acc_learner_mass.scatter_add_(0, pool_idx, h_co_learner)
        self._rollout_acc_kills.scatter_add_(0, pool_idx, h_kills)
        self._rollout_acc_deaths.scatter_add_(0, pool_idx, h_deaths)

    def finalize_rollout_stats(self) -> None:
        """Transfer compact ``(P, 5)`` rollout stats once to CPU and update PFSP EMAs."""
        if self._rollout_acc_ticks is None or not self.pool:
            return
        assert self._rollout_acc_member_mass is not None
        assert self._rollout_acc_learner_mass is not None
        assert self._rollout_acc_kills is not None
        assert self._rollout_acc_deaths is not None

        mat_cpu = (
            torch.stack(
                (
                    self._rollout_acc_ticks,
                    self._rollout_acc_member_mass,
                    self._rollout_acc_learner_mass,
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
            ticks_f, m_mass, l_mass, kills_f, deaths_f = mat_cpu[idx]
            ticks_i = int(round(float(ticks_f)))
            if ticks_i <= 0:
                continue
            member.seat_ticks += ticks_i
            member.member_mass_sum += float(m_mass)
            member.learner_mass_sum += float(l_mass)
            member.member_kills += int(round(float(kills_f)))
            member.member_deaths += int(round(float(deaths_f)))
            denom = float(l_mass) + float(m_mass)
            if denom > 1.0e-6:
                win_share = float(l_mass) / denom
                alpha = 0.25 if member.rollouts_observed == 0 else PFSP_EMA_ALPHA
                member.win_rate_ema = (1.0 - alpha) * member.win_rate_ema + alpha * win_share
            member.rollouts_observed += 1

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
            "pool_size": len(self.pool),
            "max_pool_size": int(self.max_pool_size),
            "eviction": str(self.eviction_mode),
            "self_snapshot_every_updates": int(self.self_snapshot_every_updates),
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
                "len": m["mean_alive_length"],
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
            f"seats={seats_str} sampling={summary['sampling']} pool_size={pool_str} "
            f"scripted={json.dumps(summary['scripted_opponents'])} "
            f"members={json.dumps(compact_members, separators=(',', ':'))}"
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize lightweight PFSP stats and RNG counters for checkpointing."""
        return {
            "resample_counter": int(self.resample_counter),
            "stream_seen_count": int(self.stream_seen_count),
            "member_stats": [
                {
                    "label": m.label,
                    "source_sha256": m.source_sha256,
                    "win_rate_ema": float(m.win_rate_ema),
                    "rollouts_observed": int(m.rollouts_observed),
                    "seat_ticks": int(m.seat_ticks),
                    "learner_mass_sum": float(m.learner_mass_sum),
                    "member_mass_sum": float(m.member_mass_sum),
                    "member_kills": int(m.member_kills),
                    "member_deaths": int(m.member_deaths),
                }
                for m in self.pool
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore PFSP stats for matching pool members and advance sampling salt."""
        if not isinstance(state, Mapping):
            return
        self.resample_counter = max(self.resample_counter, int(state.get("resample_counter", 0)))
        self.stream_seen_count = max(
            self.stream_seen_count, int(state.get("stream_seen_count", len(self.pool)))
        )
        saved_list = state.get("member_stats")
        if isinstance(saved_list, list):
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
                    member.win_rate_ema = float(match.get("win_rate_ema", member.win_rate_ema))
                    member.rollouts_observed = int(
                        match.get("rollouts_observed", member.rollouts_observed)
                    )
                    member.seat_ticks = int(match.get("seat_ticks", member.seat_ticks))
                    member.learner_mass_sum = float(
                        match.get("learner_mass_sum", member.learner_mass_sum)
                    )
                    member.member_mass_sum = float(
                        match.get("member_mass_sum", member.member_mass_sum)
                    )
                    member.member_kills = int(match.get("member_kills", member.member_kills))
                    member.member_deaths = int(match.get("member_deaths", member.member_deaths))
        if self.pool or self.scripted_slots > 0:
            self.resample_worlds()
