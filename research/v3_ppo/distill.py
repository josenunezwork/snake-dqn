"""Online on-policy (DAgger-style) distillation of a frozen teacher into a student policy.

The student acts in the batched Game V3.1 simulator exactly as in PPO training (same seat
layout, league opponents, world resets and checkpoints); a frozen teacher labels every
student state it visits. The student then minimises

``kl_coef * T^2 * KL(teacher_T || student_T)`` over the masked 10-action policy, plus
``value_coef *`` a value distillation term (``ce``: cross-entropy to the teacher's 255-bin
symlog value distribution, reported as a KL so it is 0 at a perfect match; ``mse``: squared
error of the decoded symlog value), plus ``ppo_coef *`` the normal PPO loss (clipped policy
surrogate, symlog value loss to the GAE returns, entropy bonus) so the student can keep
improving once it matches the teacher.

Teacher and student net sizes may differ (any :data:`research.v3_ppo.config.NET_PRESETS`
entry; the teacher's size, obs layout and value bins come from its own checkpoint). When the
two observation layouts differ, the teacher gets its own ``build_obs`` each tick.

Student checkpoints are ordinary ``light_u*.pt`` files (one extra ``distill`` provenance key),
so ``arena_eval``, the league and ``ppo`` continuations load them unchanged. The job loop is
:func:`research.v3_ppo.job.run_training_job`; ``prepare --mode distill`` packages it for Colab.

CLI (``python -m research.v3_ppo.distill``): every ``research.v3_ppo.ppo`` flag, plus
``--teacher``, ``--student-init`` and ``--distill-json`` (env ``V3_PPO_DISTILL_JSON``). On
Colab the teacher and student-init files come from the verified ledger in ``--input-dir``.
``python -m research.v3_ppo.distill agreement --teacher T --student S`` measures greedy
action agreement and KL between two policies on states the student visits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from research.arena_ppo.runtime import normalize_device, phase_stamp, sha256_file
from research.game_v3.obs import LearnerIndex, ObservationBatch, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval_common import LoadedEvalPolicy
from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.config import (
    V3_PPO_NAMESPACE,
    ObsLayout,
    V3PPOConfig,
    default_actor_chunk_learners,
    estimate_actor_chunk_temp_bytes,
    get_net_preset,
    obs_layout_from_ppo_config,
)
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state
from research.v3_ppo.exports import artifact_or_sidecar_exists, write_create_only_json
from research.v3_ppo.job import build_arg_parser as build_train_arg_parser
from research.v3_ppo.job import resolve_effective_train_config, run_training_job
from research.v3_ppo.league import HistoricalPoolMember
from research.v3_ppo.net import EgoMultiScaleNet, symlog_two_hot_loss
from research.v3_ppo.trainer import StopRequestedError, V3PPOTrainer

V3_PPO_DISTILL_SCHEMA = "v3-ppo-distill/v1"
DISTILL_VALUE_LOSSES: tuple[str, ...] = ("ce", "mse", "none")
DISTILL_TEACHER_BUNDLE_RELPATH = "distill_teacher.bundle.pt"
DISTILL_STUDENT_INIT_BUNDLE_RELPATH = "distill_student_init.bundle.pt"
DISTILL_LEDGER_KEYS: tuple[str, str] = ("distill_teacher", "distill_student_init")
DISTILL_CONFIG_JSON_NAME = "distill_config.json"


@dataclass(frozen=True)
class DistillConfig:
    """Distillation loss weights (the ``--distill-json`` / ``V3_PPO_DISTILL_JSON`` keys).

    Attributes:
        kl_coef: Weight of ``T^2 * KL(teacher || student)`` over the masked action policy.
        value_coef: Weight of the value distillation term.
        value_loss: ``ce`` (teacher 255-bin distribution), ``mse`` (decoded symlog value), or
            ``none``.
        ppo_coef: Weight of the full PPO loss (``0`` = pure distillation).
        temperature: Softmax temperature applied to both policies inside the KL term.
        max_grad_norm: Gradient-norm clip for distill updates; ``None`` keeps the training
            config's ``max_grad_norm`` (0.5, tuned for PPO losses, which can starve the KL term).
    """

    kl_coef: float = 1.0
    value_coef: float = 0.5
    value_loss: str = "ce"
    ppo_coef: float = 0.0
    temperature: float = 1.0
    max_grad_norm: float | None = None

    def __post_init__(self) -> None:
        for name in ("kl_coef", "value_coef", "ppo_coef"):
            val = float(getattr(self, name))
            if not (val >= 0.0 and val < float("inf")):
                raise ValueError(f"distill {name} must be finite and >= 0, got {val!r}")
        if self.value_loss not in DISTILL_VALUE_LOSSES:
            raise ValueError(
                f"distill value_loss must be one of {DISTILL_VALUE_LOSSES}, "
                f"got {self.value_loss!r}"
            )
        temp = float(self.temperature)
        if not (temp > 0.0 and temp < float("inf")):
            raise ValueError(f"distill temperature must be finite and > 0, got {temp!r}")
        if float(self.kl_coef) == 0.0 and float(self.ppo_coef) == 0.0:
            raise ValueError("distill kl_coef and ppo_coef cannot both be 0 (no policy loss)")
        if self.max_grad_norm is not None:
            mgn = float(self.max_grad_norm)
            if not (mgn > 0.0 and mgn < float("inf")):
                raise ValueError(f"distill max_grad_norm must be finite and > 0, got {mgn!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return the config as a plain JSON-ready dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DistillConfig:
        """Build a config from ``raw``, refusing unknown keys."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known - {"schema"})
        if unknown:
            raise ValueError(f"Unknown distill config keys: {unknown} (known: {sorted(known)})")
        kwargs: dict[str, Any] = {}
        for key in known & set(raw):
            if key == "value_loss":
                kwargs[key] = str(raw[key])
            elif key == "max_grad_norm" and raw[key] is None:
                kwargs[key] = None
            else:
                kwargs[key] = float(raw[key])
        return cls(**kwargs)


def parse_distill_json(raw: str | Path | Mapping[str, Any] | None) -> DistillConfig:
    """Parse an inline JSON object, a path to a JSON file, or a mapping into a config.

    Args:
        raw: ``None`` (defaults), a mapping, an inline ``{...}`` string, or a file path.

    Returns:
        The validated :class:`DistillConfig`.
    """
    if raw is None:
        return DistillConfig()
    if isinstance(raw, Mapping):
        return DistillConfig.from_dict(raw)
    text = str(raw)
    parsed = json.loads(text if text.lstrip().startswith("{") else Path(text).read_text("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("distill JSON must decode to an object")
    return DistillConfig.from_dict(parsed)


# ---------------------------------------------------------------------------
# Pure loss terms
# ---------------------------------------------------------------------------


def _masked_row_mean(per_row: torch.Tensor, row_mask: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``per_row`` over rows with ``row_mask == 1`` (all rows when ``None``)."""
    if row_mask is None:
        return per_row.mean()
    return (per_row * row_mask).sum() / row_mask.sum().clamp_min(1.0)


def teacher_log_probs(
    teacher_masked_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Return the teacher's tempered log-probabilities from already-masked logits."""
    return F.log_softmax(teacher_masked_logits.float() / float(temperature), dim=-1)


def policy_kl_rows(
    student_masked_logits: torch.Tensor,
    teacher_logp: torch.Tensor,
    safe_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-row ``T^2 * KL(teacher || student)`` over legal actions.

    Args:
        student_masked_logits: ``(B, A)`` float32 student logits, illegal actions already filled
            with :data:`research.v3_ppo.net.MASK_FILL_VALUE`.
        teacher_logp: ``(B, A)`` teacher log-probabilities at the same temperature.
        safe_mask: ``(B, A)`` bool legal-action mask.
        temperature: Softmax temperature.

    Returns:
        ``(B,)`` non-negative KL values (exactly 0 when the two distributions are identical).
    """
    temp = float(temperature)
    s_logp = F.log_softmax(student_masked_logits.float() / temp, dim=-1)
    t_logp = teacher_logp.float()
    terms = (t_logp.exp() * (t_logp - s_logp)).masked_fill(~safe_mask, 0.0)
    return terms.sum(dim=-1) * (temp * temp)


def value_distill_rows(
    student_value_logits: torch.Tensor,
    teacher_value_target: torch.Tensor,
    *,
    kind: str,
    bin_centers: torch.Tensor,
) -> torch.Tensor:
    """Per-row value distillation loss.

    Args:
        student_value_logits: ``(B, bins)`` student value logits.
        teacher_value_target: ``(B, bins)`` teacher value log-probabilities for ``ce``, or
            ``(B,)`` teacher expected symlog value for ``mse``.
        kind: ``ce`` (KL to the teacher distribution; gradient equals cross-entropy) or ``mse``.
        bin_centers: Student symlog bin centers.

    Returns:
        ``(B,)`` losses, 0 where the student matches the teacher.
    """
    if kind == "ce":
        s_logp = F.log_softmax(student_value_logits.float(), dim=-1)
        t_logp = teacher_value_target.float()
        return (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
    if kind == "mse":
        probs = F.softmax(student_value_logits.float(), dim=-1)
        s_sym = torch.sum(probs * bin_centers.to(probs.dtype), dim=-1)
        return (s_sym - teacher_value_target.float()) ** 2
    raise ValueError(f"value_distill_rows kind must be 'ce' or 'mse', got {kind!r}")


def expected_symlog_value(value_logits: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    """Expected symlog value ``sum_i softmax(logits)_i * center_i`` (decoder pre-``symexp``)."""
    probs = F.softmax(value_logits.float(), dim=-1)
    return torch.sum(probs * bin_centers.to(probs.dtype), dim=-1)


# ---------------------------------------------------------------------------
# Teacher / student-init loading
# ---------------------------------------------------------------------------


def load_distill_policy(
    path: Path | str,
    *,
    student_cfg: V3PPOConfig,
    device: torch.device,
    compile_model: bool = False,
    role: str = "teacher",
) -> LoadedEvalPolicy:
    """Load a frozen policy (LIGHT checkpoint or eval bundle) and check it fits the student game.

    Args:
        path: ``light_u*.pt``, policy-only file, or single-policy eval bundle.
        student_cfg: Student training config (the simulator both policies share).
        device: Target device.
        compile_model: Compile the teacher trunk.
        role: Label used in error messages.

    Returns:
        The loaded policy (``eval()`` mode, ``requires_grad=False``).

    Raises:
        ValueError: The checkpoint's game config or action count differs from the student's.
    """
    pol = load_eval_policy(
        Path(path),
        device=device,
        amp=bool(student_cfg.amp),
        use_channels_last=bool(student_cfg.use_channels_last),
        fast_learner_ops=bool(student_cfg.fast_learner_ops),
        compile_model=bool(compile_model),
    )
    if pol.ckpt_config.game_config.to_dict() != student_cfg.game_config.to_dict():
        raise ValueError(
            f"Distill {role} {path} game_config differs from the student's game_config; "
            "both policies must play the same simulator"
        )
    if pol.obs_layout.num_actions != obs_layout_from_ppo_config(student_cfg).num_actions:
        raise ValueError(f"Distill {role} {path} action count differs from the student's")
    return pol


def resolve_staged_distill_inputs(
    *,
    input_dir: Path | None,
    ledger_path: Path | None,
) -> dict[str, Path]:
    """Return verified staged ``distill_teacher`` / ``distill_student_init`` paths from a ledger.

    Args:
        input_dir: Staged inputs directory (``COLAB_INPUT_DIR``).
        ledger_path: ``verified-ledger.json``.

    Returns:
        ``{ledger_key: path}`` for each distill entry present (empty without a ledger).

    Raises:
        FileNotFoundError: A listed file is missing.
        ValueError: Foreign namespace, missing ``input_dir``, or SHA-256 mismatch.
    """
    if ledger_path is None or not Path(ledger_path).is_file():
        return {}
    ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    if ledger.get("namespace") not in (None, V3_PPO_NAMESPACE):
        raise ValueError(f"Foreign ledger namespace {ledger.get('namespace')!r}")
    out: dict[str, Path] = {}
    for key in DISTILL_LEDGER_KEYS:
        entry = ledger.get(key)
        if not isinstance(entry, dict):
            continue
        if input_dir is None:
            raise ValueError(f"ledger specifies {key}, but input_dir is None")
        staged = Path(input_dir) / str(entry["relpath"])
        if not staged.is_file():
            raise FileNotFoundError(f"Missing staged {key} at {staged}")
        actual = sha256_file(staged)
        if actual != entry.get("sha256"):
            raise ValueError(f"Staged {key} SHA-256 mismatch: {actual} != {entry.get('sha256')}")
        out[key] = staged
    return out


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class V3DistillTrainer(V3PPOTrainer):
    """PPO trainer whose learner update distils a frozen teacher (plus optional PPO loss).

    Rollout collection, league seats, world resets, evaluation and LIGHT/FULL checkpoints are
    inherited unchanged; the only hooks are teacher labelling inside the per-tick actor call
    and the learner update.
    """

    def __init__(
        self,
        cfg: V3PPOConfig,
        *,
        teacher_path: Path | str,
        distill_cfg: DistillConfig | None = None,
        student_init_path: Path | str | None = None,
        device: str | torch.device = "cpu",
        learner_mask: torch.Tensor | None = None,
        mature_sim_state: dict[str, Any] | None = None,
        historical_pool: Sequence[HistoricalPoolMember] | Sequence[Path | str] | None = None,
    ) -> None:
        super().__init__(
            cfg,
            device=device,
            learner_mask=learner_mask,
            mature_sim_state=mature_sim_state,
            historical_pool=historical_pool,
        )
        self.distill_cfg = distill_cfg if distill_cfg is not None else DistillConfig()
        self.student_init_info: dict[str, Any] | None = None
        with preserve_rng_state():
            self.teacher = load_distill_policy(
                teacher_path,
                student_cfg=cfg,
                device=self.device,
                compile_model=bool(cfg.compile_model),
            )
            if student_init_path is not None:
                self.student_init_info = self._load_student_init(Path(student_init_path))
        t_cfg = self.teacher.model.cfg
        s_cfg = self.raw_model.cfg
        if self.distill_cfg.value_loss == "ce" and (
            t_cfg.num_value_bins != s_cfg.num_value_bins
            or t_cfg.value_symlog_min != s_cfg.value_symlog_min
            or t_cfg.value_symlog_max != s_cfg.value_symlog_max
        ):
            raise ValueError(
                "Distill value_loss='ce' needs identical teacher/student value bins; "
                "use value_loss='mse'"
            )
        self.teacher_shares_obs = self.teacher.obs_layout == self.obs_layout
        self._teacher_obs: ObservationBatch | None = (
            None
            if self.teacher_shares_obs
            else allocate_obs_batch(
                self.sim,
                self.learner_index,
                obs_config=self.teacher.obs_layout.obs_config,
            )
        )
        self.teacher_logp = torch.empty((0,), device=self.device)
        self.teacher_value = torch.empty((0,), device=self.device)
        self._labeling = False
        self._label_t = 0
        self._ensure_label_storage()

    # -- setup ------------------------------------------------------------------------------

    def _load_student_init(self, path: Path) -> dict[str, Any]:
        """Copy weights (not optimizer or counters) from ``path`` into the student."""
        src = load_distill_policy(path, student_cfg=self.cfg, device=torch.device("cpu"))
        if src.net_size != self.cfg.net_size:
            raise ValueError(
                f"Student init {path} is net {src.net_size!r}, student is {self.cfg.net_size!r}"
            )
        sd = {k: v for k, v in src.model.state_dict().items()}
        own = self.raw_model.state_dict()
        missing_value_head = [k for k in own if k.startswith("value_head.") and k not in sd]
        for k in missing_value_head:
            sd[k] = own[k]
        self.raw_model.load_checkpoint_state_dict(
            sd, allow_input_adapter=bool(self.cfg.obs_warm_start_adapter)
        )
        return {
            "path": str(path),
            "sha256": src.checkpoint_sha256,
            "source_checkpoint_sha256": src.source_checkpoint_sha256,
            "value_head_from_init": not missing_value_head,
        }

    def _ensure_label_storage(self) -> None:
        """(Re)allocate teacher label tensors to the current ``(T, M)`` buffer shape."""
        t_len, m_cnt = int(self.buffer.T), int(self.M)
        n_act = int(self.obs_layout.num_actions)
        if tuple(self.teacher_logp.shape) != (t_len, m_cnt, n_act):
            self.teacher_logp = torch.zeros(
                (t_len, m_cnt, n_act), dtype=torch.float32, device=self.device
            )
        kind = self.distill_cfg.value_loss
        if kind == "ce":
            want: tuple[int, ...] = (t_len, m_cnt, int(self.teacher.model.cfg.num_value_bins))
        elif kind == "mse":
            want = (t_len, m_cnt)
        else:
            want = (0,)
        if tuple(self.teacher_value.shape) != want:
            self.teacher_value = torch.zeros(want, dtype=torch.float32, device=self.device)

    def distill_provenance(self) -> dict[str, Any]:
        """Return the ``distill`` block stored in checkpoints and ``distill_config.json``."""
        out: dict[str, Any] = {
            "schema": V3_PPO_DISTILL_SCHEMA,
            "config": self.distill_cfg.to_dict(),
            "teacher": {
                "path": str(self.teacher.checkpoint_path),
                "sha256": self.teacher.checkpoint_sha256,
                "source_checkpoint_path": self.teacher.source_checkpoint_path,
                "source_checkpoint_sha256": self.teacher.source_checkpoint_sha256,
                "net_size": self.teacher.net_size,
                "parameter_count": int(self.teacher.parameter_count),
                "obs_layout": self.teacher.obs_layout.to_dict(),
                "updates_completed": int(self.teacher.updates_completed),
            },
            "student_net_size": self.cfg.net_size,
            "teacher_shares_obs": bool(self.teacher_shares_obs),
        }
        if self.student_init_info is not None:
            out["student_init"] = dict(self.student_init_info)
        return out

    def light_checkpoint_dict(self, *, restart_generation: int | None = None) -> dict[str, Any]:
        """Normal LIGHT checkpoint plus a ``distill`` provenance block."""
        out = super().light_checkpoint_dict(restart_generation=restart_generation)
        out["distill"] = self.distill_provenance()
        return out

    # -- rollout labelling ------------------------------------------------------------------

    @torch.no_grad()
    def _label_teacher_step(
        self,
        t: int,
        obs_s1: torch.Tensor,
        obs_s4: torch.Tensor,
        obs_s16: torch.Tensor,
        obs_scalars: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> None:
        """Store teacher log-probs (and value targets) for every learner row at tick ``t``."""
        if self._teacher_obs is not None:
            build_obs(
                self.sim,
                learner_index=self.learner_index,
                out=self._teacher_obs,
                obs_config=self.teacher.obs_layout.obs_config,
            )
            self.obs_builds_executed += 1
            t_in = (
                self._teacher_obs.raster_s1,
                self._teacher_obs.raster_s4,
                self._teacher_obs.raster_s16,
                self._teacher_obs.scalars,
            )
        else:
            t_in = (obs_s1, obs_s4, obs_s16, obs_scalars)
        m_total = int(obs_mask.shape[0])
        chunk = max(1, min(m_total, int(self.teacher.actor_chunk_learners)))
        temp = float(self.distill_cfg.temperature)
        kind = self.distill_cfg.value_loss
        model = self.teacher.model
        for start in range(0, m_total, chunk):
            end = min(m_total, start + chunk)
            out = model(
                t_in[0][start:end],
                t_in[1][start:end],
                t_in[2][start:end],
                t_in[3][start:end],
                action_mask=obs_mask[start:end],
            )
            self.teacher_logp[t, start:end] = teacher_log_probs(out.policy_logits, temperature=temp)
            if kind == "ce":
                self.teacher_value[t, start:end] = F.log_softmax(out.value_logits.float(), dim=-1)
            elif kind == "mse":
                self.teacher_value[t, start:end] = expected_symlog_value(
                    out.value_logits, model.bin_centers
                )

    @torch.no_grad()
    def _act_learners_chunked(
        self,
        obs_s1: torch.Tensor,
        obs_s4: torch.Tensor,
        obs_s16: torch.Tensor,
        obs_scalars: torch.Tensor,
        obs_mask: torch.Tensor,
        *,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = super()._act_learners_chunked(
            obs_s1, obs_s4, obs_s16, obs_scalars, obs_mask, greedy=greedy
        )
        if self._labeling:
            self._label_teacher_step(self._label_t, obs_s1, obs_s4, obs_s16, obs_scalars, obs_mask)
            self._label_t += 1
        return out

    @torch.no_grad()
    def collect_rollout(
        self,
        *,
        should_stop: Callable[[], bool] | None = None,
        stage_timing: bool = False,
    ) -> dict[str, float]:
        """Collect a PPO rollout while the teacher labels every learner state."""
        self._ensure_label_storage()
        self._label_t = 0
        self._labeling = True
        try:
            out = super().collect_rollout(should_stop=should_stop, stage_timing=stage_timing)
        finally:
            self._labeling = False
        if self._label_t != int(self.buffer.T):
            raise RuntimeError(
                f"Teacher labelled {self._label_t} ticks, rollout has {int(self.buffer.T)}"
            )
        return out

    # -- learner update ---------------------------------------------------------------------

    def distill_minibatch_losses(
        self,
        flat_indices: torch.Tensor,
        *,
        normalized_advantages_flat: torch.Tensor | None = None,
        row_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward the student on buffer rows ``flat_indices`` and return every loss term.

        Args:
            flat_indices: ``(B,)`` flat ``T * M`` rollout row indices.
            normalized_advantages_flat: Advantages for the PPO surrogate (raw when ``None``).
            row_mask: Optional ``(B,)`` float mask of real (non-padding) rows.

        Returns:
            ``total_loss`` (with grad), ``policy_kl``, ``value_distill``, ``policy_loss``,
            ``td_value_loss``, ``entropy`` and no-grad diagnostics ``agree``, ``approx_kl``,
            ``clip_frac``.
        """
        dcfg = self.distill_cfg
        tm = self.buffer.T * self.buffer.M
        mb = self.buffer.gather_minibatch(
            flat_indices,
            normalized_advantages_flat=normalized_advantages_flat,
            include_old_values=False,
        )
        n_act = int(self.obs_layout.num_actions)
        t_logp = self.teacher_logp.reshape(tm, n_act).index_select(0, flat_indices)
        bin_centers = self.raw_model.bin_centers
        fwd = self.model(
            mb.raster_s1,
            mb.raster_s4,
            mb.raster_s16,
            mb.scalars,
            action_mask=mb.action_mask,
        )
        masked_logits = fwd.policy_logits
        _, safe_mask = EgoMultiScaleNet.mask_policy_logits(masked_logits, mb.action_mask)
        kl_loss = _masked_row_mean(
            policy_kl_rows(masked_logits, t_logp, safe_mask, temperature=float(dcfg.temperature)),
            row_mask,
        )
        if dcfg.value_loss == "none":
            v_distill = torch.zeros((), dtype=torch.float32, device=self.device)
        else:
            t_val = self.teacher_value.reshape(tm, -1).index_select(0, flat_indices)
            if dcfg.value_loss == "mse":
                t_val = t_val.squeeze(-1)
            v_distill = _masked_row_mean(
                value_distill_rows(
                    fwd.value_logits, t_val, kind=dcfg.value_loss, bin_centers=bin_centers
                ),
                row_mask,
            )

        logp_all = F.log_softmax(masked_logits, dim=-1)
        new_logp = logp_all.gather(-1, mb.actions.unsqueeze(-1)).squeeze(-1)
        entropy_rows = -(logp_all.exp() * logp_all).masked_fill(~safe_mask, 0.0).sum(-1)
        log_ratio = (new_logp - mb.old_log_probs).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * mb.advantages
        surr2 = (
            torch.clamp(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio) * mb.advantages
        )
        policy_loss = _masked_row_mean(-torch.minimum(surr1, surr2), row_mask)
        entropy = _masked_row_mean(entropy_rows, row_mask)
        td_value_loss = symlog_two_hot_loss(
            fwd.value_logits,
            mb.returns,
            bin_centers,
            mask=row_mask,
            fast=bool(self.cfg.fast_learner_ops),
        )
        total_loss = float(dcfg.kl_coef) * kl_loss + float(dcfg.value_coef) * v_distill
        if float(dcfg.ppo_coef) > 0.0:
            total_loss = total_loss + float(dcfg.ppo_coef) * (
                policy_loss
                + float(self.cfg.value_coef) * td_value_loss
                - float(self.cfg.entropy_coef) * entropy
            )
        with torch.no_grad():
            agree = _masked_row_mean(
                (masked_logits.argmax(-1) == t_logp.argmax(-1)).to(torch.float32), row_mask
            )
            approx_kl = _masked_row_mean((ratio - 1.0) - log_ratio, row_mask)
            clip_frac = _masked_row_mean(
                ((ratio - 1.0).abs() > self.cfg.clip_ratio).to(torch.float32), row_mask
            )
        return {
            "total_loss": total_loss,
            "policy_kl": kl_loss,
            "value_distill": v_distill,
            "policy_loss": policy_loss,
            "td_value_loss": td_value_loss,
            "entropy": entropy,
            "agree": agree,
            "approx_kl": approx_kl,
            "clip_frac": clip_frac,
        }

    def ppo_update(
        self,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, float], float]:
        """Distillation (+ optional PPO) learner update over the collected rollout.

        Minibatch sizing, shuffling, gradient clipping and the single host sync mirror
        :meth:`V3PPOTrainer.ppo_update`. PPO diagnostics (``policy_loss``, ``value_loss``,
        ``entropy``, ``approx_kl``, ``clip_frac``) are always reported; they enter the loss only
        when ``ppo_coef > 0``.
        """
        self.model.train()
        t0 = time.perf_counter()
        stat_keys = (
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "grad_norm",
            "distill_kl",
            "distill_value_loss",
            "distill_agree",
            "distill_total_loss",
        )

        valid_idx = self.buffer.valid_flat_indices()
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            zero = {k: 0.0 for k in stat_keys}
            zero.update(
                epoch0_approx_kl=0.0,
                distill_epoch0_kl=0.0,
                distill_epoch0_agree=0.0,
                valid_learner_rows=0.0,
                minibatches=0.0,
            )
            return zero, time.perf_counter() - t0

        tm = self.buffer.T * self.buffer.M
        adv_flat = self.buffer.advantages.reshape(tm)
        if self.cfg.normalize_advantages and n_valid > 1:
            valid_adv = adv_flat.index_select(0, valid_idx)
            norm_adv_flat = (adv_flat - valid_adv.mean()) / valid_adv.std(unbiased=False).clamp_min(
                1.0e-8
            )
        else:
            norm_adv_flat = adv_flat
        mb_size = max(1, int(self.cfg.resolved_minibatch_size))
        pad_small_batch = n_valid < mb_size
        n_usable = mb_size if pad_small_batch else (n_valid // mb_size) * mb_size
        row_mask: torch.Tensor | None = None
        if pad_small_batch:
            row_mask = torch.zeros((mb_size,), dtype=torch.float32, device=self.device)
            row_mask[:n_valid] = 1.0

        sums = {k: torch.zeros((), dtype=torch.float32, device=self.device) for k in stat_keys}
        epoch0 = {
            k: torch.zeros((), dtype=torch.float32, device=self.device)
            for k in ("approx_kl", "distill_kl", "distill_agree")
        }
        all_finite_t = torch.ones((), dtype=torch.bool, device=self.device)
        epoch0_batches = 0
        num_minibatches = 0
        fast_ops = bool(self.cfg.fast_learner_ops)
        clip_kwargs = self._clip_grad_kwargs if fast_ops else {}
        max_grad_norm = (
            float(self.cfg.max_grad_norm)
            if self.distill_cfg.max_grad_norm is None
            else float(self.distill_cfg.max_grad_norm)
        )

        for epoch in range(int(self.cfg.ppo_epochs)):
            if should_stop is not None and should_stop():
                raise StopRequestedError("Cooperative stop requested during distill epochs")
            perm_cpu = torch.randperm(n_valid, generator=self.perm_gen)
            perm_dev = (
                perm_cpu.pin_memory().to(device=self.device, non_blocking=True)
                if (fast_ops and self.device.type == "cuda")
                else perm_cpu.to(device=self.device)
            )
            shuffled_valid = valid_idx.index_select(0, perm_dev)

            for start in range(0, n_usable, mb_size):
                if should_stop is not None and should_stop():
                    raise StopRequestedError("Cooperative stop requested between minibatches")
                if pad_small_batch:
                    pad_fill = shuffled_valid[:1].expand(mb_size - n_valid)
                    batch_idx = torch.cat((shuffled_valid, pad_fill), dim=0)
                else:
                    batch_idx = shuffled_valid[start : start + mb_size]

                self.optimizer.zero_grad(set_to_none=True)
                losses = self.distill_minibatch_losses(
                    batch_idx, normalized_advantages_flat=norm_adv_flat, row_mask=row_mask
                )
                total_loss = losses["total_loss"]
                all_finite_t = all_finite_t & torch.isfinite(total_loss).all()

                if self.scaler.is_enabled():
                    self.scaler.scale(total_loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = nn.utils.clip_grad_norm_(
                        self._trainable_params, max_grad_norm, **clip_kwargs
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    total_loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(
                        self._trainable_params, max_grad_norm, **clip_kwargs
                    )
                    self.optimizer.step()

                with torch.no_grad():
                    agree = losses["agree"]
                    approx_kl_t = losses["approx_kl"]
                    kl_loss = losses["policy_kl"].detach()
                    grad_norm_t = (
                        grad_norm.detach().to(device=self.device, dtype=torch.float32)
                        if isinstance(grad_norm, torch.Tensor)
                        else torch.tensor(float(grad_norm), device=self.device)
                    )
                    batch_stats = {
                        "policy_loss": losses["policy_loss"].detach(),
                        "value_loss": losses["td_value_loss"].detach(),
                        "entropy": losses["entropy"].detach(),
                        "approx_kl": approx_kl_t,
                        "clip_frac": losses["clip_frac"],
                        "grad_norm": grad_norm_t,
                        "distill_kl": kl_loss,
                        "distill_value_loss": losses["value_distill"].detach(),
                        "distill_agree": agree,
                        "distill_total_loss": total_loss.detach().float(),
                    }
                    for k, v in batch_stats.items():
                        sums[k] = sums[k] + v
                    if epoch == 0:
                        epoch0["approx_kl"] = epoch0["approx_kl"] + approx_kl_t
                        epoch0["distill_kl"] = epoch0["distill_kl"] + kl_loss
                        epoch0["distill_agree"] = epoch0["distill_agree"] + agree
                        epoch0_batches += 1
                    num_minibatches += 1

        synced = (
            torch.stack(
                [
                    *(sums[k] for k in stat_keys),
                    epoch0["approx_kl"],
                    epoch0["distill_kl"],
                    epoch0["distill_agree"],
                    all_finite_t.to(torch.float32),
                ]
            )
            .detach()
            .cpu()
            .tolist()
        )
        if synced[-1] < 0.5:
            raise RuntimeError(
                f"Non-finite distill loss at update {self.updates_completed + 1}: "
                f"kl_sum={synced[stat_keys.index('distill_kl')]}"
            )
        self.updates_completed += 1
        learn_sec = time.perf_counter() - t0
        inv = 1.0 / float(max(1, num_minibatches))
        inv0 = 1.0 / float(max(1, epoch0_batches))
        n_stat = len(stat_keys)
        stats = {k: float(synced[i]) * inv for i, k in enumerate(stat_keys)}
        stats["epoch0_approx_kl"] = float(synced[n_stat]) * inv0
        stats["distill_epoch0_kl"] = float(synced[n_stat + 1]) * inv0
        stats["distill_epoch0_agree"] = float(synced[n_stat + 2]) * inv0
        stats["valid_learner_rows"] = float(n_valid)
        stats["minibatches"] = float(num_minibatches)
        return stats, learn_sec

    def train_step(
        self,
        *,
        should_stop: Callable[[], bool] | None = None,
        stage_timing: bool = False,
    ) -> dict[str, Any]:
        """One rollout + distill update; also prints a ``V3_PPO_DISTILL`` telemetry line."""
        out = super().train_step(should_stop=should_stop, stage_timing=stage_timing)
        print(
            f"V3_PPO_DISTILL update={out['update']} "
            f"kl={out['distill_kl']:.5f} kl_epoch0={out['distill_epoch0_kl']:.5f} "
            f"agree={out['distill_agree']:.4f} agree_epoch0={out['distill_epoch0_agree']:.4f} "
            f"v_distill={out['distill_value_loss']:.5f} "
            f"loss={out['distill_total_loss']:.5f} ppo_coef={self.distill_cfg.ppo_coef:g}",
            flush=True,
        )
        return out


def make_distill_trainer_factory(
    *,
    teacher_path: Path | str,
    distill_cfg: DistillConfig,
    student_init_path: Path | str | None = None,
) -> Callable[..., V3DistillTrainer]:
    """Return a ``run_training_job`` trainer factory building :class:`V3DistillTrainer`."""

    def _factory(
        cfg: V3PPOConfig,
        *,
        device: str | torch.device = "cpu",
        historical_pool: Sequence[HistoricalPoolMember] | Sequence[Path | str] | None = None,
    ) -> V3DistillTrainer:
        return V3DistillTrainer(
            cfg,
            teacher_path=teacher_path,
            distill_cfg=distill_cfg,
            student_init_path=student_init_path,
            device=device,
            historical_pool=historical_pool,
        )

    return _factory


# ---------------------------------------------------------------------------
# Memory estimate (used by ``prepare --mode distill``)
# ---------------------------------------------------------------------------


def estimate_distill_extra_memory_bytes(
    cfg: V3PPOConfig,
    *,
    teacher_net_size: str,
    teacher_obs_layout: ObsLayout,
    distill_cfg: DistillConfig,
) -> dict[str, int]:
    """Bytes a distill run needs on top of :func:`estimate_training_memory` for ``cfg``.

    Counts teacher fp32 weights, per-rollout teacher labels, a teacher observation batch when
    the layouts differ, and one teacher actor chunk of forward temporaries (taken as resident
    at the training peak, which over-counts since labelling and learning do not overlap).
    """
    preset = get_net_preset(teacher_net_size)  # type: ignore[arg-type]
    rows = int(cfg.rollout_len) * int(cfg.num_envs) * int(cfg.resolved_learner_slots)
    n_bins = (
        255 if distill_cfg.value_loss == "ce" else (1 if distill_cfg.value_loss == "mse" else 0)
    )
    label_bytes = rows * (int(teacher_obs_layout.num_actions) + n_bins) * 4
    student_layout = obs_layout_from_ppo_config(cfg)
    learners = int(cfg.num_envs) * int(cfg.resolved_learner_slots)
    teacher_obs_bytes = (
        0
        if teacher_obs_layout == student_layout
        else learners * int(teacher_obs_layout.obs_batch_bytes_per_row)
    )
    chunk_cap = default_actor_chunk_learners(teacher_net_size)  # type: ignore[arg-type]
    chunk_rows = min(max(1, learners), chunk_cap)
    teacher_fwd = estimate_actor_chunk_temp_bytes(
        actor_chunk_rows=chunk_rows,
        net_size=teacher_net_size,  # type: ignore[arg-type]
        amp=bool(cfg.amp),
        game_cfg=cfg.game_config,
        obs_config=teacher_obs_layout.obs_config,
    )
    weights = int(preset.memory_model_param_count) * 4
    total = int(weights + label_bytes + teacher_obs_bytes + teacher_fwd)
    return {
        "teacher_weights_bytes": int(weights),
        "teacher_label_bytes": int(label_bytes),
        "teacher_obs_bytes": int(teacher_obs_bytes),
        "teacher_fwd_temp_bytes": int(teacher_fwd),
        "distill_extra_bytes": total,
    }


# ---------------------------------------------------------------------------
# Agreement measurement
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_teacher_agreement(
    student: EgoMultiScaleNet,
    student_layout: ObsLayout,
    teacher: EgoMultiScaleNet,
    teacher_layout: ObsLayout,
    *,
    cfg: V3PPOConfig,
    device: torch.device | str = "cpu",
    num_envs: int = 4,
    burnin_ticks: int = 50,
    ticks: int = 200,
    seed: int = 4242,
    actor: str = "student",
) -> dict[str, Any]:
    """Greedy action agreement and ``KL(teacher || student)`` on states visited in self-play.

    Every seat in ``num_envs`` fresh worlds is driven by ``actor`` (``student`` or ``teacher``,
    sampled at temperature 1 with a seeded generator). After ``burnin_ticks`` the two policies'
    greedy actions are compared on every alive seat for ``ticks`` ticks.

    Returns:
        ``{"agreement", "mean_kl", "rows", ...}``.
    """
    if actor not in ("student", "teacher"):
        raise ValueError(f"actor must be 'student' or 'teacher', got {actor!r}")
    dev = normalize_device(device)
    sim = GameV3Sim(
        cfg.game_config,
        num_envs=int(num_envs),
        device=dev,
        seeds=derive_world_seeds(int(seed), int(num_envs), stream_id=0),
    )
    idx = LearnerIndex(sim, torch.ones((sim.E, sim.N), dtype=torch.bool, device=dev))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) ^ 0x51A7)
    student.eval()
    teacher.eval()
    agree_sum = 0.0
    kl_sum = 0.0
    rows = 0
    for tick in range(int(burnin_ticks) + int(ticks)):
        s_obs = build_obs(sim, learner_index=idx, obs_config=student_layout.obs_config)
        t_obs = (
            s_obs
            if teacher_layout == student_layout
            else build_obs(sim, learner_index=idx, obs_config=teacher_layout.obs_config)
        )
        s_out = student(
            s_obs.raster_s1,
            s_obs.raster_s4,
            s_obs.raster_s16,
            s_obs.scalars,
            action_mask=s_obs.action_mask,
        )
        t_out = teacher(
            t_obs.raster_s1,
            t_obs.raster_s4,
            t_obs.raster_s16,
            t_obs.scalars,
            action_mask=s_obs.action_mask,
        )
        acting = s_out if actor == "student" else t_out
        probs = F.softmax(acting.policy_logits, dim=-1).cpu()
        actions = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
        if tick >= int(burnin_ticks):
            alive = (sim.alive & ~sim.truncated_pending)[idx.env_idx, idx.slot_idx]
            _, safe = EgoMultiScaleNet.mask_policy_logits(s_out.policy_logits, s_obs.action_mask)
            kl = policy_kl_rows(s_out.policy_logits, teacher_log_probs(t_out.policy_logits), safe)
            same = s_out.policy_logits.argmax(-1) == t_out.policy_logits.argmax(-1)
            agree_sum += float(same[alive].to(torch.float32).sum().item())
            kl_sum += float(kl[alive].sum().item())
            rows += int(alive.sum().item())
        sim.step(actions.view(sim.E, sim.N))
    return {
        "agreement": agree_sum / max(1, rows),
        "mean_kl": kl_sum / max(1, rows),
        "rows": rows,
        "num_envs": int(num_envs),
        "burnin_ticks": int(burnin_ticks),
        "ticks": int(ticks),
        "seed": int(seed),
        "actor": actor,
    }


@torch.no_grad()
def collect_teacher_heldout_batch(
    teacher: EgoMultiScaleNet,
    teacher_layout: ObsLayout,
    student_layout: ObsLayout,
    *,
    cfg: V3PPOConfig,
    device: torch.device | str = "cpu",
    num_envs: int = 2,
    burnin_ticks: int = 50,
    ticks: int = 200,
    stride: int = 4,
    seed: int = 9001,
    actor: EgoMultiScaleNet | None = None,
    actor_layout: ObsLayout | None = None,
) -> dict[str, Any]:
    """Collect a fixed held-out batch from worlds where one frozen policy plays every seat.

    The acting policy is the teacher unless ``actor`` (with ``actor_layout``) is given, e.g. a
    frozen student checkpoint to measure on a student-like state distribution. Every
    ``stride``-th tick after ``burnin_ticks``, each alive seat contributes one row: its
    observation in ``student_layout`` and the teacher's masked log-probabilities. The batch never
    enters training, so student checkpoints can be compared on identical states.

    Returns:
        ``{"obs": {raster_s1, raster_s4, raster_s16, scalars, action_mask}, "teacher_logp",
        "safe_mask", "meta"}`` (CPU tensors).
    """
    dev = normalize_device(device)
    sim = GameV3Sim(
        cfg.game_config,
        num_envs=int(num_envs),
        device=dev,
        seeds=derive_world_seeds(int(seed), int(num_envs), stream_id=0),
    )
    idx = LearnerIndex(sim, torch.ones((sim.E, sim.N), dtype=torch.bool, device=dev))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) ^ 0x51A7)
    teacher.eval()
    if actor is not None:
        if actor_layout is None:
            raise ValueError("actor_layout is required with actor")
        actor.eval()
    keys = ("raster_s1", "raster_s4", "raster_s16", "scalars", "action_mask")
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in (*keys, "teacher_logp", "safe_mask")}
    for tick in range(int(burnin_ticks) + int(ticks)):
        t_obs = build_obs(sim, learner_index=idx, obs_config=teacher_layout.obs_config)
        t_out = teacher(
            t_obs.raster_s1,
            t_obs.raster_s4,
            t_obs.raster_s16,
            t_obs.scalars,
            action_mask=t_obs.action_mask,
        )
        k = tick - int(burnin_ticks)
        if k >= 0 and k % max(1, int(stride)) == 0:
            alive = (sim.alive & ~sim.truncated_pending)[idx.env_idx, idx.slot_idx]
            s_obs = (
                t_obs
                if student_layout == teacher_layout
                else build_obs(sim, learner_index=idx, obs_config=student_layout.obs_config)
            )
            for key in keys:
                parts[key].append(getattr(s_obs, key)[alive].cpu())
            _, safe = EgoMultiScaleNet.mask_policy_logits(t_out.policy_logits, t_obs.action_mask)
            parts["teacher_logp"].append(teacher_log_probs(t_out.policy_logits)[alive].cpu())
            parts["safe_mask"].append(safe[alive].cpu())
        act_logits = t_out.policy_logits
        if actor is not None:
            assert actor_layout is not None
            a_obs = (
                t_obs
                if actor_layout == teacher_layout
                else build_obs(sim, learner_index=idx, obs_config=actor_layout.obs_config)
            )
            act_logits = actor(
                a_obs.raster_s1,
                a_obs.raster_s4,
                a_obs.raster_s16,
                a_obs.scalars,
                action_mask=t_obs.action_mask,
            ).policy_logits
        probs = F.softmax(act_logits, dim=-1).cpu()
        actions = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
        sim.step(actions.view(sim.E, sim.N))
    cat = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    return {
        "obs": {k: cat[k] for k in keys},
        "teacher_logp": cat["teacher_logp"],
        "safe_mask": cat["safe_mask"],
        "meta": {
            "rows": int(cat["teacher_logp"].shape[0]),
            "num_envs": int(num_envs),
            "burnin_ticks": int(burnin_ticks),
            "ticks": int(ticks),
            "stride": int(stride),
            "seed": int(seed),
            "actor": "teacher" if actor is None else "given",
        },
    }


def heldout_majority_baseline(batch: dict[str, Any]) -> dict[str, Any]:
    """Agreement of always picking the teacher's most common greedy action on ``batch``."""
    greedy = batch["teacher_logp"].argmax(-1)
    counts = torch.bincount(greedy, minlength=int(batch["teacher_logp"].shape[-1]))
    top = int(counts.argmax().item())
    return {
        "majority_action": top,
        "majority_agreement": float(counts[top].item()) / max(1, int(greedy.numel())),
        "teacher_action_counts": [int(c) for c in counts.tolist()],
    }


@torch.no_grad()
def evaluate_on_heldout(
    student: EgoMultiScaleNet,
    batch: dict[str, Any],
    *,
    device: torch.device | str = "cpu",
    chunk: int = 256,
) -> dict[str, float]:
    """Greedy agreement and mean ``KL(teacher || student)`` of ``student`` on a held-out batch."""
    dev = normalize_device(device)
    student.eval()
    obs = batch["obs"]
    rows = int(batch["teacher_logp"].shape[0])
    agree = 0.0
    kl_sum = 0.0
    for start in range(0, rows, int(chunk)):
        end = min(rows, start + int(chunk))
        out = student(
            obs["raster_s1"][start:end].to(dev),
            obs["raster_s4"][start:end].to(dev),
            obs["raster_s16"][start:end].to(dev),
            obs["scalars"][start:end].to(dev),
            action_mask=obs["action_mask"][start:end].to(dev),
        )
        t_logp = batch["teacher_logp"][start:end].to(dev)
        safe = batch["safe_mask"][start:end].to(dev)
        kl_sum += float(policy_kl_rows(out.policy_logits, t_logp, safe).sum().item())
        same = out.policy_logits.argmax(-1) == t_logp.argmax(-1)
        agree += float(same.to(torch.float32).sum().item())
    return {"agreement": agree / max(1, rows), "mean_kl": kl_sum / max(1, rows), "rows": rows}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the ``ppo`` parser plus ``--teacher``, ``--student-init`` and ``--distill-json``."""
    parser = build_train_arg_parser()
    parser.description = "Online on-policy distillation of a frozen teacher (Game V3.1)."
    parser.add_argument(
        "--teacher",
        type=Path,
        default=None,
        help="Teacher LIGHT checkpoint or eval bundle (default: staged ledger distill_teacher).",
    )
    parser.add_argument(
        "--student-init",
        type=Path,
        default=None,
        help=(
            "Copy student weights from this checkpoint (fresh optimizer and counters); ignored "
            "when resuming (default: staged ledger distill_student_init, else from scratch)."
        ),
    )
    parser.add_argument(
        "--distill-json",
        type=str,
        default=None,
        help=f"Inline JSON or path; keys {[f.name for f in fields(DistillConfig)]}.",
    )
    return parser


def _build_agreement_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research.v3_ppo.distill agreement",
        description="Teacher-student greedy action agreement on student-visited states.",
    )
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--burnin-ticks", type=int, default=50)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--actor", choices=("student", "teacher"), default="student")
    return parser


def agreement_main(argv: Sequence[str]) -> int:
    """``agreement`` subcommand: print the :func:`measure_teacher_agreement` JSON."""
    args = _build_agreement_parser().parse_args(list(argv))
    dev = normalize_device(args.device)
    student = load_eval_policy(args.student, device=dev)
    teacher = load_eval_policy(args.teacher, device=dev)
    res = measure_teacher_agreement(
        student.model,
        student.obs_layout,
        teacher.model,
        teacher.obs_layout,
        cfg=student.ckpt_config,
        device=dev,
        num_envs=args.num_envs,
        burnin_ticks=args.burnin_ticks,
        ticks=args.ticks,
        seed=args.seed,
        actor=args.actor,
    )
    res["student"] = str(args.student)
    res["teacher"] = str(args.teacher)
    print(json.dumps(res, sort_keys=True), flush=True)
    return 0


def heldout_main(argv: Sequence[str]) -> int:
    """``heldout`` subcommand: score students on one fixed teacher-played batch (JSON lines)."""
    parser = argparse.ArgumentParser(
        prog="python -m research.v3_ppo.distill heldout",
        description="Agreement/KL of student checkpoints on a fixed teacher-played batch.",
    )
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--students", type=Path, nargs="+", required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--burnin-ticks", type=int, default=50)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument(
        "--actor",
        type=Path,
        default=None,
        help="Checkpoint that plays every seat while the batch is collected (default: teacher).",
    )
    args = parser.parse_args(list(argv))
    dev = normalize_device(args.device)
    teacher = load_eval_policy(args.teacher, device=dev)
    actor = load_eval_policy(args.actor, device=dev) if args.actor is not None else None
    students = [load_eval_policy(p, device=dev) for p in args.students]
    layout = students[0].obs_layout
    if any(s.obs_layout != layout for s in students):
        raise SystemExit("heldout: all --students must share one obs layout")
    batch = collect_teacher_heldout_batch(
        teacher.model,
        teacher.obs_layout,
        layout,
        cfg=teacher.ckpt_config,
        device=dev,
        num_envs=args.num_envs,
        burnin_ticks=args.burnin_ticks,
        ticks=args.ticks,
        stride=args.stride,
        seed=args.seed,
        actor=actor.model if actor is not None else None,
        actor_layout=actor.obs_layout if actor is not None else None,
    )
    head = {
        "teacher": str(args.teacher),
        **batch["meta"],
        "actor": str(args.actor) if args.actor is not None else "teacher",
        **heldout_majority_baseline(batch),
    }
    print(json.dumps(head, sort_keys=True), flush=True)
    for path, pol in zip(args.students, students):
        res = evaluate_on_heldout(pol.model, batch, device=dev)
        rec = {"student": str(path), **res}
        print(json.dumps(rec, sort_keys=True), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint; exits non-zero whenever the terminal ``status != 'PASS'``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "agreement":
        return agreement_main(raw[1:])
    if raw and raw[0] == "heldout":
        return heldout_main(raw[1:])
    args = build_arg_parser().parse_args(raw)
    eff = resolve_effective_train_config(args)
    raw_distill = args.distill_json or os.environ.get("V3_PPO_DISTILL_JSON") or None
    distill_cfg = parse_distill_json(raw_distill)
    staged = resolve_staged_distill_inputs(input_dir=eff.input_dir, ledger_path=eff.ledger_path)
    teacher_path = args.teacher or staged.get("distill_teacher")
    if teacher_path is None:
        raise SystemExit("distill needs --teacher or a staged ledger distill_teacher entry")
    student_init = args.student_init or staged.get("distill_student_init")
    phase_stamp(
        "distill_setup",
        "OK",
        teacher=str(teacher_path),
        student_init=str(student_init) if student_init is not None else "none",
        student_net=eff.cfg.net_size,
        config=json.dumps(distill_cfg.to_dict(), sort_keys=True),
    )
    out_dir = Path(eff.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dc_path = out_dir / DISTILL_CONFIG_JSON_NAME
    if not artifact_or_sidecar_exists(dc_path):
        write_create_only_json(
            dc_path,
            {
                "schema": V3_PPO_DISTILL_SCHEMA,
                "config": distill_cfg.to_dict(),
                "teacher_path": str(teacher_path),
                "teacher_sha256": sha256_file(teacher_path),
                "student_init_path": str(student_init) if student_init is not None else None,
                "student_net_size": eff.cfg.net_size,
            },
        )
    res = run_training_job(
        cfg=eff.cfg,
        output_dir=eff.output_dir,
        work_dir=eff.work_dir,
        device=eff.device,
        input_dir=eff.input_dir,
        ledger_path=eff.ledger_path,
        max_wall_seconds=eff.max_wall_seconds,
        max_session_export_bytes=eff.max_session_export_bytes,
        allow_recipe_change=eff.allow_recipe_change,
        historical_pool=eff.historical_pool,
        log_update_times=eff.log_update_times,
        trainer_factory=make_distill_trainer_factory(
            teacher_path=teacher_path,
            distill_cfg=distill_cfg,
            student_init_path=student_init,
        ),
    )
    return 0 if res.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
