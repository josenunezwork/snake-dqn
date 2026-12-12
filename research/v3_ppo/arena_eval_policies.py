"""Policy loading, labels, checkpoint discovery, and staged-ledger inputs for ``arena_eval``.

Turns checkpoint paths, eval bundles, or a Colab CLI verified ledger into verified
:class:`~research.v3_ppo.arena_eval_common.LoadedEvalPolicy` objects with unique labels.
Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from research.arena_ppo.runtime import ensure_cuda_initialized, normalize_device, sha256_file
from research.game_v3.config import NUM_TURN_LEVELS, GameV3Config
from research.v3_ppo.arena_eval_bundle import (
    _VALUE_HEAD_PREFIX,
    _is_eval_policy_bundle_file,
    _load_checkpoint_payload,
    _unpack_and_verify_eval_policy_bundle,
    autocast_bf16_exact_keys,
)
from research.v3_ppo.arena_eval_common import (
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
    LoadedEvalPolicy,
)
from research.v3_ppo.config import (
    V3_PPO_NAMESPACE,
    ObsLayout,
    OpponentPolicy,
    V3PPOConfig,
    default_actor_chunk_learners,
    extract_eval_policy_config_dict,
    extract_recipe_dict,
    obs_layout_from_ppo_config,
    recipe_overrides_from_default,
    verify_cuda_device_support,
)
from research.v3_ppo.net import EgoMultiScaleNet, EgoMultiScaleNetConfig


def _default_policy_label(path: Path) -> str:
    """Build a compact human-readable label from a checkpoint path."""
    stem = path.name[: -len(".eval.pt")] if path.name.endswith(".eval.pt") else path.stem
    m_upd = re.search(r"u0*(\d+)", stem)
    upd_tag = f"u{m_upd.group(1)}" if m_upd else stem
    parts = path.parts
    for idx in range(len(parts) - 1, -1, -1):
        seg = parts[idx]
        if seg.startswith("v3-ppo-train-"):
            short = seg[len("v3-ppo-train-") :]
            short = re.sub(r"^(a100|l4|h100|t4|g4|cpu)-", "", short)
            return f"{short}:{upd_tag}"
    if path.parent.name and path.parent.name not in {
        "checkpoints",
        "exports",
        "inputs",
        "policies",
    }:
        return f"{path.parent.name}:{upd_tag}"
    return stem


def resolve_unique_labels(
    paths: Sequence[Path],
    explicit_labels: Sequence[str] | None = None,
) -> list[str]:
    """Resolve non-empty unique labels for ``paths``."""
    if explicit_labels is not None:
        if len(explicit_labels) != len(paths):
            raise ValueError(
                f"--labels length ({len(explicit_labels)}) must match number of policies "
                f"({len(paths)})"
            )
        cleaned = [str(lbl).strip() for lbl in explicit_labels]
        if any(not lbl for lbl in cleaned):
            raise ValueError("Policy labels must be non-empty strings")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"Policy labels must be unique, got {cleaned}")
        return cleaned

    raw = [_default_policy_label(Path(p)) for p in paths]
    seen: dict[str, int] = {}
    unique: list[str] = []
    counts: dict[str, int] = {}
    for lbl in raw:
        counts[lbl] = counts.get(lbl, 0) + 1
    for lbl in raw:
        if counts[lbl] == 1:
            unique.append(lbl)
        else:
            idx = seen.get(lbl, 0)
            seen[lbl] = idx + 1
            unique.append(f"{lbl}#{idx + 1}")
    return unique


def _require_bf16_autocast_exact(
    model: EgoMultiScaleNet,
    bf16_keys: Sequence[str],
    device: torch.device,
    eff_amp: bool,
    loaded_path: Path,
) -> None:
    """Refuse a ``trunk_bf16`` staged policy unless eval runs it under CUDA bf16 autocast.

    Only there are its outputs those of the float32 checkpoint (see
    :func:`research.v3_ppo.arena_eval_bundle.autocast_bf16_exact_keys`).
    """
    allowed = autocast_bf16_exact_keys(model)
    stray = [k for k in bf16_keys if k not in allowed]
    if stray:
        raise ValueError(f"Eval policy {loaded_path} has bf16 tensors outside the trunk: {stray}")
    if not (device.type == "cuda" and eff_amp and torch.cuda.is_bf16_supported()):
        raise ValueError(
            f"Eval policy {loaded_path} was staged with bf16 trunk weights (trunk_bf16); it "
            "equals its float32 checkpoint only under CUDA bf16 autocast, got "
            f"device={device.type} amp={eff_amp}"
        )


def _instantiate_loaded_eval_policy_from_record(
    *,
    pol_rec: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
    loaded_path: Path,
    loaded_sha256: str,
    loaded_size_bytes: int,
    checkpoint_schema: str,
    policy_only_sha256: str | None,
    device: torch.device,
    label: str | None,
    amp: bool | None,
    use_channels_last: bool | None,
    fast_learner_ops: bool | None,
    compile_model: bool,
    allow_missing_value_head: bool,
) -> LoadedEvalPolicy:
    """Validate policy config/shapes and load weights onto ``device`` as a ``LoadedEvalPolicy``."""
    raw_cfg = pol_rec["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Checkpoint {loaded_path} 'config' must be a mapping")
    ckpt_cfg = V3PPOConfig.from_dict(raw_cfg)
    if pol_rec.get("net_size") is not None and str(pol_rec["net_size"]) != str(ckpt_cfg.net_size):
        raise ValueError(
            f"Checkpoint {loaded_path} net_size {pol_rec['net_size']!r} disagrees with "
            f"config.net_size {ckpt_cfg.net_size!r}"
        )
    if pol_rec.get("game_config") is not None:
        top_game = GameV3Config.from_dict(pol_rec["game_config"])
        if top_game.to_dict() != ckpt_cfg.game_config.to_dict():
            raise ValueError(
                f"Checkpoint {loaded_path} game_config disagrees with config.game_config"
            )
    if pol_rec.get("action_space") is not None:
        expected_action_space = {
            "num_actions": int(ckpt_cfg.game_config.num_actions),
            "num_turn_levels": int(NUM_TURN_LEVELS),
        }
        if dict(pol_rec["action_space"]) != expected_action_space:
            raise ValueError(
                f"Checkpoint {loaded_path} action_space {pol_rec['action_space']!r} disagrees with "
                f"expected {expected_action_space!r}"
            )
    expected_layout = obs_layout_from_ppo_config(ckpt_cfg)
    if pol_rec.get("obs_layout") is not None:
        obs_layout = ObsLayout.from_dict(pol_rec["obs_layout"])
        if obs_layout != expected_layout:
            raise ValueError(
                f"Checkpoint {loaded_path} obs_layout {obs_layout.to_dict()} disagrees with "
                f"config layout {expected_layout.to_dict()}"
            )
    else:
        obs_layout = expected_layout

    eff_amp = (bool(ckpt_cfg.amp) if amp is None else bool(amp)) and device.type == "cuda"
    eff_cl = (
        bool(ckpt_cfg.use_channels_last) if use_channels_last is None else bool(use_channels_last)
    )
    eff_fast = (
        bool(ckpt_cfg.fast_learner_ops) if fast_learner_ops is None else bool(fast_learner_ops)
    )

    net_cfg = EgoMultiScaleNetConfig.from_size(
        ckpt_cfg.net_size,
        in_channels=obs_layout.channels,
        scalar_dim=obs_layout.scalar_dim,
        use_channels_last=eff_cl,
        use_bf16_autocast=eff_amp,
        fast_preprocess=eff_fast,
    )
    model = EgoMultiScaleNet(net_cfg).to(device)
    model.validate_obs_layout(obs_layout)
    bf16_staged = sorted(k for k, v in state_dict.items() if v.dtype == torch.bfloat16)
    if bf16_staged:
        _require_bf16_autocast_exact(model, bf16_staged, device, eff_amp, loaded_path)
    if allow_missing_value_head:
        incompat = model.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in incompat.missing_keys if not k.startswith(_VALUE_HEAD_PREFIX)]
        if bad_missing or incompat.unexpected_keys:
            raise ValueError(
                f"Eval policy bundle {loaded_path} state_dict mismatch: "
                f"missing={bad_missing}, unexpected={incompat.unexpected_keys}"
            )
    else:
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if compile_model and hasattr(torch, "compile"):
        model.compile_execution_paths()

    actor_chunk = (
        int(ckpt_cfg.actor_chunk_learners)
        if ckpt_cfg.actor_chunk_learners is not None
        else default_actor_chunk_learners(ckpt_cfg.net_size)
    )
    src_path = str(pol_rec.get("source_checkpoint_path") or loaded_path)
    src_sha = str(pol_rec.get("source_checkpoint_sha256") or loaded_sha256)
    src_size = int(pol_rec.get("source_checkpoint_size_bytes") or loaded_size_bytes)
    resolved_label = (label.strip() if label is not None else "") or _default_policy_label(
        Path(src_path)
    )

    counters = pol_rec.get("counters") if isinstance(pol_rec.get("counters"), Mapping) else {}
    updates_completed = int(counters.get("updates_completed", pol_rec.get("updates_completed", 0)))
    world_steps_collected = int(
        counters.get("world_steps_collected", pol_rec.get("world_steps_collected", 0))
    )
    agent_steps_collected = int(
        counters.get("agent_steps_collected", pol_rec.get("agent_steps_collected", 0))
    )
    learner_steps_collected = int(
        counters.get("learner_steps_collected", pol_rec.get("learner_steps_collected", 0))
    )

    return LoadedEvalPolicy(
        label=resolved_label,
        checkpoint_path=loaded_path,
        source_checkpoint_path=src_path,
        checkpoint_sha256=loaded_sha256,
        source_checkpoint_sha256=src_sha,
        checkpoint_size_bytes=src_size,
        loaded_size_bytes=int(loaded_size_bytes),
        checkpoint_schema=checkpoint_schema,
        net_size=ckpt_cfg.net_size,
        parameter_count=int(model.parameter_count()),
        updates_completed=updates_completed,
        world_steps_collected=world_steps_collected,
        agent_steps_collected=agent_steps_collected,
        learner_steps_collected=learner_steps_collected,
        actor_chunk_learners=int(actor_chunk),
        obs_layout=obs_layout,
        ckpt_config=ckpt_cfg,
        training_config_dict=extract_eval_policy_config_dict(ckpt_cfg),
        training_recipe=extract_recipe_dict(ckpt_cfg),
        recipe_overrides=recipe_overrides_from_default(ckpt_cfg),
        model=model,
        policy_only_sha256=policy_only_sha256,
    )


def load_eval_policy_bundle(
    bundle_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    labels: Sequence[str | None] | None = None,
    expected_bundle_sha256: str | None = None,
    expected_policies: Sequence[Mapping[str, Any]] | None = None,
    amp: bool | None = None,
    use_channels_last: bool | None = None,
    fast_learner_ops: bool | None = None,
    compile_model: bool = False,
) -> list[LoadedEvalPolicy]:
    """Verify bundle + per-policy hashes on load and instantiate all ``LoadedEvalPolicy`` models."""
    dev = normalize_device(device)
    ensure_cuda_initialized(dev)
    verify_cuda_device_support(dev)
    resolved = Path(bundle_path).resolve()
    header, state_dicts, bundle_sha, bundle_size = _unpack_and_verify_eval_policy_bundle(
        resolved,
        expected_bundle_sha256=expected_bundle_sha256,
        expected_policies=expected_policies,
    )
    raw_policies = header["policies"]
    if labels is not None and len(labels) != len(raw_policies):
        raise ValueError(
            f"labels length ({len(labels)}) must match bundle policy count ({len(raw_policies)})"
        )
    loaded: list[LoadedEvalPolicy] = []
    for idx, (pol_rec, sd) in enumerate(zip(raw_policies, state_dicts)):
        lbl = labels[idx] if labels is not None else None
        loaded.append(
            _instantiate_loaded_eval_policy_from_record(
                pol_rec=pol_rec,
                state_dict=sd,
                loaded_path=resolved,
                loaded_sha256=bundle_sha,
                loaded_size_bytes=bundle_size,
                checkpoint_schema=V3_EVAL_POLICY_BUNDLE_SCHEMA,
                policy_only_sha256=str(pol_rec["policy_sha256"]),
                device=dev,
                label=lbl,
                amp=amp,
                use_channels_last=use_channels_last,
                fast_learner_ops=fast_learner_ops,
                compile_model=compile_model,
                allow_missing_value_head=bool(pol_rec.get("weights_only", True)),
            )
        )
    return loaded


def load_eval_policy(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    label: str | None = None,
    amp: bool | None = None,
    use_channels_last: bool | None = None,
    fast_learner_ops: bool | None = None,
    compile_model: bool = False,
    policy_index: int | None = None,
) -> LoadedEvalPolicy:
    """Load a LIGHT checkpoint, policy-only file, or multi-policy bundle entry."""
    dev = normalize_device(device)
    ensure_cuda_initialized(dev)
    verify_cuda_device_support(dev)
    path = Path(checkpoint_path).resolve()
    if _is_eval_policy_bundle_file(path):
        pols = load_eval_policy_bundle(
            path,
            device=dev,
            amp=amp,
            use_channels_last=use_channels_last,
            fast_learner_ops=fast_learner_ops,
            compile_model=compile_model,
        )
        if policy_index is None:
            if len(pols) != 1:
                raise ValueError(
                    f"Eval policy bundle {path} contains {len(pols)} policies; pass policy_index "
                    "or use load_eval_policy_bundle()"
                )
            chosen = pols[0]
        else:
            if not (0 <= int(policy_index) < len(pols)):
                raise ValueError(
                    f"policy_index={policy_index} out of range for bundle {path} ({len(pols)} "
                    "policies)"
                )
            chosen = pols[int(policy_index)]
        if label is not None and label.strip():
            chosen = replace(chosen, label=label.strip())
        return chosen

    payload, loaded_sha, size_bytes = _load_checkpoint_payload(path)
    return _instantiate_loaded_eval_policy_from_record(
        pol_rec=payload,
        state_dict=payload["model_state_dict"],
        loaded_path=path,
        loaded_sha256=loaded_sha,
        loaded_size_bytes=size_bytes,
        checkpoint_schema=str(payload.get("schema", "")),
        policy_only_sha256=(
            loaded_sha
            if str(payload.get("schema", "")) == V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA
            else None
        ),
        device=dev,
        label=label,
        amp=amp,
        use_channels_last=use_channels_last,
        fast_learner_ops=fast_learner_ops,
        compile_model=compile_model,
        allow_missing_value_head=False,
    )


def discover_round_robin_checkpoints(
    sources: Sequence[str | Path],
    *,
    latest_per_run: bool = False,
    min_checkpoints: int = 2,
) -> list[Path]:
    """Resolve checkpoint paths from files, directories, or `.txt`/`.json` manifests."""
    discovered: list[Path] = []
    for raw in sources:
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Round-robin source does not exist: {p}")
        if p.is_file():
            if p.suffix == ".pt":
                discovered.append(p.resolve())
            elif p.suffix == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, str):
                            discovered.append(Path(item).expanduser().resolve())
                        elif isinstance(item, Mapping) and "path" in item:
                            discovered.append(Path(str(item["path"])).expanduser().resolve())
                        else:
                            raise ValueError(f"Unsupported JSON entry in {p}: {item!r}")
                else:
                    raise ValueError(f"Round-robin JSON list {p} must be a JSON array")
            else:
                for line in p.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        discovered.append(Path(stripped).expanduser().resolve())
        elif p.is_dir():
            direct_lights = sorted(
                c.resolve()
                for c in p.glob("light_*.pt")
                if ".sim_shard_" not in c.name and not c.name.endswith(".eval.pt") and c.is_file()
            )
            if direct_lights:
                if latest_per_run:
                    discovered.append(direct_lights[-1])
                else:
                    discovered.extend(direct_lights)
                continue

            # Check standard run layout: <dir>/<run>/output/exports/checkpoints/light_*.pt
            nested_runs = sorted(d for d in p.iterdir() if d.is_dir())
            found_nested = False
            for sub in nested_runs:
                for ckpt_dir in (
                    sub / "output" / "exports" / "checkpoints",
                    sub / "exports" / "checkpoints",
                    sub / "checkpoints",
                    sub,
                ):
                    if ckpt_dir.is_dir():
                        lights = sorted(
                            c.resolve()
                            for c in ckpt_dir.glob("light_*.pt")
                            if ".sim_shard_" not in c.name
                            and not c.name.endswith(".eval.pt")
                            and c.is_file()
                        )
                        if lights:
                            found_nested = True
                            discovered.append(lights[-1])
                            break
            if not found_nested:
                any_pt = sorted(
                    c.resolve()
                    for c in p.glob("*.pt")
                    if ".sim_shard_" not in c.name
                    and not c.name.startswith("full_")
                    and c.is_file()
                )
                if latest_per_run and any_pt:
                    discovered.append(any_pt[-1])
                else:
                    discovered.extend(any_pt)

    # Deduplicate preserving order
    deduped: list[Path] = []
    seen: set[Path] = set()
    for c in discovered:
        if c not in seen:
            seen.add(c)
            deduped.append(c)
    if len(deduped) < int(min_checkpoints):
        if int(min_checkpoints) == 2:
            raise ValueError(
                f"Round-robin requires at least 2 checkpoints, discovered {len(deduped)} from "
                f"{sources}"
            )
        raise ValueError(
            f"Expected at least {int(min_checkpoints)} checkpoint(s), discovered {len(deduped)} "
            f"from {sources}"
        )
    return deduped


def discover_eval_checkpoints(
    sources: Sequence[str | Path],
    *,
    latest_per_run: bool = False,
    min_checkpoints: int = 1,
) -> list[Path]:
    """Resolve `>= min_checkpoints` checkpoints from files, directories, or `.txt`/`.json` lists."""
    return discover_round_robin_checkpoints(
        sources,
        latest_per_run=latest_per_run,
        min_checkpoints=min_checkpoints,
    )


def relabel_policies(
    policies: Sequence[LoadedEvalPolicy],
    explicit_labels: Sequence[str] | None,
) -> list[LoadedEvalPolicy]:
    """Return copies of ``policies`` carrying unique labels.

    Args:
        policies: Loaded policies in evaluation order.
        explicit_labels: Labels to use verbatim, or None to derive them from each policy's
            source checkpoint path (see :func:`resolve_unique_labels`).

    Returns:
        New :class:`LoadedEvalPolicy` objects, one per input, in the same order.
    """
    eff_labels = resolve_unique_labels(
        [Path(pol.source_checkpoint_path) for pol in policies],
        explicit_labels,
    )
    return [replace(pol, label=lbl) for pol, lbl in zip(policies, eff_labels)]


def _read_verified_ledger(ledger_path: Path) -> dict[str, Any]:
    """Read a Colab CLI verified ledger and refuse one from a foreign namespace."""
    ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    if ledger.get("namespace") != V3_PPO_NAMESPACE:
        raise ValueError(
            f"Foreign verified ledger namespace {ledger.get('namespace')!r} != {V3_PPO_NAMESPACE!r}"
        )
    return ledger


def _resolve_verified_units(
    input_dir: Path,
    ledger: Mapping[str, Any],
    *,
    prefix: str,
    noun: str,
) -> dict[str, Path]:
    """Verify the completed JSON units whose ``unit_id`` starts with ``prefix``.

    Args:
        input_dir: Directory the ledger's ``relpath`` entries are relative to.
        ledger: Parsed verified ledger.
        prefix: Unit id prefix, e.g. ``"pair:"``; it is stripped from the returned keys.
        noun: Unit kind used in error messages, e.g. ``"pair"``.

    Returns:
        Map from unit name (``unit_id`` without ``prefix``) to its verified file path.

    Raises:
        FileNotFoundError: If a declared unit file is missing.
        ValueError: If a unit file's sha256 differs from the ledger.
    """
    verified: dict[str, Path] = {}
    for unit in ledger.get("verified_units", []):
        uid = str(unit.get("unit_id", ""))
        if uid.startswith(prefix):
            name = uid[len(prefix) :]
            u_file = Path(input_dir) / str(unit["relpath"])
            if not u_file.is_file():
                raise FileNotFoundError(f"Verified {noun} unit missing at {u_file}")
            actual_sha = sha256_file(u_file)
            if actual_sha != str(unit["sha256"]):
                raise ValueError(f"Verified {noun} {uid} sha256 mismatch")
            verified[name] = u_file
    return verified


def _resolve_verified_pair_units(
    input_dir: Path,
    ledger: Mapping[str, Any],
) -> dict[str, Path]:
    """Verify completed ``pair:*`` JSON units declared in ``ledger``."""
    return _resolve_verified_units(input_dir, ledger, prefix="pair:", noun="pair")


def resolve_staged_ledger_inputs(
    input_dir: Path,
    ledger_path: Path,
) -> tuple[list[Path], list[str] | None, dict[str, Path]]:
    """Verify staged policies and prior completed pair units from a Colab CLI verified ledger."""
    ledger = _read_verified_ledger(ledger_path)
    policy_paths: list[Path] = []
    policy_labels: list[str] = []
    eval_entries = list(ledger.get("eval_policies", []))
    bundle_entry = ledger.get("eval_policy_bundle")

    if isinstance(bundle_entry, Mapping):
        rel = str(bundle_entry["relpath"])
        b_file = Path(input_dir) / rel
        if not b_file.is_file():
            raise FileNotFoundError(f"Staged eval policy bundle missing at {b_file}")
        _unpack_and_verify_eval_policy_bundle(
            b_file,
            expected_bundle_sha256=str(bundle_entry["sha256"]),
            expected_policies=eval_entries,
        )
        for entry in eval_entries:
            policy_paths.append(b_file)
            if entry.get("label"):
                policy_labels.append(str(entry["label"]))
    else:
        for entry in eval_entries:
            rel = str(entry["relpath"])
            p_file = Path(input_dir) / rel
            if not p_file.is_file():
                raise FileNotFoundError(f"Staged eval policy missing at {p_file}")
            actual_sha = sha256_file(p_file)
            if actual_sha != str(entry["sha256"]):
                raise ValueError(
                    f"Staged eval policy sha256 mismatch for {rel}: {actual_sha} != "
                    f"{entry['sha256']}"
                )
            policy_paths.append(p_file)
            if entry.get("label"):
                policy_labels.append(str(entry["label"]))

    verified_pairs = _resolve_verified_pair_units(Path(input_dir), ledger)
    resolved_labels = (
        policy_labels if len(policy_labels) == len(policy_paths) and policy_labels else None
    )
    return policy_paths, resolved_labels, verified_pairs


def load_staged_ledger_policies(
    input_dir: Path,
    ledger_path: Path,
    *,
    device: torch.device | str = "cpu",
    explicit_labels: Sequence[str] | None = None,
    amp: bool | None = None,
    use_channels_last: bool | None = None,
    fast_learner_ops: bool | None = None,
    compile_model: bool = False,
) -> tuple[list[LoadedEvalPolicy], dict[str, Path]]:
    """Verify and load all staged policies (single-file bundle or legacy files) from ``ledger``."""
    ledger = _read_verified_ledger(ledger_path)
    eval_entries = list(ledger.get("eval_policies", []))
    bundle_entry = ledger.get("eval_policy_bundle")
    ledger_labels_raw = [str(e["label"]) for e in eval_entries if e.get("label")]
    ledger_labels = (
        ledger_labels_raw
        if len(ledger_labels_raw) == len(eval_entries) and ledger_labels_raw
        else None
    )
    chosen_labels = explicit_labels if explicit_labels is not None else ledger_labels

    if isinstance(bundle_entry, Mapping):
        b_file = Path(input_dir) / str(bundle_entry["relpath"])
        if not b_file.is_file():
            raise FileNotFoundError(f"Staged eval policy bundle missing at {b_file}")
        raw_policies = load_eval_policy_bundle(
            b_file,
            device=device,
            expected_bundle_sha256=str(bundle_entry["sha256"]),
            expected_policies=eval_entries,
            amp=amp,
            use_channels_last=use_channels_last,
            fast_learner_ops=fast_learner_ops,
            compile_model=compile_model,
        )
    else:
        policy_paths, _, _ = resolve_staged_ledger_inputs(Path(input_dir), Path(ledger_path))
        raw_policies = [
            load_eval_policy(
                p_path,
                device=device,
                label=None,
                amp=amp,
                use_channels_last=use_channels_last,
                fast_learner_ops=fast_learner_ops,
                compile_model=compile_model,
            )
            for p_path in policy_paths
        ]

    loaded = relabel_policies(raw_policies, chosen_labels)
    verified_pairs = _resolve_verified_pair_units(Path(input_dir), ledger)
    return loaded, verified_pairs


def _resolve_verified_candidate_units(
    input_dir: Path,
    ledger: Mapping[str, Any],
) -> dict[str, Path]:
    """Verify completed ``cand:*`` JSON units declared in ``ledger``."""
    return _resolve_verified_units(input_dir, ledger, prefix="cand:", noun="anchor candidate")


def _ledger_label_list(raw_labels: Any, expected_len: int) -> list[str] | None:
    """Return ledger labels as strings if they form a sequence of ``expected_len``, else None."""
    if (
        isinstance(raw_labels, Sequence)
        and not isinstance(raw_labels, (str, bytes))
        and len(raw_labels) == expected_len
    ):
        return [str(x) for x in raw_labels]
    return None


def load_staged_ledger_anchor_inputs(
    input_dir: Path,
    ledger_path: Path,
    *,
    device: torch.device | str = "cpu",
    explicit_candidate_labels: Sequence[str] | None = None,
    explicit_reference_labels: Sequence[str] | None = None,
    amp: bool | None = None,
    use_channels_last: bool | None = None,
    fast_learner_ops: bool | None = None,
    compile_model: bool = False,
) -> tuple[
    list[LoadedEvalPolicy],
    list[LoadedEvalPolicy],
    tuple[OpponentPolicy, ...],
    int | None,
    dict[str, Path],
]:
    """Load candidates, references, scripted opponents, and verified units for anchor mode."""
    from research.v3_ppo.anchor_eval import parse_anchor_scripted_opponents

    ledger = _read_verified_ledger(ledger_path)
    anchor_spec = ledger.get("anchor_eval")
    if not isinstance(anchor_spec, Mapping):
        raise ValueError(f"Verified ledger {ledger_path} missing 'anchor_eval' metadata block")
    if anchor_spec.get("anchor_pool") is not None and explicit_reference_labels is not None:
        raise ValueError(
            "Cannot combine anchor_pool with explicit_reference_labels; "
            "named anchor pools reorder references by SHA-256 and use pool labels."
        )

    loaded_all, _ = load_staged_ledger_policies(
        input_dir,
        ledger_path,
        device=device,
        explicit_labels=None,
        amp=amp,
        use_channels_last=use_channels_last,
        fast_learner_ops=fast_learner_ops,
        compile_model=compile_model,
    )
    cand_indices = [int(i) for i in anchor_spec.get("candidate_bundle_indices", [])]
    ref_indices = [int(i) for i in anchor_spec.get("reference_bundle_indices", [])]
    if not cand_indices:
        raise ValueError(f"anchor_eval in {ledger_path} must declare >= 1 candidate_bundle_indices")

    raw_cands = [loaded_all[i] for i in cand_indices]
    raw_refs = [loaded_all[i] for i in ref_indices]

    chosen_cand_labels = (
        explicit_candidate_labels
        if explicit_candidate_labels is not None
        else _ledger_label_list(anchor_spec.get("candidate_labels"), len(raw_cands))
    )
    candidates = relabel_policies(raw_cands, chosen_cand_labels)

    if raw_refs:
        chosen_ref_labels = (
            explicit_reference_labels
            if explicit_reference_labels is not None
            else _ledger_label_list(anchor_spec.get("reference_labels"), len(raw_refs))
        )
        references = relabel_policies(raw_refs, chosen_ref_labels)
    else:
        references = []

    raw_scripted = anchor_spec.get("scripted_opponents")
    scripted = parse_anchor_scripted_opponents(raw_scripted)
    raw_ls = anchor_spec.get("learner_slots")
    learner_slots = int(raw_ls) if raw_ls is not None else None
    verified_cands = _resolve_verified_candidate_units(Path(input_dir), ledger)
    return candidates, references, scripted, learner_slots, verified_cands
