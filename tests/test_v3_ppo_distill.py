"""Tests for `research.v3_ppo.distill` (online on-policy teacher -> student distillation)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from research.game_v3.config import GameV3Config
from research.v3_ppo.arena_eval import load_eval_policy
from research.v3_ppo.config import V3PPOConfig
from research.v3_ppo.distill import (
    DistillConfig,
    V3DistillTrainer,
)
from research.v3_ppo.distill import build_arg_parser as build_distill_arg_parser
from research.v3_ppo.distill import (
    collect_teacher_heldout_batch,
    evaluate_on_heldout,
    heldout_majority_baseline,
    make_distill_trainer_factory,
    parse_distill_json,
    policy_kl_rows,
    resolve_staged_distill_inputs,
    value_distill_rows,
)
from research.v3_ppo.job import resolve_effective_train_config, run_training_job
from research.v3_ppo.net import EgoMultiScaleNet
from research.v3_ppo.prepare import ROOT, prepare_v3_ppo_packet
from research.v3_ppo.trainer import V3PPOTrainer


def _tiny_cfg(*, seed: int = 20261211, lr: float = 2.5e-4, **kw: object) -> V3PPOConfig:
    gcfg = GameV3Config(arena_radius=60.0, num_snakes=6, ambient_food_density=0.02, respawn_delay=8)
    base = V3PPOConfig(
        game_config=gcfg,
        num_envs=2,
        learner_slots=6,
        net_size="S",
        amp=False,
        use_channels_last=False,
        rollout_len=6,
        ppo_epochs=2,
        minibatch_size=16,
        total_updates=2,
        eval_every_minutes=0.0,
        eval_every_updates=0,
        lr=lr,
        seed=seed,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def _save_teacher(tmp_path: Path, *, seed: int, sharpen: float = 1.0) -> Path:
    """Write a LIGHT checkpoint of a fresh S policy; ``sharpen`` scales its policy logits."""
    trainer = V3PPOTrainer(_tiny_cfg(seed=seed), device="cpu")
    if sharpen != 1.0:
        with torch.no_grad():
            trainer.raw_model.policy_head[-1].weight.mul_(sharpen)
            trainer.raw_model.policy_head[-1].bias.normal_(0.0, 1.0)
            trainer.raw_model.value_head[-1].weight.normal_(0.0, 0.05)
    path = tmp_path / f"teacher_s{seed}" / "light_u0000000.pt"
    path.parent.mkdir(parents=True)
    trainer.save_light_checkpoint(path)
    return path


def _valid_rows(trainer: V3DistillTrainer) -> torch.Tensor:
    return trainer.buffer.valid_flat_indices()


def test_pure_loss_terms_are_zero_at_a_match() -> None:
    logits = torch.randn(7, 10)
    mask = torch.rand(7, 10) > 0.3
    mask[:, 0] = True
    masked, safe = EgoMultiScaleNet.mask_policy_logits(logits, mask)
    t_logp = F.log_softmax(masked / 2.0, dim=-1)
    assert torch.all(policy_kl_rows(masked, t_logp, safe, temperature=2.0).abs() < 1e-6)
    other = policy_kl_rows(masked + torch.randn(7, 10), t_logp, safe, temperature=2.0)
    assert torch.all(other >= -1e-6) and float(other.sum()) > 0.0

    centers = torch.linspace(-20.0, 20.0, 255)
    v_logits = torch.randn(7, 255)
    ce = value_distill_rows(
        v_logits, F.log_softmax(v_logits, dim=-1), kind="ce", bin_centers=centers
    )
    assert torch.all(ce.abs() < 1e-5)
    sym = (F.softmax(v_logits, dim=-1) * centers).sum(-1)
    assert torch.all(
        value_distill_rows(v_logits, sym, kind="mse", bin_centers=centers).abs() < 1e-8
    )


def test_distill_config_parsing_and_validation(tmp_path: Path) -> None:
    assert parse_distill_json(None) == DistillConfig()
    cfg = parse_distill_json('{"kl_coef": 2, "value_loss": "mse", "ppo_coef": 0.5}')
    assert cfg.kl_coef == 2.0 and cfg.value_loss == "mse" and cfg.ppo_coef == 0.5
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"temperature": 2.0}))
    assert parse_distill_json(str(f)).temperature == 2.0
    with pytest.raises(ValueError, match="Unknown distill config keys"):
        parse_distill_json('{"kl": 1}')
    with pytest.raises(ValueError, match="value_loss"):
        DistillConfig(value_loss="huber")
    with pytest.raises(ValueError, match="cannot both be 0"):
        DistillConfig(kl_coef=0.0, ppo_coef=0.0)
    assert DistillConfig().max_grad_norm is None
    assert parse_distill_json('{"max_grad_norm": 5}').max_grad_norm == 5.0
    assert parse_distill_json('{"max_grad_norm": null}').max_grad_norm is None
    with pytest.raises(ValueError, match="max_grad_norm"):
        DistillConfig(max_grad_norm=0.0)


def test_loss_is_zero_when_student_equals_teacher(tmp_path: Path) -> None:
    teacher = _save_teacher(tmp_path, seed=11, sharpen=50.0)
    for kind in ("ce", "mse"):
        tr = V3DistillTrainer(
            _tiny_cfg(seed=3),
            teacher_path=teacher,
            student_init_path=teacher,
            distill_cfg=DistillConfig(value_loss=kind),
        )
        tr.collect_rollout()
        rows = _valid_rows(tr)
        assert rows.numel() > 0
        with torch.no_grad():
            losses = tr.distill_minibatch_losses(rows)
        assert float(losses["policy_kl"]) < 1e-6
        assert float(losses["value_distill"]) < 1e-6
        assert float(losses["total_loss"]) < 1e-6
        assert float(losses["agree"]) == 1.0


def test_gradients_flow_to_every_student_parameter(tmp_path: Path) -> None:
    teacher = _save_teacher(tmp_path, seed=12, sharpen=50.0)
    tr = V3DistillTrainer(
        _tiny_cfg(seed=4), teacher_path=teacher, distill_cfg=DistillConfig(ppo_coef=0.5)
    )
    tr.collect_rollout()
    # The last value layer is zero-initialised, which zeroes the first-step gradient of the
    # value layers below it; give it small weights so every layer's gradient is observable.
    with torch.no_grad():
        tr.raw_model.value_head[-1].weight.normal_(0.0, 0.01)
    tr.optimizer.zero_grad(set_to_none=True)
    losses = tr.distill_minibatch_losses(_valid_rows(tr))
    assert float(losses["policy_kl"].detach()) > 0.0
    losses["total_loss"].backward()
    for name, p in tr.raw_model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert float(p.grad.abs().sum()) > 0.0, name
    for p in tr.teacher.model.parameters():
        assert p.grad is None and not p.requires_grad


def test_distill_steps_from_scratch_reduce_kl_on_a_fixed_batch(tmp_path: Path) -> None:
    teacher = _save_teacher(tmp_path, seed=13, sharpen=200.0)
    tr = V3DistillTrainer(
        _tiny_cfg(seed=5, lr=1.0e-3, ppo_epochs=4),
        teacher_path=teacher,
        distill_cfg=DistillConfig(value_loss="ce"),
    )
    tr.collect_rollout()
    rows = _valid_rows(tr)
    with torch.no_grad():
        before = tr.distill_minibatch_losses(rows)
    for _ in range(6):
        stats, _ = tr.ppo_update()
        assert stats["minibatches"] > 0
    with torch.no_grad():
        after = tr.distill_minibatch_losses(rows)
    assert float(after["policy_kl"]) < 0.5 * float(before["policy_kl"])
    assert float(after["value_distill"]) < float(before["value_distill"])
    assert float(after["agree"]) >= float(before["agree"])


def test_teacher_with_other_size_and_obs_layout_labels_with_its_own_obs(tmp_path: Path) -> None:
    t_tr = V3PPOTrainer(_tiny_cfg(seed=14, net_size="M", obs_ttv_channels=True), device="cpu")
    teacher = tmp_path / "tM" / "light_u0000000.pt"
    teacher.parent.mkdir()
    t_tr.save_light_checkpoint(teacher)
    tr = V3DistillTrainer(_tiny_cfg(seed=6), teacher_path=teacher)
    assert tr.teacher.net_size == "M" and tr.cfg.net_size == "S"
    assert not tr.teacher_shares_obs
    builds0 = tr.obs_builds_executed
    tr.collect_rollout()
    # one extra teacher build_obs per tick on top of the student's
    assert tr.obs_builds_executed - builds0 >= 2 * tr.cfg.rollout_len
    rows = _valid_rows(tr)
    lp = tr.teacher_logp.reshape(-1, 10).index_select(0, rows)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(rows.numel()), atol=1e-5)
    stats, _ = tr.ppo_update()
    assert stats["distill_kl"] >= 0.0


def test_saved_student_loads_in_arena_eval_loader(tmp_path: Path) -> None:
    teacher = _save_teacher(tmp_path, seed=15, sharpen=50.0)
    tr = V3DistillTrainer(_tiny_cfg(seed=7), teacher_path=teacher)
    tr.train_step()
    out = tmp_path / "student" / f"light_u{tr.updates_completed:07d}.pt"
    out.parent.mkdir()
    tr.save_light_checkpoint(out)
    raw = torch.load(out, map_location="cpu", weights_only=False)
    assert raw["distill"]["teacher"]["net_size"] == "S"
    pol = load_eval_policy(out, device="cpu")
    assert pol.net_size == "S" and pol.updates_completed == 1
    for k, v in tr.raw_model.state_dict().items():
        assert torch.equal(pol.model.state_dict()[k], v), k
    # a plain PPO trainer continues from the distilled student unchanged
    cont = V3PPOTrainer(_tiny_cfg(seed=7), device="cpu")
    cont.load_checkpoint(out, verify_markers=True)
    assert cont.updates_completed == 1


def test_run_training_job_with_distill_factory_exports_light_checkpoints(tmp_path: Path) -> None:
    teacher = _save_teacher(tmp_path, seed=16, sharpen=50.0)
    res = run_training_job(
        cfg=_tiny_cfg(seed=8),
        output_dir=tmp_path / "out",
        device="cpu",
        trainer_factory=make_distill_trainer_factory(
            teacher_path=teacher, distill_cfg=DistillConfig(ppo_coef=0.25)
        ),
    )
    assert res["status"] == "PASS"
    lights = sorted((tmp_path / "out" / "checkpoints").glob("light_u*.pt"))
    assert lights, "no LIGHT checkpoint exported"
    pol = load_eval_policy(lights[-1], device="cpu")
    assert pol.updates_completed == 2
    metrics = (tmp_path / "out" / "metrics").glob("updates_*.jsonl")
    rows = [json.loads(line) for m in metrics for line in m.read_text().splitlines() if line]
    assert rows and all("distill_kl" in r and "distill_agree" in r for r in rows)


def test_default_trainer_factory_matches_plain_trainer(tmp_path: Path) -> None:
    """`trainer_factory=None` keeps the default train path: same weights as V3PPOTrainer."""

    def _run(sub: str, factory: object) -> dict[str, torch.Tensor]:
        run_training_job(
            cfg=_tiny_cfg(seed=9),
            output_dir=tmp_path / sub,
            device="cpu",
            trainer_factory=factory,  # type: ignore[arg-type]
        )
        light = sorted((tmp_path / sub / "checkpoints").glob("light_u*.pt"))[-1]
        ckpt = torch.load(light, map_location="cpu", weights_only=False)
        assert "distill" not in ckpt
        return ckpt["model_state_dict"]

    a = _run("default", None)
    b = _run("explicit", V3PPOTrainer)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_resolve_staged_distill_inputs_verifies_sha(tmp_path: Path) -> None:
    from research.arena_ppo.runtime import sha256_file

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    f = inputs / "distill_teacher.bundle.pt"
    f.write_bytes(b"abc")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps({"distill_teacher": {"relpath": f.name, "sha256": sha256_file(f)}})
    )
    got = resolve_staged_distill_inputs(input_dir=inputs, ledger_path=ledger)
    assert got == {"distill_teacher": f}
    ledger.write_text(json.dumps({"distill_teacher": {"relpath": f.name, "sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_staged_distill_inputs(input_dir=inputs, ledger_path=ledger)
    assert resolve_staged_distill_inputs(input_dir=None, ledger_path=None) == {}


def _default_game_teacher(tmp_path: Path, net_size: str = "M") -> Path:
    """LIGHT checkpoint of a fresh policy on the default (R=600, N=24) game."""
    trainer = V3PPOTrainer(
        V3PPOConfig(
            num_envs=1,
            net_size=net_size,  # type: ignore[arg-type]
            amp=False,
            use_channels_last=False,
            rollout_len=2,
        ),
        device="cpu",
    )
    path = tmp_path / f"teacher_default_{net_size}" / "light_u0000000.pt"
    path.parent.mkdir(parents=True)
    trainer.save_light_checkpoint(path)
    return path


def _run_job_sh_stub(manifest_path: Path, pkt_dir: Path, run_dir: Path) -> dict:
    """Run `job.sh` with a stub `python` and return the argv/env it would exec."""
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    bin_dir = run_dir / "bin"
    bin_dir.mkdir(parents=True)
    cap = run_dir / "cap.json"
    stub = bin_dir / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f"{sys.executable} -c 'import json, os, sys; "
        f'open({json.dumps(str(cap))}, "w").write(json.dumps({{"argv": sys.argv[1:], '
        '"env": {k: v for k, v in os.environ.items() if k.startswith(("V3_PPO_", "SNAKE_"))}'
        '}))\' "$@"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    cli_root = run_dir / "cli_root"
    (cli_root / "output").mkdir(parents=True)
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": os.environ.get("HOME", "/tmp"),
        "COLAB_CLI_ROOT": str(cli_root),
        "COLAB_INPUT_DIR": str(pkt_dir / "inputs"),
        **{k: str(v) for k, v in mf["env"].items()},
    }
    subprocess.run(
        ["bash", str(ROOT / "research" / "v3_ppo" / "job.sh")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(cap.read_text(encoding="utf-8"))


def test_prepare_distill_packet_stages_teacher_and_job_sh_runs_distill(tmp_path: Path) -> None:
    teacher = _default_game_teacher(tmp_path, "M")
    info = prepare_v3_ppo_packet(
        tmp_path / "pkt",
        commit="HEAD",
        mode="distill",
        gpu="L4",
        hours=2.0,
        net_size="S",
        num_envs=64,
        distill_teacher=teacher,
        distill_json='{"kl_coef": 1.0, "ppo_coef": 0.1, "value_loss": "ce"}',
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out",
        allow_unmerged_commit=True,
    )
    assert info["mode"] == "distill"
    assert info["job_id"].startswith("v3-ppo-distill-l4-")
    assert info["distill"]["teacher"]["net_size"] == "M"
    assert info["memory_estimate"]["distill_teacher_net_size"] == "M"
    assert info["memory_estimate"]["distill_extra_bytes"] > 0
    mf = json.loads(Path(info["manifest_path"]).read_text())
    assert "research/v3_ppo/distill.py" in mf["source_paths"]
    assert mf["env"]["V3_PPO_MODE"] == "distill"
    assert json.loads(mf["env"]["V3_PPO_DISTILL_JSON"])["ppo_coef"] == 0.1
    pkt = Path(info["packet_dir"])
    ledger = json.loads((pkt / "inputs" / "verified-ledger.json").read_text())
    assert ledger["distill_teacher"]["net_size"] == "M"

    staged = resolve_staged_distill_inputs(
        input_dir=pkt / "inputs", ledger_path=pkt / "inputs" / "verified-ledger.json"
    )
    bundled = load_eval_policy(staged["distill_teacher"], device="cpu")
    src = torch.load(teacher, map_location="cpu", weights_only=False)["model_state_dict"]
    got = bundled.model.state_dict()
    assert any(k.startswith("value_head.") for k in got)
    for k, v in src.items():
        assert torch.equal(got[k], v), k

    cap = _run_job_sh_stub(Path(info["manifest_path"]), pkt, tmp_path / "run")
    assert cap["argv"][:2] == ["-m", "research.v3_ppo.distill"]
    args = build_distill_arg_parser().parse_args(cap["argv"][2:])
    assert json.loads(args.distill_json)["ppo_coef"] == 0.1
    eff = resolve_effective_train_config(args, environ=cap["env"])
    assert eff.cfg.net_size == "S" and eff.cfg.num_envs == 64


def test_prepare_distill_option_guards(tmp_path: Path) -> None:
    teacher = _default_game_teacher(tmp_path, "S")
    common: dict[str, Any] = dict(
        commit="HEAD", gpu="L4", allow_missing_canary_receipt=True, allow_unmerged_commit=True
    )
    with pytest.raises(ValueError, match="only supported with --mode distill"):
        prepare_v3_ppo_packet(
            tmp_path / "p1",
            mode="train",
            distill_teacher=teacher,
            output_dir=tmp_path / "o1",
            **common,
        )
    with pytest.raises(ValueError, match="requires --distill-teacher"):
        prepare_v3_ppo_packet(tmp_path / "p2", mode="distill", output_dir=tmp_path / "o2", **common)
    with pytest.raises(ValueError, match="net 'S', student is 'M'"):
        prepare_v3_ppo_packet(
            tmp_path / "p3",
            mode="distill",
            net_size="M",
            distill_teacher=teacher,
            distill_student_init=teacher,
            output_dir=tmp_path / "o3",
            **common,
        )


def test_train_packet_has_no_distill_env(tmp_path: Path) -> None:
    info = prepare_v3_ppo_packet(
        tmp_path / "pkt",
        commit="HEAD",
        mode="train",
        gpu="L4",
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out",
        allow_unmerged_commit=True,
    )
    mf = json.loads(Path(info["manifest_path"]).read_text())
    assert info["job_id"].startswith("v3-ppo-train-l4-")
    assert "V3_PPO_DISTILL_JSON" not in mf["env"] and "distill" not in info
    ledger = json.loads((Path(info["packet_dir"]) / "inputs" / "verified-ledger.json").read_text())
    assert not any(k.startswith("distill") for k in ledger)


def test_heldout_batch_is_fixed_and_scores_teacher_perfectly(tmp_path: Path) -> None:
    teacher = load_eval_policy(_save_teacher(tmp_path, seed=31, sharpen=8.0), device="cpu")
    other = load_eval_policy(_save_teacher(tmp_path, seed=32, sharpen=8.0), device="cpu")
    kw: dict[str, Any] = dict(
        cfg=teacher.ckpt_config, num_envs=1, burnin_ticks=3, ticks=8, stride=2
    )
    a = collect_teacher_heldout_batch(teacher.model, teacher.obs_layout, teacher.obs_layout, **kw)
    b = collect_teacher_heldout_batch(teacher.model, teacher.obs_layout, teacher.obs_layout, **kw)
    assert a["meta"]["rows"] > 0
    assert torch.equal(a["teacher_logp"], b["teacher_logp"])
    assert torch.equal(a["obs"]["raster_s1"], b["obs"]["raster_s1"])
    self_score = evaluate_on_heldout(teacher.model, a)
    assert self_score["agreement"] == 1.0 and abs(self_score["mean_kl"]) < 1e-5
    other_score = evaluate_on_heldout(other.model, a)
    assert other_score["mean_kl"] > 0.01
    base = heldout_majority_baseline(a)
    assert 0.0 < base["majority_agreement"] <= 1.0
    assert sum(base["teacher_action_counts"]) == a["meta"]["rows"]
