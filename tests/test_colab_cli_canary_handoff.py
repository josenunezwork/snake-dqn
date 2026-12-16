"""Hermetic tests for opt-in canary-to-job session handoff (`colab-canary-handoff/v1`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import research.arena_ppo.prepare as arena_prepare_mod
import research.v3_ppo.prepare as v3_prepare_mod
from research.arena_ppo.prepare import prepare_arena_ppo_packet
from research.colab_cli import canary, supervisor
from research.v3_ppo.prepare import main as v3_prepare_main
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from research.v3_ppo.ruler import CANARY_REQUIRED_EXPORTS, TRAIN_REQUIRED_EXPORTS
from tools.ops import dispatch as ops_dispatch

REPO = Path(__file__).resolve().parents[1]
FAKE_COLAB = REPO / "tests" / "fixtures" / "fake_colab.py"
FAKE_HELPER = REPO / "tests" / "fixtures" / "fake_colab_helper.py"


def _make_pinned_transport_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[str, Path]:
    """Return ``(commit, repo_root)`` whose ``HEAD`` matches working-tree ``research/colab_cli``."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if canary.executable_identity(REPO, head) == canary.executable_identity(REPO):
        return head, REPO

    index = tmp_path / "git-index"
    git_env = os.environ.copy()
    git_env["GIT_INDEX_FILE"] = str(index)
    subprocess.run(["git", "read-tree", "HEAD"], cwd=REPO, env=git_env, check=True)
    transport_files = [
        str(p.relative_to(REPO))
        for p in sorted((REPO / "research" / "colab_cli").iterdir())
        if p.is_file() and p.suffix in {".py", ".sh"}
    ]
    subprocess.run(["git", "add", *transport_files], cwd=REPO, env=git_env, check=True)
    tree = subprocess.check_output(["git", "write-tree"], cwd=REPO, env=git_env, text=True).strip()
    commit = subprocess.check_output(
        ["git", "commit-tree", tree, "-p", head],
        cwd=REPO,
        env=git_env,
        input="temporary transport closure for canary handoff test\n",
        text=True,
    ).strip()

    shadow_repo = tmp_path / "shadow-repo"
    shadow_repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=shadow_repo, check=True)
    common_git = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], cwd=REPO, text=True
        ).strip()
    )
    if not common_git.is_absolute():
        common_git = (REPO / common_git).resolve()
    alternates = shadow_repo / ".git" / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(f"{common_git / 'objects'}\n", encoding="utf-8")
    subprocess.run(["git", "update-ref", "HEAD", commit], cwd=shadow_repo, check=True)
    (shadow_repo / "research").symlink_to(REPO / "research")
    monkeypatch.setattr(v3_prepare_mod, "ROOT", shadow_repo)
    monkeypatch.setattr(arena_prepare_mod, "ROOT", shadow_repo)
    monkeypatch.setattr(supervisor, "REPO", shadow_repo)
    return commit, shadow_repo


def _setup_fake_gpu_colab(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mode: str = "normal",
    existing_sessions: dict[str, dict[str, str]] | None = None,
    no_stock: bool = False,
) -> tuple[str, Path, Path]:
    """Configure a GPU-aware wrapper around fake_colab.py without touching real Colab."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    state_path = tmp_path / "fake-state.json"
    log_path = tmp_path / "fake-calls.jsonl"
    remote_path = tmp_path / "remote"
    sessions = dict(existing_sessions or {})
    state_path.write_text(
        json.dumps(
            {
                "balance": 950.0,
                "rate": 8.0 * len(sessions),
                "sessions": sessions,
                "exec_count": {},
            }
        ),
        encoding="utf-8",
    )
    log_path.touch()
    remote_path.mkdir()
    stub = tmp_path / "cli-stub" / "colab_cli"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("", encoding="utf-8")
    (stub / "client.py").write_text(
        "class Client:\n    def assign(self,*a,**k): pass\n"
        "    def _issue_request(self,*a,**k): pass\n",
        encoding="utf-8",
    )
    existing_py_path = os.environ.get("PYTHONPATH", "")
    combined_py_path = f"{REPO}{os.pathsep}{stub.parent}" + (
        f"{os.pathsep}{existing_py_path}" if existing_py_path else ""
    )
    monkeypatch.setenv("PYTHONPATH", combined_py_path)
    monkeypatch.setenv("FAKE_COLAB_STATE", str(state_path))
    monkeypatch.setenv("FAKE_COLAB_LOG", str(log_path))
    monkeypatch.setenv("FAKE_COLAB_REMOTE", str(remote_path))
    monkeypatch.setenv("FAKE_COLAB_MODE", mode)
    monkeypatch.setenv("FAKE_COLAB_SOURCE_REPO", str(supervisor.REPO))
    monkeypatch.setenv("SNAKE_COLAB_OAUTH_PYTHON", str(FAKE_HELPER))

    wrapper = tmp_path / "fake_gpu_colab.py"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, re, runpy, sys\n"
        "from pathlib import Path\n"
        f"FAKE = Path({str(FAKE_COLAB)!r})\n"
        "args = sys.argv[1:]\n"
        "if os.environ.get('FAKE_COLAB_NO_STOCK') == '1' and len(args) > 4 and args[4] == 'new':\n"
        "    sess = args[args.index('-s') + 1]\n"
        "    gpu = args[args.index('--gpu') + 1] if '--gpu' in args else 'L4'\n"
        "    log = Path(os.environ['FAKE_COLAB_LOG'])\n"
        "    with log.open('a', encoding='utf-8') as h:\n"
        "        h.write(json.dumps({'argv': args, 'auth': args[1], 'config': args[3],"
        " 'assign_retries': None, 'request_timeout': None}) + '\\n')\n"
        "    sys.stderr.write(\n"
        "        f\"[colab] Creating session '{sess}'...\\n\"\n"
        '        "ColabRequestError: Failed to issue request POST "\n'
        '        "https://colab.research.google.com/tun/m/assign"\n'
        '        f"?nbh=abc&variant=GPU&accelerator={gpu}: "\n'
        '        "Service Unavailable\\n"\n'
        "    )\n"
        "    raise SystemExit(1)\n"
        "if len(args) > 4 and args[4] == 'exec' and '-f' in args:\n"
        "    code_path = Path(args[args.index('-f') + 1])\n"
        "    code = code_path.read_text(encoding='utf-8')\n"
        "    if 'checks=' in code and 'ready.json' in code and 'nvidia-smi' in code:\n"
        "        state = json.loads(Path(os.environ['FAKE_COLAB_STATE']).read_text())\n"
        "        sess = args[args.index('-s') + 1]\n"
        "        gpu = next(\n"
        "            (r['gpu'] for r in state['sessions'].values() if r['name'] == sess),\n"
        "            'A100',\n"
        "        )\n"
        "        names = {\n"
        "            'A100': ('NVIDIA A100-SXM4-40GB', '8.0'),\n"
        "            'L4': ('NVIDIA L4', '8.9'),\n"
        "            'H100': ('NVIDIA H100 80GB HBM3', '9.0'),\n"
        "            'G4': ('NVIDIA RTX PRO 6000 Blackwell Server Edition', '12.0'),\n"
        "        }\n"
        "        gname, gcap = names.get(gpu, (f'NVIDIA {gpu}', '8.0'))\n"
        "        hw = {\n"
        "            'ready': True,\n"
        "            'hardware': {'kind': gpu, 'name': gname, 'compute_cap': gcap},\n"
        "        }\n"
        '        pat = r"_snake_record=_SnakePath\\(([\'\\"])([^\'\\"]+)\\1\\)"\n'
        "        rec_m = re.search(pat, code)\n"
        "        if rec_m:\n"
        "            rel = rec_m.group(2).lstrip('/')\n"
        "            rem = Path(os.environ['FAKE_COLAB_REMOTE']) / sess / rel\n"
        "            rem.parent.mkdir(parents=True, exist_ok=True)\n"
        "            rem.write_text(json.dumps({'status': 'completed', 'result': hw}))\n"
        "        nonce = re.search(r'SNAKE_RPC_[0-9a-f]+', code).group(0)\n"
        "        log = Path(os.environ['FAKE_COLAB_LOG'])\n"
        "        with log.open('a', encoding='utf-8') as h:\n"
        "            h.write(json.dumps({'argv': args, 'auth': args[1], 'config': args[3],"
        " 'assign_retries': None, 'request_timeout': None}) + '\\n')\n"
        "        print(nonce + json.dumps({'ok': True, 'value': hw}))\n"
        "        raise SystemExit(0)\n"
        "runpy.run_path(str(FAKE), run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    if no_stock:
        monkeypatch.setenv("FAKE_COLAB_NO_STOCK", "1")
    return str(wrapper), state_path, log_path


def _write_remote_exports(
    remote_root: Path,
    files: dict[str, bytes],
) -> list[dict[str, Any]]:
    """Publish payload + .sha256 + .complete triples into fake remote output/."""
    out = remote_root / "output"
    out.mkdir(parents=True, exist_ok=True)
    inventory: list[dict[str, Any]] = []
    for rel, payload in sorted(files.items()):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        target.with_name(target.name + ".sha256").write_text(f"{digest}  {rel}\n", encoding="utf-8")
        target.with_name(target.name + ".complete").write_text("complete\n", encoding="utf-8")
        inventory.append({"path": rel, "size": len(payload), "sha256": digest})
    return sorted(inventory, key=lambda row: row["path"])


def test_prepare_v3_ppo_and_arena_ppo_default_byte_identical_and_validate_options_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Default prepare flags remain byte-identical; --validate-options-only touches no disk."""
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)

    pkt_default = tmp_path / "v3-canary-default"
    out_default = tmp_path / "v3-out-default"
    summary_default = prepare_v3_ppo_packet(
        pkt_default,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=out_default,
        attempt="byteid-01",
        allow_unmerged_commit=True,
    )
    mf_default = json.loads((pkt_default / "dispatch-manifest.json").read_text(encoding="utf-8"))
    assert "retained_handoff" not in mf_default["canary"]

    pkt_explicit = tmp_path / "v3-canary-explicit"
    out_explicit = tmp_path / "v3-out-explicit"
    summary_explicit = prepare_v3_ppo_packet(
        pkt_explicit,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=out_explicit,
        attempt="byteid-01",
        allow_unmerged_commit=True,
        retained_canary_handoff=False,
        validate_options_only=False,
    )
    mf_explicit = json.loads((pkt_explicit / "dispatch-manifest.json").read_text(encoding="utf-8"))
    mf_explicit["output_dir"] = mf_default["output_dir"]
    for inp_d, inp_e in zip(mf_default["inputs"], mf_explicit["inputs"]):
        assert inp_d["dest"] == inp_e["dest"]
        assert inp_d["sha256"] == inp_e["sha256"]
        inp_e["path"] = inp_d["path"]
    assert json.dumps(mf_explicit, sort_keys=True) == json.dumps(mf_default, sort_keys=True)
    assert set(summary_explicit) == set(summary_default)

    # --validate-options-only validates train options offline and writes no packet directory.
    dry_pkt = tmp_path / "never-created-v3"
    dry_out = tmp_path / "never-created-v3-out"
    rc = v3_prepare_main(
        [
            "--packet",
            str(dry_pkt),
            "--output-dir",
            str(dry_out),
            "--commit",
            commit,
            "--mode",
            "train",
            "--gpu",
            "A100",
            "--hours",
            "2.0",
            "--net-size",
            "M",
            "--attempt",
            "optcheck-01",
            "--allow-unmerged-commit",
            "--validate-options-only",
        ]
    )
    assert rc == 0
    assert not dry_pkt.exists()
    assert not dry_out.exists()

    with pytest.raises(ValueError, match="hours"):
        prepare_v3_ppo_packet(
            tmp_path / "bad-hours-pkt",
            commit=commit,
            mode="train",
            gpu="A100",
            hours=-1.0,
            allow_unmerged_commit=True,
            validate_options_only=True,
        )
    assert not (tmp_path / "bad-hours-pkt").exists()

    # Arena PPO default and validate_options_only check.
    arena_dry = tmp_path / "never-created-arena"
    arena_res = prepare_arena_ppo_packet(
        arena_dry,
        commit=commit,
        mode="train",
        gpu="L4",
        hours=1.0,
        attempt="arena-opt-01",
        allow_unmerged_commit=True,
        validate_options_only=True,
    )
    assert arena_res["status"] == "VALIDATED_OPTIONS_ONLY"
    assert not arena_dry.exists()


def test_broker_handoff_run_single_allocation_canary_to_v3_ppo_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Passing canary hands its GPU directly to real v3_ppo train job with 1 new and 1 stop."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "8.0")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)

    canary_pkt = tmp_path / "canary-pkt"
    canary_out = tmp_path / "canary-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="A100",
        output_dir=canary_out,
        attempt="handoff-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))

    job_pkt = tmp_path / "train-pkt"
    job_out = tmp_path / "train-out"
    ops_job_manifest = tmp_path / "ops-manifests" / "v3-ppo-train-a100-handoff-01.json"
    prep_log = tmp_path / "train.prepare.log"
    if repo_root == REPO:
        prepare_launcher = [sys.executable, "-m", "research.v3_ppo.prepare"]
    else:
        prep_driver = tmp_path / "run_v3_prepare.py"
        prep_driver.write_text(
            f"#!{sys.executable}\n"
            "import sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "import research.v3_ppo.prepare as p\n"
            "from research.colab_cli import supervisor as s\n"
            f"p.ROOT = Path({str(repo_root)!r})\n"
            f"s.REPO = Path({str(repo_root)!r})\n"
            "raise SystemExit(p.main())\n",
            encoding="utf-8",
        )
        prep_driver.chmod(0o755)
        prepare_launcher = [str(prep_driver)]

    handoff_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-a100-handoff-01",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            *prepare_launcher,
            "--mode",
            "train",
            "--gpu",
            "A100",
            "--commit",
            commit,
            "--attempt",
            "handoff-01",
            "--packet",
            str(job_pkt),
            "--output-dir",
            str(job_out),
            "--hours",
            "2.0",
            "--net-size",
            "S",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
        "prepare_log_path": str(prep_log),
        "ops_manifest_target": str(ops_job_manifest),
        "prepare_timeout_seconds": 120.0,
        "max_job_timeout_minutes": 240.0,
    }

    observed_active_caps_during_job: list[float | None] = []

    def observer(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        cli = context["cli"]
        session = cli.session
        remote = state["runtime"][session]
        remote_root = tmp_path / "remote" / session / remote["root"].lstrip("/")
        m = context["manifest"]
        if canary.is_canary(m):
            checks_payload = json.dumps(
                {"default_eval_wall_seconds": 12.5, "default_eval_peak_memory_bytes": 123456789}
            ).encode("utf-8")
            files = {
                "canary_checks.json": checks_payload,
                "ruler_result.json": b'{"status":"ok"}',
                "config.json": b'{"schema":"v3"}',
                "train_result.json": b'{"status":"ok"}',
                "checkpoints/latest_manifest.json": b'{"latest":null}',
            }
            assert set(CANARY_REQUIRED_EXPORTS) <= set(files)
            inv = _write_remote_exports(remote_root, files)
            remote["terminal"] = {
                "job_id": m["job_id"],
                "generation": context["generation"],
                "status": "succeeded",
                "returncode": 0,
                "reason": None,
                "exports": inv,
                "export_scanner": {"name": "runtime._exports", "inventory": inv},
                "canary_observations": [
                    {
                        "cuda_decisions": 8,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [16, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            # Verify no canary instrumentation leaked into the real train job!
            assert "SNAKE_COLAB_CANARY" not in m.get("env", {})
            active_files = list(supervisor.ACCOUNT_ROOT.glob("active-*.json"))
            assert len(active_files) == 1
            active_doc = json.loads(active_files[0].read_text(encoding="utf-8"))
            observed_active_caps_during_job.append(active_doc.get("unit_cap"))
            files = {
                "config.json": b'{"schema":"v3"}',
                "train_result.json": b'{"updates_completed":10}',
                "checkpoints/latest_manifest.json": b'{"latest":"light_u0000010.pt"}',
            }
            assert set(TRAIN_REQUIRED_EXPORTS) <= set(files)
            inv = _write_remote_exports(remote_root, files)
            remote["terminal"] = {
                "job_id": m["job_id"],
                "generation": context["generation"],
                "status": "succeeded",
                "returncode": 0,
                "reason": None,
                "exports": inv,
                "export_scanner": {"name": "runtime._exports", "inventory": inv},
                "canary_observations": [],
            }
        state_path.write_text(json.dumps(state), encoding="utf-8")

    supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(
        canary_manifest, handoff_spec
    )

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(ev["argv"][4] == "new" for ev in events) == 1
    assert sum(ev["argv"][4] == "stop" for ev in events) == 1

    # Canary receipt is create-only COMPLETED_SESSION_RETAINED; released sibling is PASS.
    canary_rcpt = json.loads((canary_out / "receipt.json").read_text(encoding="utf-8"))
    assert canary_rcpt["status"] == "COMPLETED_SESSION_RETAINED"
    assert canary_rcpt["stop_verified"] is False
    assert isinstance(canary_rcpt.get("canary_evidence"), dict)

    release_doc = json.loads((canary_out / "session-release.json").read_text(encoding="utf-8"))
    assert release_doc["stop_verified"] is True
    assert release_doc["error"] is None

    released_rcpt_path = canary_out / "receipt-released.json"
    released_rcpt = json.loads(released_rcpt_path.read_text(encoding="utf-8"))
    assert released_rcpt["status"] == "PASS"
    assert released_rcpt["stop_verified"] is True

    # Job receipt is a standard PASS receipt with stop_verified=True on the same endpoint/session.
    job_rcpt = json.loads((job_out / "receipt.json").read_text(encoding="utf-8"))
    assert job_rcpt["status"] == "PASS"
    assert job_rcpt["stop_verified"] is True
    assert job_rcpt["endpoint"] == canary_rcpt["endpoint"]
    assert job_rcpt["session"] == canary_rcpt["session"]
    assert job_rcpt["generation"] != canary_rcpt["generation"]

    # Job manifest consumed the canary's measured default_eval_wall_seconds (12.5s).
    assert ops_job_manifest.is_file()
    job_mf = json.loads(ops_job_manifest.read_text(encoding="utf-8"))
    assert job_mf["technical_envelope"]["canary_eval_wall_seconds"] == 12.5
    assert observed_active_caps_during_job == [job_mf["budget"]["unit_cap"]]

    # Handoff summary reflects full completion.
    handoff_res = json.loads((canary_out / "handoff-result.json").read_text(encoding="utf-8"))
    assert handoff_res["phase"] == "completed"
    assert handoff_res["canary_passed"] is True
    assert handoff_res["job_started"] is True
    assert handoff_res["job_status"] == "PASS"
    assert handoff_res["stop_verified"] is True

    # Account directory has zero lingering active or pending records.
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []

    # Standalone canary.check and prepare MUST refuse unstopped retained receipt.json,
    # AND accept receipt-released.json for continuations without --retained-canary-handoff!
    with pytest.raises(supervisor.Refused, match="retained_handoff"):
        supervisor.validate(
            {**job_mf, "output_dir": str(tmp_path / "standalone-fresh-out")},
            repo_root,
        )
    with pytest.raises(canary.CanaryError, match="verified release"):
        prepare_v3_ppo_packet(
            tmp_path / "followup-bad-pkt",
            commit=commit,
            mode="train",
            gpu="A100",
            output_dir=tmp_path / "followup-bad-out",
            canary_receipt=canary_out / "receipt.json",
            attempt="followup-bad",
            allow_unmerged_commit=True,
        )

    followup_pkt = tmp_path / "followup-ok-pkt"
    followup_info = prepare_v3_ppo_packet(
        followup_pkt,
        commit=commit,
        mode="train",
        gpu="A100",
        output_dir=tmp_path / "followup-ok-out",
        canary_receipt=released_rcpt_path,
        attempt="followup-ok",
        allow_unmerged_commit=True,
    )
    followup_mf = json.loads(Path(followup_info["manifest_path"]).read_text(encoding="utf-8"))
    canary.check(followup_mf, repo_root)
    supervisor.validate(followup_mf, repo_root)


def test_retained_handoff_canary_refuses_wrong_session_or_uncovered_upload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """check_retained_handoff_canary enforces session binding and canary.check coverage."""
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)
    small_input = tmp_path / "small.bin"
    small_input.write_bytes(b"0123456789")

    canary_pkt = tmp_path / "can-pkt"
    canary_out = tmp_path / "can-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="cov-01",
        allow_unmerged_commit=True,
    )
    probe = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    canary_out.mkdir(parents=True)
    (canary_out / "manifest.json").write_text(json.dumps(probe), encoding="utf-8")
    (canary_out / "upload-measurement.json").write_text(
        json.dumps(
            {"elapsed_seconds": 25.0, "transfer_seconds": 5.0, "source_delivery_seconds": 15.0}
        ),
        encoding="utf-8",
    )
    (canary_out / "hardware.json").write_text(
        json.dumps(
            {"ready": True, "hardware": {"kind": "L4", "name": "NVIDIA L4", "compute_cap": "8.9"}}
        ),
        encoding="utf-8",
    )
    files = {
        "canary_checks.json": b'{"default_eval_wall_seconds":5.0}',
        "ruler_result.json": b"{}",
        "config.json": b"{}",
        "train_result.json": b"{}",
        "checkpoints/latest_manifest.json": b"{}",
    }
    remote_tmp = tmp_path / "fake-remote"
    inv = _write_remote_exports(remote_tmp, files)
    (canary_out / "exports").mkdir()
    for rel, payload in files.items():
        dst = canary_out / "exports" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)

    ledger_inp = probe["inputs"][0]
    ledger_size = Path(ledger_inp["path"]).stat().st_size
    rcpt: dict[str, Any] = {
        "job_id": probe["job_id"],
        "generation": "gen123",
        "commit": commit,
        "manifest_sha256": canary.digest(canary_out / "manifest.json"),
        "session": "snake-cov-live-session",
        "endpoint": "gpu-l4-01",
        "status": "COMPLETED_SESSION_RETAINED",
        "stop_verified": False,
        "error": None,
        "cleanup_error": None,
        "failure_class": None,
        "exports": inv,
        "terminal": {
            "job_id": probe["job_id"],
            "generation": "gen123",
            "returncode": 0,
            "status": "succeeded",
            "export_scanner": {"name": "runtime._exports", "inventory": inv},
            "canary_observations": [
                {
                    "cuda_decisions": 2,
                    "device": "cuda:0",
                    "package": "research/v3_ppo",
                    "caller": "research/v3_ppo/ruler.py",
                    "operation": "torch.argmax",
                    "shape": [4, 6],
                    "root": "/content/snake-cli/gen123",
                }
            ],
        },
        "transfers": [
            {
                "direction": "upload",
                "status": "verified",
                "remote": f"/content/snake-cli/gen123/inputs/{ledger_inp['dest']}",
                "size_bytes": ledger_size,
                "sha256": ledger_inp["sha256"],
            }
        ],
    }
    rcpt["canary_evidence"] = canary.evidence(probe, rcpt, canary_out, repo_root)
    rcpt_path = canary_out / "receipt.json"
    rcpt_path.write_text(json.dumps(rcpt), encoding="utf-8")

    job_info = prepare_v3_ppo_packet(
        tmp_path / "job-pkt",
        commit=commit,
        mode="train",
        gpu="L4",
        output_dir=tmp_path / "job-out",
        canary_receipt=rcpt_path,
        retained_canary_handoff=True,
        attempt="cov-01",
        allow_unmerged_commit=True,
    )
    job_mf = json.loads(Path(job_info["manifest_path"]).read_text(encoding="utf-8"))

    # Wrong live session must be refused.
    with pytest.raises(canary.CanaryError, match="session differs"):
        supervisor.check_retained_handoff_canary(
            job_mf,
            repo_root,
            expected_receipt_path=rcpt_path,
            expected_session="snake-other-session",
        )

    # Extra uncovered input file on job manifest must be refused by sealed canary.check.
    uncovered_mf = json.loads(json.dumps(job_mf))
    uncovered_mf["inputs"].append(
        {
            "path": str(small_input),
            "dest": "extra.bin",
            "sha256": canary.digest(small_input),
        }
    )
    with pytest.raises(canary.CanaryError, match="cover real upload bytes"):
        supervisor.check_retained_handoff_canary(
            uncovered_mf,
            repo_root,
            expected_receipt_path=rcpt_path,
            expected_session="snake-cov-live-session",
        )


def test_broker_handoff_run_aborts_and_verifies_stop_when_canary_evidence_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If canary finishes exit 0 without CUDA decision evidence, handoff stops GPU and skips job."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)

    canary_pkt = tmp_path / "can-fail-pkt"
    canary_out = tmp_path / "can-fail-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="evfail-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    prep_marker = tmp_path / "prepare-ran-marker"
    prep_script = tmp_path / "should_not_run.py"
    prep_script.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(prep_marker)!r}).touch()\n",
        encoding="utf-8",
    )
    prep_script.chmod(0o755)

    handoff_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-evfail-01",
        "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-out"),
        "prepare_argv": [str(prep_script), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
    }

    def observer(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = tmp_path / "remote" / session / remote["root"].lstrip("/")
        files = {name: b"{}" for name in CANARY_REQUIRED_EXPORTS}
        inv = _write_remote_exports(remote_root, files)
        # Missing CUDA action decision -> canary.evidence() must reject!
        remote["terminal"] = {
            "job_id": context["manifest"]["job_id"],
            "generation": context["generation"],
            "status": "succeeded",
            "returncode": 0,
            "reason": None,
            "exports": inv,
            "export_scanner": {"name": "runtime._exports", "inventory": inv},
            "canary_observations": [],
        }
        state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(supervisor.Refused, match="CUDA action decision"):
        supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(
            canary_manifest, handoff_spec
        )

    assert not prep_marker.exists()
    assert not (tmp_path / "job-out").exists()
    assert not (canary_out / "receipt-released.json").exists()
    rcpt = json.loads((canary_out / "receipt.json").read_text(encoding="utf-8"))
    assert rcpt["status"] == "INCOMPLETE"
    assert rcpt["stop_verified"] is True
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(ev["argv"][4] == "new" for ev in events) == 1
    assert sum(ev["argv"][4] == "stop" for ev in events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []


def test_broker_handoff_run_prepare_failure_stops_gpu_and_saves_released_canary_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If Mac-side job prepare fails after canary PASS, GPU stops and receipt-released is saved."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)

    canary_pkt = tmp_path / "can-prepfail-pkt"
    canary_out = tmp_path / "can-prepfail-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="prepfail-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))

    bad_prep = tmp_path / "fail_prepare.py"
    bad_prep.write_text(
        f"#!{sys.executable}\n"
        "import sys\nsys.stderr.write('simulated bad job flag\\n')\nsys.exit(4)\n",
        encoding="utf-8",
    )
    bad_prep.chmod(0o755)
    prep_log = tmp_path / "job.prepare.log"

    handoff_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-prepfail-01",
        "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-out"),
        "prepare_argv": [str(bad_prep), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
        "prepare_log_path": str(prep_log),
    }

    def observer(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = tmp_path / "remote" / session / remote["root"].lstrip("/")
        files = {name: b"{}" for name in CANARY_REQUIRED_EXPORTS}
        inv = _write_remote_exports(remote_root, files)
        remote["terminal"] = {
            "job_id": context["manifest"]["job_id"],
            "generation": context["generation"],
            "status": "succeeded",
            "returncode": 0,
            "reason": None,
            "exports": inv,
            "export_scanner": {"name": "runtime._exports", "inventory": inv},
            "canary_observations": [
                {
                    "cuda_decisions": 3,
                    "device": "cuda:0",
                    "package": "research/v3_ppo",
                    "caller": "research/v3_ppo/ruler.py",
                    "operation": "torch.argmax",
                    "shape": [8, 6],
                    "root": remote["root"],
                }
            ],
        }
        state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(supervisor.Refused, match="handoff prepare failed"):
        supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(
            canary_manifest, handoff_spec
        )

    assert "simulated bad job flag" in prep_log.read_text(encoding="utf-8")
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(ev["argv"][4] == "new" for ev in events) == 1
    assert sum(ev["argv"][4] == "stop" for ev in events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []

    handoff_res = json.loads((canary_out / "handoff-result.json").read_text(encoding="utf-8"))
    assert handoff_res["phase"] == "prepare"
    assert handoff_res["canary_passed"] is True
    assert handoff_res["job_started"] is False
    assert handoff_res["stop_verified"] is True

    released = json.loads((canary_out / "receipt-released.json").read_text(encoding="utf-8"))
    assert released["status"] == "PASS"
    assert released["stop_verified"] is True


def test_broker_handoff_run_no_stock_and_per_type_caps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """No-stock leaves pending record for reconciliation and enforces per-type caps unchanged."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "8.0")
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)

    # 1. Per-type cap full (3 A100s active): refuses before calling colab new.
    existing = {f"ep-a100-{i}": {"name": f"snake-peer-{i}", "gpu": "A100"} for i in range(1, 4)}
    binary_cap, _, log_cap = _setup_fake_gpu_colab(
        monkeypatch, tmp_path / "cap-case", existing_sessions=existing
    )
    supervisor.ACCOUNT_ROOT.mkdir(parents=True, exist_ok=True)
    for i in range(1, 4):
        (supervisor.ACCOUNT_ROOT / f"active-snake-peer-{i}.json").write_text(
            json.dumps(
                {
                    "session": f"snake-peer-{i}",
                    "endpoint": f"ep-a100-{i}",
                    "rate_units_per_hour": 8.0,
                }
            ),
            encoding="utf-8",
        )

    canary_info = prepare_v3_ppo_packet(
        tmp_path / "cap-can-pkt",
        commit=commit,
        mode="canary",
        gpu="A100",
        output_dir=tmp_path / "cap-can-out",
        attempt="cap-01",
        allow_unmerged_commit=True,
    )
    canary_mf = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    noop_prep = tmp_path / "noop_prep.py"
    noop_prep.write_text(f"#!{sys.executable}\nraise SystemExit(99)\n", encoding="utf-8")
    noop_prep.chmod(0o755)
    spec_cap = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-a100-cap-01",
        "job_manifest_path": str(tmp_path / "cap-job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "cap-job-out"),
        "prepare_argv": [str(noop_prep), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
    }
    with pytest.raises(supervisor.Refused, match="account A100 assignment cap 3"):
        supervisor.Broker(tmp_path / "lanes-cap", binary_cap).handoff_run(canary_mf, spec_cap)
    cap_events = [json.loads(line) for line in log_cap.read_text(encoding="utf-8").splitlines()]
    assert not any(ev["argv"][4] == "new" for ev in cap_events)

    # 2. No stock (503 Service Unavailable): leaves pending record, never runs prepare.
    account_ns = tmp_path / "account-nostock"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", account_ns)
    binary_ns, _, log_ns = _setup_fake_gpu_colab(monkeypatch, tmp_path / "ns-case", no_stock=True)
    canary_ns_info = prepare_v3_ppo_packet(
        tmp_path / "ns-can-pkt",
        commit=commit,
        mode="canary",
        gpu="A100",
        output_dir=tmp_path / "ns-can-out",
        attempt="ns-01",
        allow_unmerged_commit=True,
    )
    canary_ns_mf = json.loads(Path(canary_ns_info["manifest_path"]).read_text(encoding="utf-8"))
    spec_ns = {
        **spec_cap,
        "job_name": "v3-ppo-train-a100-ns-01",
        "job_manifest_path": str(tmp_path / "ns-job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "ns-job-out"),
    }
    with pytest.raises(supervisor.Refused, match="Service Unavailable"):
        supervisor.Broker(tmp_path / "lanes-ns", binary_ns).handoff_run(canary_ns_mf, spec_ns)
    assert len(list(account_ns.glob("pending-*.json"))) == 1
    assert list(account_ns.glob("active-*.json")) == []
    assert not (tmp_path / "ns-job-out").exists()


def test_ops_dispatch_canary_handoff_dry_run_and_released_membership_evidence(
    tmp_path: Path,
) -> None:
    """dispatch.py validates --canary-handoff on dry-run and reconciles retained session-release."""
    ops = tmp_path / "ops"
    account = tmp_path / "account"
    for sub in ("manifests", "logs", "dispatch", "state"):
        (ops / sub).mkdir(parents=True)
    account.mkdir(parents=True)

    # Verify membership_evidence accepts COMPLETED_SESSION_RETAINED + session-release.json
    # when a handoff session stops before m2 writes its own receipt, and refuses if unreleased.
    can_out = tmp_path / "can-out"
    can_out.mkdir()
    commit = "a" * 40
    can_pkt = {
        "job_id": "v3-ppo-canary-l4-m01",
        "commit": commit,
        "output_dir": str(can_out),
    }
    (ops / "manifests" / "can-m01.json").write_text(json.dumps(can_pkt), encoding="utf-8")
    exec_mf_bytes = json.dumps(can_pkt).encode("utf-8")
    (can_out / "manifest.json").write_bytes(exec_mf_bytes)
    (can_out / "receipt.json").write_text(
        json.dumps(
            {
                "job_id": "v3-ppo-canary-l4-m01",
                "commit": commit,
                "endpoint": "ep-retained-01",
                "manifest_sha256": hashlib.sha256(exec_mf_bytes).hexdigest(),
                "status": "COMPLETED_SESSION_RETAINED",
                "stop_verified": False,
                "cleanup_error": None,
            }
        ),
        encoding="utf-8",
    )

    # Without session-release.json, removed endpoint is NOT proven stopped.
    with pytest.raises(ops_dispatch.Refused, match="account membership changed"):
        ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])

    # With verified session-release.json, removed endpoint IS proven stopped.
    (can_out / "session-release.json").write_text(
        json.dumps({"endpoint": "ep-retained-01", "stop_verified": True, "error": None}),
        encoding="utf-8",
    )
    ev = ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])
    assert "ep-retained-01" in ev["removed"]
    assert ev["removed"]["ep-retained-01"]["session_release"] == str(
        can_out / "session-release.json"
    )

    # Test _validate_dispatch_canary_handoff accepts valid probe + spec and rejects non-probe.
    prep_exe = tmp_path / "prep.py"
    prep_exe.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    prep_exe.chmod(0o755)
    spec_file = tmp_path / "handoff-spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "schema": supervisor.CANARY_HANDOFF_SCHEMA,
                "job_name": "v3-ppo-train-l4-m02",
                "job_manifest_path": str(tmp_path / "m02-job-pkt" / "dispatch-manifest.json"),
                "job_output_dir": str(tmp_path / "m02-job-out"),
                "prepare_argv": [str(prep_exe), "{canary_receipt}"],
                "prepare_cwd": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    valid_probe = {
        "canary": {
            "schema": "colab-family-canary/v1",
            "mode": "probe",
            "family": "research/v3_ppo/job.sh",
        },
        "requirements": {"gpu": "L4", "allowed_gpus": ["L4"]},
    }
    parsed = ops_dispatch._validate_dispatch_canary_handoff(
        spec_file,
        canary_manifest=valid_probe,
        primary_name="v3-ppo-canary-l4-m02",
        primary_output=str(tmp_path / "m02-can-out"),
        ops=ops,
        control_nice0=False,
        small_config=None,
    )
    assert parsed["job_name"] == "v3-ppo-train-l4-m02"

    with pytest.raises(ops_dispatch.Refused, match="probe canary manifest"):
        ops_dispatch._validate_dispatch_canary_handoff(
            spec_file,
            canary_manifest={"canary": {"receipt": {"path": "/x", "sha256": "0" * 64}}},
            primary_name="v3-ppo-train-l4-notprobe",
            primary_output=str(tmp_path / "m02-can-out"),
            ops=ops,
            control_nice0=False,
            small_config=None,
        )

    # Confirm no non-hermetic paths exist in this test file.
    own_text = Path(__file__).read_text(encoding="utf-8")
    assert not re.search(r"/" + "Users/", own_text)


def test_broker_handoff_run_upload_cap_failure_stops_gpu_and_skips_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When canary staging hits UPLOAD_CAP, GPU is stopped+verified and job prepare is skipped."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    monkeypatch.setattr(canary.transfer_policy, "transfer_limit", lambda _m: 1e-9)
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, _, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)

    canary_pkt = tmp_path / "can-upcap-pkt"
    canary_out = tmp_path / "can-upcap-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="upcap-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    prep_marker = tmp_path / "prepare-should-not-run"
    prep_script = tmp_path / "prep_skip.py"
    prep_script.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(prep_marker)!r}).touch()\n",
        encoding="utf-8",
    )
    prep_script.chmod(0o755)

    handoff_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-upcap-01",
        "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-out"),
        "prepare_argv": [str(prep_script), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
    }

    with pytest.raises(supervisor.Refused, match="ClassifiedFailure"):
        supervisor.Broker(tmp_path / "lanes", binary).handoff_run(canary_manifest, handoff_spec)

    assert not prep_marker.exists()
    assert not (tmp_path / "job-out").exists()
    assert not (canary_out / "receipt-released.json").exists()
    rcpt = json.loads((canary_out / "receipt.json").read_text(encoding="utf-8"))
    assert rcpt["status"] == "INCOMPLETE"
    assert rcpt["failure_class"] == "UPLOAD_CAP"
    assert rcpt["stop_verified"] is True
    handoff_res = json.loads((canary_out / "handoff-result.json").read_text(encoding="utf-8"))
    assert handoff_res["phase"] == "canary"
    assert handoff_res["canary_passed"] is False
    assert handoff_res["job_started"] is False
    assert handoff_res["failure_class"] == "UPLOAD_CAP"
    assert handoff_res["stop_verified"] is True

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(ev["argv"][4] == "new" for ev in events) == 1
    assert sum(ev["argv"][4] == "stop" for ev in events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []


def test_dispatch_sh_canary_handoff_dry_run_and_live_execution(tmp_path: Path) -> None:
    """tools/ops/dispatch.sh --canary-handoff dry-runs, reserves both names, runs handoff-run."""
    home = tmp_path / "home"
    binaries = home / ".local/bin"
    binaries.mkdir(parents=True)
    colab = binaries / "colab"
    colab.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:] != ['--auth', 'oauth2', 'sessions']:\n"
        "    Path(os.environ['HOME'], 'real-colab-called').touch()\n"
        "    raise SystemExit(99)\n"
        "sessions = json.loads(Path(os.environ['INVENTORY']).read_text())\n"
        "for endpoint, hardware in sessions.items():\n"
        "    print(f'[?] {endpoint} | Hardware: {hardware} | Shape: Standard | Variant: GPU')\n"
        "if not sessions:\n"
        "    print('No active sessions found on server.')\n",
        encoding="utf-8",
    )
    colab.chmod(0o755)
    tmux = binaries / "tmux"
    tmux.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "if sys.argv[1] == 'has-session':\n"
        "    raise SystemExit(0)\n"
        "subprocess.Popen(['bash', '-c', sys.argv[-1]], stdin=subprocess.DEVNULL,\n"
        "                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "                 start_new_session=True)\n",
        encoding="utf-8",
    )
    tmux.chmod(0o755)

    broker = tmp_path / "broker"
    transport = broker / "research/colab_cli"
    transport.mkdir(parents=True)
    (transport / "cli_guard.py").write_text("print('{}')\n", encoding="utf-8")
    launch = transport / "launch.sh"
    launch.write_text(
        f"#!{sys.executable}\n"
        "import hashlib, json, os, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if '--handoff-spec' in args:\n"
        "    idx = args.index('--handoff-spec')\n"
        "    spec_path = Path(args[idx + 1])\n"
        "    action = args[idx - 2]\n"
        "    manifest_path = Path(args[idx - 1])\n"
        "else:\n"
        "    spec_path = None\n"
        "    action = args[-2]\n"
        "    manifest_path = Path(args[-1])\n"
        "manifest = json.loads(manifest_path.read_text())\n"
        "with open(os.environ['TRACE'], 'a') as tr:\n"
        "    tr.write(json.dumps({'action': action, 'manifest': str(manifest_path),\n"
        "                         'spec': str(spec_path) if spec_path else None}) + '\\n')\n"
        "if action == 'validate':\n"
        "    raise SystemExit(0)\n"
        "assert action == 'handoff-run' and spec_path is not None, args\n"
        "spec = json.loads(spec_path.read_text())\n"
        "output = Path(manifest['output_dir'])\n"
        "output.mkdir(parents=True)\n"
        "raw_mf = json.dumps(manifest).encode()\n"
        "(output / 'manifest.json').write_bytes(raw_mf)\n"
        "(output / 'rate-calibration.json').write_text(json.dumps({'status': 'PASS'}))\n"
        "(output / 'receipt.json').write_text(json.dumps({\n"
        "    'job_id': manifest['job_id'],\n"
        "    'commit': manifest['commit'],\n"
        "    'endpoint': 'ep-l4-handoff',\n"
        "    'manifest_sha256': hashlib.sha256(raw_mf).hexdigest(),\n"
        "    'status': 'COMPLETED_SESSION_RETAINED',\n"
        "    'stop_verified': False,\n"
        "    'cleanup_error': None,\n"
        "}))\n"
        "(output / 'session-release.json').write_text(json.dumps({\n"
        "    'endpoint': 'ep-l4-handoff', 'stop_verified': True, 'error': None\n"
        "}))\n"
        "if spec.get('ops_manifest_target'):\n"
        "    target = Path(spec['ops_manifest_target'])\n"
        "    target.write_text(json.dumps({'job_id': spec['job_name']}))\n"
        "time.sleep(0.05)\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    launch.chmod(0o755)

    def git(*gargs: str) -> str:
        return subprocess.check_output(["git", "-C", str(broker), *gargs], text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Ops Tests")
    git("config", "user.email", "ops@example.invalid")
    git("add", ".")
    git("commit", "-qm", "fixture transport")
    commit = git("rev-parse", "HEAD")

    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "colab-cli-qualified.json").write_text(
        json.dumps(
            {
                "schema": "snake-dqn-colab-cli-qualified/v1",
                "independent_review_status": "ACCEPT",
                "tree_hash": git("rev-parse", "HEAD:research/colab_cli"),
            }
        ),
        encoding="utf-8",
    )
    can_out = tmp_path / "canary-output"
    manifest_file = tmp_path / "canary-manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "job_id": "v3-ppo-canary-l4-d01",
                "commit": commit,
                "output_dir": str(can_out),
                "requirements": {"gpu": "L4", "allowed_gpus": ["L4"]},
                "budget": {"other_assignments": {}},
                "canary": {
                    "schema": "colab-family-canary/v1",
                    "mode": "probe",
                    "family": "research/v3_ppo/job.sh",
                },
                "resume_exemption": {"kind": "short-canary", "reason": "probe canary"},
                "timeout_minutes": 30,
            }
        ),
        encoding="utf-8",
    )
    prep_exe = tmp_path / "prep.py"
    prep_exe.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    prep_exe.chmod(0o755)
    spec_file = tmp_path / "handoff-spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "schema": supervisor.CANARY_HANDOFF_SCHEMA,
                "job_name": "v3-ppo-train-l4-d01",
                "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
                "job_output_dir": str(tmp_path / "job-output"),
                "prepare_argv": [str(prep_exe), "{canary_receipt}"],
                "prepare_cwd": str(broker),
            }
        ),
        encoding="utf-8",
    )
    inventory_file = tmp_path / "inventory.json"
    inventory_file.write_text("{}", encoding="utf-8")
    trace_file = tmp_path / "trace.jsonl"
    env = dict(
        os.environ,
        HOME=str(home),
        OPS_DIR=str(ops),
        TRACE=str(trace_file),
        INVENTORY=str(inventory_file),
        PATH=f"{binaries}:{os.environ['PATH']}",
        OPS_ALLOC_POLL_INTERVAL_SECONDS=".01",
        OPS_ALLOC_LOCK_TIMEOUT_SECONDS="5",
        SNAKE_DQN_PYTHON=sys.executable,
    )
    script = str(REPO / "tools/ops/dispatch.sh")

    # 1. Dry-run succeeds with zero reservations or mutations.
    dry = subprocess.run(
        [
            script,
            "v3-ppo-canary-l4-d01",
            str(manifest_file),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
            "--canary-handoff",
            str(spec_file),
            "--dry-run",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert dry.returncode == 0, dry.stderr
    assert "PASS_DRY_RUN v3-ppo-canary-l4-d01 handoff_job=v3-ppo-train-l4-d01" in dry.stdout
    assert not (ops / "dispatch").exists()

    # 2. Pre-existing job_name reservation refuses before allocation.
    (ops / "dispatch" / "v3-ppo-train-l4-d01").mkdir(parents=True)
    collision = subprocess.run(
        [
            script,
            "v3-ppo-canary-l4-d01",
            str(manifest_file),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
            "--canary-handoff",
            str(spec_file),
            "--dry-run",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert collision.returncode == 1
    assert "handoff dispatch identity already used" in collision.stderr
    (ops / "dispatch" / "v3-ppo-train-l4-d01").rmdir()

    # 3. Live dispatch reserves both names, snapshots canary-handoff.json, and launches handoff-run.
    live = subprocess.run(
        [
            script,
            "v3-ppo-canary-l4-d01",
            str(manifest_file),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
            "--canary-handoff",
            str(spec_file),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert live.returncode == 0, live.stderr
    assert "allocation=success" in live.stdout
    assert (ops / "dispatch" / "v3-ppo-canary-l4-d01").is_dir()
    assert (ops / "dispatch" / "v3-ppo-train-l4-d01").is_dir()
    snap = ops / "dispatch" / "v3-ppo-canary-l4-d01" / "v3-ppo-canary-l4-d01.canary-handoff.json"
    assert snap.is_file()
    snap_data = json.loads(snap.read_text(encoding="utf-8"))
    assert snap_data["ops_manifest_target"] == str(ops / "manifests" / "v3-ppo-train-l4-d01.json")

    log_file = ops / "logs" / "v3-ppo-canary-l4-d01.log"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and "EXIT=" not in log_file.read_text(encoding="utf-8"):
        time.sleep(0.02)
    assert "EXIT=0" in log_file.read_text(encoding="utf-8")
    assert (ops / "manifests" / "v3-ppo-train-l4-d01.json").is_file()
    trace_rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    handoff_calls = [r for r in trace_rows if r["action"] == "handoff-run"]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["spec"] == str(snap)
    assert not (home / "real-colab-called").exists()
