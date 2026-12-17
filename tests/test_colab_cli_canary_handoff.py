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
from research.arena_ppo.ruler import CANARY_REQUIRED_EXPORTS as ARENA_CANARY_REQUIRED_EXPORTS
from research.arena_ppo.ruler import TRAIN_REQUIRED_EXPORTS as ARENA_TRAIN_REQUIRED_EXPORTS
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

    observed_active_caps_before_calibrate: list[float | None] = []
    observed_active_caps_during_job: list[float | None] = []
    observed_job_deadlines: list[tuple[float]] = []
    observed_retained_deadlines: list[float] = []

    def observer(event: str, context: dict[str, Any]) -> None:
        m = context["manifest"]
        if event == "runtime_ready" and not canary.is_canary(m):
            # Fires inside Broker.execute BEFORE calibrate_rate runs!
            active_files = list(supervisor.ACCOUNT_ROOT.glob("active-*.json"))
            assert len(active_files) == 1
            active_doc = json.loads(active_files[0].read_text(encoding="utf-8"))
            observed_active_caps_before_calibrate.append(active_doc.get("unit_cap"))
            return
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        cli = context["cli"]
        session = cli.session
        remote = state["runtime"][session]
        remote_root = tmp_path / "remote" / session / remote["root"].lstrip("/")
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
            now = supervisor.time.monotonic()
            assert cli.deadline is not None
            observed_job_deadlines.append((cli.deadline - now,))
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

    broker = supervisor.Broker(tmp_path / "lanes", binary, observer=observer)
    orig_execute = broker.execute

    def spy_execute(
        cli: supervisor.CLI,
        m: dict[str, Any],
        generation: str,
        output: Path,
        started: float,
        baseline: dict[str, float],
        retained: dict[str, Any] | None = None,
        admission_lock: Any = None,
    ) -> tuple[Any, list[Any]]:
        if not canary.is_canary(m) and retained is not None:
            observed_retained_deadlines.append(retained["deadline"] - supervisor.time.monotonic())
        return orig_execute(cli, m, generation, output, started, baseline, retained, admission_lock)

    monkeypatch.setattr(broker, "execute", spy_execute)
    broker.handoff_run(canary_manifest, handoff_spec)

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
    assert observed_active_caps_before_calibrate == [job_mf["budget"]["unit_cap"]]
    assert observed_active_caps_during_job == [job_mf["budget"]["unit_cap"]]
    assert len(observed_job_deadlines) == 1
    assert len(observed_retained_deadlines) == 1
    # m2 has timeout_minutes=120.0 (7200s), tightened well below max_job_timeout_minutes=240.0!
    assert observed_job_deadlines[0][0] <= 120.0 * 60.0 - 40.0
    assert observed_retained_deadlines[0] <= 120.0 * 60.0 - 40.0
    assert observed_retained_deadlines[0] > 110.0 * 60.0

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

    # Corrupt/truncated session-release.json must not crash with JSONDecodeError.
    (can_out / "session-release.json").write_text("{truncated-json", encoding="utf-8")
    with pytest.raises(ops_dispatch.Refused, match="account membership changed"):
        ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])

    # Unstopped, errored, or wrong-endpoint session-release.json must also decline.
    for bad_rel in (
        {"endpoint": "ep-retained-01", "stop_verified": False, "error": None},
        {"endpoint": "ep-retained-01", "stop_verified": True, "error": "Refused('stop failed')"},
        {"endpoint": "ep-other", "stop_verified": True, "error": None},
    ):
        (can_out / "session-release.json").write_text(json.dumps(bad_rel), encoding="utf-8")
        with pytest.raises(ops_dispatch.Refused, match="account membership changed"):
            ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])

    # Retained receipt with cleanup_error != None must also decline even with valid session-release.
    (can_out / "session-release.json").write_text(
        json.dumps({"endpoint": "ep-retained-01", "stop_verified": True, "error": None}),
        encoding="utf-8",
    )
    (can_out / "receipt.json").write_text(
        json.dumps(
            {
                "job_id": "v3-ppo-canary-l4-m01",
                "commit": commit,
                "endpoint": "ep-retained-01",
                "manifest_sha256": hashlib.sha256(exec_mf_bytes).hexdigest(),
                "status": "COMPLETED_SESSION_RETAINED",
                "stop_verified": False,
                "cleanup_error": "stop failed",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ops_dispatch.Refused, match="account membership changed"):
        ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])

    # Restore clean retained receipt: verified session-release.json proves removed endpoint stopped.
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
    ev = ops_dispatch.membership_evidence(ops, account, ["ep-retained-01"], [])
    assert "ep-retained-01" in ev["removed"]
    assert ev["removed"]["ep-retained-01"]["session_release"] == str(
        can_out / "session-release.json"
    )
    assert (
        ev["removed"]["ep-retained-01"]["session_release_sha256"]
        == hashlib.sha256((can_out / "session-release.json").read_bytes()).hexdigest()
    )

    # Test _validate_dispatch_canary_handoff accepts valid probe + spec and rejects bad inputs.
    prep_exe = tmp_path / "prep.py"
    prep_exe.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    prep_exe.chmod(0o755)
    base_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-m02",
        "job_manifest_path": str(tmp_path / "m02-job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "m02-job-out"),
        "prepare_argv": [str(prep_exe), "{canary_receipt}"],
        "prepare_cwd": str(tmp_path),
    }
    spec_file = tmp_path / "handoff-spec.json"
    spec_file.write_text(json.dumps(base_spec), encoding="utf-8")
    valid_probe = {
        "canary": {
            "schema": "colab-family-canary/v1",
            "mode": "probe",
            "family": "research/v3_ppo/job.sh",
        },
        "requirements": {"gpu": "L4", "allowed_gpus": ["L4"]},
    }
    primary_can_out = tmp_path / "m02-can-out"
    retry_can_out = tmp_path / "m02-can-out-retry-1"
    parsed = ops_dispatch._validate_dispatch_canary_handoff(
        spec_file,
        canary_manifest=valid_probe,
        primary_name="v3-ppo-canary-l4-m02",
        primary_output=str(primary_can_out),
        ops=ops,
        control_nice0=False,
        small_config=None,
    )
    assert parsed["job_name"] == "v3-ppo-train-l4-m02"

    # Missing or malformed spec_path must raise ops_dispatch.Refused (not OSError/JSONDecodeError).
    with pytest.raises(ops_dispatch.Refused, match="cannot read canary handoff spec"):
        ops_dispatch._validate_dispatch_canary_handoff(
            tmp_path / "missing-handoff-spec.json",
            canary_manifest=valid_probe,
            primary_name="v3-ppo-canary-l4-m02",
            primary_output=str(primary_can_out),
            ops=ops,
            control_nice0=False,
            small_config=None,
        )
    bad_json_spec = tmp_path / "bad-json-spec.json"
    bad_json_spec.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ops_dispatch.Refused, match="cannot read canary handoff spec"):
        ops_dispatch._validate_dispatch_canary_handoff(
            bad_json_spec,
            canary_manifest=valid_probe,
            primary_name="v3-ppo-canary-l4-m02",
            primary_output=str(primary_can_out),
            ops=ops,
            control_nice0=False,
            small_config=None,
        )

    # requirements: None and collector-v2 / sandbox_supervision must raise ops_dispatch.Refused.
    with pytest.raises(ops_dispatch.Refused, match="requirements must be an object"):
        ops_dispatch._validate_dispatch_canary_handoff(
            spec_file,
            canary_manifest={**valid_probe, "requirements": None},
            primary_name="v3-ppo-canary-l4-m02",
            primary_output=str(primary_can_out),
            ops=ops,
            control_nice0=False,
            small_config=None,
        )
    with pytest.raises(ops_dispatch.Refused, match="collector-v2|sandbox_supervision"):
        ops_dispatch._validate_dispatch_canary_handoff(
            spec_file,
            canary_manifest={
                **valid_probe,
                "sandbox_admission": {},
                "sandbox_supervision": "collector-v2",
                "output_dir": str(primary_can_out.resolve()),
            },
            primary_name="v3-ppo-canary-l4-m02",
            primary_output=str(primary_can_out),
            ops=ops,
            control_nice0=False,
            small_config=None,
        )

    # Collision / nesting checks against primary_out, <primary_out>-retry-1, and job_output_dir.
    collision_cases = [
        ("eq_primary", {**base_spec, "job_output_dir": str(primary_can_out)}, str(primary_can_out)),
        ("eq_retry", {**base_spec, "job_output_dir": str(retry_can_out)}, str(primary_can_out)),
        (
            "job_inside_primary",
            {**base_spec, "job_output_dir": str(primary_can_out / "job")},
            str(primary_can_out),
        ),
        (
            "job_inside_retry",
            {**base_spec, "job_output_dir": str(retry_can_out / "job")},
            str(primary_can_out),
        ),
        (
            "primary_inside_job",
            {**base_spec, "job_output_dir": str(tmp_path / "exp-nest")},
            str(tmp_path / "exp-nest" / "canary"),
        ),
        (
            "manifest_inside_primary",
            {
                **base_spec,
                "job_manifest_path": str(primary_can_out / "pkt" / "dispatch-manifest.json"),
            },
            str(primary_can_out),
        ),
        (
            "manifest_inside_retry",
            {
                **base_spec,
                "job_manifest_path": str(retry_can_out / "pkt" / "dispatch-manifest.json"),
            },
            str(primary_can_out),
        ),
        (
            "manifest_inside_job_out",
            {
                **base_spec,
                "job_manifest_path": str(tmp_path / "m02-job-out" / "dispatch-manifest.json"),
            },
            str(primary_can_out),
        ),
        (
            "preplog_inside_primary",
            {**base_spec, "prepare_log_path": str(primary_can_out / "job.prepare.log")},
            str(primary_can_out),
        ),
        (
            "preplog_inside_retry",
            {**base_spec, "prepare_log_path": str(retry_can_out / "job.prepare.log")},
            str(primary_can_out),
        ),
        (
            "preplog_inside_job_out",
            {**base_spec, "prepare_log_path": str(tmp_path / "m02-job-out" / "job.prepare.log")},
            str(primary_can_out),
        ),
    ]
    for case_label, bad_spec, case_primary_out in collision_cases:
        bad_spec_path = tmp_path / f"bad-{case_label}.json"
        bad_spec_path.write_text(json.dumps(bad_spec), encoding="utf-8")
        with pytest.raises(
            ops_dispatch.Refused, match="must not equal or nest|must not lie inside"
        ):
            ops_dispatch._validate_dispatch_canary_handoff(
                bad_spec_path,
                canary_manifest=valid_probe,
                primary_name="v3-ppo-canary-l4-m02",
                primary_output=case_primary_out,
                ops=ops,
                control_nice0=False,
                small_config=None,
            )

    with pytest.raises(ops_dispatch.Refused, match="probe canary manifest"):
        ops_dispatch._validate_dispatch_canary_handoff(
            spec_file,
            canary_manifest={
                "canary": {"receipt": {"path": "/x", "sha256": "0" * 64}},
                "requirements": {"gpu": "L4"},
            },
            primary_name="v3-ppo-train-l4-notprobe",
            primary_output=str(primary_can_out),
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


def test_handoff_write_once_canary_receipt_failure_stops_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If write_once(canary_out/'receipt.json') raises OSError when keep=True, GPU still stops."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)

    canary_pkt = tmp_path / "can-rcpterr-pkt"
    canary_out = tmp_path / "can-rcpterr-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="rcpterr-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    prep_marker = tmp_path / "prepare-must-not-run"
    prep_script = tmp_path / "prep_never.py"
    prep_script.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(prep_marker)!r}).touch()\n",
        encoding="utf-8",
    )
    prep_script.chmod(0o755)
    handoff_spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-rcpterr-01",
        "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-out"),
        "prepare_argv": [str(prep_script), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
    }

    orig_write_once = supervisor.write_once

    def flaky_write_once(path: Path, value: Any) -> None:
        if path == canary_out / "receipt.json":
            raise OSError("simulated disk full writing canary receipt")
        orig_write_once(path, value)

    monkeypatch.setattr(supervisor, "write_once", flaky_write_once)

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
                    "cuda_decisions": 4,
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

    with pytest.raises(OSError, match="simulated disk full writing canary receipt"):
        supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(
            canary_manifest, handoff_spec
        )

    assert not prep_marker.exists()
    assert not (canary_out / "receipt-released.json").exists()
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(ev["argv"][4] == "new" for ev in events) == 1
    assert sum(ev["argv"][4] == "stop" for ev in events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []


def test_require_handoff_job_policy_parity_and_secondary_hardening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_require_handoff_resume_policy matches dispatch.require_resume_policy; hardening holds."""
    base_fields = {
        "requirements": {"gpu": "L4", "allowed_gpus": ["L4"]},
        "budget": {"other_assignments": {}},
        "timeout_minutes": 180.0,
    }
    p1_ruling = "fe0584595cca6f6fcb28071692e52e4fe8460f3ab90fc29429c027203ff9ebfc"
    p1_attempt2_ruling = ops_dispatch.P1_ATTEMPT2_RULING
    a1_manifest_fields = {
        "script": "research/gpu_sim_spike/colab.sh",
        "env": {"GPU_SIM_SPIKE_ENTRYPOINT": "a1-ruler"},
        "requirements": {"gpu": "A100", "allowed_gpus": ["A100"]},
        "budget": {"unit_cap": 20, "other_assignments": {}},
        "a1": {
            "shapes": [6, 256, 1024],
            "mixes": ["scripted", "frozen", "mixed"],
            "repeats": 3,
            "ticks_per_repeat": 8,
        },
    }
    valid_resume = {
        "unit_kind": "checkpoint",
        "ledger_path": "inputs/verified-ledger.json",
        "skip_verified": True,
        "max_outcome_blind_retries": 2,
    }
    cases: list[tuple[str, dict[str, Any], bool]] = [
        ("valid_standard_3h", {**base_fields, "resume": dict(valid_resume)}, True),
        ("missing_both", dict(base_fields), False),
        (
            "both_resume_and_exemption",
            {
                **base_fields,
                "resume": dict(valid_resume),
                "resume_exemption": {"kind": "short-canary", "reason": "x"},
                "timeout_minutes": 20,
            },
            False,
        ),
        ("resume_none", {**base_fields, "resume": None}, False),
        ("resume_list", {**base_fields, "resume": []}, False),
        ("empty_unit_kind", {**base_fields, "resume": {**valid_resume, "unit_kind": "  "}}, False),
        (
            "missing_ledger_path",
            {
                **base_fields,
                "resume": {k: v for k, v in valid_resume.items() if k != "ledger_path"},
            },
            False,
        ),
        (
            "skip_verified_false",
            {**base_fields, "resume": {**valid_resume, "skip_verified": False}},
            False,
        ),
        (
            "skip_verified_int",
            {**base_fields, "resume": {**valid_resume, "skip_verified": 1}},
            False,
        ),
        (
            "retries_bool",
            {**base_fields, "resume": {**valid_resume, "max_outcome_blind_retries": True}},
            False,
        ),
        (
            "retries_float",
            {**base_fields, "resume": {**valid_resume, "max_outcome_blind_retries": 2.0}},
            False,
        ),
        (
            "retries_three",
            {**base_fields, "resume": {**valid_resume, "max_outcome_blind_retries": 3}},
            False,
        ),
        (
            "short_canary_40_ok",
            {
                **base_fields,
                "timeout_minutes": 40,
                "resume_exemption": {"kind": "short-canary", "reason": "probe"},
            },
            True,
        ),
        (
            "short_canary_41_refused",
            {
                **base_fields,
                "timeout_minutes": 41,
                "resume_exemption": {"kind": "short-canary", "reason": "probe"},
            },
            False,
        ),
        (
            "acceptance_60_ok",
            {
                **base_fields,
                "timeout_minutes": 60,
                "resume_exemption": {"kind": "acceptance", "reason": "ruler"},
            },
            True,
        ),
        (
            "acceptance_61_refused",
            {
                **base_fields,
                "timeout_minutes": 61,
                "resume_exemption": {"kind": "acceptance", "reason": "ruler"},
            },
            False,
        ),
        (
            "exemption_bool_timeout",
            {
                **base_fields,
                "timeout_minutes": True,
                "resume_exemption": {"kind": "short-canary", "reason": "probe"},
            },
            False,
        ),
        (
            "a1_acceptance_120_ok",
            {
                **a1_manifest_fields,
                "timeout_minutes": 120,
                "resume_exemption": {
                    "kind": "acceptance",
                    "reason": "A1 ruler",
                    "authority_sha256": ops_dispatch.A1_AUTHORITY_SHA256,
                },
            },
            True,
        ),
        (
            "a1_acceptance_121_refused",
            {
                **a1_manifest_fields,
                "timeout_minutes": 121,
                "resume_exemption": {
                    "kind": "acceptance",
                    "reason": "A1 ruler",
                    "authority_sha256": ops_dispatch.A1_AUTHORITY_SHA256,
                },
            },
            False,
        ),
        (
            "p1_qual_1m_zero_ok",
            {
                **base_fields,
                "p1_finalisation_ruling_sha256": p1_ruling,
                "env": {"BL_P1_MODE": "qual-1m"},
                "resume": {**valid_resume, "max_outcome_blind_retries": 0},
            },
            True,
        ),
        (
            "p1_qual_1m_two_refused",
            {
                **base_fields,
                "p1_finalisation_ruling_sha256": p1_ruling,
                "env": {"BL_P1_MODE": "qual-1m"},
                "resume": dict(valid_resume),
            },
            False,
        ),
        (
            "p1_y3_source_one_ok",
            {
                **base_fields,
                "p1_finalisation_ruling_sha256": p1_ruling,
                "env": {"BL_P1_MODE": "y3-source"},
                "resume": {**valid_resume, "max_outcome_blind_retries": 1},
            },
            True,
        ),
        (
            "p1_attempt2_two_ok",
            {
                **base_fields,
                "p1_finalisation_ruling_sha256": p1_ruling,
                "env": {"BL_P1_MODE": "y3-source"},
                "p1_attempt2": {
                    "ruling_sha256": p1_attempt2_ruling,
                    "canary_attempts": 1,
                    "repair_attempts": 1,
                    "canary_retries": 0,
                    "further_repair_retries": 0,
                },
                "resume": dict(valid_resume),
            },
            True,
        ),
    ]
    for label, manifest, expected_ok in cases:
        if expected_ok:
            ops_dispatch.require_resume_policy(manifest)
            supervisor._require_handoff_resume_policy(manifest)
            if "p1_attempt2" not in manifest:
                supervisor._require_handoff_job_policy(manifest)
        else:
            with pytest.raises(ops_dispatch.Refused) as disp_exc:
                ops_dispatch.require_resume_policy(manifest)
            with pytest.raises(supervisor.Refused) as sup_exc:
                supervisor._require_handoff_resume_policy(manifest)
            assert str(sup_exc.value) == str(disp_exc.value), label
            if "p1_attempt2" not in manifest:
                with pytest.raises(supervisor.Refused):
                    supervisor._require_handoff_job_policy(manifest)

    # Finding #8: JSON null requirements or budget raises supervisor.Refused cleanly.
    with pytest.raises(supervisor.Refused, match="requirements"):
        supervisor._require_handoff_job_policy(
            {"requirements": None, "budget": {"other_assignments": {}}, "resume": valid_resume}
        )
    with pytest.raises(supervisor.Refused, match="budget"):
        supervisor._require_handoff_job_policy(
            {"requirements": {"gpu": "L4"}, "budget": None, "resume": valid_resume}
        )

    # Finding #8: extra keys in manifest["canary"] must be refused by check_retained_handoff_canary.
    with pytest.raises(canary.CanaryError, match="exact canary"):
        supervisor.check_retained_handoff_canary(
            {
                "canary": {
                    "receipt": {"path": "/abs/rcpt.json", "sha256": "0" * 64},
                    "retained_handoff": True,
                    "unexpected_extra": 123,
                }
            }
        )

    # Finding #8: corroborated_released_other_endpoints rejects mismatched session-release endpoint.
    monkeypatch.setenv("HOME", str(tmp_path / "fake-home"))
    owner_out = tmp_path / "owner-out"
    owner_out.mkdir()
    (owner_out / "receipt.json").write_text(
        json.dumps(
            {
                "endpoint": "ep-owner-1",
                "status": "COMPLETED_SESSION_RETAINED",
                "stop_verified": False,
                "cleanup_error": None,
            }
        ),
        encoding="utf-8",
    )
    (owner_out / "session-release.json").write_text(
        json.dumps({"endpoint": "ep-wrong", "stop_verified": True, "error": None}),
        encoding="utf-8",
    )
    cur_out = tmp_path / "cur-out"
    cur_out.mkdir()
    cur_mf_bytes = json.dumps(
        {
            "job_id": "j1",
            "commit": "b" * 40,
            "budget": {"other_assignments": {"ep-owner-1": 1.54}},
        }
    ).encode("utf-8")
    (cur_out / "manifest.json").write_bytes(cur_mf_bytes)
    (cur_out / "receipt.json").write_text(
        json.dumps(
            {
                "job_id": "j1",
                "commit": "b" * 40,
                "manifest_sha256": hashlib.sha256(cur_mf_bytes).hexdigest(),
                "session": "snake-j1-0123456789ab",
                "status": "INCOMPLETE",
                "failure_class": "ACCOUNTING",
                "endpoint": None,
                "accounting": None,
                "usage_before": {"balance": 100.0, "rate": 0.0, "assignments": 0},
                "usage_after": None,
                "terminal": None,
                "stop_verified": False,
                "cleanup_error": None,
                "control_operations": [],
                "exports": [],
                "transfers": [],
                "contents_transfers": [],
                "cli_calls": [
                    {
                        "command": "version",
                        "operation": "control",
                        "status": "completed",
                        "attempt": 1,
                    },
                    {
                        "command": "sessions",
                        "operation": "control",
                        "status": "completed",
                        "attempt": 1,
                    },
                    {
                        "command": "usage",
                        "operation": "control",
                        "status": "completed",
                        "attempt": 1,
                    },
                ],
                "error": (
                    "AccountingError('accounted assignment endpoints are no longer active: "
                    "ep-owner-1')"
                ),
            }
        ),
        encoding="utf-8",
    )
    cur_log = tmp_path / "cur.log"
    cur_log.write_text("EXIT=1\n", encoding="utf-8")
    ev_path = tmp_path / "acc.json"
    ev_path.write_text(
        json.dumps(
            {
                "other_assignments": {"ep-owner-1": 1.54},
                "broker_records": [
                    {
                        "endpoint": "ep-owner-1",
                        "path": str(tmp_path / "gone-active.json"),
                        "output": str(owner_out),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert not ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)

    # MAJOR #1 regression checks: None/omitted/empty endpoints and wrong-but-equal "ep-other"
    # endpoints in owner_receipt + session-release.json must all be rejected, as must
    # stop_verified=False, error!=None, malformed JSON, and non-dict owner_receipt.
    for bad_owner_ep, bad_rel_doc in (
        (None, {"endpoint": None, "stop_verified": True, "error": None}),
        ("", {"endpoint": "", "stop_verified": True, "error": None}),
        ("ep-other", {"endpoint": "ep-other", "stop_verified": True, "error": None}),
        ("ep-other", {"endpoint": "ep-owner-1", "stop_verified": True, "error": None}),
        ("ep-owner-1", {"endpoint": "ep-owner-1", "stop_verified": False, "error": None}),
        ("ep-owner-1", {"endpoint": "ep-owner-1", "stop_verified": True, "error": "stop error"}),
    ):
        owner_payload: dict[str, Any] = {
            "status": "COMPLETED_SESSION_RETAINED",
            "stop_verified": False,
            "cleanup_error": None,
        }
        if bad_owner_ep is not None:
            owner_payload["endpoint"] = bad_owner_ep
        (owner_out / "receipt.json").write_text(json.dumps(owner_payload), encoding="utf-8")
        (owner_out / "session-release.json").write_text(json.dumps(bad_rel_doc), encoding="utf-8")
        assert not ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)

    # Malformed session-release.json and non-dict owner_receipt return False cleanly.
    (owner_out / "receipt.json").write_text(
        json.dumps(
            {
                "endpoint": "ep-owner-1",
                "status": "COMPLETED_SESSION_RETAINED",
                "stop_verified": False,
                "cleanup_error": None,
            }
        ),
        encoding="utf-8",
    )
    (owner_out / "session-release.json").write_text("{corrupt", encoding="utf-8")
    assert not ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)
    (owner_out / "receipt.json").write_text("[]", encoding="utf-8")
    assert not ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)

    # Normal non-retained receipt (flag-off default path, including receipts omitting "endpoint")
    # must continue working identically to origin/main.
    (owner_out / "session-release.json").unlink()
    (owner_out / "receipt.json").write_text(
        json.dumps({"status": "PASS", "stop_verified": True, "cleanup_error": None}),
        encoding="utf-8",
    )
    assert ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)

    # Matching non-empty endpoint in both retained receipt and verified session-release.json passes.
    (owner_out / "receipt.json").write_text(
        json.dumps(
            {
                "endpoint": "ep-owner-1",
                "status": "COMPLETED_SESSION_RETAINED",
                "stop_verified": False,
                "cleanup_error": None,
            }
        ),
        encoding="utf-8",
    )
    (owner_out / "session-release.json").write_text(
        json.dumps({"endpoint": "ep-owner-1", "stop_verified": True, "error": None}),
        encoding="utf-8",
    )
    assert ops_dispatch.corroborated_released_other_endpoints(cur_out, cur_log, ev_path)


def test_broker_handoff_run_m2_failures_pre_exec_and_post_start_stop_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both pre-exec and post-start m2 failures inside Broker.run stop GPU once and clean up."""
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)

    def make_prep_launcher(case_dir: Path) -> list[str]:
        if repo_root == REPO:
            return [sys.executable, "-m", "research.v3_ppo.prepare"]
        drv = case_dir / "run_v3_prep.py"
        drv.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "import research.v3_ppo.prepare as p\nfrom research.colab_cli import supervisor as s\n"
            f"p.ROOT = Path({str(repo_root)!r})\ns.REPO = Path({str(repo_root)!r})\n"
            "raise SystemExit(p.main())\n",
            encoding="utf-8",
        )
        drv.chmod(0o755)
        return [str(drv)]

    # --- Subcase A: m2 fails pre-exec inside Broker.run(m2_raw, retained) (input_preflight) ---
    case_a = tmp_path / "m2-pre-exec"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case_a / "account")
    bin_a, state_a, log_a = _setup_fake_gpu_colab(monkeypatch, case_a / "colab")
    can_out_a = case_a / "can-out"
    can_info_a = prepare_v3_ppo_packet(
        case_a / "can-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out_a,
        attempt="m2pre-01",
        allow_unmerged_commit=True,
    )
    can_mf_a = json.loads(Path(can_info_a["manifest_path"]).read_text(encoding="utf-8"))
    job_pkt_a = case_a / "job-pkt"
    job_out_a = case_a / "job-out"
    spec_a = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-m2pre-01",
        "job_manifest_path": str(job_pkt_a / "dispatch-manifest.json"),
        "job_output_dir": str(job_out_a),
        "prepare_argv": [
            *make_prep_launcher(case_a),
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "m2pre-01",
            "--packet",
            str(job_pkt_a),
            "--output-dir",
            str(job_out_a),
            "--hours",
            "1.0",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
    }

    orig_preflight = supervisor.input_preflight

    def fail_m2_preflight(m: dict[str, Any]) -> list[dict[str, Any]]:
        if not canary.is_canary(m):
            raise supervisor.Refused("simulated pre-exec m2 input_preflight failure")
        return orig_preflight(m)

    monkeypatch.setattr(supervisor, "input_preflight", fail_m2_preflight)

    def obs_a(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_a.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = case_a / "colab" / "remote" / session / remote["root"].lstrip("/")
        files = {
            "canary_checks.json": b'{"default_eval_wall_seconds":5.0}',
            "ruler_result.json": b"{}",
            "config.json": b"{}",
            "train_result.json": b"{}",
            "checkpoints/latest_manifest.json": b"{}",
        }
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
                    "shape": [4, 6],
                    "root": remote["root"],
                }
            ],
        }
        state_a.write_text(json.dumps(state), encoding="utf-8")

    orig_stop_verified = supervisor.stop_verified
    stop_deadline_observations: list[tuple[Any, Any]] = []

    def spy_stop_verified(cli_obj: Any, ep: str) -> None:
        stop_deadline_observations.append((cli_obj.deadline, cli_obj.priced_deadline))
        orig_stop_verified(cli_obj, ep)

    monkeypatch.setattr(supervisor, "stop_verified", spy_stop_verified)

    with pytest.raises(supervisor.Refused, match="simulated pre-exec m2 input_preflight"):
        supervisor.Broker(case_a / "lanes", bin_a, observer=obs_a).handoff_run(can_mf_a, spec_a)

    monkeypatch.setattr(supervisor, "input_preflight", orig_preflight)
    monkeypatch.setattr(supervisor, "stop_verified", orig_stop_verified)
    assert stop_deadline_observations == [(None, None)]
    ev_a = [json.loads(line) for line in log_a.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev_a) == 1
    assert sum(e["argv"][4] == "stop" for e in ev_a) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []
    assert not job_out_a.exists()
    can_rcpt_a = json.loads((can_out_a / "receipt.json").read_text())
    sess_rel_a = json.loads((can_out_a / "session-release.json").read_text())
    assert sess_rel_a["endpoint"] == can_rcpt_a["endpoint"]
    assert sess_rel_a["stop_verified"] is True
    assert sess_rel_a["error"] is None
    assert sess_rel_a["handoff_phase"] == "job"
    assert "simulated pre-exec m2 input_preflight" in sess_rel_a["handoff_error"]
    assert json.loads((can_out_a / "receipt-released.json").read_text())["status"] == "PASS"
    res_a = json.loads((can_out_a / "handoff-result.json").read_text())
    assert res_a["phase"] == "job"
    assert res_a["job_started"] is True
    assert res_a["job_receipt"] is None
    assert res_a["job_status"] is None
    assert res_a["stop_verified"] is True
    assert res_a["canary_passed"] is True

    # --- Subcase B: m2 fails post-start (non-zero returncode=1) on the reused GPU ---
    case_b = tmp_path / "m2-post-start"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case_b / "account")
    bin_b, state_b, log_b = _setup_fake_gpu_colab(monkeypatch, case_b / "colab")
    can_out_b = case_b / "can-out"
    can_info_b = prepare_v3_ppo_packet(
        case_b / "can-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out_b,
        attempt="m2post-01",
        allow_unmerged_commit=True,
    )
    can_mf_b = json.loads(Path(can_info_b["manifest_path"]).read_text(encoding="utf-8"))
    job_pkt_b = case_b / "job-pkt"
    job_out_b = case_b / "job-out"
    spec_b = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-m2post-01",
        "job_manifest_path": str(job_pkt_b / "dispatch-manifest.json"),
        "job_output_dir": str(job_out_b),
        "prepare_argv": [
            *make_prep_launcher(case_b),
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "m2post-01",
            "--packet",
            str(job_pkt_b),
            "--output-dir",
            str(job_out_b),
            "--hours",
            "1.0",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
    }

    def obs_b(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_b.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = case_b / "colab" / "remote" / session / remote["root"].lstrip("/")
        m = context["manifest"]
        if canary.is_canary(m):
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":5.0}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            }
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
                        "cuda_decisions": 3,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [4, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            remote["terminal"] = {
                "job_id": m["job_id"],
                "generation": context["generation"],
                "status": "failed",
                "returncode": 1,
                "reason": "child_exit",
                "exports": [],
                "export_scanner": {"name": "runtime._exports", "inventory": []},
                "canary_observations": [],
            }
        state_b.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(supervisor.Refused, match="INCOMPLETE"):
        supervisor.Broker(case_b / "lanes", bin_b, observer=obs_b).handoff_run(can_mf_b, spec_b)

    ev_b = [json.loads(line) for line in log_b.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev_b) == 1
    assert sum(e["argv"][4] == "stop" for e in ev_b) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []
    job_rcpt_b = json.loads((job_out_b / "receipt.json").read_text())
    assert job_rcpt_b["status"] == "INCOMPLETE"
    assert job_rcpt_b["stop_verified"] is True
    can_rcpt_b = json.loads((can_out_b / "receipt.json").read_text())
    sess_rel_b = json.loads((can_out_b / "session-release.json").read_text())
    assert sess_rel_b["endpoint"] == can_rcpt_b["endpoint"]
    assert sess_rel_b["stop_verified"] is True
    assert sess_rel_b["error"] is None
    assert sess_rel_b["handoff_phase"] == "job"
    assert "INCOMPLETE" in sess_rel_b["handoff_error"]
    rel_b = json.loads((can_out_b / "receipt-released.json").read_text())
    assert rel_b["status"] == "PASS"
    assert rel_b["stop_verified"] is True
    res_b = json.loads((can_out_b / "handoff-result.json").read_text())
    assert res_b["job_started"] is True
    assert res_b["job_status"] == "INCOMPLETE"
    assert res_b["stop_verified"] is True

    # --- Subcase C: m2 fails in phase="validate" before Broker.run(m2) ---
    case_c = tmp_path / "m2-validate-fail"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case_c / "account")
    bin_c, state_c, log_c = _setup_fake_gpu_colab(monkeypatch, case_c / "colab")
    can_out_c = case_c / "can-out"
    can_info_c = prepare_v3_ppo_packet(
        case_c / "can-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out_c,
        attempt="m2val-01",
        allow_unmerged_commit=True,
    )
    can_mf_c = json.loads(Path(can_info_c["manifest_path"]).read_text(encoding="utf-8"))
    job_pkt_c = case_c / "job-pkt"
    job_out_c = case_c / "job-out"
    spec_c = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-m2val-01",
        "job_manifest_path": str(job_pkt_c / "dispatch-manifest.json"),
        "job_output_dir": str(job_out_c),
        "max_job_timeout_minutes": 10.0,
        "prepare_argv": [
            *make_prep_launcher(case_c),
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "m2val-01",
            "--packet",
            str(job_pkt_c),
            "--output-dir",
            str(job_out_c),
            "--hours",
            "1.0",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
    }

    def obs_c(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_c.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = case_c / "colab" / "remote" / session / remote["root"].lstrip("/")
        inv = _write_remote_exports(
            remote_root,
            {
                "canary_checks.json": b'{"default_eval_wall_seconds":5.0}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            },
        )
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
                    "shape": [4, 6],
                    "root": remote["root"],
                }
            ],
        }
        state_c.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(supervisor.Refused, match="exceeds max_job_timeout_minutes"):
        supervisor.Broker(case_c / "lanes", bin_c, observer=obs_c).handoff_run(can_mf_c, spec_c)

    ev_c = [json.loads(line) for line in log_c.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev_c) == 1
    assert sum(e["argv"][4] == "stop" for e in ev_c) == 1
    sess_rel_c = json.loads((can_out_c / "session-release.json").read_text())
    assert sess_rel_c["stop_verified"] is True
    assert sess_rel_c["error"] is None
    assert sess_rel_c["handoff_phase"] == "validate"
    res_c = json.loads((can_out_c / "handoff-result.json").read_text())
    assert res_c["phase"] == "validate"
    assert res_c["job_started"] is False
    assert res_c["job_receipt"] is None
    assert res_c["stop_verified"] is True


def test_broker_handoff_run_succeeds_on_reuse_at_per_type_gpu_cap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """With 2 peer A100s active, m1 allocates the 3rd A100 and m2 reuses it at the 3-A100 cap."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "8.0")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)

    peers = {f"ep-a100-peer-{i}": {"name": f"snake-peer-{i}", "gpu": "A100"} for i in (1, 2)}
    binary, state_path, log_path = _setup_fake_gpu_colab(
        monkeypatch, tmp_path / "colab", existing_sessions=peers
    )
    supervisor.ACCOUNT_ROOT.mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        (supervisor.ACCOUNT_ROOT / f"active-snake-peer-{i}.json").write_text(
            json.dumps(
                {
                    "session": f"snake-peer-{i}",
                    "endpoint": f"ep-a100-peer-{i}",
                    "unit_cap": 16.0,
                    "reserve_units": 0,
                    "rate_units_per_hour": 8.0,
                }
            ),
            encoding="utf-8",
        )

    can_out = tmp_path / "can-out"
    can_info = prepare_v3_ppo_packet(
        tmp_path / "can-pkt",
        commit=commit,
        mode="canary",
        gpu="A100",
        output_dir=can_out,
        attempt="atcap-01",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_info["manifest_path"]).read_text(encoding="utf-8"))
    can_mf["budget"]["other_assignments"] = {"ep-a100-peer-1": 8.0, "ep-a100-peer-2": 8.0}

    if repo_root == REPO:
        prep_launcher = [sys.executable, "-m", "research.v3_ppo.prepare"]
    else:
        drv = tmp_path / "run_v3_prep_cap.py"
        drv.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "import research.v3_ppo.prepare as p\nfrom research.colab_cli import supervisor as s\n"
            f"p.ROOT = Path({str(repo_root)!r})\ns.REPO = Path({str(repo_root)!r})\n"
            "raise SystemExit(p.main())\n",
            encoding="utf-8",
        )
        drv.chmod(0o755)
        prep_launcher = [str(drv)]

    job_pkt = tmp_path / "job-pkt"
    job_out = tmp_path / "job-out"
    spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-a100-atcap-01",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            *prep_launcher,
            "--mode",
            "train",
            "--gpu",
            "A100",
            "--commit",
            commit,
            "--attempt",
            "atcap-01",
            "--packet",
            str(job_pkt),
            "--output-dir",
            str(job_out),
            "--hours",
            "1.5",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
    }

    def observer(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        # Confirm 3 A100s (2 peers + our session) are concurrently active during both m1 and m2!
        assert len(state["sessions"]) == 3
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = tmp_path / "colab" / "remote" / session / remote["root"].lstrip("/")
        m = context["manifest"]
        if canary.is_canary(m):
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":9.0}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            }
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
                        "cuda_decisions": 5,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            files = {name: b"{}" for name in TRAIN_REQUIRED_EXPORTS}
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

    supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(can_mf, spec)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in events) == 1
    assert sum(e["argv"][4] == "stop" for e in events) == 1
    assert json.loads((job_out / "receipt.json").read_text())["status"] == "PASS"
    remaining_active = sorted(p.name for p in supervisor.ACCOUNT_ROOT.glob("active-*.json"))
    assert remaining_active == ["active-snake-peer-1.json", "active-snake-peer-2.json"]


def test_broker_handoff_run_arena_ppo_end_to_end_and_symlink_tempdir_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """arena_ppo cleans up tempdir/symlinks and runs full canary -> prepare -> train handoff."""
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)

    # 1. Dangling symlink packet_dir / output_dir must be refused even in validate_options_only.
    dangling_pkt = tmp_path / "dangling-arena-pkt"
    dangling_pkt.symlink_to(tmp_path / "missing-target")
    with pytest.raises(FileExistsError):
        prepare_arena_ppo_packet(
            dangling_pkt,
            commit=commit,
            mode="train",
            gpu="L4",
            hours=1.0,
            allow_unmerged_commit=True,
            validate_options_only=True,
        )
    dangling_out = tmp_path / "dangling-arena-out"
    dangling_out.symlink_to(tmp_path / "missing-out-target")
    with pytest.raises(FileExistsError):
        prepare_arena_ppo_packet(
            tmp_path / "fresh-arena-pkt",
            commit=commit,
            mode="train",
            gpu="L4",
            hours=1.0,
            output_dir=dangling_out,
            allow_unmerged_commit=True,
            validate_options_only=True,
        )
    dangling_v3_out = tmp_path / "dangling-v3-out"
    dangling_v3_out.symlink_to(tmp_path / "missing-v3-out-target")
    with pytest.raises(FileExistsError):
        prepare_v3_ppo_packet(
            tmp_path / "fresh-v3-pkt",
            commit=commit,
            mode="train",
            gpu="L4",
            hours=1.0,
            output_dir=dangling_v3_out,
            allow_unmerged_commit=True,
            validate_options_only=True,
        )

    # 2. TemporaryDirectory created under validate_options_only=True is cleaned up on ValueError.
    created_temp_dirs: list[Path] = []
    real_temp_dir = subprocess_tempfile_cls = __import__("tempfile").TemporaryDirectory

    class SpyTempDir(subprocess_tempfile_cls):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_temp_dirs.append(Path(self.name))

    monkeypatch.setattr(__import__("tempfile"), "TemporaryDirectory", SpyTempDir)
    with pytest.raises(ValueError, match="hours"):
        prepare_arena_ppo_packet(
            tmp_path / "bad-arena-hours-pkt",
            commit=commit,
            mode="train",
            gpu="L4",
            hours=-2.0,
            allow_unmerged_commit=True,
            validate_options_only=True,
        )
    monkeypatch.setattr(__import__("tempfile"), "TemporaryDirectory", real_temp_dir)
    assert len(created_temp_dirs) == 1
    assert not created_temp_dirs[0].exists()

    # 3. Full end-to-end Broker.handoff_run for arena_ppo canary -> train on a single L4.
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda _s: None)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path / "colab")

    can_out = tmp_path / "arena-can-out"
    can_info = prepare_arena_ppo_packet(
        tmp_path / "arena-can-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out,
        attempt="arhand-01",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_info["manifest_path"]).read_text(encoding="utf-8"))

    if repo_root == REPO:
        prep_launcher = [sys.executable, "-m", "research.arena_ppo.prepare"]
    else:
        drv = tmp_path / "run_arena_prep.py"
        drv.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "import research.arena_ppo.prepare as p\n"
            "from research.colab_cli import supervisor as s\n"
            f"p.ROOT = Path({str(repo_root)!r})\ns.REPO = Path({str(repo_root)!r})\n"
            "raise SystemExit(p.main())\n",
            encoding="utf-8",
        )
        drv.chmod(0o755)
        prep_launcher = [str(drv)]

    job_pkt = tmp_path / "arena-train-pkt"
    job_out = tmp_path / "arena-train-out"
    spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "arena-ppo-train-l4-arhand-01",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            *prep_launcher,
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "arhand-01",
            "--packet",
            str(job_pkt),
            "--output-dir",
            str(job_out),
            "--hours",
            "1.0",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
    }

    def observer(event: str, context: dict[str, Any]) -> None:
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = tmp_path / "colab" / "remote" / session / remote["root"].lstrip("/")
        m = context["manifest"]
        if canary.is_canary(m):
            files = {name: b"{}" for name in ARENA_CANARY_REQUIRED_EXPORTS}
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
                        "cuda_decisions": 6,
                        "device": "cuda:0",
                        "package": "research/arena_ppo",
                        "caller": "research/arena_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [16, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            assert "SNAKE_COLAB_CANARY" not in m.get("env", {})
            files = {name: b"{}" for name in ARENA_TRAIN_REQUIRED_EXPORTS}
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

    supervisor.Broker(tmp_path / "lanes", binary, observer=observer).handoff_run(can_mf, spec)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in events) == 1
    assert sum(e["argv"][4] == "stop" for e in events) == 1
    assert json.loads((job_out / "receipt.json").read_text())["status"] == "PASS"
    released_rcpt = can_out / "receipt-released.json"
    assert json.loads(released_rcpt.read_text())["status"] == "PASS"
    followup = prepare_arena_ppo_packet(
        tmp_path / "arena-followup-pkt",
        commit=commit,
        mode="train",
        gpu="L4",
        hours=1.0,
        output_dir=tmp_path / "arena-followup-out",
        canary_receipt=released_rcpt,
        attempt="arhand-02",
        allow_unmerged_commit=True,
    )
    followup_mf = json.loads(Path(followup["manifest_path"]).read_text(encoding="utf-8"))
    canary.check(followup_mf, repo_root)


def test_broker_handoff_prepare_timeout_and_interrupt_kill_process_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """prepare timeout and BaseException kill the child process group and tear down live GPU."""
    real_sleep = time.sleep
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setattr(supervisor.time, "sleep", lambda s: real_sleep(min(float(s), 0.01)))
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "1.54")
    commit, _ = _make_pinned_transport_commit(monkeypatch, tmp_path)
    binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path / "colab")

    can_out = tmp_path / "can-to-out"
    can_info = prepare_v3_ppo_packet(
        tmp_path / "can-to-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out,
        attempt="prepto-01",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_info["manifest_path"]).read_text(encoding="utf-8"))

    pids_file = tmp_path / "spawned-pids.json"
    slow_prep = tmp_path / "slow_prepare.py"
    slow_prep.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"child = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(pids_file)!r}).write_text(json.dumps([os.getpid(), child.pid]))\n"
        "sys.stdout.write('slow prepare started\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    slow_prep.chmod(0o755)
    prep_log = tmp_path / "slow.prepare.log"

    # Pre-existing prepare_log_path must be refused by validate_handoff_spec.
    prep_log.write_text("existing", encoding="utf-8")
    spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-prepto-01",
        "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-out"),
        "prepare_argv": [str(slow_prep), "{canary_receipt}"],
        "prepare_cwd": str(REPO),
        "prepare_log_path": str(prep_log),
        "prepare_timeout_seconds": 1.5,
    }
    with pytest.raises(supervisor.Refused, match="prepare_log_path already exists"):
        supervisor.validate_handoff_spec(spec)
    prep_log.unlink()

    def make_canary_observer(st_path: Path, colab_root: Path) -> Any:
        def observer(event: str, context: dict[str, Any]) -> None:
            if event != "ready":
                return
            state = json.loads(st_path.read_text(encoding="utf-8"))
            session = context["cli"].session
            remote = state["runtime"][session]
            remote_root = colab_root / "remote" / session / remote["root"].lstrip("/")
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
                        "cuda_decisions": 2,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [4, 6],
                        "root": remote["root"],
                    }
                ],
            }
            st_path.write_text(json.dumps(state), encoding="utf-8")

        return observer

    with pytest.raises(supervisor.Refused, match="handoff prepare timed out"):
        supervisor.Broker(
            tmp_path / "lanes",
            binary,
            observer=make_canary_observer(state_path, tmp_path / "colab"),
        ).handoff_run(can_mf, spec)

    assert prep_log.is_file()
    spawned_pids = json.loads(pids_file.read_text(encoding="utf-8"))
    assert len(spawned_pids) == 2
    deadline = time.time() + 3.0
    for pid in spawned_pids:
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            real_sleep(0.02)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in events) == 1
    assert sum(e["argv"][4] == "stop" for e in events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []
    assert json.loads((can_out / "receipt-released.json").read_text())["status"] == "PASS"

    # Also verify BaseException (KeyboardInterrupt) during prepare inside Broker.handoff_run kills
    # the child process group AND stops/verifies the retained GPU session in finally:.
    pids_file.unlink()
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account-int")
    bin_int, state_int, log_int = _setup_fake_gpu_colab(monkeypatch, tmp_path / "colab-int")
    can_out_int = tmp_path / "can-int-out"
    can_info_int = prepare_v3_ppo_packet(
        tmp_path / "can-int-pkt",
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out_int,
        attempt="prepint-01",
        allow_unmerged_commit=True,
    )
    can_mf_int = json.loads(Path(can_info_int["manifest_path"]).read_text(encoding="utf-8"))
    orig_popen = supervisor.subprocess.Popen

    def interrupt_popen(*args: Any, **kwargs: Any) -> Any:
        proc = orig_popen(*args, **kwargs)
        if args and isinstance(args[0], list) and args[0] and args[0][0] == str(slow_prep):
            orig_comm = proc.communicate

            def raise_kbd(*_ca: Any, **_ck: Any) -> tuple[str, str]:
                wait_end = time.time() + 5.0
                while not pids_file.is_file() and time.time() < wait_end:
                    real_sleep(0.02)
                raise KeyboardInterrupt("simulated interrupt")

            proc.communicate = raise_kbd  # type: ignore[method-assign]
            _ = orig_comm
        return proc

    monkeypatch.setattr(supervisor.subprocess, "Popen", interrupt_popen)
    spec_int = {
        **spec,
        "job_name": "v3-ppo-train-l4-prepint-01",
        "job_manifest_path": str(tmp_path / "job-int-pkt" / "dispatch-manifest.json"),
        "job_output_dir": str(tmp_path / "job-int-out"),
        "prepare_log_path": None,
        "prepare_timeout_seconds": 30.0,
    }
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        supervisor.Broker(
            tmp_path / "lanes-int",
            bin_int,
            observer=make_canary_observer(state_int, tmp_path / "colab-int"),
        ).handoff_run(can_mf_int, spec_int)
    monkeypatch.setattr(supervisor.subprocess, "Popen", orig_popen)

    int_pids = json.loads(pids_file.read_text(encoding="utf-8"))
    for pid in int_pids:
        deadline = time.time() + 3.0
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            real_sleep(0.02)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    int_events = [json.loads(line) for line in log_int.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in int_events) == 1
    assert sum(e["argv"][4] == "stop" for e in int_events) == 1
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []
    int_rel = json.loads((can_out_int / "session-release.json").read_text())
    assert int_rel["stop_verified"] is True
    assert int_rel["error"] is None
    assert int_rel["handoff_phase"] == "prepare"
    int_res = json.loads((can_out_int / "handoff-result.json").read_text())
    assert int_res["phase"] == "prepare"
    assert int_res["stop_verified"] is True
    assert "KeyboardInterrupt" in int_res["error"]


def test_dispatch_sh_canary_handoff_automatic_retry_on_accounting_failure(tmp_path: Path) -> None:
    """dispatch.sh --canary-handoff retries automatically as NAME-retry-1 on accounting failure."""
    home = tmp_path / "home"
    binaries = home / ".local/bin"
    binaries.mkdir(parents=True)
    colab = binaries / "colab"
    colab.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if sys.argv[1:] != ['--auth', 'oauth2', 'sessions']:\n"
        "    raise SystemExit(99)\n"
        "print('No active sessions found on server.')\n",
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
        "    if os.environ.get('REJECT_HANDOFF_SPEC') == '1':\n"
        "        sys.stderr.write('unrecognized arguments: --handoff-spec\\n')\n"
        "        raise SystemExit(2)\n"
        "    idx = args.index('--handoff-spec')\n"
        "    spec_path = Path(args[idx + 1])\n"
        "    action = args[idx - 2]\n"
        "    manifest_path = Path(args[idx - 1])\n"
        "else:\n"
        "    spec_path = None\n"
        "    action = args[-2]\n"
        "    manifest_path = Path(args[-1])\n"
        "manifest = json.loads(manifest_path.read_text())\n"
        "if action == 'validate':\n"
        "    if os.environ.get('FAIL_VALIDATE') == '1':\n"
        "        sys.stderr.write('simulated broker validate failure\\n')\n"
        "        raise SystemExit(1)\n"
        "    raise SystemExit(0)\n"
        "if action == 'run':\n"
        "    output = Path(manifest['output_dir'])\n"
        "    output.mkdir(parents=True)\n"
        "    (output / 'manifest.json').write_text(json.dumps(manifest))\n"
        "    (output / 'rate-calibration.json').write_text(json.dumps({'status': 'PASS'}))\n"
        "    (output / 'receipt.json').write_text(json.dumps({\n"
        "        'status': 'PASS', 'stop_verified': True, 'cleanup_error': None\n"
        "    }))\n"
        "    time.sleep(0.03)\n"
        "    raise SystemExit(0)\n"
        "assert action == 'handoff-run' and spec_path is not None\n"
        "count_file = Path(os.environ['RUN_COUNT'])\n"
        "n = int(count_file.read_text()) if count_file.exists() else 0\n"
        "count_file.write_text(str(n + 1))\n"
        "output = Path(manifest['output_dir'])\n"
        "output.mkdir(parents=True)\n"
        "raw_mf = json.dumps(manifest).encode()\n"
        "(output / 'manifest.json').write_bytes(raw_mf)\n"
        "with open(os.environ['TRACE'], 'a') as tr:\n"
        "    tr.write(json.dumps({'run': n, 'output': str(output),\n"
        "                         'spec': str(spec_path)}) + '\\n')\n"
        "if n == 0:\n"
        "    (output / 'receipt.json').write_text(json.dumps({\n"
        "        'job_id': manifest['job_id'],\n"
        "        'commit': manifest['commit'],\n"
        "        'status': 'INCOMPLETE',\n"
        "        'failure_class': 'ACCOUNTING',\n"
        "        'error': \"AccountingError('assignment endpoints changed during allocation')\",\n"
        "        'cleanup_error': None,\n"
        "        'stop_verified': True,\n"
        "    }))\n"
        "    raise SystemExit(1)\n"
        "spec = json.loads(spec_path.read_text())\n"
        "(output / 'rate-calibration.json').write_text(json.dumps({'status': 'PASS'}))\n"
        "(output / 'receipt.json').write_text(json.dumps({\n"
        "    'job_id': manifest['job_id'],\n"
        "    'commit': manifest['commit'],\n"
        "    'endpoint': 'ep-l4-retry',\n"
        "    'manifest_sha256': hashlib.sha256(raw_mf).hexdigest(),\n"
        "    'status': 'COMPLETED_SESSION_RETAINED',\n"
        "    'stop_verified': False,\n"
        "    'cleanup_error': None,\n"
        "}))\n"
        "(output / 'session-release.json').write_text(json.dumps({\n"
        "    'endpoint': 'ep-l4-retry', 'stop_verified': True, 'error': None\n"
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
                "job_id": "v3-ppo-canary-l4-r01",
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
                "job_name": "v3-ppo-train-l4-r01",
                "job_manifest_path": str(tmp_path / "job-pkt" / "dispatch-manifest.json"),
                "job_output_dir": str(tmp_path / "job-output"),
                "prepare_argv": [str(prep_exe), "{canary_receipt}"],
                "prepare_cwd": str(broker),
            }
        ),
        encoding="utf-8",
    )
    trace_file = tmp_path / "trace.jsonl"
    env = dict(
        os.environ,
        HOME=str(home),
        OPS_DIR=str(ops),
        TRACE=str(trace_file),
        RUN_COUNT=str(tmp_path / "run-count.txt"),
        PATH=f"{binaries}:{os.environ['PATH']}",
        OPS_ALLOC_POLL_INTERVAL_SECONDS=".01",
        OPS_ALLOC_LOCK_TIMEOUT_SECONDS="5",
        SNAKE_DQN_PYTHON=sys.executable,
    )
    # Optional #5: --dry-run validates --handoff-spec through --broker's supervisor_launcher.
    dry_bad_broker = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "--dry-run",
            "v3-ppo-canary-l4-r01",
            str(manifest_file),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
            "--canary-handoff",
            str(spec_file),
        ],
        env={**env, "REJECT_HANDOFF_SPEC": "1"},
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert dry_bad_broker.returncode != 0
    assert "unrecognized arguments: --handoff-spec" in dry_bad_broker.stderr

    dry_ok = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "--dry-run",
            "v3-ppo-canary-l4-r01",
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
    assert dry_ok.returncode == 0, dry_ok.stderr
    assert "PASS_DRY_RUN v3-ppo-canary-l4-r01 handoff_job=v3-ppo-train-l4-r01" in dry_ok.stdout

    # MINOR #4: pre-launch failure between mkdir(ops/dispatch/<job_name>) and start() must remove
    # ops/dispatch/<job_name> so job_name is not leaked.
    prelaunch_fail = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "v3-ppo-canary-l4-prefail",
            str(manifest_file),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
            "--canary-handoff",
            str(spec_file),
        ],
        env={**env, "FAIL_VALIDATE": "1"},
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert prelaunch_fail.returncode != 0
    assert not (ops / "dispatch" / "v3-ppo-train-l4-r01").exists()

    res = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "v3-ppo-canary-l4-r01",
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
    assert res.returncode == 0, res.stderr
    assert "allocation=success" in res.stdout
    assert "v3-ppo-canary-l4-r01-retry-1.log" in res.stdout

    retry_log = ops / "logs" / "v3-ppo-canary-l4-r01-retry-1.log"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and "EXIT=" not in retry_log.read_text(encoding="utf-8"):
        time.sleep(0.02)
    assert "EXIT=0" in retry_log.read_text(encoding="utf-8")

    snap0 = ops / "dispatch" / "v3-ppo-canary-l4-r01" / "v3-ppo-canary-l4-r01.canary-handoff.json"
    snap1 = (
        ops
        / "dispatch"
        / "v3-ppo-canary-l4-r01"
        / "v3-ppo-canary-l4-r01-retry-1.canary-handoff.json"
    )
    assert snap0.is_file()
    assert snap1.is_file()
    assert (ops / "dispatch" / "v3-ppo-train-l4-r01").is_dir()
    expected_ops_target = str(ops / "manifests" / "v3-ppo-train-l4-r01.json")
    for snap in (snap0, snap1):
        snap_doc = json.loads(snap.read_text(encoding="utf-8"))
        assert snap_doc["schema"] == supervisor.CANARY_HANDOFF_SCHEMA
        assert snap_doc["job_name"] == "v3-ppo-train-l4-r01"
        assert snap_doc["job_output_dir"] == str(tmp_path / "job-output")
        assert snap_doc["job_manifest_path"] == str(tmp_path / "job-pkt" / "dispatch-manifest.json")
        assert snap_doc["ops_manifest_target"] == expected_ops_target
    assert (ops / "manifests" / "v3-ppo-train-l4-r01.json").is_file()
    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["output"] == str(can_out)
    assert rows[0]["spec"] == str(snap0)
    assert rows[1]["output"] == f"{can_out}-retry-1"
    assert rows[1]["spec"] == str(snap1)

    # MINOR #7: ops/dispatch/v3-ppo-train-l4-r01 fences colliding reuse of job_name, while an
    # unrelated flag-off dispatch still succeeds cleanly.
    other_manifest = tmp_path / "other-manifest.json"
    other_manifest.write_text(
        json.dumps(
            {
                "job_id": "v3-ppo-canary-l4-other01",
                "commit": commit,
                "output_dir": str(tmp_path / "other-output"),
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
    colliding = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "v3-ppo-train-l4-r01",
            str(other_manifest),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert colliding.returncode != 0
    assert "dispatch identity already used" in colliding.stderr

    unrelated = subprocess.run(
        [
            str(REPO / "tools/ops/dispatch.sh"),
            "v3-ppo-canary-l4-other01",
            str(other_manifest),
            "--broker",
            str(broker),
            "--cwd",
            str(broker),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert unrelated.returncode == 0, unrelated.stderr
    assert "allocation=success" in unrelated.stdout
    unrelated_log = ops / "logs" / "v3-ppo-canary-l4-other01.log"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and "EXIT=" not in unrelated_log.read_text(encoding="utf-8"):
        time.sleep(0.02)
    assert "EXIT=0" in unrelated_log.read_text(encoding="utf-8")


class _VirtualLeaseClock:
    """Deterministic virtual clock synchronized with live `colab-lease` background heartbeats."""

    def __init__(self, clock_file: Path, start: float = 1000.0) -> None:
        import threading

        self.clock_file = clock_file
        self._cond = threading.Condition()
        self._now = start
        self._written_now = start
        self._real_event_cls = threading.Event
        self._waiters: list[dict[str, Any]] = []
        self._write_clock(start)

    def _write_clock(self, value: float) -> None:
        tmp = self.clock_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"now": value}), encoding="utf-8")
        os.replace(tmp, self.clock_file)
        self._written_now = value

    def monotonic(self) -> float:
        with self._cond:
            self._now += 1e-4
            if self._now - self._written_now >= 0.05:
                self._write_clock(self._now)
            return self._now

    def time(self) -> float:
        return 1797460000.0 + self.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.advance(seconds)

    def advance(self, seconds: float) -> float:
        with self._cond:
            self._now += max(0.0, float(seconds))
            current = self._now
            self._write_clock(current)
            self._cond.notify_all()
            return current

    def make_event(self) -> Any:
        clock = self

        class _VirtualEvent:
            def __init__(self) -> None:
                self._flag = False

            def is_set(self) -> bool:
                with clock._cond:
                    return self._flag

            def set(self) -> None:
                with clock._cond:
                    self._flag = True
                    clock._cond.notify_all()

            def clear(self) -> None:
                with clock._cond:
                    self._flag = False

            def wait(self, timeout: float | None = None) -> bool:
                import threading as _th

                is_lease = _th.current_thread().name == "colab-lease"
                with clock._cond:
                    if self._flag:
                        return True
                    if timeout is None:
                        while not self._flag:
                            clock._cond.wait(timeout=0.05)
                        return self._flag
                    target = clock._now + max(0.0, float(timeout))
                    slot = {"event": self, "target": target}
                    if is_lease:
                        clock._waiters.append(slot)
                        clock._cond.notify_all()
                    try:
                        while not self._flag and clock._now < target:
                            clock._cond.wait(timeout=0.05)
                        return self._flag
                    finally:
                        if is_lease:
                            if slot in clock._waiters:
                                clock._waiters.remove(slot)
                            clock._cond.notify_all()

        return _VirtualEvent()

    def wait_for_lease_parked(self, cli: Any, real_timeout: float = 5.0) -> None:
        """Wait in real wall time until `colab-lease` finishes in-flight PUTs and parks."""
        end = time.time() + real_timeout
        with self._cond:
            while time.time() < end:
                thread = getattr(cli, "_lease_thread", None)
                stop_ev = getattr(cli, "_lease_stop", None)
                if thread is None or not thread.is_alive():
                    return
                if stop_ev is not None and stop_ev.is_set():
                    return
                if any(slot["target"] > self._now for slot in self._waiters):
                    return
                self._cond.wait(timeout=0.02)

    def advance_in_steps(
        self, cli: Any, total_seconds: float, *, step_seconds: float = 30.0
    ) -> None:
        """Advance virtual time in steps, giving `colab-lease` one full beat per step."""
        remaining = float(total_seconds)
        while remaining > 1e-9:
            self.wait_for_lease_parked(cli)
            delta = min(step_seconds, remaining)
            self.advance(delta)
            remaining -= delta
            self.wait_for_lease_parked(cli)


def _install_virtual_lease_clock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> _VirtualLeaseClock:
    """Patch colab_cli time and supervisor Event creation with `_VirtualLeaseClock`."""
    import threading
    import types

    from research.colab_cli import accounting, cli_guard, inputs, release, transfers

    clock = _VirtualLeaseClock(tmp_path / "virtual-clock.json")
    fake_time = types.SimpleNamespace(
        **{
            **vars(time),
            "monotonic": clock.monotonic,
            "time": clock.time,
            "sleep": clock.sleep,
        }
    )
    for mod in (supervisor, transfers, accounting, release, cli_guard, inputs):
        monkeypatch.setattr(mod, "time", fake_time)
    fake_threading = types.SimpleNamespace(
        **{
            **vars(threading),
            "Event": clock.make_event,
        }
    )
    monkeypatch.setattr(supervisor, "threading", fake_threading)
    return clock


def _install_multi_watchdog_fake_colab(
    base_binary: str,
    tmp_path: Path,
    clock_file: Path,
) -> str:
    """Wrap `fake_gpu_colab.py` to track every root's independent remote watchdog lease.

    Unlike `fake_colab.py` (which keys `state["runtime"]` by `session`, overwriting the
    canary's root when the handed-off job launches on the retained session), real Colab VMs
    keep the completed canary's `runtime.py` process running in its post-terminal watchdog
    loop alongside the new job's `runtime.py`. If ANY root's lease (`lease_seconds`) expires
    without either a `<root>/lease-heartbeat.json` Contents PUT or `<root>/lease.json` RPC
    renewal, that watchdog unassigns the shared session endpoint from `state["sessions"]`.
    """
    multi_wrapper = tmp_path / "fake_multi_watchdog_colab.py"
    multi_wrapper.write_text(
        f"#!{sys.executable}\n"
        "import fcntl, json, os, re, subprocess, sys\n"
        "from pathlib import Path\n"
        f"BASE = {str(base_binary)!r}\n"
        f"CLOCK_FILE = Path({str(clock_file)!r})\n"
        "STATE = Path(os.environ['FAKE_COLAB_STATE'])\n"
        "REMOTE = Path(os.environ['FAKE_COLAB_REMOTE'])\n"
        "LOCK = STATE.with_suffix('.multi-wd.lock')\n"
        "args = sys.argv[1:]\n"
        "op = args[4] if len(args) > 4 else ''\n"
        "sess = args[args.index('-s') + 1] if '-s' in args else ''\n"
        "now = json.loads(CLOCK_FILE.read_text(encoding='utf-8'))['now']\n"
        "env = os.environ.copy()\n"
        "env['FAKE_COLAB_NOW'] = str(now)\n"
        "\n"
        "def _check_and_update_pre() -> None:\n"
        "    if not STATE.exists():\n"
        "        return\n"
        "    st = json.loads(STATE.read_text(encoding='utf-8'))\n"
        "    wds = st.setdefault('multi_watchdogs', {})\n"
        "    for root_key, wd in list(wds.items()):\n"
        "        if wd.get('unassigned'):\n"
        "            continue\n"
        "        if now - float(wd['renewed_at']) > float(wd['lease_seconds']):\n"
        "            wd['unassigned'] = True\n"
        "            wd['expired_at'] = now\n"
        "            for ep, rec in list(st.get('sessions', {}).items()):\n"
        "                if rec.get('name') == wd['session']:\n"
        "                    del st['sessions'][ep]\n"
        "                    st['rate'] = 0.0\n"
        "                    st.setdefault('watchdog_unassigned', []).append({\n"
        "                        'root': root_key,\n"
        "                        'generation': wd['generation'],\n"
        "                        'endpoint': ep,\n"
        "                        'renewed_at': wd['renewed_at'],\n"
        "                        'expired_at': now,\n"
        "                    })\n"
        "    STATE.write_text(json.dumps(st, sort_keys=True), encoding='utf-8')\n"
        "\n"
        "def _update_post(rc: int) -> None:\n"
        "    if rc != 0 or not STATE.exists():\n"
        "        return\n"
        "    st = json.loads(STATE.read_text(encoding='utf-8'))\n"
        "    wds = st.setdefault('multi_watchdogs', {})\n"
        "    if op == 'stop':\n"
        "        for wd in wds.values():\n"
        "            if wd.get('session') == sess:\n"
        "                wd['unassigned'] = True\n"
        "    elif op == 'upload' and len(args) >= 2:\n"
        "        dest = args[-1]\n"
        "        if dest.endswith('/lease-heartbeat.json'):\n"
        "            root_key = str(Path(dest).parent)\n"
        "            hb_file = REMOTE / sess / dest.lstrip('/')\n"
        "            if hb_file.is_file() and root_key in wds:\n"
        "                hb = json.loads(hb_file.read_text(encoding='utf-8'))\n"
        "                wd = wds[root_key]\n"
        "                if (\n"
        "                    str(hb.get('generation')) == str(wd['generation'])\n"
        "                    and hb.get('renewal_clock') == 'contents-mtime'\n"
        "                    and not wd.get('unassigned')\n"
        "                ):\n"
        "                    wd['renewed_at'] = now\n"
        "                    wd['heartbeat_puts'] = int(wd.get('heartbeat_puts', 0)) + 1\n"
        "    elif op == 'exec' and '-f' in args:\n"
        "        code_file = Path(args[args.index('-f') + 1])\n"
        "        if code_file.is_file():\n"
        "            code = code_file.read_text(encoding='utf-8')\n"
        "            if (\n"
        "                'spec.json' in code\n"
        "                and 'runtime.py' in code\n"
        "                and 'subprocess.Popen' in code\n"
        "            ):\n"
        "                m_root = re.search(\n"
        '                    r"root=Path\\(([\'\\"])(/content/snake-cli/[^\'\\"]+)\\1\\)",\n'
        "                    code,\n"
        "                )\n"
        "                m_gen = re.search(r\"'generation': '([^']+)'\", code)\n"
        "                m_lease = re.search(r\"'lease_seconds': ([0-9.]+)\", code)\n"
        "                if m_root and m_gen and m_lease:\n"
        "                    rk = m_root.group(2)\n"
        "                    wds[rk] = {\n"
        "                        'session': sess,\n"
        "                        'generation': m_gen.group(1),\n"
        "                        'lease_seconds': float(m_lease.group(1)),\n"
        "                        'renewed_at': now,\n"
        "                        'heartbeat_puts': 0,\n"
        "                        'exec_renewals': 0,\n"
        "                        'unassigned': False,\n"
        "                    }\n"
        "                # Persist actual release-credential.json files on fake remote FS.\n"
        '                m_sec = re.search(r"secret=Path\\(([\'\\"])([^\'\\"]+)\\1\\)", code)\n'
        "                if m_root and m_sec:\n"
        "                    src_c = REMOTE / sess / m_sec.group(2).lstrip('/')\n"
        "                    dst_c = (\n"
        "                        REMOTE\n"
        "                        / sess\n"
        "                        / m_root.group(2).lstrip('/')\n"
        "                        / 'release-credential.json'\n"
        "                    )\n"
        "                    if src_c.is_file():\n"
        "                        dst_c.parent.mkdir(parents=True, exist_ok=True)\n"
        "                        dst_c.write_bytes(src_c.read_bytes())\n"
        "                        dst_c.chmod(0o600)\n"
        "                        src_c.unlink(missing_ok=True)\n"
        "                    old_rks = re.findall(r\"'/content/snake-cli/[0-9a-f]+'\", code)\n"
        "                    for old_rk in old_rks:\n"
        '                        ork = old_rk.strip("\'")\n'
        "                        if ork != m_root.group(2) and dst_c.is_file():\n"
        "                            odst = (\n"
        "                                REMOTE\n"
        "                                / sess\n"
        "                                / ork.lstrip('/')\n"
        "                                / 'release-credential.json'\n"
        "                            )\n"
        "                            odst.parent.mkdir(parents=True, exist_ok=True)\n"
        "                            odst.write_bytes(dst_c.read_bytes())\n"
        "                            odst.chmod(0o600)\n"
        "            if (\n"
        "                \"/'release-credential.json'\" in code\n"
        "                and 'p=Path(' in code\n"
        "                and 'p.chmod(0o600)' in code\n"
        "            ):\n"
        "                m_p = re.search(\n"
        '                    r"p=Path\\(([\'\\"])(/content/snake-cli-[^\'\\"]+)\\1\\)",\n'
        "                    code,\n"
        "                )\n"
        "                if m_p:\n"
        "                    src_c = REMOTE / sess / m_p.group(2).lstrip('/')\n"
        "                    if src_c.is_file():\n"
        "                        payload = src_c.read_bytes()\n"
        '                        rks = re.findall(r"/content/snake-cli/[0-9a-f]+", code)\n'
        "                        for rk in rks:\n"
        "                            odst = (\n"
        "                                REMOTE\n"
        "                                / sess\n"
        "                                / rk.lstrip('/')\n"
        "                                / 'release-credential.json'\n"
        "                            )\n"
        "                            odst.parent.mkdir(parents=True, exist_ok=True)\n"
        "                            odst.write_bytes(payload)\n"
        "                            odst.chmod(0o600)\n"
        "                        src_c.unlink(missing_ok=True)\n"
        "            for rk, wd in wds.items():\n"
        "                if wd.get('unassigned') or wd.get('session') != sess:\n"
        "                    continue\n"
        "                has_renew = (\n"
        "                    'renew_lease(' in code\n"
        "                    or ('read_state(' in code and 'renew=True' in code)\n"
        "                    or \"/'lease.json'\" in code\n"
        "                )\n"
        "                if rk in code and has_renew:\n"
        "                    wd['renewed_at'] = now\n"
        "                    wd['exec_renewals'] = int(wd.get('exec_renewals', 0)) + 1\n"
        "    STATE.write_text(json.dumps(st, sort_keys=True), encoding='utf-8')\n"
        "\n"
        "with LOCK.open('a+') as lf:\n"
        "    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "    try:\n"
        "        _check_and_update_pre()\n"
        "    finally:\n"
        "        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)\n"
        "proc = subprocess.run([BASE, *args], env=env)\n"
        "with LOCK.open('a+') as lf:\n"
        "    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "    try:\n"
        "        _update_post(proc.returncode)\n"
        "    finally:\n"
        "        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)\n"
        "raise SystemExit(proc.returncode)\n",
        encoding="utf-8",
    )
    multi_wrapper.chmod(0o755)
    return str(multi_wrapper)


def test_handoff_keeps_canary_watchdog_alive_across_staging_longer_than_lease_seconds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduce 2026-12-16 live failure: m2 staging >180s lease must not expire canary watchdog."""
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)
    clock = _install_virtual_lease_clock(monkeypatch, tmp_path)
    base_binary, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)
    binary = _install_multi_watchdog_fake_colab(base_binary, tmp_path, clock.clock_file)

    canary_pkt = tmp_path / "canary-pkt"
    canary_out = tmp_path / "canary-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=canary_out,
        attempt="fix3-repro-01",
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))
    assert supervisor.validate(canary_manifest)["lease_seconds"] == 180.0

    job_pkt = tmp_path / "train-pkt"
    job_out = tmp_path / "train-out"
    if repo_root == REPO:
        prepare_launcher = [sys.executable, "-m", "research.v3_ppo.prepare"]
    else:
        prep_driver = tmp_path / "run_v3_prepare_repro.py"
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
        "job_name": "v3-ppo-train-l4-fix3-repro-01",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            *prepare_launcher,
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "fix3-repro-01",
            "--packet",
            str(job_pkt),
            "--output-dir",
            str(job_out),
            "--hours",
            "4.0",
            "--net-size",
            "S",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
        "prepare_log_path": str(tmp_path / "train.prepare.log"),
        "prepare_timeout_seconds": 300.0,
        "max_job_timeout_minutes": 300.0,
    }

    # Simulate the >180s multi-phase transition and staging profile from 2026-12-16:
    # - 75s during m2 local input staging + 205s during m2 source-fetch = 280s (> 180s lease),
    # - PLUS if any foreground `colab exec` touches `lease.json` while inside `staging_controls`
    #   (the exact 165s SOURCE_CONTROL_SECONDS hang from the live run), simulate a 165s hang.
    active_job_id = {"current": ""}
    staging_exec_renewals_attempted: list[str] = []
    orig_call_once = supervisor.CLI._call_once

    def slow_staging_call_once(self: supervisor.CLI, *args: str, timeout: float) -> str:
        is_train = active_job_id["current"] == "v3-ppo-train-l4-fix3-repro-01"
        in_staging = getattr(self._control_context, "deadline", float("inf")) != float("inf")
        if is_train and args and args[0] == "upload" and args[-1].endswith("/source.py"):
            result = orig_call_once(self, *args, timeout=timeout)
            clock.advance_in_steps(self, 75.0, step_seconds=30.0)
            return result
        if is_train and args and args[0] == "exec" and "-f" in args:
            code = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
            if "SNAKE_SOURCE_DELIVERY" in code:
                # MainThread is blocked for 205s (> 180s canary lease_seconds) inside source-fetch.
                clock.advance_in_steps(self, 205.0, step_seconds=30.0)
                return orig_call_once(self, *args, timeout=timeout)
            if in_staging and "/'lease.json'" in code:
                staging_exec_renewals_attempted.append(code)
                clock.advance_in_steps(self, 165.0, step_seconds=30.0)
                raise subprocess.TimeoutExpired(cmd=["colab", "exec"], timeout=165.0)
        return orig_call_once(self, *args, timeout=timeout)

    monkeypatch.setattr(supervisor.CLI, "_call_once", slow_staging_call_once)

    def observer(event: str, context: dict[str, Any]) -> None:
        m = context["manifest"]
        active_job_id["current"] = m["job_id"]
        if event != "ready":
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        session = context["cli"].session
        remote = state["runtime"][session]
        remote_root = tmp_path / "remote" / session / remote["root"].lstrip("/")
        if canary.is_canary(m):
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":10.0}',
                "ruler_result.json": b'{"status":"ok"}',
                "config.json": b'{"schema":"v3"}',
                "train_result.json": b'{"status":"ok"}',
                "checkpoints/latest_manifest.json": b'{"latest":null}',
            }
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
                        "cuda_decisions": 4,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            files = {
                "config.json": b'{"schema":"v3-train"}',
                "train_result.json": b'{"status":"ok"}',
                "checkpoints/latest_manifest.json": b'{"latest":"u1"}',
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
            }
        state_path.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")

    broker = supervisor.Broker(tmp_path / "lanes", binary, observer=observer)
    broker.handoff_run(canary_manifest, handoff_spec)

    # Zero kernel exec lease renewals were submitted during staging_controls.
    assert staging_exec_renewals_attempted == []

    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert final_state.get("watchdog_unassigned", []) == []
    canary_rcpt = json.loads((canary_out / "receipt.json").read_text(encoding="utf-8"))
    train_rcpt = json.loads((job_out / "receipt.json").read_text(encoding="utf-8"))
    handoff_res = json.loads((canary_out / "handoff-result.json").read_text(encoding="utf-8"))
    upload_meas = json.loads((job_out / "upload-measurement.json").read_text(encoding="utf-8"))

    assert upload_meas["elapsed_seconds"] >= 280.0
    assert canary_rcpt["status"] == "COMPLETED_SESSION_RETAINED"
    assert train_rcpt["status"] == "PASS"
    assert train_rcpt["stop_verified"] is True
    assert handoff_res["phase"] == "completed"
    assert handoff_res["job_status"] == "PASS"
    assert handoff_res["stop_verified"] is True

    old_root_key = "/content/snake-cli/" + canary_rcpt["generation"]
    new_root_key = "/content/snake-cli/" + train_rcpt["generation"]
    wds = final_state["multi_watchdogs"]
    assert wds[old_root_key]["heartbeat_puts"] >= 6
    assert wds[new_root_key]["heartbeat_puts"] >= 6

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in events) == 1
    assert sum(e["argv"][4] == "stop" for e in events) == 1


def test_handoff_retained_lease_respects_deadline_rotates_credential_and_cleans_up_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Retained heartbeats stop at cli.deadline, sync 0o600 tokens, and clean up on failure."""
    # --- Part 1: Heartbeats cover both roots before cli.deadline and stop at cli.deadline ---
    case1 = tmp_path / "deadline-fence"
    case1.mkdir()
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case1 / "account")
    clock1 = _install_virtual_lease_clock(monkeypatch, case1)
    base_bin1, state_path1, _ = _setup_fake_gpu_colab(monkeypatch, case1)
    bin1 = _install_multi_watchdog_fake_colab(base_bin1, case1, clock1.clock_file)

    cli = supervisor.CLI(bin1, case1 / "sessions.json", "snake-deadline-fence")
    cli.deadline = clock1.monotonic() + 600.0
    cli.call("new", "-s", cli.session, "--gpu", "L4")
    endpoint1 = json.loads(cli.config.read_text(encoding="utf-8"))[cli.session]["endpoint"]

    old_root = "/content/snake-cli/" + ("1" * 32)
    new_root = "/content/snake-cli/" + ("2" * 32)
    st1 = json.loads(state_path1.read_text(encoding="utf-8"))
    now0 = clock1.monotonic()
    st1["multi_watchdogs"] = {
        old_root: {
            "session": cli.session,
            "generation": "1" * 32,
            "lease_seconds": 180.0,
            "renewed_at": now0,
            "heartbeat_puts": 0,
            "exec_renewals": 0,
            "unassigned": False,
        },
        new_root: {
            "session": cli.session,
            "generation": "2" * 32,
            "lease_seconds": 180.0,
            "renewed_at": now0,
            "heartbeat_puts": 0,
            "exec_renewals": 0,
            "unassigned": False,
        },
    }
    state_path1.write_text(json.dumps(st1, sort_keys=True), encoding="utf-8")
    for rk in (old_root, new_root):
        (case1 / "remote" / cli.session / rk.lstrip("/")).mkdir(parents=True, exist_ok=True)

    # Bound session deadline to +75s: heartbeats at +0s, +30s, +60s succeed, then STOP after +75s.
    cli.deadline = now0 + 75.0
    cli._retained_leases.append((old_root, "1" * 32, 180.0))
    cli.start_lease(new_root, "2" * 32, 180.0)
    try:
        clock1.advance_in_steps(cli, 60.0, step_seconds=30.0)
        st_mid = json.loads(state_path1.read_text(encoding="utf-8"))
        puts_old_before_cap = st_mid["multi_watchdogs"][old_root]["heartbeat_puts"]
        puts_new_before_cap = st_mid["multi_watchdogs"][new_root]["heartbeat_puts"]
        assert puts_old_before_cap >= 2
        assert puts_new_before_cap >= 2
        assert endpoint1 in st_mid["sessions"]

        # Advance 220s past +75s deadline (> 180s lease_seconds after last beat at <=75s).
        clock1.advance_in_steps(cli, 220.0, step_seconds=30.0)
        # Trigger one read with cleanup_mode so the fake provider evaluates watchdog expiry at now.
        cli.cleanup_mode = True
        remaining_sessions = cli.sessions()
        cli.cleanup_mode = False
        st_after = json.loads(state_path1.read_text(encoding="utf-8"))
        # No heartbeat was permitted once now >= cli.deadline (now0 + 75.0).
        assert st_after["multi_watchdogs"][old_root]["renewed_at"] < cli.deadline
        assert st_after["multi_watchdogs"][new_root]["renewed_at"] < cli.deadline
        assert remaining_sessions == {}
        assert len(st_after.get("watchdog_unassigned", [])) >= 1
    finally:
        cli.stop_lease(wait=True)
        cli._retained_leases.clear()

    # --- Part 2: Credential rotation syncs 0o600 token to old_root & failed m2 verifies stop ---
    case2 = tmp_path / "fail-cleanup"
    case2.mkdir()
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case2 / "account")
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, case2)
    clock2 = _install_virtual_lease_clock(monkeypatch, case2)
    base_bin2, state_path2, log_path2 = _setup_fake_gpu_colab(monkeypatch, case2)
    bin2 = _install_multi_watchdog_fake_colab(base_bin2, case2, clock2.clock_file)

    can_pkt2 = case2 / "can-pkt"
    can_out2 = case2 / "can-out"
    can_info2 = prepare_v3_ppo_packet(
        can_pkt2,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out2,
        attempt="fix3-safe-02",
        allow_unmerged_commit=True,
    )
    can_mf2 = json.loads(Path(can_info2["manifest_path"]).read_text(encoding="utf-8"))

    job_pkt2 = case2 / "train-pkt"
    job_out2 = case2 / "train-out"
    if repo_root == REPO:
        prep_launcher2 = [sys.executable, "-m", "research.v3_ppo.prepare"]
    else:
        prep_drv2 = case2 / "run_v3_prepare_safe.py"
        prep_drv2.write_text(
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
        prep_drv2.chmod(0o755)
        prep_launcher2 = [str(prep_drv2)]

    spec2 = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-fix3-safe-02",
        "job_manifest_path": str(job_pkt2 / "dispatch-manifest.json"),
        "job_output_dir": str(job_out2),
        "prepare_argv": [
            *prep_launcher2,
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "fix3-safe-02",
            "--packet",
            str(job_pkt2),
            "--output-dir",
            str(job_out2),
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
        "prepare_timeout_seconds": 300.0,
        "max_job_timeout_minutes": 240.0,
    }

    from research.colab_cli import release as release_mod

    mint_counter = [0]
    orig_mint = release_mod.mint_release_credential

    def distinct_mint(
        oauth_python: str | Path,
        endpoint: str,
        min_valid_seconds: float,
        *,
        timeout: float = 150,
    ) -> dict[str, Any]:
        cred = orig_mint(oauth_python, endpoint, min_valid_seconds, timeout=timeout)
        mint_counter[0] += 1
        return {
            **cred,
            "access_token": f"fake-distinct-token-{mint_counter[0]:04d}-" + ("x" * 24),
            "expires_at": clock2.time() + 3600.0 + mint_counter[0],
        }

    monkeypatch.setattr(release_mod, "mint_release_credential", distinct_mint)

    captured_cli: list[supervisor.CLI] = []
    observed_synced_tokens: list[tuple[str, str, int]] = []

    def observer2(event: str, context: dict[str, Any]) -> None:
        m = context["manifest"]
        cli_obj: supervisor.CLI = context["cli"]
        if cli_obj not in captured_cli:
            captured_cli.append(cli_obj)
        if event == "runtime_started" and not canary.is_canary(m):
            # After m2's initial RPC + calibrate_rate, old_root holds m2's rotated 0o600 token.
            can_gen = json.loads((can_out2 / "receipt.json").read_text(encoding="utf-8"))[
                "generation"
            ]
            old_cred_file = (
                case2
                / "remote"
                / cli_obj.session
                / "content"
                / "snake-cli"
                / can_gen
                / "release-credential.json"
            )
            new_cred_file = (
                case2
                / "remote"
                / cli_obj.session
                / "content"
                / "snake-cli"
                / context["generation"]
                / "release-credential.json"
            )
            old_doc = json.loads(old_cred_file.read_text(encoding="utf-8"))
            new_doc = json.loads(new_cred_file.read_text(encoding="utf-8"))
            observed_synced_tokens.append(
                (
                    old_doc["access_token"],
                    new_doc["access_token"],
                    old_cred_file.stat().st_mode & 0o777,
                )
            )
            # Now simulate an m2 staging failure after 190s (>180s) of slow work.
            clock2.advance_in_steps(cli_obj, 190.0, step_seconds=30.0)
            monkeypatch.setenv("FAKE_COLAB_MODE", "github_identity_mismatch")
            return
        if event == "ready" and canary.is_canary(m):
            st = json.loads(state_path2.read_text(encoding="utf-8"))
            remote = st["runtime"][cli_obj.session]
            remote_root = case2 / "remote" / cli_obj.session / remote["root"].lstrip("/")
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":8.0}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            }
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
                        "cuda_decisions": 4,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
            state_path2.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")

    broker2 = supervisor.Broker(case2 / "lanes", bin2, observer=observer2)
    with pytest.raises(supervisor.Refused, match="INCOMPLETE"):
        broker2.handoff_run(can_mf2, spec2)

    assert len(observed_synced_tokens) == 1
    old_tok, new_tok, old_mode = observed_synced_tokens[0]
    assert old_tok == new_tok
    assert "fake-distinct-token-0002-" in old_tok
    assert old_mode == 0o600

    assert len(captured_cli) == 1
    reused_cli = captured_cli[0]
    if reused_cli._lease_thread is not None:
        reused_cli._lease_thread.join(timeout=2.0)
        assert not reused_cli._lease_thread.is_alive()
    assert reused_cli._retained_leases == []

    st2_final = json.loads(state_path2.read_text(encoding="utf-8"))
    assert st2_final.get("watchdog_unassigned", []) == []
    assert st2_final["sessions"] == {}
    assert list(supervisor.ACCOUNT_ROOT.glob("active-*.json")) == []
    assert list(supervisor.ACCOUNT_ROOT.glob("pending-*.json")) == []
    train_rcpt2 = json.loads((job_out2 / "receipt.json").read_text(encoding="utf-8"))
    handoff_res2 = json.loads((can_out2 / "handoff-result.json").read_text(encoding="utf-8"))
    sess_rel2 = json.loads((can_out2 / "session-release.json").read_text(encoding="utf-8"))
    assert train_rcpt2["status"] == "INCOMPLETE"
    assert train_rcpt2["stop_verified"] is True
    assert handoff_res2["stop_verified"] is True
    assert sess_rel2["stop_verified"] is True
    ev2 = [json.loads(line) for line in log_path2.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev2) == 1
    assert sum(e["argv"][4] == "stop" for e in ev2) == 1


def test_handoff_pre_execute_failure_stops_retained_lease_before_teardown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MAJOR regression: any pre-execute Broker.run failure stops colab-lease before teardown."""
    # --- Part 1: Direct Broker.run pre-admission UPLOAD_CAP failure stops & clears colab-lease ---
    case1 = tmp_path / "direct-upload-cap"
    case1.mkdir()
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case1 / "account")
    commit, _ = _make_pinned_transport_commit(monkeypatch, case1)
    clock1 = _install_virtual_lease_clock(monkeypatch, case1)
    base_bin1, state_path1, _ = _setup_fake_gpu_colab(monkeypatch, case1)
    bin1 = _install_multi_watchdog_fake_colab(base_bin1, case1, clock1.clock_file)

    cli1 = supervisor.CLI(bin1, case1 / "sessions.json", "snake-pre-exec-direct")
    cli1.deadline = clock1.monotonic() + 600.0
    cli1.call("new", "-s", cli1.session, "--gpu", "L4")
    ep1 = json.loads(cli1.config.read_text(encoding="utf-8"))[cli1.session]["endpoint"]
    old_root1 = "/content/snake-cli/" + ("a" * 32)
    (case1 / "remote" / cli1.session / old_root1.lstrip("/")).mkdir(parents=True, exist_ok=True)
    st1 = json.loads(state_path1.read_text(encoding="utf-8"))
    st1["multi_watchdogs"] = {
        old_root1: {
            "session": cli1.session,
            "generation": "a" * 32,
            "lease_seconds": 180.0,
            "renewed_at": clock1.monotonic(),
            "heartbeat_puts": 0,
            "exec_renewals": 0,
            "unassigned": False,
        }
    }
    state_path1.write_text(json.dumps(st1, sort_keys=True), encoding="utf-8")

    cli1._retained_leases.append((old_root1, "a" * 32, 180.0))
    cli1.start_lease(old_root1, "a" * 32, 180.0)
    clock1.wait_for_lease_parked(cli1)

    in_file = case1 / "input.bin"
    in_file.write_bytes(b"small")
    tiny_cap_manifest = {
        "job_id": "pre-exec-upload-cap",
        "commit": commit,
        "script": "research/colab_cli/acceptance_probe.sh",
        "requirements": {"gpu": "L4", "min_vcpu": 1, "est_minutes": 1.0},
        "timeout_minutes": 3.0,
        "budget": {"rate_units_per_hour": 2.73, "unit_cap": 1.0, "reserve_units": 0.0},
        "output_dir": str(case1 / "upload-cap-out"),
        "env": {"FAKE_JOB": "1"},
        "inputs": [
            {
                "path": str(in_file),
                "dest": "input.bin",
                "sha256": hashlib.sha256(in_file.read_bytes()).hexdigest(),
            }
        ],
        "lease_seconds": 180,
        # runtime.py in staging exceeds 64 bytes -> raises ClassifiedFailure(UPLOAD_CAP) pre-1886.
        "max_export_bytes": 64,
    }
    retained1: dict[str, Any] = {
        "cli": cli1,
        "endpoint": ep1,
        "completed": [(old_root1, "a" * 32)],
        "deadline": clock1.monotonic() + 500.0,
        "retain_after": False,
    }
    from research.colab_cli.failures import ClassifiedFailure

    broker1 = supervisor.Broker(case1 / "lanes", bin1)
    with pytest.raises(ClassifiedFailure):
        broker1.run(tiny_cap_manifest, retained1)

    # Immediately upon Broker.run raising (without any outer handoff_run/chain finally),
    # colab-lease must already be signaled to stop and _retained_leases cleared.
    assert cli1._lease_stop.is_set() is True
    assert cli1._retained_leases == []
    if cli1._lease_thread is not None:
        cli1._lease_thread.join(timeout=2.0)
        assert not cli1._lease_thread.is_alive()
    puts_after_fail1 = json.loads(state_path1.read_text(encoding="utf-8"))["multi_watchdogs"][
        old_root1
    ]["heartbeat_puts"]
    clock1.advance(60.0)
    assert (
        json.loads(state_path1.read_text(encoding="utf-8"))["multi_watchdogs"][old_root1][
            "heartbeat_puts"
        ]
        == puts_after_fail1
    )

    # --- Part 2: Full handoff_run where m2 fails pre-execute (both pre-lock & admission) ---
    for fail_kind in ("input_preflight", "admit_account"):
        sub = tmp_path / f"handoff-{fail_kind}"
        sub.mkdir()
        monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", sub / "account")
        monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
        sub_commit, sub_repo = _make_pinned_transport_commit(monkeypatch, sub)
        sub_clock = _install_virtual_lease_clock(monkeypatch, sub)
        sub_base_bin, sub_state_path, sub_log_path = _setup_fake_gpu_colab(monkeypatch, sub)
        sub_bin = _install_multi_watchdog_fake_colab(sub_base_bin, sub, sub_clock.clock_file)

        can_pkt = sub / "can-pkt"
        can_out = sub / "can-out"
        can_info = prepare_v3_ppo_packet(
            can_pkt,
            commit=sub_commit,
            mode="canary",
            gpu="L4",
            output_dir=can_out,
            attempt=f"fix4-{fail_kind[:6]}",
            allow_unmerged_commit=True,
        )
        can_mf = json.loads(Path(can_info["manifest_path"]).read_text(encoding="utf-8"))

        job_pkt = sub / "train-pkt"
        job_out = sub / "train-out"
        if sub_repo == REPO:
            prep_cmd = [sys.executable, "-m", "research.v3_ppo.prepare"]
        else:
            drv = sub / "run_prep.py"
            drv.write_text(
                f"#!{sys.executable}\n"
                "import sys\nfrom pathlib import Path\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "import research.v3_ppo.prepare as p\n"
                "from research.colab_cli import supervisor as s\n"
                f"p.ROOT = Path({str(sub_repo)!r})\n"
                f"s.REPO = Path({str(sub_repo)!r})\n"
                "raise SystemExit(p.main())\n",
                encoding="utf-8",
            )
            drv.chmod(0o755)
            prep_cmd = [str(drv)]

        target_job_name = f"v3-ppo-train-l4-fix4-{fail_kind[:6]}"
        spec = {
            "schema": supervisor.CANARY_HANDOFF_SCHEMA,
            "job_name": target_job_name,
            "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
            "job_output_dir": str(job_out),
            "prepare_argv": [
                *prep_cmd,
                "--mode",
                "train",
                "--gpu",
                "L4",
                "--commit",
                sub_commit,
                "--attempt",
                f"fix4-{fail_kind[:6]}",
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
            "prepare_timeout_seconds": 300.0,
            "max_job_timeout_minutes": 240.0,
        }

        from research.colab_cli import accounting as accounting_mod

        orig_preflight = supervisor.input_preflight
        orig_admit = accounting_mod.admit_account
        orig_stop_verified = supervisor.stop_verified
        puts_at_failure: list[int] = []
        teardown_checks: list[tuple[bool, list[Any], int, int]] = []

        def _record_old_puts() -> int:
            st_cur = json.loads(sub_state_path.read_text(encoding="utf-8"))
            can_gen = json.loads((can_out / "receipt.json").read_text(encoding="utf-8"))[
                "generation"
            ]
            return int(st_cur["multi_watchdogs"]["/content/snake-cli/" + can_gen]["heartbeat_puts"])

        with monkeypatch.context() as mp:
            if fail_kind == "input_preflight":

                def fail_m2_preflight(m: dict[str, Any]) -> Any:
                    if not canary.is_canary(m):
                        puts_at_failure.append(_record_old_puts())
                        raise supervisor.Refused("simulated pre-lock input_preflight failure")
                    return orig_preflight(m)

                mp.setattr(supervisor, "input_preflight", fail_m2_preflight)
            else:

                def fail_m2_admit(*args: Any, **kwargs: Any) -> Any:
                    if (can_out / "receipt.json").is_file():
                        puts_at_failure.append(_record_old_puts())
                        raise supervisor.Refused("simulated pre-execute admit_account refusal")
                    return orig_admit(*args, **kwargs)

                mp.setattr(accounting_mod, "admit_account", fail_m2_admit)

            orig_broker_run = supervisor.Broker.run

            def spy_broker_run(
                self_b: supervisor.Broker,
                manifest: dict[str, Any],
                retained: dict[str, Any] | None = None,
            ) -> None:
                try:
                    orig_broker_run(self_b, manifest, retained)
                except BaseException:
                    if retained and retained.get("cli"):
                        r_cli: supervisor.CLI = retained["cli"]
                        # Advance 45s right after Broker.run fails before outer teardown runs:
                        # colab-lease must ALREADY be stopped so zero extra lease PUTs fire.
                        puts_before_wait = _record_old_puts()
                        sub_clock.advance(45.0)
                        if r_cli._lease_thread is not None:
                            r_cli._lease_thread.join(timeout=1.0)
                        puts_after_wait = _record_old_puts()
                        assert r_cli._lease_stop.is_set() is True
                        assert r_cli._retained_leases == []
                        assert puts_after_wait == puts_before_wait
                    raise

            mp.setattr(supervisor.Broker, "run", spy_broker_run)

            def checked_stop_verified(c: supervisor.CLI, ep: str) -> None:
                puts_before = _record_old_puts()
                sub_clock.advance(45.0)
                puts_after = _record_old_puts()
                teardown_checks.append(
                    (c._lease_stop.is_set(), list(c._retained_leases), puts_before, puts_after)
                )
                orig_stop_verified(c, ep)

            mp.setattr(supervisor, "stop_verified", checked_stop_verified)

            def sub_observer(event: str, context: dict[str, Any]) -> None:
                m = context["manifest"]
                if event == "ready" and canary.is_canary(m):
                    st = json.loads(sub_state_path.read_text(encoding="utf-8"))
                    remote = st["runtime"][context["cli"].session]
                    r_root = sub / "remote" / context["cli"].session / remote["root"].lstrip("/")
                    files = {
                        "canary_checks.json": b'{"default_eval_wall_seconds":9.0}',
                        "ruler_result.json": b"{}",
                        "config.json": b"{}",
                        "train_result.json": b"{}",
                        "checkpoints/latest_manifest.json": b"{}",
                    }
                    inv = _write_remote_exports(r_root, files)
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
                                "cuda_decisions": 4,
                                "device": "cuda:0",
                                "package": "research/v3_ppo",
                                "caller": "research/v3_ppo/ruler.py",
                                "operation": "torch.argmax",
                                "shape": [8, 6],
                                "root": remote["root"],
                            }
                        ],
                    }
                    sub_state_path.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")

            sub_broker = supervisor.Broker(sub / "lanes", sub_bin, observer=sub_observer)
            with pytest.raises(supervisor.Refused, match=f"simulated.*{fail_kind.split('_')[0]}"):
                sub_broker.handoff_run(can_mf, spec)

        assert len(puts_at_failure) == 1
        assert len(teardown_checks) == 1
        stop_set, leases_at_teardown, p_before, p_after = teardown_checks[0]
        assert stop_set is True
        assert leases_at_teardown == []
        assert p_before == p_after == puts_at_failure[0]
        handoff_doc = json.loads((can_out / "handoff-result.json").read_text(encoding="utf-8"))
        rel_doc = json.loads((can_out / "session-release.json").read_text(encoding="utf-8"))
        assert handoff_doc["stop_verified"] is True
        assert rel_doc["stop_verified"] is True
        sub_ev = [json.loads(ln) for ln in sub_log_path.read_text(encoding="utf-8").splitlines()]
        assert sum(e["argv"][4] == "new" for e in sub_ev) == 1
        assert sum(e["argv"][4] == "stop" for e in sub_ev) == 1


def test_handoff_credential_rotations_cover_pre_prepare_and_in_job_with_0o600_tempfiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MINOR #2 & #3(a,b): pre-prepare + in-job credential syncs create 0o600 .rotation.tmp."""
    import builtins

    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", tmp_path / "account")
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)
    clock = _install_virtual_lease_clock(monkeypatch, tmp_path)
    base_bin, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, tmp_path)
    binary = _install_multi_watchdog_fake_colab(base_bin, tmp_path, clock.clock_file)

    can_pkt = tmp_path / "can-pkt"
    can_out = tmp_path / "can-out"
    can_info = prepare_v3_ppo_packet(
        can_pkt,
        commit=commit,
        mode="canary",
        gpu="L4",
        output_dir=can_out,
        attempt="fix4-rot-01",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_info["manifest_path"]).read_text(encoding="utf-8"))

    job_pkt = tmp_path / "train-pkt"
    job_out = tmp_path / "train-out"
    prepare_cred_obs = tmp_path / "prepare-cred-observation.json"
    prep_wrapper = tmp_path / "run_prepare_and_inspect_cred.py"
    prep_wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "import research.v3_ppo.prepare as p\n"
        "from research.colab_cli import supervisor as s\n"
        f"p.ROOT = Path({str(repo_root)!r})\n"
        f"s.REPO = Path({str(repo_root)!r})\n"
        "rcpt_idx = sys.argv.index('--canary-receipt') + 1\n"
        "rcpt = json.loads(Path(sys.argv[rcpt_idx]).read_text(encoding='utf-8'))\n"
        f"rem = Path({str(tmp_path / 'remote')!r}) / rcpt['session']\n"
        "cred = rem / 'content' / 'snake-cli' / rcpt['generation'] / 'release-credential.json'\n"
        "doc = json.loads(cred.read_text(encoding='utf-8'))\n"
        "obs = {'token': doc['access_token'], 'mode': cred.stat().st_mode & 0o777}\n"
        f"Path({str(prepare_cred_obs)!r}).write_text(json.dumps(obs), encoding='utf-8')\n"
        "raise SystemExit(p.main())\n",
        encoding="utf-8",
    )
    prep_wrapper.chmod(0o755)

    spec = {
        "schema": supervisor.CANARY_HANDOFF_SCHEMA,
        "job_name": "v3-ppo-train-l4-fix4-rot-01",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            str(prep_wrapper),
            "--mode",
            "train",
            "--gpu",
            "L4",
            "--commit",
            commit,
            "--attempt",
            "fix4-rot-01",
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
        "prepare_timeout_seconds": 300.0,
        "max_job_timeout_minutes": 240.0,
    }

    from research.colab_cli import release as release_mod

    mint_seq = [0]
    orig_mint = release_mod.mint_release_credential

    def sequenced_mint(
        oauth_python: str | Path,
        endpoint: str,
        min_valid_seconds: float,
        *,
        timeout: float = 150,
    ) -> dict[str, Any]:
        cred = orig_mint(oauth_python, endpoint, min_valid_seconds, timeout=timeout)
        mint_seq[0] += 1
        return {
            **cred,
            "access_token": f"fake-rot-token-{mint_seq[0]:04d}-" + ("z" * 24),
            "expires_at": clock.time() + 3600.0,
        }

    monkeypatch.setattr(release_mod, "mint_release_credential", sequenced_mint)

    # Execute the REAL Python credential-sync/rotation RPC snippets generated by supervisor.py
    # under umask 0o022 against tmp_path/remote/<session>/content/ and record the mode of every
    # *.rotation.tmp file at the moment its fd is opened/created (before chmod/replace).
    rotation_tmp_birth_modes: list[tuple[str, int]] = []

    def _exec_real_cred_snippet(session: str, snippet: str, extra_globals: dict[str, Any]) -> None:
        remote_content = str(tmp_path / "remote" / session / "content") + "/"
        rewritten = snippet.replace("/content/", remote_content)
        real_os_open = os.open
        real_builtin_open = builtins.open
        import io as _io

        real_io_open = _io.open

        def traced_os_open(path: Any, flags: int, mode: int = 0o777, *a: Any, **kw: Any) -> int:
            fd = real_os_open(path, flags, mode, *a, **kw)
            if str(path).endswith(".rotation.tmp"):
                rotation_tmp_birth_modes.append(("os.open", os.fstat(fd).st_mode & 0o777))
            return fd

        def traced_open(file: Any, mode: str = "r", *a: Any, **kw: Any) -> Any:
            fh = real_io_open(file, mode, *a, **kw)
            if (
                not isinstance(file, int)
                and str(file).endswith(".rotation.tmp")
                and ("w" in mode or "a" in mode or "x" in mode)
            ):
                rotation_tmp_birth_modes.append(("open", os.fstat(fh.fileno()).st_mode & 0o777))
            return fh

        prev_umask = os.umask(0o022)
        monkeypatch.setattr(os, "open", traced_os_open)
        monkeypatch.setattr(builtins, "open", traced_open)
        monkeypatch.setattr(_io, "open", traced_open)
        try:
            ns: dict[str, Any] = {"Path": Path, **extra_globals}
            exec(compile(rewritten, "<real-cred-sync-rpc>", "exec"), ns)
        finally:
            monkeypatch.setattr(os, "open", real_os_open)
            monkeypatch.setattr(builtins, "open", real_builtin_open)
            monkeypatch.setattr(_io, "open", real_io_open)
            os.umask(prev_umask)

    orig_recoverable_rpc = supervisor.CLI.recoverable_rpc
    orig_poll_rpc = supervisor.CLI.poll_rpc
    executed_rpc_kinds: list[str] = []

    def checked_recoverable_rpc(
        self_cli: supervisor.CLI, code: str, timeout: float | None = None
    ) -> Any:
        if "spec.json" in code and "runtime.py" in code and "subprocess.Popen" in code:
            m_root = re.search(r"root=Path\((['\"])(/content/snake-cli/[^'\"]+)\1\)", code)
            m_gen = re.search(r"'generation': '([^']+)'", code)
            assert m_root is not None and m_gen is not None
            local_rk = tmp_path / "remote" / self_cli.session / m_root.group(2).lstrip("/")
            local_rk.mkdir(parents=True, exist_ok=True)
            (local_rk / "lease.json").write_text(
                json.dumps({"generation": m_gen.group(1), "renewed_at": clock.time()}),
                encoding="utf-8",
            )
            start_idx = code.index("secret=Path(")
            end_idx = code.index("(root/'spec.json')")
            cred_slice = code[start_idx:end_idx]
            _exec_real_cred_snippet(self_cli.session, cred_slice, {"root": local_rk})
            if "rotation.tmp" in cred_slice:
                executed_rpc_kinds.append("initial_retained_cred_sync")
        elif "/'release-credential.json'" in code and "p=Path(" in code:
            _exec_real_cred_snippet(self_cli.session, code, {})
            if "rotation.tmp" in code:
                executed_rpc_kinds.append("in_job_rotation_cred_sync")
            else:
                executed_rpc_kinds.append("pre_prepare_rotation")
        return orig_recoverable_rpc(self_cli, code, timeout=timeout)

    def checked_poll_rpc(self_cli: supervisor.CLI, code: str, timeout: float | None = None) -> Any:
        if (
            "/'lease.json'" in code
            and "credential=Path(" in code
            and "subprocess.Popen" not in code
        ):
            _exec_real_cred_snippet(
                self_cli.session,
                code,
                {"time": supervisor.time},
            )
            executed_rpc_kinds.append("poll_renew_retained")
        return orig_poll_rpc(self_cli, code, timeout=timeout)

    monkeypatch.setattr(supervisor.CLI, "recoverable_rpc", checked_recoverable_rpc)
    monkeypatch.setattr(supervisor.CLI, "poll_rpc", checked_poll_rpc)

    in_job_tokens: list[tuple[str, str, int, int]] = []

    def observer(event: str, context: dict[str, Any]) -> None:
        m = context["manifest"]
        cli_obj: supervisor.CLI = context["cli"]
        if event == "terminal" and canary.is_canary(m):
            # Expire m1's token inside prepare_safety_seconds (840s) so supervisor.py:3248-3280
            # runs pre-prepare rotation to token-0002 BEFORE _run_handoff_prepare starts!
            cli_obj.release_credential = {
                **cli_obj.release_credential,
                "expires_at": clock.time() + 500.0,
            }
            return
        if event == "ready" and canary.is_canary(m):
            st = json.loads(state_path.read_text(encoding="utf-8"))
            remote = st["runtime"][cli_obj.session]
            r_root = tmp_path / "remote" / cli_obj.session / remote["root"].lstrip("/")
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":8.5}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            }
            inv = _write_remote_exports(r_root, files)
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
                        "cuda_decisions": 4,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
            state_path.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")
            return
        if event == "ready" and not canary.is_canary(m):
            # Seed stale token in old_root once and call non-staging Broker.renew_retained to cover
            # its 0o600 .rotation.tmp sync branch, then trigger in-job Poll 0 credential rotation!
            can_gen = json.loads((can_out / "receipt.json").read_text(encoding="utf-8"))[
                "generation"
            ]
            old_cred_p = (
                tmp_path
                / "remote"
                / cli_obj.session
                / "content"
                / "snake-cli"
                / can_gen
                / "release-credential.json"
            )
            old_cred_p.write_text('{"access_token":"stale"}', encoding="utf-8")
            old_cred_p.chmod(0o600)
            supervisor.Broker.renew_retained(
                cli_obj, {"completed": [("/content/snake-cli/" + can_gen, can_gen)]}
            )
            # Now force in-job credential rotation (token-0004) on Poll 0 renew(force=True):
            cli_obj.release_credential = {
                **cli_obj.release_credential,
                "expires_at": clock.time() + 500.0,
            }
            st = json.loads(state_path.read_text(encoding="utf-8"))
            remote = st["runtime"][cli_obj.session]
            r_root = tmp_path / "remote" / cli_obj.session / remote["root"].lstrip("/")
            files = {
                "config.json": b'{"schema":"v3-train"}',
                "train_result.json": b'{"status":"ok"}',
                "checkpoints/latest_manifest.json": b'{"latest":"u1"}',
            }
            inv = _write_remote_exports(r_root, files)
            remote["terminal"] = {
                "job_id": m["job_id"],
                "generation": context["generation"],
                "status": "succeeded",
                "returncode": 0,
                "reason": None,
                "exports": inv,
                "export_scanner": {"name": "runtime._exports", "inventory": inv},
            }
            state_path.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")
            return
        if event == "terminal" and not canary.is_canary(m):
            can_gen = json.loads((can_out / "receipt.json").read_text(encoding="utf-8"))[
                "generation"
            ]
            old_c = (
                tmp_path
                / "remote"
                / cli_obj.session
                / "content"
                / "snake-cli"
                / can_gen
                / "release-credential.json"
            )
            new_c = (
                tmp_path
                / "remote"
                / cli_obj.session
                / "content"
                / "snake-cli"
                / context["generation"]
                / "release-credential.json"
            )
            in_job_tokens.append(
                (
                    json.loads(old_c.read_text(encoding="utf-8"))["access_token"],
                    json.loads(new_c.read_text(encoding="utf-8"))["access_token"],
                    old_c.stat().st_mode & 0o777,
                    new_c.stat().st_mode & 0o777,
                )
            )

    broker = supervisor.Broker(tmp_path / "lanes", binary, observer=observer)
    broker.handoff_run(can_mf, spec)

    # 1. Pre-prepare rotation (token-0002) updated old_root with 0o600 before prepare ran.
    prep_obs = json.loads(prepare_cred_obs.read_text(encoding="utf-8"))
    assert "fake-rot-token-0002-" in prep_obs["token"]
    assert prep_obs["mode"] == 0o600

    # 2. In-job rotation_cred_sync (token-0004) updated both new_root and old_root with 0o600.
    assert len(in_job_tokens) == 1
    old_tok, new_tok, old_mode, new_mode = in_job_tokens[0]
    assert old_tok == new_tok
    assert "fake-rot-token-0004-" in old_tok
    assert old_mode == 0o600
    assert new_mode == 0o600

    # 3. All 4 RPC branches ran and EVERY .rotation.tmp was created directly at 0o600 via os.open.
    assert "pre_prepare_rotation" in executed_rpc_kinds
    assert "initial_retained_cred_sync" in executed_rpc_kinds
    assert "poll_renew_retained" in executed_rpc_kinds
    assert "in_job_rotation_cred_sync" in executed_rpc_kinds
    assert len(rotation_tmp_birth_modes) >= 3
    assert all(opener == "os.open" and mode == 0o600 for opener, mode in rotation_tmp_birth_modes)

    ev = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev) == 1
    assert sum(e["argv"][4] == "stop" for e in ev) == 1


def test_chain_retains_watchdog_leases_across_long_staging_and_raw_manifest_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MINOR #1, #3(c), #4: Broker.chain >180s stall liveness, lease fallback, 3-root cap."""
    # --- Part 1: Broker.chain across >180s job-2 staging stall keeps job-1 watchdog alive ---
    case1 = tmp_path / "chain-liveness"
    case1.mkdir()
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", case1 / "account")
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "11.78")
    commit, _ = _make_pinned_transport_commit(monkeypatch, case1)
    clock1 = _install_virtual_lease_clock(monkeypatch, case1)
    base_bin1, state_path1, log_path1 = _setup_fake_gpu_colab(monkeypatch, case1)
    bin1 = _install_multi_watchdog_fake_colab(base_bin1, case1, clock1.clock_file)

    in_path = case1 / "chain-input.bin"
    in_path.write_bytes(b"chain-input")
    in_sha = hashlib.sha256(in_path.read_bytes()).hexdigest()
    out_a = case1 / "out-a"
    out_b = case1 / "out-b"
    manifests_h100 = [
        {
            "job_id": jid,
            "commit": commit,
            "script": "research/colab_cli/acceptance_probe.sh",
            "requirements": {"gpu": "H100", "min_vcpu": 1, "est_minutes": 4.0},
            "timeout_minutes": 15.0,
            "budget": {"rate_units_per_hour": 11.78, "unit_cap": 6.0, "reserve_units": 0.0},
            "output_dir": str(out_dir),
            "env": {"FAKE_JOB": "1"},
            "inputs": [{"path": str(in_path), "dest": "input.bin", "sha256": in_sha}],
            "lease_seconds": 180,
            "max_export_bytes": 256 * 1024 * 1024,
        }
        for jid, out_dir in (("chain-h100-a", out_a), ("chain-h100-b", out_b))
    ]

    active_chain_job = {"current": ""}
    orig_call_once = supervisor.CLI._call_once

    def slow_chain_call_once(self_cli: supervisor.CLI, *args: str, timeout: float) -> str:
        is_second = active_chain_job["current"] == "chain-h100-b"
        in_staging = getattr(self_cli._control_context, "deadline", float("inf")) != float("inf")
        if is_second and args and args[0] == "exec" and "-f" in args:
            code = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
            if "SNAKE_SOURCE_DELIVERY" in code:
                clock1.advance_in_steps(self_cli, 215.0, step_seconds=30.0)
                return orig_call_once(self_cli, *args, timeout=timeout)
            if in_staging and "/'lease.json'" in code:
                raise subprocess.TimeoutExpired(cmd=["colab", "exec"], timeout=165.0)
        return orig_call_once(self_cli, *args, timeout=timeout)

    monkeypatch.setattr(supervisor.CLI, "_call_once", slow_chain_call_once)

    captured_chain_cli: list[supervisor.CLI] = []

    def chain_observer(event: str, context: dict[str, Any]) -> None:
        active_chain_job["current"] = context["manifest"]["job_id"]
        if context["cli"] not in captured_chain_cli:
            captured_chain_cli.append(context["cli"])

    broker1 = supervisor.Broker(case1 / "lanes", bin1, observer=chain_observer)
    broker1.chain(manifests_h100, retention_minutes=40.0, retention_units=20.0)

    st1 = json.loads(state_path1.read_text(encoding="utf-8"))
    assert st1.get("watchdog_unassigned", []) == []
    rcpt_a = json.loads((out_a / "receipt.json").read_text(encoding="utf-8"))
    rcpt_b = json.loads((out_b / "receipt.json").read_text(encoding="utf-8"))
    assert rcpt_a["status"] == "COMPLETED_SESSION_RETAINED"
    assert rcpt_b["status"] == "COMPLETED_SESSION_RETAINED"
    assert (
        st1["multi_watchdogs"]["/content/snake-cli/" + rcpt_a["generation"]]["heartbeat_puts"] >= 6
    )
    assert (
        json.loads((out_a / "session-release.json").read_text(encoding="utf-8"))["stop_verified"]
        is True
    )
    assert (
        json.loads((out_b / "session-release.json").read_text(encoding="utf-8"))["stop_verified"]
        is True
    )
    assert len(captured_chain_cli) == 1
    assert captured_chain_cli[0]._lease_stop.is_set() is True
    assert captured_chain_cli[0]._retained_leases == []
    ev1 = [json.loads(ln) for ln in log_path1.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev1) == 1
    assert sum(e["argv"][4] == "stop" for e in ev1) == 1

    # --- Part 2: MINOR #1 raw manifest without lease_seconds prefers _retained_leases / 180.0 ---
    import contextlib as _ctx
    from types import SimpleNamespace

    case2 = tmp_path / "chain-fallback"
    case2.mkdir()
    started_leases: list[tuple[str, str, float]] = []
    for seeded_retained_leases, expected_lease in (
        ([("/content/snake-cli/gen0", "gen0", 240.0)], 240.0),
        ([], 180.0),
    ):
        sub2 = case2 / f"lease-{int(expected_lease)}"
        sub2.mkdir()
        with monkeypatch.context() as mp2:
            mp2.setattr(supervisor, "ACCOUNT_ROOT", sub2 / "account")
            mp2.setattr(supervisor, "validate", lambda value: value)
            mp2.setattr(supervisor, "account_locked", lambda *_a, **_k: _ctx.nullcontext())
            mp2.setattr(supervisor, "stop_verified", lambda *_a, **_k: None)
            stub_cli = SimpleNamespace(
                deadline=None,
                _retained_leases=list(seeded_retained_leases),
                start_lease=lambda r, g, ls: started_leases.append((r, g, ls)),
                stop_lease=lambda **_kw: None,
                usage=lambda: {"balance": 100.0, "rate": 0.0, "assignments": 0.0},
            )
            b2 = supervisor.Broker(sub2 / "lanes", "never-call")

            def fake_run(m_item: dict[str, Any], ret: dict[str, Any]) -> None:
                o = sub2 / m_item["job_id"]
                o.mkdir()
                act, pend = sub2 / "active.json", sub2 / "pending.json"
                act.touch()
                pend.touch()
                ret.update(cli=stub_cli, endpoint="ep-h100", active=act, intent=pend)
                ret.setdefault("completed", []).append(("/content/snake-cli/gen0", "gen0"))
                ret.setdefault("outputs", []).append(str(o))

            mp2.setattr(b2, "run", fake_run)
            raw_jobs = [
                {
                    "job_id": name,
                    "requirements": {"gpu": "H100"},
                    "budget": {"rate_units_per_hour": 11.78},
                    "timeout_minutes": 4.0,
                }
                for name in ("raw-first", "raw-second")
            ]
            b2.chain(raw_jobs, retention_minutes=12.0, retention_units=None)

    assert started_leases == [
        ("/content/snake-cli/gen0", "gen0", 240.0),
        ("/content/snake-cli/gen0", "gen0", 180.0),
    ]

    # --- Part 3: MINOR #4 per-target _put_lease timeout scales down for 3-target chains ---
    case3 = tmp_path / "timeout-scale"
    case3.mkdir()
    observed_put_timeouts: list[tuple[str, float]] = []
    cli3 = supervisor.CLI("never-call", case3 / "sessions.json", "snake-scale")
    cli3.deadline = clock1.monotonic() + 600.0
    monkeypatch.setattr(
        cli3,
        "_put_lease",
        lambda root, _gen, timeout: observed_put_timeouts.append((root, timeout)),
    )
    cli3._retained_leases.extend(
        [
            ("/content/snake-cli/r1", "g1", 180.0),
            ("/content/snake-cli/r2", "g2", 180.0),
        ]
    )
    cli3.start_lease("/content/snake-cli/r3", "g3", 180.0)
    try:
        clock1.wait_for_lease_parked(cli3)
    finally:
        cli3.stop_lease(wait=True)
        cli3._retained_leases.clear()

    assert len(observed_put_timeouts) >= 3
    for _root, put_timeout in observed_put_timeouts[:3]:
        # 3 targets -> divisor = 2*3 + 1 = 7 -> 180 / 7 ~= 25.71s (3 serial timeouts < 78s << 180s).
        assert abs(put_timeout - (180.0 / 7.0)) < 1e-3


def _make_v3_handoff_pair(
    tmp_path: Path,
    *,
    commit: str,
    repo_root: Path,
    attempt: str,
    gpu: str = "L4",
    hours: str = "2.0",
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    """Prepare a canary manifest and handoff_spec pair in isolated subdirectories."""
    canary_pkt = tmp_path / "canary-pkt"
    canary_out = tmp_path / "canary-out"
    canary_info = prepare_v3_ppo_packet(
        canary_pkt,
        commit=commit,
        mode="canary",
        gpu=gpu,
        output_dir=canary_out,
        attempt=attempt,
        allow_unmerged_commit=True,
    )
    canary_manifest = json.loads(Path(canary_info["manifest_path"]).read_text(encoding="utf-8"))

    job_pkt = tmp_path / "train-pkt"
    job_out = tmp_path / "train-out"
    if repo_root == REPO:
        prepare_launcher = [sys.executable, "-m", "research.v3_ppo.prepare"]
    else:
        prep_driver = tmp_path / f"run_v3_prepare_{attempt}.py"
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
        "job_name": f"v3-ppo-train-{gpu.lower()}-{attempt}",
        "job_manifest_path": str(job_pkt / "dispatch-manifest.json"),
        "job_output_dir": str(job_out),
        "prepare_argv": [
            *prepare_launcher,
            "--mode",
            "train",
            "--gpu",
            gpu,
            "--commit",
            commit,
            "--attempt",
            attempt,
            "--packet",
            str(job_pkt),
            "--output-dir",
            str(job_out),
            "--hours",
            hours,
            "--net-size",
            "S",
            "--allow-unmerged-commit",
            "--retained-canary-handoff",
            "--canary-receipt",
            "{canary_receipt}",
        ],
        "prepare_cwd": str(REPO),
        "prepare_log_path": str(tmp_path / "train.prepare.log"),
        "prepare_timeout_seconds": 300.0,
        "max_job_timeout_minutes": 240.0,
    }
    return canary_manifest, handoff_spec, canary_out, job_out


def test_handoff_waits_for_foreign_pending_releases_lock_keeps_lease_and_preserves_accounting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fix 5: reusing handoff waits for foreign pending records; non-reusing & own still block."""
    import fcntl

    # --- Part 1: Foreign pending records clear under broker.lock during m2 admission wait ---
    case1 = tmp_path / "foreign-clears"
    case1.mkdir()
    account1 = case1 / "account"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", account1)
    monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
    commit, repo_root = _make_pinned_transport_commit(monkeypatch, case1)
    clock1 = _install_virtual_lease_clock(monkeypatch, case1)
    base_bin1, state_path1, log_path1 = _setup_fake_gpu_colab(monkeypatch, case1)
    bin1 = _install_multi_watchdog_fake_colab(base_bin1, case1, clock1.clock_file)

    canary_mf1, spec1, canary_out1, job_out1 = _make_v3_handoff_pair(
        case1, commit=commit, repo_root=repo_root, attempt="fix5-clear-01"
    )

    foreign_session_a = "snake-v3-ppo-canary-l4-pe13ds01-004-1796b99042a9"
    foreign_session_b = "snake-v3-ppo-canary-g4-pe13ls01-005-0e0f7c2d8388"
    foreign_pending_a = account1 / f"pending-{foreign_session_a}.json"
    foreign_pending_b = account1 / f"pending-{foreign_session_b}.json"
    peer_active_b = account1 / f"active-{foreign_session_b}.json"
    peer_endpoint_b = "gpu-g4-peer-0002"

    wait_state: dict[str, Any] = {
        "seeded": False,
        "wait_t0": None,
        "puts_before_wait": 0,
        "puts_after_clear": None,
        "lock_acquisitions_during_sleep": 0,
        "retired_a": False,
        "calibrated_b": False,
    }
    orig_prepare = supervisor.Broker._run_handoff_prepare
    orig_sleep = clock1.sleep

    def seed_foreign_pending_during_prepare(
        spec_arg: dict[str, Any], canary_receipt_path: Path
    ) -> None:
        orig_prepare(spec_arg, canary_receipt_path)
        can_rcpt = json.loads(canary_receipt_path.read_text(encoding="utf-8"))
        own_ep = can_rcpt["endpoint"]
        st_cur = json.loads(state_path1.read_text(encoding="utf-8"))
        old_rk = "/content/snake-cli/" + can_rcpt["generation"]
        wait_state["puts_before_wait"] = int(st_cur["multi_watchdogs"][old_rk]["heartbeat_puts"])
        wait_state["old_rk"] = old_rk
        wait_state["seeded"] = True
        wait_state["wait_t0"] = clock1.monotonic()
        # Two concurrent peer hunters: A failed L4 allocation (retires at +35s),
        # B allocates G4 (calibrates into active-*.json and unlinks pending at +65s).
        foreign_pending_a.write_text(
            json.dumps(
                {
                    "session": foreign_session_a,
                    "config": str(case1 / "peer-a" / "sessions.json"),
                    "assignment_record": str(case1 / "peer-a" / "sessions.assignment.json"),
                    "output": str(case1 / "peer-a" / "output"),
                    "before": [own_ep],
                    "notebook_hash": "1bb40ae86ab34b9b8bb7037e5891bcf7",
                }
            ),
            encoding="utf-8",
        )
        foreign_pending_b.write_text(
            json.dumps(
                {
                    "session": foreign_session_b,
                    "config": str(case1 / "peer-b" / "sessions.json"),
                    "assignment_record": str(case1 / "peer-b" / "sessions.assignment.json"),
                    "output": str(case1 / "peer-b" / "output"),
                    "before": [own_ep],
                    "notebook_hash": "c5497c0ca7b84648aa7e74769d857279",
                }
            ),
            encoding="utf-8",
        )

    def peer_reconciler_sleep(seconds: float) -> None:
        if wait_state["seeded"] and not wait_state["calibrated_b"]:
            # Prove broker.lock IS genuinely released while Broker.run sleeps between checks!
            lock_file = account1 / "broker.lock"
            with lock_file.open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    wait_state["lock_acquisitions_during_sleep"] += 1
                    orig_sleep(seconds)
                    waited = clock1.monotonic() - float(wait_state["wait_t0"])
                    if waited >= 35.0 and not wait_state["retired_a"]:
                        # Peer A's reconcile_gpu_pending retires its unassigned pending record.
                        foreign_pending_a.unlink()
                        wait_state["retired_a"] = True
                    if waited >= 65.0 and not wait_state["calibrated_b"]:
                        # Peer B completes calibration: adds G4 at 10.05/h, balance 949.61,
                        # writes active-*.json, and unlinks its pending-*.json under broker.lock.
                        wd_lock = state_path1.with_suffix(".multi-wd.lock")
                        with wd_lock.open("a+") as wlf:
                            fcntl.flock(wlf.fileno(), fcntl.LOCK_EX)
                            try:
                                st_now = json.loads(state_path1.read_text(encoding="utf-8"))
                                st_now["balance"] = 949.61
                                st_now["rate"] = round(float(st_now["rate"]) + 10.05, 4)
                                st_now["sessions"][peer_endpoint_b] = {
                                    "name": foreign_session_b,
                                    "gpu": "G4",
                                    "notebook_hash": "c5497c0ca7b84648aa7e74769d857279",
                                }
                                state_path1.write_text(
                                    json.dumps(st_now, sort_keys=True), encoding="utf-8"
                                )
                            finally:
                                fcntl.flock(wlf.fileno(), fcntl.LOCK_UN)
                        peer_active_b.write_text(
                            json.dumps(
                                {
                                    "session": foreign_session_b,
                                    "endpoint": peer_endpoint_b,
                                    "config": str(case1 / "peer-b" / "sessions.json"),
                                    "output": str(case1 / "peer-b" / "output"),
                                    "unit_cap": 5.025,
                                    "reserve_units": 0.0,
                                    "rate_units_per_hour": 10.05,
                                    "priced_rate_units_per_hour": 10.05,
                                    "observed_rate_units_per_hour": 10.05,
                                }
                            ),
                            encoding="utf-8",
                        )
                        foreign_pending_b.unlink()
                        wait_state["calibrated_b"] = True
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
            return
        orig_sleep(seconds)

    monkeypatch.setattr(
        supervisor.Broker, "_run_handoff_prepare", staticmethod(seed_foreign_pending_during_prepare)
    )
    monkeypatch.setattr(supervisor.time, "sleep", peer_reconciler_sleep)

    def observer1(event: str, context: dict[str, Any]) -> None:
        m = context["manifest"]
        if event == "runtime_ready" and not canary.is_canary(m):
            st_mid = json.loads(state_path1.read_text(encoding="utf-8"))
            wait_state["puts_after_clear"] = int(
                st_mid["multi_watchdogs"][wait_state["old_rk"]]["heartbeat_puts"]
            )
            return
        if event != "ready":
            return
        st = json.loads(state_path1.read_text(encoding="utf-8"))
        sess = context["cli"].session
        remote = st["runtime"][sess]
        remote_root = case1 / "remote" / sess / remote["root"].lstrip("/")
        if canary.is_canary(m):
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":10.0}',
                "ruler_result.json": b'{"status":"ok"}',
                "config.json": b'{"schema":"v3"}',
                "train_result.json": b'{"status":"ok"}',
                "checkpoints/latest_manifest.json": b'{"latest":null}',
            }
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
                        "cuda_decisions": 4,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
        else:
            files = {
                "config.json": b'{"schema":"v3-train"}',
                "train_result.json": b'{"updates_completed":5}',
                "checkpoints/latest_manifest.json": b'{"latest":"light_u0000005.pt"}',
            }
            inv = _write_remote_exports(remote_root, files)
            remote["terminal"] = {
                "job_id": m["job_id"],
                "generation": context["generation"],
                "status": "succeeded",
                "returncode": 0,
                "reason": None,
                "exports": inv,
                "export_scanner": {"name": "runtime._exports", "inventory": inv},
            }
        state_path1.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")

    broker1 = supervisor.Broker(case1 / "lanes", bin1, observer=observer1)
    broker1.handoff_run(canary_mf1, spec1)

    assert wait_state["retired_a"] is True
    assert wait_state["calibrated_b"] is True
    assert wait_state["lock_acquisitions_during_sleep"] >= 30
    # Retained canary lease received >=2 Contents heartbeats during the 65s admission wait.
    assert wait_state["puts_after_clear"] is not None
    assert wait_state["puts_after_clear"] >= wait_state["puts_before_wait"] + 2

    st1_final = json.loads(state_path1.read_text(encoding="utf-8"))
    assert st1_final.get("watchdog_unassigned", []) == []
    # Peer B's calibrated G4 session and active-*.json remain untouched!
    assert set(st1_final["sessions"]) == {peer_endpoint_b}
    assert [p.name for p in account1.glob("active-*.json")] == [peer_active_b.name]
    assert list(account1.glob("pending-*.json")) == []

    job_rcpt1 = json.loads((job_out1 / "receipt.json").read_text(encoding="utf-8"))
    baseline1 = json.loads((job_out1 / "accounting-baseline.json").read_text(encoding="utf-8"))
    handoff_res1 = json.loads((canary_out1 / "handoff-result.json").read_text(encoding="utf-8"))
    assert job_rcpt1["status"] == "PASS"
    assert job_rcpt1["stop_verified"] is True
    assert handoff_res1["phase"] == "completed"
    assert handoff_res1["job_status"] == "PASS"
    assert handoff_res1["stop_verified"] is True
    # Accounting reflects exact post-wait balance, peer G4 rate (10.05/h), and own L4 rate (2.73/h).
    assert baseline1["baseline_balance_units"] == pytest.approx(949.61)
    assert baseline1["baseline_rate_units_per_hour"] == pytest.approx(10.05)
    assert baseline1["declared_other_rate_units_per_hour"] == pytest.approx(10.05)
    assert [row["endpoint"] for row in baseline1["assignments"]] == [peer_endpoint_b]
    assert job_rcpt1["accounting"]["observed_rate_units_per_hour"] == pytest.approx(2.73)
    assert job_rcpt1["usage_after"]["assignments"] == 1.0
    assert job_rcpt1["usage_after"]["rate"] == pytest.approx(10.05)
    ev1 = [json.loads(line) for line in log_path1.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev1) == 1
    assert sum(e["argv"][4] == "stop" for e in ev1) == 1

    # --- Part 2: Non-reusing paths (standalone run & canary m1) refuse immediately (0s wait) ---
    case2 = tmp_path / "non-reusing-immediate"
    case2.mkdir()
    account2 = case2 / "account"
    account2.mkdir(parents=True)
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", account2)
    bin2, _, log_path2 = _setup_fake_gpu_colab(monkeypatch, case2)
    (account2 / "pending-foreign-hunter.json").write_text(
        json.dumps({"session": "snake-foreign-hunter-123456789abc"}), encoding="utf-8"
    )
    canary_mf2, spec2, canary_out2, job_out2 = _make_v3_handoff_pair(
        case2, commit=commit, repo_root=repo_root, attempt="fix5-imm-02"
    )
    slept2: list[float] = []
    monkeypatch.setattr(supervisor.time, "sleep", lambda s: slept2.append(float(s)))

    # Standalone Broker.run refuses immediately with exact byte-identical error and zero sleeps.
    standalone_mf = json.loads(json.dumps(canary_mf2))
    standalone_mf["job_id"] = "v3-ppo-canary-l4-standalone-02"
    standalone_mf["output_dir"] = str(case2 / "standalone-out")
    with pytest.raises(
        supervisor.Refused, match=r"unresolved allocation/stop: reconcile pending records first"
    ):
        supervisor.Broker(case2 / "lanes-standalone", bin2).run(standalone_mf)
    assert slept2 == []
    standalone_rcpt = json.loads(
        (case2 / "standalone-out" / "receipt.json").read_text(encoding="utf-8")
    )
    assert (
        standalone_rcpt["error"]
        == "Refused('unresolved allocation/stop: reconcile pending records first')"
    )
    assert standalone_rcpt["cli_calls"] == []

    # Canary leg m1 of Broker.handoff_run also refuses immediately with zero sleeps.
    with pytest.raises(
        supervisor.Refused, match=r"unresolved allocation/stop: reconcile pending records first"
    ):
        supervisor.Broker(case2 / "lanes-handoff", bin2).handoff_run(canary_mf2, spec2)
    assert slept2 == []
    assert not job_out2.exists()
    assert log_path2.read_text(encoding="utf-8") == ""

    # --- Part 3: A pending record belonging to THIS SAME HANDOFF blocks immediately (0s wait) ---
    case3 = tmp_path / "own-pending-blocks"
    case3.mkdir()
    account3 = case3 / "account"
    monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", account3)
    clock3 = _install_virtual_lease_clock(monkeypatch, case3)
    base_bin3, state_path3, log_path3 = _setup_fake_gpu_colab(monkeypatch, case3)
    bin3 = _install_multi_watchdog_fake_colab(base_bin3, case3, clock3.clock_file)
    canary_mf3, spec3, canary_out3, job_out3 = _make_v3_handoff_pair(
        case3, commit=commit, repo_root=repo_root, attempt="fix5-own-03"
    )
    m2_wait_t0: list[float] = []

    def seed_own_endpoint_pending(spec_arg: dict[str, Any], canary_receipt_path: Path) -> None:
        orig_prepare(spec_arg, canary_receipt_path)
        can_rcpt = json.loads(canary_receipt_path.read_text(encoding="utf-8"))
        # Record has a different filename, but binds THIS handoff's retained endpoint -> must block!
        (account3 / "pending-same-handoff-endpoint.json").write_text(
            json.dumps(
                {
                    "session": "snake-stale-stop-intent-000000000000",
                    "endpoint": can_rcpt["endpoint"],
                    "output": str(canary_out3),
                }
            ),
            encoding="utf-8",
        )
        m2_wait_t0.append(clock3.monotonic())

    monkeypatch.setattr(
        supervisor.Broker, "_run_handoff_prepare", staticmethod(seed_own_endpoint_pending)
    )

    def observer3(event: str, context: dict[str, Any]) -> None:
        if event == "ready" and canary.is_canary(context["manifest"]):
            st = json.loads(state_path3.read_text(encoding="utf-8"))
            sess = context["cli"].session
            remote = st["runtime"][sess]
            remote_root = case3 / "remote" / sess / remote["root"].lstrip("/")
            files = {
                "canary_checks.json": b'{"default_eval_wall_seconds":9.0}',
                "ruler_result.json": b"{}",
                "config.json": b"{}",
                "train_result.json": b"{}",
                "checkpoints/latest_manifest.json": b"{}",
            }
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
                        "cuda_decisions": 4,
                        "device": "cuda:0",
                        "package": "research/v3_ppo",
                        "caller": "research/v3_ppo/ruler.py",
                        "operation": "torch.argmax",
                        "shape": [8, 6],
                        "root": remote["root"],
                    }
                ],
            }
            state_path3.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")

    with pytest.raises(
        supervisor.Refused, match=r"unresolved allocation/stop: reconcile pending records first"
    ):
        supervisor.Broker(case3 / "lanes", bin3, observer=observer3).handoff_run(canary_mf3, spec3)

    # Zero 120s wait elapsed: refused immediately (< 10s including cleanup) and verified stop!
    assert len(m2_wait_t0) == 1
    assert clock3.monotonic() - m2_wait_t0[0] < 10.0
    job_rcpt3 = json.loads((job_out3 / "receipt.json").read_text(encoding="utf-8"))
    assert (
        job_rcpt3["error"]
        == "Refused('unresolved allocation/stop: reconcile pending records first')"
    )
    assert job_rcpt3["stop_verified"] is True
    assert json.loads(state_path3.read_text(encoding="utf-8"))["sessions"] == {}
    ev3 = [json.loads(line) for line in log_path3.read_text(encoding="utf-8").splitlines()]
    assert sum(e["argv"][4] == "new" for e in ev3) == 1
    assert sum(e["argv"][4] == "stop" for e in ev3) == 1


def test_handoff_foreign_pending_never_clears_bounds_timeout_and_verifies_stop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fix 5: wedged foreign pending times out well inside lease/deadline and verifies stop."""
    import fcntl

    commit, repo_root = _make_pinned_transport_commit(monkeypatch, tmp_path)

    for sub_name, tighten_deadline_seconds, expected_wait in (
        ("default-120s-bound", None, 120.0),
        ("deadline-clipped-20s", 50.0, 20.0),
    ):
        sub = tmp_path / sub_name
        sub.mkdir()
        account = sub / "account"
        monkeypatch.setattr(supervisor, "ACCOUNT_ROOT", account)
        monkeypatch.setenv("FAKE_COLAB_OWN_RATE", "2.73")
        clock = _install_virtual_lease_clock(monkeypatch, sub)
        base_bin, state_path, log_path = _setup_fake_gpu_colab(monkeypatch, sub)
        binary = _install_multi_watchdog_fake_colab(base_bin, sub, clock.clock_file)

        canary_mf, spec, canary_out, job_out = _make_v3_handoff_pair(
            sub, commit=commit, repo_root=repo_root, attempt=f"fix5-{sub_name[:8]}"
        )
        wedged_pending = account / "pending-snake-wedged-foreign-999999999999.json"
        metrics: dict[str, Any] = {
            "seeded": False,
            "t0": 0.0,
            "lock_free_sleeps": 0,
            "puts_before": 0,
            "captured_cli": None,
        }
        orig_prepare = supervisor.Broker._run_handoff_prepare
        orig_run = supervisor.Broker.run
        orig_sleep = clock.sleep

        def seed_wedged(
            spec_arg: dict[str, Any],
            canary_receipt_path: Path,
            _wp: Path = wedged_pending,
            _sp: Path = state_path,
            _clk: Any = clock,
            _m: dict[str, Any] = metrics,
            _sub: Path = sub,
        ) -> None:
            orig_prepare(spec_arg, canary_receipt_path)
            can_rcpt = json.loads(canary_receipt_path.read_text(encoding="utf-8"))
            st_cur = json.loads(_sp.read_text(encoding="utf-8"))
            old_rk = "/content/snake-cli/" + can_rcpt["generation"]
            _m["old_rk"] = old_rk
            _m["puts_before"] = int(st_cur["multi_watchdogs"][old_rk]["heartbeat_puts"])
            _wp.write_text(
                json.dumps(
                    {
                        "session": "snake-wedged-foreign-999999999999",
                        "config": str(_sub / "wedged" / "sessions.json"),
                        "assignment_record": str(_sub / "wedged" / "sessions.assignment.json"),
                        "output": str(_sub / "wedged" / "output"),
                        "before": [can_rcpt["endpoint"]],
                        "notebook_hash": "9" * 32,
                    }
                ),
                encoding="utf-8",
            )
            _m["seeded"] = True

        def spy_run(
            self_b: supervisor.Broker,
            manifest: dict[str, Any],
            retained: dict[str, Any] | None = None,
            _tighten: float | None = tighten_deadline_seconds,
            _clk: Any = clock,
            _m: dict[str, Any] = metrics,
        ) -> None:
            if retained is not None and retained.get("endpoint"):
                _m["captured_cli"] = retained.get("cli")
                _m["t0"] = _clk.monotonic()
                if _tighten is not None:
                    # Leave 50s on retained["deadline"] -> wait_deadline clips to 50 - 30 = 20s.
                    retained["deadline"] = _clk.monotonic() + _tighten
            return orig_run(self_b, manifest, retained)

        def check_lock_sleep(
            seconds: float,
            _acc: Path = account,
            _orig: Any = orig_sleep,
            _m: dict[str, Any] = metrics,
        ) -> None:
            if _m["seeded"]:
                lock_file = _acc / "broker.lock"
                if lock_file.exists():
                    with lock_file.open("a") as handle:
                        try:
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pass
                        else:
                            _m["lock_free_sleeps"] += 1
                            fcntl.flock(handle, fcntl.LOCK_UN)
            _orig(seconds)

        def observer_timeout(
            event: str,
            context: dict[str, Any],
            _sp: Path = state_path,
            _sub: Path = sub,
        ) -> None:
            if event == "ready" and canary.is_canary(context["manifest"]):
                st = json.loads(_sp.read_text(encoding="utf-8"))
                sess = context["cli"].session
                remote = st["runtime"][sess]
                remote_root = _sub / "remote" / sess / remote["root"].lstrip("/")
                files = {
                    "canary_checks.json": b'{"default_eval_wall_seconds":9.0}',
                    "ruler_result.json": b"{}",
                    "config.json": b"{}",
                    "train_result.json": b"{}",
                    "checkpoints/latest_manifest.json": b"{}",
                }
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
                            "cuda_decisions": 4,
                            "device": "cuda:0",
                            "package": "research/v3_ppo",
                            "caller": "research/v3_ppo/ruler.py",
                            "operation": "torch.argmax",
                            "shape": [8, 6],
                            "root": remote["root"],
                        }
                    ],
                }
                _sp.write_text(json.dumps(st, sort_keys=True), encoding="utf-8")

        with monkeypatch.context() as mp:
            mp.setattr(supervisor.Broker, "_run_handoff_prepare", staticmethod(seed_wedged))
            mp.setattr(supervisor.Broker, "run", spy_run)
            mp.setattr(supervisor.time, "sleep", check_lock_sleep)
            with pytest.raises(
                supervisor.Refused,
                match=rf"foreign pending did not clear within {int(expected_wait)}s handoff wait",
            ):
                supervisor.Broker(sub / "lanes", binary, observer=observer_timeout).handoff_run(
                    canary_mf, spec
                )

        elapsed_m2 = clock.monotonic() - float(metrics["t0"])
        # Wait bounded strictly around expected_wait (well inside 180s lease & cli.deadline).
        assert expected_wait <= elapsed_m2 <= expected_wait + 8.0
        assert elapsed_m2 < 180.0
        assert metrics["lock_free_sleeps"] >= int(expected_wait // 2)

        st_final = json.loads(state_path.read_text(encoding="utf-8"))
        # Watchdog never expired during wait; runtime was cleanly stopped with verification!
        assert st_final.get("watchdog_unassigned", []) == []
        assert st_final["sessions"] == {}
        if expected_wait >= 60.0:
            assert (
                int(st_final["multi_watchdogs"][metrics["old_rk"]]["heartbeat_puts"])
                >= int(metrics["puts_before"]) + 3
            )

        reused_cli = metrics["captured_cli"]
        assert reused_cli is not None
        if reused_cli._lease_thread is not None:
            reused_cli._lease_thread.join(timeout=2.0)
            assert not reused_cli._lease_thread.is_alive()
        assert reused_cli._retained_leases == []

        # Our active-*.json is cleaned up; the wedged foreign pending record is preserved untouched.
        assert list(account.glob("active-*.json")) == []
        assert [p.name for p in account.glob("pending-*.json")] == [wedged_pending.name]

        job_rcpt = json.loads((job_out / "receipt.json").read_text(encoding="utf-8"))
        sess_rel = json.loads((canary_out / "session-release.json").read_text(encoding="utf-8"))
        rel_rcpt = json.loads((canary_out / "receipt-released.json").read_text(encoding="utf-8"))
        handoff_res = json.loads((canary_out / "handoff-result.json").read_text(encoding="utf-8"))
        assert job_rcpt["status"] == "INCOMPLETE"
        assert job_rcpt["failure_class"] == "SUPERVISOR"
        assert job_rcpt["stop_verified"] is True
        assert sess_rel["stop_verified"] is True
        assert rel_rcpt["status"] == "PASS"
        assert rel_rcpt["stop_verified"] is True
        assert handoff_res["phase"] == "job"
        assert handoff_res["job_status"] == "INCOMPLETE"
        assert handoff_res["stop_verified"] is True
        events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert sum(e["argv"][4] == "new" for e in events) == 1
        assert sum(e["argv"][4] == "stop" for e in events) == 1
