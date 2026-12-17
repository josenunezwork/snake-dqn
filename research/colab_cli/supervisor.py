"""Mac broker for pinned jobs. No allocation retries, Drive mounts, or purchases.

All broker processes share one account mutation lock, even across worktrees and
state directories. A lane lock excludes duplicate dispatch; remote generations
and create-only records fence attempts. Live acceptance is deliberately separate.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator, Literal, overload

from research.colab_cli import policy
from research.colab_cli.accounting import (
    ACCOUNT_ASSIGNMENT_CAP,
    ACCOUNT_TYPE_CAPS,
    budget_warning,
    measurement_rate,
    warning_threshold,
)

ACCOUNT_ROOT = Path.home() / ".config/colab-cli/snake"
REPO = Path(__file__).resolve().parents[2]
OAUTH_PYTHON = str(Path.home() / ".venvs/colab-cli/bin/python")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RATE_CALIBRATION_INTERVAL_SECONDS = 5.0
RATE_CALIBRATION_STABLE_READS = 3
RATE_CALIBRATION_SECONDS = (
    2 * RATE_CALIBRATION_STABLE_READS * policy.READ_SECONDS
    + (RATE_CALIBRATION_STABLE_READS - 1) * RATE_CALIBRATION_INTERVAL_SECONDS
)
RATE_CALIBRATION_STABILITY_UNITS_PER_HOUR = 0.01
RETAINED_HANDOFF_PENDING_WAIT_SECONDS = 120.0
RETAINED_HANDOFF_PENDING_POLL_SECONDS = 2.0


class Refused(RuntimeError):
    """Admission, execution or evidence was not proven safe."""


def redact(value: str) -> str:
    """HTTP failures can contain proxy tokens in query parameters."""
    value = re.sub(
        r"(?i)((?:[?&]|%26)(?:[^=\s&]*token|key|code)=)[^&\s\"'<>]+",
        r"\1[REDACTED]",
        value,
    )
    return re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", value)


def sha256(path: Path) -> str:
    """Hash in bounded memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_once(path: Path, value: Any) -> None:
    """Create durable evidence without replacing an earlier attempt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=".receipt-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.link(temporary, path)  # Atomic create-only publication.
        finally:
            temporary.unlink(missing_ok=True)


def write_once_text(path: Path, text: str) -> None:
    """Create a durable UTF-8 log or text artifact without replacing an earlier file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=".log-", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def locked(path: Path, blocking: bool = True) -> Iterator[None]:
    """Cross-process account or lane lock; never unlink lock inodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise Refused(f"already supervised: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.contextmanager
def account_locked(
    cli: Any, *, cleanup: bool = False, deadline: float | None = None
) -> Iterator[None]:
    """Wait for the allocator without starving another lane's runtime lease."""
    path = ACCOUNT_ROOT / "broker.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    cleanup_deadline = time.monotonic() + 600
    effective_deadline = (
        cli.deadline
        if deadline is None
        else (deadline if cli.deadline is None else min(cli.deadline, deadline))
    )
    with path.open("a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cleanup and time.monotonic() >= cleanup_deadline:
                    print(
                        "\aSTOP_LOCK_UNAVAILABLE: durable recovery record retained",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise Refused("STOP_LOCK_UNAVAILABLE after 600s")
                if (
                    not cleanup
                    and effective_deadline is not None
                    and time.monotonic() >= effective_deadline
                ):
                    raise Refused("deadline reached while awaiting account broker")
                if not cleanup and cli.renew is not None:
                    cli.renew()
                time.sleep(2)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def safe_relative(value: str) -> str:
    """Reject traversal and ambiguous remote paths."""
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(p in {"..", "."} for p in value.split("/")):
        raise Refused(f"unsafe relative path: {value!r}")
    return str(path)


def positive(value: Any, name: str) -> float:
    """Validate caps without accepting booleans, infinities, or NaNs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Refused(f"{name} must be numeric")
    if not math.isfinite(value) or value <= 0:
        raise Refused(f"{name} must be finite and positive")
    return float(value)


CANARY_HANDOFF_SCHEMA = "colab-canary-handoff/v1"
CANARY_HANDOFF_RESULT_SCHEMA = "colab-canary-handoff-result/v1"
_HANDOFF_BLOCK_RE = re.compile(
    r"^\s*(?:BLOCK|HOLD)\b|RUNTIME BLOCKED|do not run this|PREPARED_NOT_DISPATCHED"
)


def check_retained_handoff_canary(
    manifest: dict[str, Any],
    repo: Path | None = None,
    *,
    expected_receipt_path: Path | None = None,
    expected_session: str | None = None,
) -> None:
    """Validate a job manifest bound to a live COMPLETED_SESSION_RETAINED canary receipt.

    Verifies the retained receipt's create-only status and optional live session
    identity, then delegates every family, transport, input-coverage, export,
    hardware, and CUDA-observation check to sealed ``canary.check`` via an
    ephemeral directory view without modifying the canary output directory.
    """
    from research.colab_cli import canary

    repo = REPO if repo is None else repo
    if canary.is_canary(manifest):
        raise canary.CanaryError("retained canary handoff target cannot itself be a probe canary")
    request = manifest.get("canary")
    if (
        not isinstance(request, dict)
        or set(request) != {"receipt", "retained_handoff"}
        or request.get("retained_handoff") is not True
    ):
        raise canary.CanaryError(
            "retained canary handoff requires exact canary={receipt, retained_handoff=true}"
        )
    binding = request.get("receipt")
    if not isinstance(binding, dict) or not re.fullmatch(
        r"[0-9a-f]{64}", str(binding.get("sha256", ""))
    ):
        raise canary.CanaryError("dispatch requires a SHA-bound family canary receipt")
    path = Path(str(binding.get("path", ""))).expanduser()
    if not path.is_absolute() or not path.is_file() or canary.digest(path) != binding["sha256"]:
        raise canary.CanaryError("canary receipt is missing or its SHA256 differs")
    if expected_receipt_path is not None and path.resolve() != expected_receipt_path.resolve():
        raise canary.CanaryError("handoff job does not bind the active session's canary receipt")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise canary.CanaryError("canary receipt must be a JSON object")
    if (
        receipt.get("status") != "COMPLETED_SESSION_RETAINED"
        or receipt.get("stop_verified") is not False
        or receipt.get("error")
        or receipt.get("cleanup_error")
        or receipt.get("failure_class") is not None
        or not isinstance(receipt.get("canary_evidence"), dict)
    ):
        raise canary.CanaryError(
            "retained canary handoff requires a clean COMPLETED_SESSION_RETAINED canary receipt"
        )
    if expected_session is not None and receipt.get("session") != expected_session:
        raise canary.CanaryError("retained canary receipt session differs from live session")

    source_output = path.parent
    with tempfile.TemporaryDirectory(prefix="canary-handoff-check-") as temp_dir:
        temp_output = Path(temp_dir)
        for item_name in ("manifest.json", "upload-measurement.json", "hardware.json", "exports"):
            src_item = source_output / item_name
            if src_item.exists():
                (temp_output / item_name).symlink_to(src_item.resolve())
        temp_receipt_path = temp_output / "receipt.json"
        released_view = {**receipt, "status": "PASS", "stop_verified": True}
        temp_receipt_path.write_text(json.dumps(released_view, sort_keys=True), encoding="utf-8")
        manifest_view = json.loads(json.dumps(manifest))
        manifest_view["canary"] = {
            "receipt": {
                "path": str(temp_receipt_path),
                "sha256": canary.digest(temp_receipt_path),
            }
        }
        canary.check(manifest_view, repo)


def validate_handoff_spec(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a ``colab-canary-handoff/v1`` specification before allocation."""
    if not isinstance(raw, dict) or raw.get("schema") != CANARY_HANDOFF_SCHEMA:
        raise Refused(f"canary handoff spec requires schema {CANARY_HANDOFF_SCHEMA!r}")
    job_name = raw.get("job_name")
    if not isinstance(job_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", job_name):
        raise Refused("handoff job_name must contain only letters, digits, dot, underscore, hyphen")
    raw_manifest_path = raw.get("job_manifest_path")
    if not isinstance(raw_manifest_path, str) or not Path(raw_manifest_path).is_absolute():
        raise Refused("handoff job_manifest_path must be an absolute path")
    job_manifest_path = Path(raw_manifest_path)
    if job_manifest_path.exists() or job_manifest_path.is_symlink():
        raise Refused(f"handoff job_manifest_path already exists: {job_manifest_path}")
    raw_output_dir = raw.get("job_output_dir")
    if not isinstance(raw_output_dir, str) or not Path(raw_output_dir).is_absolute():
        raise Refused("handoff job_output_dir must be an absolute path")
    job_output_dir = Path(raw_output_dir)
    if job_output_dir.exists() or job_output_dir.is_symlink():
        raise Refused(f"handoff job_output_dir already exists: {job_output_dir}")
    prepare_argv = raw.get("prepare_argv")
    if (
        not isinstance(prepare_argv, list)
        or not prepare_argv
        or any(not isinstance(tok, str) or not tok for tok in prepare_argv)
    ):
        raise Refused("handoff prepare_argv must be a nonempty list of nonempty strings")
    executable = Path(prepare_argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise Refused("handoff prepare_argv[0] must be an existing absolute executable")
    if not any("{canary_receipt}" in tok for tok in prepare_argv):
        raise Refused("handoff prepare_argv must include the {canary_receipt} placeholder")
    raw_cwd = raw.get("prepare_cwd")
    if not isinstance(raw_cwd, str) or not Path(raw_cwd).is_absolute():
        raise Refused("handoff prepare_cwd must be an absolute directory")
    prepare_cwd = Path(raw_cwd)
    if not prepare_cwd.is_dir():
        raise Refused(f"handoff prepare_cwd does not exist: {prepare_cwd}")
    raw_log = raw.get("prepare_log_path")
    prepare_log_path: str | None = None
    if raw_log is not None:
        if not isinstance(raw_log, str) or not Path(raw_log).is_absolute():
            raise Refused("handoff prepare_log_path must be an absolute path when set")
        log_path = Path(raw_log)
        if log_path.exists() or log_path.is_symlink():
            raise Refused(f"handoff prepare_log_path already exists: {log_path}")
        prepare_log_path = str(log_path)
    raw_ops_manifest = raw.get("ops_manifest_target")
    ops_manifest_target: str | None = None
    if raw_ops_manifest is not None:
        if not isinstance(raw_ops_manifest, str) or not Path(raw_ops_manifest).is_absolute():
            raise Refused("handoff ops_manifest_target must be an absolute path when set")
        ops_path = Path(raw_ops_manifest)
        if ops_path.exists() or ops_path.is_symlink():
            raise Refused(f"handoff ops_manifest_target already exists: {ops_path}")
        ops_manifest_target = str(ops_path)
    prepare_timeout = positive(raw.get("prepare_timeout_seconds", 300.0), "prepare_timeout_seconds")
    if prepare_timeout > 600.0:
        raise Refused("handoff prepare_timeout_seconds must be <= 600")
    max_job_timeout = positive(raw.get("max_job_timeout_minutes", 720.0), "max_job_timeout_minutes")
    if max_job_timeout > 1440.0:
        raise Refused("handoff max_job_timeout_minutes must be <= 1440")
    resolved_job_out = job_output_dir.resolve()
    for field_name, candidate_str in (
        ("job_manifest_path", str(job_manifest_path)),
        ("prepare_log_path", prepare_log_path),
        ("ops_manifest_target", ops_manifest_target),
    ):
        if candidate_str is not None:
            resolved_candidate = Path(candidate_str).resolve()
            if resolved_candidate == resolved_job_out or resolved_candidate.is_relative_to(
                resolved_job_out
            ):
                raise Refused(
                    f"handoff {field_name} ({resolved_candidate}) must not lie inside "
                    f"job_output_dir ({resolved_job_out})"
                )
    return {
        "schema": CANARY_HANDOFF_SCHEMA,
        "job_name": job_name,
        "job_manifest_path": str(job_manifest_path),
        "job_output_dir": str(job_output_dir),
        "prepare_argv": list(prepare_argv),
        "prepare_cwd": str(prepare_cwd),
        "prepare_log_path": prepare_log_path,
        "ops_manifest_target": ops_manifest_target,
        "prepare_timeout_seconds": prepare_timeout,
        "max_job_timeout_minutes": max_job_timeout,
    }


_HANDOFF_A1_AUTHORITY_SHA256 = "1c87898be554d8e66788da6f0a09ee7b842a514e530c1d0e1c624bcf58c3962c"
_HANDOFF_P1_FINALISATION_RULING = "fe0584595cca6f6fcb28071692e52e4fe8460f3ab90fc29429c027203ff9ebfc"
_HANDOFF_P1_ATTEMPT2_RULING = "55b13197d9d92f8eeb1c895180f01993ca11908f51c74a60d9a67065a0550d13"


def _handoff_a1_acceptance_limit(manifest: dict[str, Any], exemption: dict[str, Any]) -> bool:
    """Recognize the source-bound A1 ruler's authorized two-hour envelope."""
    budget = manifest.get("budget")
    unit_cap = budget.get("unit_cap") if isinstance(budget, dict) else None
    if unit_cap not in (None, 20):
        budget_warning("A1_LEGACY_UNIT_THRESHOLD", unit_cap=unit_cap)
    env = manifest.get("env")
    req = manifest.get("requirements")
    a1 = manifest.get("a1")
    return (
        exemption.get("kind") == "acceptance"
        and exemption.get("authority_sha256") == _HANDOFF_A1_AUTHORITY_SHA256
        and manifest.get("script") == "research/gpu_sim_spike/colab.sh"
        and isinstance(env, dict)
        and env.get("GPU_SIM_SPIKE_ENTRYPOINT") == "a1-ruler"
        and isinstance(req, dict)
        and req.get("gpu") == "A100"
        and req.get("allowed_gpus") == ["A100"]
        and isinstance(a1, dict)
        and a1.get("shapes") == [6, 256, 1024]
        and a1.get("mixes") == ["scripted", "frozen", "mixed"]
        and a1.get("repeats") == 3
        and a1.get("ticks_per_repeat") == 8
    )


def _require_handoff_resume_policy(manifest: dict[str, Any]) -> None:
    """Enforce exact parity with ``tools/ops/dispatch.py::require_resume_policy``."""
    if "resume" in manifest and "resume_exemption" in manifest:
        raise Refused("declare resume or resume_exemption, never both")
    if "resume_exemption" in manifest:
        exemption = manifest["resume_exemption"]
        if not isinstance(exemption, dict) or exemption.get("kind") not in (
            "short-canary",
            "acceptance",
        ):
            raise Refused("resume_exemption.kind must be short-canary or acceptance")
        reason = exemption.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise Refused("resume_exemption.reason must be nonempty")
        timeout = manifest.get("timeout_minutes")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise Refused("resume exemption requires a finite positive timeout_minutes")
        limit = 40 if exemption["kind"] == "short-canary" else 60
        if _handoff_a1_acceptance_limit(manifest, exemption):
            limit = 120
        if timeout > limit:
            raise Refused(
                f"{exemption['kind']} resume exemption requires timeout_minutes <= {limit}"
            )
        return
    resume = manifest.get("resume")
    if not isinstance(resume, dict):
        raise Refused("manifest requires a resume block (or declared resume_exemption)")
    for field in ("unit_kind", "ledger_path"):
        if not isinstance(resume.get(field), str) or not resume[field].strip():
            raise Refused(f"resume.{field} must be nonempty")
    if resume.get("skip_verified") is not True:
        raise Refused("resume.skip_verified must be true")
    retries = resume.get("max_outcome_blind_retries")
    env = manifest.get("env")
    phase = env.get("BL_P1_MODE") if isinstance(env, dict) else None
    ruled = manifest.get("p1_finalisation_ruling_sha256") == _HANDOFF_P1_FINALISATION_RULING
    maximum = {"y3-source": 1, "y3-replacement": 1, "qual-1m": 0}.get(phase)
    raw_attempt2 = manifest.get("p1_attempt2")
    attempt2 = raw_attempt2 if isinstance(raw_attempt2, dict) else {}
    if (
        ruled
        and phase == "y3-source"
        and attempt2.get("ruling_sha256") == _HANDOFF_P1_ATTEMPT2_RULING
    ):
        if (
            type(retries) is not int
            or retries != 2
            or attempt2.get("canary_attempts") != 1
            or attempt2.get("repair_attempts") != 1
            or attempt2.get("canary_retries") != 0
            or attempt2.get("further_repair_retries") != 0
        ):
            raise Refused("P1 attempt-2 requires wrapper maximum 2 and no further research retries")
    elif ruled and maximum is not None:
        if type(retries) is not int or retries != maximum:
            raise Refused(f"resume.max_outcome_blind_retries must be the ruled integer {maximum}")
    elif type(retries) is not int or retries != 2:
        raise Refused("resume.max_outcome_blind_retries must be the integer 2")


def _require_handoff_job_policy(manifest: dict[str, Any]) -> None:
    """Enforce dispatch-equivalent resume and admission policies on a handed-off job."""
    if manifest.get("scientific_admission") is False:
        raise Refused("manifest scientific_admission=false")
    forbidden_keys = (
        "operational_admission",
        "sandbox_admission",
        "p1_attempt2",
        "colab_control_nice0",
        "timing_calibration",
    )
    for key in forbidden_keys:
        if key in manifest:
            raise Refused(f"canary handoff forbids special admission block {key!r}")
    req = manifest.get("requirements")
    if not isinstance(req, dict):
        raise Refused("manifest requirements must be a map")
    if "prefer" in req:
        raise Refused("canary handoff target cannot declare requirements.prefer")
    budget = manifest.get("budget")
    if not isinstance(budget, dict) or not isinstance(budget.get("other_assignments", {}), dict):
        raise Refused("budget.other_assignments must be a map")
    _require_handoff_resume_policy(manifest)


def validate(
    manifest: dict[str, Any],
    repo: Path | None = None,
    *,
    retained_handoff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate inputs and a conservatively priced whole-session envelope."""
    repo = REPO if repo is None else repo
    m = json.loads(json.dumps(manifest))
    from research.colab_cli.schema import SchemaError, validate_manifest

    try:
        validate_manifest(m)
    except SchemaError as exc:
        raise Refused(str(exc)) from exc
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", m.get("job_id", "")):
        raise Refused("job_id must be a short lowercase identifier")
    commit = m.get("commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused("commit must be a full 40-character SHA")
    kind = subprocess.run(
        ["git", "cat-file", "-t", commit], cwd=repo, capture_output=True, text=True, timeout=10
    )
    if kind.returncode or kind.stdout.strip() != "commit":
        raise Refused("commit SHA must identify a Git commit object")
    script = safe_relative(m.get("script", ""))
    if not script.endswith(".sh"):
        raise Refused("script must be a pinned Bash .sh entrypoint")
    result = subprocess.run(
        ["git", "cat-file", "-t", f"{commit}:{script}"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode or result.stdout.strip() != "blob":
        raise Refused("script absent from pinned commit")
    req = m["requirements"]
    if req.get("gpu") not in {"cpu", "L4", "A100", "H100", "G4", "T4"}:
        raise Refused("explicit cpu/L4/A100/H100/G4/T4 required")
    allowed = req.get("allowed_gpus", [req["gpu"]])
    if (
        not isinstance(allowed, list)
        or not allowed
        or any(gpu not in {"cpu", "L4", "A100", "H100", "G4", "T4"} for gpu in allowed)
    ):
        raise Refused("allowed_gpus must name explicitly prepriced hardware")
    req["allowed_gpus"] = allowed
    if type(req.get("min_vcpu")) is not int or req["min_vcpu"] < 1:
        raise Refused("min_vcpu must be a positive integer")
    estimate = positive(req["est_minutes"], "est_minutes")
    timeout = positive(m["timeout_minutes"], "timeout_minutes")
    if timeout < 3:
        raise Refused("timeout_minutes must be >=3 for allocation and guarded cleanup")
    if timeout < 2 * estimate:
        raise Refused("timeout must include at least 2x measured estimate")
    budget = m.setdefault("budget", {})
    rate = budget["rate_units_per_hour"] = measurement_rate(
        budget.get("rate_units_per_hour", 0), "budget.rate_units_per_hour"
    )
    cap = warning_threshold(budget.get("unit_cap"), "budget.unit_cap")
    if "unit_cap" in budget:
        budget["unit_cap"] = cap
    reserve = warning_threshold(budget.get("reserve_units"), "reserve_units", 0)
    budget["reserve_units"] = reserve
    # Includes allocation, bootstrap and final transfer/stop, not just trainer time.
    if cap is not None and timeout * rate / 60 > cap:
        budget_warning(
            "TIMEOUT_PRICE_ABOVE_UNIT_CAP", priced_units=timeout * rate / 60, unit_cap=cap
        )
    output = Path(m["output_dir"]).expanduser()
    if not output.is_absolute() or output.exists():
        raise Refused("output_dir must be an absolute fresh Mac directory")
    m["output_dir"] = str(output)
    if m.get("backup_dir") and not Path(m["backup_dir"]).expanduser().is_absolute():
        raise Refused("backup_dir must be an absolute Mac/Drive-for-desktop path")
    env = m.get("env", {})
    if not isinstance(env, dict) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not isinstance(v, str)
        for k, v in env.items()
    ):
        raise Refused("env must map valid variable names to strings")
    if any(
        k in env for k in ("HOME", "PATH", "PYTHONPATH", "COLAB_OUTPUT_DIR", "QUEUE_OUTPUT_DIR")
    ):
        raise Refused("env cannot replace transport paths")
    m["env"] = env
    destinations = set()
    for item in m.get("inputs", []):
        if not isinstance(item, dict):
            raise Refused("input must be an object")
        dest = safe_relative(item["dest"])
        if dest in destinations:
            raise Refused("duplicate input destination")
        destinations.add(dest)
        if "url" in item:
            if "path" in item:
                raise Refused("public input cannot also name a local path")
            from research.colab_cli.inputs import InputError, validate_public_input

            try:
                public = validate_public_input(item)
            except InputError as exc:
                raise Refused(str(exc)) from exc
            if public["size_bytes"] > 2 * 1024**3:
                raise Refused("public input exceeds 2 GiB bounded delivery limit")
            item.update(public)
            continue
        path = Path(item["path"]).expanduser().resolve(strict=True)
        if not path.is_file() or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise Refused("input must be a file with SHA256")
        if sha256(path) != item["sha256"]:
            raise Refused(f"input hash mismatch: {path}")
        item["path"] = str(path)
    if "exec_poll_recovery_seconds" in m:
        recovery = positive(m["exec_poll_recovery_seconds"], "exec_poll_recovery_seconds")
        if recovery > policy.EXEC_POLL_RECOVERY_SECONDS:
            raise Refused("exec_poll_recovery_seconds must be <=1200")
    lease = positive(m.get("lease_seconds", 180), "lease_seconds")
    if not 180 <= lease <= 600:
        raise Refused("lease_seconds must be 180..600 (bounded transfer margin)")
    m["lease_seconds"] = lease
    m["max_export_bytes"] = int(positive(m.get("max_export_bytes", 1024**3), "max_export_bytes"))
    if m["max_export_bytes"] > 2 * 1024**3:
        raise Refused("maximum artifact size is 2 GiB (transferred in bounded chunks)")
    from research.colab_cli.admission import check_study_manifest

    check_study_manifest(m, repo)
    from research.colab_cli.canary import CanaryError, check

    try:
        if retained_handoff is not None:
            check_retained_handoff_canary(
                m,
                repo,
                expected_receipt_path=retained_handoff.get("receipt_path"),
                expected_session=retained_handoff.get("session"),
            )
        else:
            if isinstance(m.get("canary"), dict) and m["canary"].get("retained_handoff"):
                raise Refused(
                    "retained_handoff manifest can only run inside an active Broker handoff"
                )
            check(m, repo)
    except CanaryError as exc:
        raise Refused(str(exc)) from exc
    return m


def input_preflight(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify public input bytes on the Mac before reserving or allocating."""
    from research.colab_cli.inputs import InputError, preflight

    rows = [item for item in manifest.get("inputs", []) if "url" in item]
    if not rows:
        return []
    try:
        return preflight(rows)
    except InputError as exc:
        raise Refused(str(exc)) from exc


class CLI:
    """Pinned official CLI as a bounded subprocess, never a shell command."""

    def __init__(self, binary: str, config: Path, session: str = "") -> None:
        self.binary, self.config, self.session = binary, config, session
        self.exec_uncertain = False
        self.cleanup_uncertain_reason: str | None = None
        self.poll_recovery_endpoint: str | None = None
        self.exec_poll_recovery_seconds = policy.EXEC_POLL_RECOVERY_SECONDS
        self.cleanup_mode = False
        self.deadline: float | None = None
        self.priced_deadline: float | None = None
        self.notebook_hash = uuid.uuid4().hex
        self.assignment_record = config.with_suffix(".assignment.json")
        self.oauth_python = os.environ.get("SNAKE_COLAB_OAUTH_PYTHON", OAUTH_PYTHON)
        self.renew: Callable[[], Any] | None = None
        self.transfer_records: list[dict[str, Any]] = []
        self.contents_transfers: list[dict[str, Any]] = []
        self.call_records: list[dict[str, Any]] = []
        self.operation_records: list[dict[str, Any]] = []
        self._control_context = threading.local()
        self.verified_exports: dict[str, dict[str, Any]] = {}
        self.periodic_export_failures: dict[str, int] = {}
        self.periodic_export_stalled_cycles = 0
        self._deferred_remote_cleanups: dict[str, list[str]] = {}
        self._deferred_remote_cleanups_lock = threading.Lock()
        self.warmup_seconds = 0.0
        self._lease_stop = threading.Event()
        self._lease_thread: threading.Thread | None = None
        self._retained_leases: list[tuple[str, str, float]] = []

    def _cap_label(self) -> str:
        return (
            "download"
            if getattr(self._control_context, "transfer_direction", "upload") == "download"
            else "upload"
        )

    def remaining_seconds(self, allowance: float, *, staging_control: bool = True) -> float:
        """Clip non-CLI helpers to the same first-cap-wins session clock."""
        staging_deadline = getattr(self._control_context, "deadline", math.inf)
        transfer_direction = getattr(self._control_context, "transfer_direction", "upload")
        remaining = min(
            allowance,
            (
                self.staging_control_seconds()
                if staging_control
                and staging_deadline != math.inf
                and transfer_direction == "upload"
                else math.inf
            ),
            staging_deadline - time.monotonic(),
            (self.deadline if self.deadline is not None else math.inf) - time.monotonic(),
        )
        if remaining <= 0:
            if (
                transfer_direction == "download"
                and time.monotonic() >= staging_deadline
                and (self.deadline is None or staging_deadline <= self.deadline)
            ):
                raise Refused("total download time cap reached before helper")
            raise Refused("whole-session deadline reached before helper")
        return remaining

    def staging_control_seconds(self) -> float:
        """Return the source-only exception to the short staging RPC budget."""
        return (
            policy.SOURCE_CONTROL_SECONDS
            if getattr(self._control_context, "source_delivery", False)
            else policy.STAGING_CONTROL_SECONDS
        )

    @contextlib.contextmanager
    def staging_controls(self, deadline: float, *, source_delivery: bool = False) -> Iterator[None]:
        """Bound foreground staging without starving the independent lease thread."""
        previous = getattr(self._control_context, "deadline", math.inf)
        previous_direction = getattr(self._control_context, "transfer_direction", "upload")
        previous_source = getattr(self._control_context, "source_delivery", False)
        self._control_context.deadline = min(previous, deadline)
        self._control_context.transfer_direction = "upload"
        self._control_context.source_delivery = source_delivery
        try:
            if time.monotonic() >= self._control_context.deadline:
                raise Refused("total upload time cap reached before staging control")
            yield
        finally:
            self._control_context.deadline = previous
            self._control_context.transfer_direction = previous_direction
            self._control_context.source_delivery = previous_source

    @contextlib.contextmanager
    def download_controls(self, deadline: float) -> Iterator[None]:
        """Bound per-file downloads and route lease renewals through Contents PUT."""
        previous = getattr(self._control_context, "deadline", math.inf)
        previous_direction = getattr(self._control_context, "transfer_direction", "upload")
        previous_source = getattr(self._control_context, "source_delivery", False)
        self._control_context.deadline = min(previous, deadline)
        self._control_context.transfer_direction = "download"
        self._control_context.source_delivery = False
        try:
            if time.monotonic() >= self._control_context.deadline:
                raise Refused("total download time cap reached before download control")
            yield
        finally:
            self._control_context.deadline = previous
            self._control_context.transfer_direction = previous_direction
            self._control_context.source_delivery = previous_source

    @contextlib.contextmanager
    def operation(self, tag: str) -> Iterator[None]:
        """Record monotonic intervals; overlapping heartbeat work stays identifiable."""
        previous = getattr(self._control_context, "tag", "control")
        self._control_context.tag = tag
        started = time.monotonic()
        status = "failed"
        try:
            yield
            status = "completed"
        finally:
            ended = time.monotonic()
            self.operation_records.append(
                {
                    "operation": tag,
                    "started_monotonic": started,
                    "ended_monotonic": ended,
                    "elapsed_seconds": ended - started,
                    "status": status,
                    "thread": threading.current_thread().name,
                }
            )
            self._control_context.tag = previous

    def start_lease(self, root: str, generation: str, lease_seconds: float) -> None:
        """Renew via Contents while a kernel/control RPC is blocked.

        This single daemon owns only generation-bound lease PUTs (including any
        retained completed roots sharing the live session). It never submits
        kernel code, allocates, launches, or stops. The watchdog remains
        responsible for actual Mac loss or exhausted wall/unit budget.
        """
        self.stop_lease(wait=True)
        self._lease_stop = threading.Event()
        stop_event = self._lease_stop

        def heartbeat() -> None:
            while not stop_event.is_set() and not self.cleanup_mode:
                cycle_started = time.monotonic()
                targets = [(root, generation, lease_seconds)]
                seen = {(root, generation)}
                for item in list(self._retained_leases):
                    key = (item[0], item[1])
                    if key not in seen:
                        seen.add(key)
                        targets.append(item)
                divisor = 2 * len(targets) + 1
                for target_root, target_gen, target_lease in targets:
                    if stop_event.is_set() or self.cleanup_mode:
                        return
                    try:
                        timeout = self.remaining_seconds(
                            min(policy.READ_SECONDS, max(5.0, target_lease / divisor))
                        )
                        self._put_lease(target_root, target_gen, timeout)
                    except Exception:
                        # A missing heartbeat is handled by the remote watchdog;
                        # transport errors cannot extend the session or its lease.
                        pass
                delay = max(1.0, 30.0 - (time.monotonic() - cycle_started))
                if stop_event.wait(delay):
                    return

        self._lease_thread = threading.Thread(target=heartbeat, name="colab-lease", daemon=True)
        self._lease_thread.start()

    def _put_lease(self, root: str, generation: str, timeout: float) -> None:
        """Write one complete lease using the Contents atomic file-save path."""
        if threading.current_thread() is self._lease_thread and (
            self._lease_stop.is_set() or self.cleanup_mode
        ):
            return
        with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
            json.dump({"generation": generation, "renewal_clock": "contents-mtime"}, handle)
            handle.flush()
            with self.operation("renewal-heartbeat"):
                self.call(
                    "upload",
                    "-s",
                    self.session,
                    handle.name,
                    root + "/lease-heartbeat.json",
                    timeout=timeout,
                )

    def renew_runtime_lease(self, root: str, generation: str, *, force: bool = False) -> Any:
        """Use fenced Contents during staging; obtain kernel state when requested."""
        with self.operation("renewal"):
            if not force and getattr(self._control_context, "deadline", math.inf) != math.inf:
                # The watchdog validates the generation and VM mtime. Staging
                # needs no kernel state read, and must not queue renewal execs
                # behind data PUTs. The caller retains credential/account checks.
                # Contents heartbeats do not execute kernel controls.
                # Match the background heartbeat's 60s allowance;
                # keep the real staging/session caps and single dispatch.
                self._put_lease(
                    root,
                    generation,
                    self.remaining_seconds(policy.STAGING_HEARTBEAT_SECONDS, staging_control=False),
                )
                return None
            operation = (
                f"read_state({root!r},{generation!r},renew=True,compact=True)"
                if force
                else f"renew_lease({root!r},{generation!r})"
            )
            return self.poll_rpc(
                "import importlib.util\n"
                f"runtime_path={root + '/runtime.py'!r}\n"
                "s=importlib.util.spec_from_file_location('snake_runtime',runtime_path)\n"
                "mod=importlib.util.module_from_spec(s)\ns.loader.exec_module(mod)\n"
                f"result=mod.{operation}"
            )

    def stop_lease(self, *, wait: bool = False) -> None:
        """Fence future lease PUTs before simulated Mac loss or broker cleanup."""
        self._lease_stop.set()
        if wait and self._lease_thread is not None:
            self._lease_thread.join(timeout=policy.READ_SECONDS + 5)
            if self._lease_thread.is_alive():
                raise Refused("lease PUT did not quiesce before Mac-loss observation")
        # Do not wait on an in-flight idempotent PUT before stopping spending.
        # It cannot allocate or undo a verified unassignment.

    @contextlib.contextmanager
    def limit_deadline(self, deadline: float) -> Iterator[None]:
        """Temporarily narrow the session cap; never use for input staging."""
        original = self.deadline
        self.deadline = min(original if original is not None else math.inf, deadline)
        try:
            yield
        finally:
            self.deadline = original

    def call(self, *args: str, timeout: float = policy.READ_SECONDS) -> str:
        """Retry read-only commands within one budget; mutations get one dispatch."""
        deadline = time.monotonic() + timeout
        attempts = policy.ATTEMPTS if args[0] in policy.READ_COMMANDS else 1
        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Refused(f"colab {args[0]} operation budget exhausted")
            started = time.monotonic()
            status = "failed"
            try:
                result = self._call_once(*args, timeout=remaining)
                status = "completed"
                return result
            except (Refused, OSError, subprocess.SubprocessError) as exc:
                if attempt + 1 == attempts or not policy.transient_error(exc):
                    raise
                delay = min(policy.BACKOFF_SECONDS[attempt], max(0, deadline - time.monotonic()))
                if delay:
                    time.sleep(delay)
            finally:
                self.call_records.append(
                    {
                        "command": args[0],
                        "operation": getattr(self._control_context, "tag", "control"),
                        "started_monotonic": started,
                        "ended_monotonic": time.monotonic(),
                        "thread": threading.current_thread().name,
                        "attempt": attempt + 1,
                        "timeout_seconds": remaining,
                        "status": status,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
        raise Refused("read retry budget exhausted")

    def _call_once(self, *args: str, timeout: float) -> str:
        if args[0] != "stop" and not (args[0] == "sessions" and self.cleanup_mode):
            deadline = min(
                self.deadline if self.deadline is not None else math.inf,
                getattr(self._control_context, "deadline", math.inf),
            )
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                if time.monotonic() >= getattr(self._control_context, "deadline", math.inf):
                    raise Refused(f"total {self._cap_label()} time cap reached before CLI call")
                raise Refused("whole-session deadline reached before CLI call")
        env = {
            **os.environ,
            "SNAKE_COLAB_NOTEBOOK_HASH": self.notebook_hash,
            "SNAKE_COLAB_ASSIGNMENT_RECORD": str(self.assignment_record),
            "SNAKE_COLAB_CONFIG": str(self.config),
            "SNAKE_COLAB_SESSION": self.session,
            "NO_COLOR": "1",
            "COLUMNS": "240",
        }
        self.config.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        hook = self.config.parent / "cli-hook"
        hook.mkdir(exist_ok=True, mode=0o700)
        guard_path = Path(__file__).with_name("cli_guard.py")
        hook_code = (
            "import os,runpy\ntry:\n    runpy.run_path("
            + repr(str(guard_path))
            + ", run_name='snake_cli_guard')\nexcept BaseException:\n    os._exit(70)\n"
        )
        hook_file = hook / "sitecustomize.py"
        if not hook_file.exists() or hook_file.read_text() != hook_code:
            with tempfile.NamedTemporaryFile("w", dir=hook, delete=False) as handle:
                handle.write(hook_code)
                temporary = Path(handle.name)
            try:
                os.replace(temporary, hook_file)
            finally:
                temporary.unlink(missing_ok=True)
        env["PYTHONPATH"] = str(hook) + os.pathsep + env.get("PYTHONPATH", "")
        transfer_started = time.monotonic()
        transfer_status = "failed"
        size = Path(args[-2]).stat().st_size if args[0] == "upload" else 0
        try:
            result = subprocess.run(
                [self.binary, "--auth", "oauth2", "--config", str(self.config), *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                umask=0o077,
            )
            if result.returncode == 0:
                transfer_status = "completed"
                if args[0] == "download":
                    size = Path(args[-1]).stat().st_size
        finally:
            if self.config.exists():
                self.config.chmod(0o600)
            if args[0] in {"upload", "download"}:
                elapsed = max(time.monotonic() - transfer_started, 1e-9)
                self.contents_transfers.append(
                    {
                        "direction": args[0],
                        "operation": getattr(self._control_context, "tag", "control"),
                        "started_monotonic": transfer_started,
                        "ended_monotonic": time.monotonic(),
                        "thread": threading.current_thread().name,
                        "remote": args[-1] if args[0] == "upload" else args[-2],
                        "size_bytes": size if transfer_status == "completed" else None,
                        "elapsed_seconds": elapsed,
                        "bytes_per_second": (
                            size / elapsed if transfer_status == "completed" else None
                        ),
                        "status": transfer_status,
                    }
                )
        output = redact(ANSI.sub("", result.stdout + result.stderr))
        if result.returncode:
            raise Refused(f"colab {args[0]} failed ({result.returncode}): {output[-2000:]}")
        return output

    @overload
    def sessions(
        self, timeout: float = ..., *, include_hardware: Literal[False] = ...
    ) -> dict[str, str]: ...

    @overload
    def sessions(
        self, timeout: float = ..., *, include_hardware: Literal[True]
    ) -> tuple[dict[str, str], dict[str, str]]: ...

    def sessions(
        self, timeout: float = policy.READ_SECONDS, *, include_hardware: bool = False
    ) -> dict[str, str] | tuple[dict[str, str], dict[str, str]]:
        output = self.call("sessions", timeout=timeout)
        rows = re.findall(
            r"^\[([^\]]+)\]\s+(\S+)\s+\| Hardware:[ \t]*([^|\n]*?)[ \t]*(?:\|.*)?$",
            output,
            re.M,
        )
        if not rows and "No active sessions found on server." not in output:
            raise Refused("unrecognized account sessions output")
        endpoints = {endpoint: name for name, endpoint, _ in rows}
        if include_hardware:
            hardware = {endpoint: hw.strip().upper() for _, endpoint, hw in rows}
            return endpoints, hardware
        return endpoints

    def usage(self, timeout: float = policy.READ_SECONDS) -> dict[str, float]:
        output = self.call("usage", timeout=timeout)
        result = {}
        for key, label in (
            ("balance", "Current balance"),
            ("rate", "Usage rate"),
            ("assignments", "Active assignments"),
        ):
            match = re.search(rf"{label}:\s*(-?[0-9]+(?:\.[0-9]+)?)", output)
            if not match:
                raise Refused("unrecognized account usage output")
            result[key] = float(match[1])
        return result

    def rpc(
        self, code: str, timeout: float = policy.RPC_SECONDS, *, completion_grace: float = 10
    ) -> Any:
        """Prove completion by nonce, with optional transport acknowledgement grace."""
        if self.exec_uncertain:
            raise Refused("previous exec uncertain/busy; refusing to resubmit to kernel")
        staging_deadline = getattr(self._control_context, "deadline", math.inf)
        transfer_direction = getattr(self._control_context, "transfer_direction", "upload")
        if staging_deadline != math.inf:
            timeout = min(
                timeout,
                self.staging_control_seconds() if transfer_direction == "upload" else math.inf,
                staging_deadline - time.monotonic(),
            )
            completion_grace = 0
            if timeout <= 0:
                raise Refused(f"total {self._cap_label()} time cap reached before control RPC")
        nonce = "SNAKE_RPC_" + uuid.uuid4().hex
        wrapped = (
            "import json, traceback\ntry:\n"
            + "\n".join("    " + line for line in code.splitlines())
            + f"\n    print({nonce!r} + json.dumps({{'ok':True,'value':result}}))\n"
            + "except BaseException as exc:\n"
            + f"    print({nonce!r} + json.dumps({{'ok':False,'error':repr(exc)}}))\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py") as handle:
            compile(wrapped, "<colab-cli-rpc>", "exec")
            handle.write(wrapped)
            handle.flush()
            try:
                output = self.call(
                    "exec",
                    "-s",
                    self.session,
                    "-f",
                    handle.name,
                    "--timeout",
                    str(timeout),
                    timeout=timeout + completion_grace,
                )
                matches = re.findall(re.escape(nonce) + r"(\{[^\n]*\})", output)
                if not matches:
                    raise Refused("kernel completion not acknowledged (busy/error/timeout)")
                reply = json.loads(matches[-1])
            except BaseException:
                self.exec_uncertain = True
                raise
        if not reply["ok"]:
            raise Refused(f"kernel error despite CLI exit zero: {reply.get('error')}")
        return reply["value"]

    def wait_runtime_ready(self, output: Path) -> None:
        """Bound cold-start latency before credentials, uploads or their clock.

        Only read-only probes repeat. After an ambiguous tiny exec, another
        exec requires fresh independent idle proof, just like telemetry.
        Allocation and useful work are never retried here.
        """
        from research.colab_cli.cli_guard import kernel_idle, runtime_ready

        started = time.monotonic()
        evidence: dict[str, Any] = {"status": "INCOMPLETE", "attempts": 0}
        try:
            deadline = started + self.remaining_seconds(policy.WARMUP_SECONDS)
            # A count bound also protects against a stalled monotonic clock.
            for attempt in range(int(policy.WARMUP_SECONDS / policy.WARMUP_INTERVAL_SECONDS) + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                evidence["attempts"] = attempt + 1
                submitted = False
                try:
                    ready = runtime_ready(
                        self.oauth_python,
                        self.config,
                        self.session,
                        timeout=self.remaining_seconds(min(policy.WARMUP_PROBE_SECONDS, remaining)),
                    )
                    if ready and self.exec_uncertain:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        ready = kernel_idle(
                            self.oauth_python,
                            self.config,
                            self.session,
                            timeout=self.remaining_seconds(
                                min(policy.WARMUP_PROBE_SECONDS, remaining)
                            ),
                        )
                    if ready:
                        # A first exec creates the kernel. After uncertainty,
                        # only the independent kernel GET permits another exec.
                        self.exec_uncertain = False
                        self.cleanup_uncertain_reason = None
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        submitted = True
                        result = self.rpc(
                            "# SNAKE_RUNTIME_READINESS\n"
                            "from pathlib import Path\n"
                            "result={'ready': Path('/content').is_dir()}",
                            timeout=self.remaining_seconds(
                                min(policy.WARMUP_PROBE_SECONDS, remaining)
                            ),
                            completion_grace=0,
                        )
                        if result != {"ready": True}:
                            raise Refused("runtime readiness exec returned unknown state")
                        if time.monotonic() >= deadline:
                            break
                        self.remaining_seconds(1)
                        evidence["status"] = "PASS"
                        return
                except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    # An unacknowledged exec may still be busy. Poll GETs until
                    # independent idle proof; acknowledged kernel errors fail.
                    if (submitted and not self.exec_uncertain) or not policy.transient_error(exc):
                        raise
                    evidence["last_probe_error"] = redact(repr(exc))
                delay = min(policy.WARMUP_INTERVAL_SECONDS, max(0, deadline - time.monotonic()))
                if delay:
                    time.sleep(delay)
            raise Refused("runtime readiness warmup deadline reached; kernel remains busy/unknown")
        except BaseException as exc:
            evidence["error"] = redact(repr(exc))
            raise
        finally:
            self.warmup_seconds = max(0, time.monotonic() - started)
            evidence["elapsed_seconds"] = self.warmup_seconds
            write_once(output / "warmup-measurement.json", evidence)

    def recoverable_rpc(self, code: str, timeout: float | None = None) -> Any:
        """Recover an acknowledgement without repeating a committed mutation.

        One durable UUID record fences the operation across verified-idle
        retries. A completed record returns its saved result; a started record
        without a result is ambiguous and refuses. The operation may start only
        when its record does not exist, never merely because the kernel is idle.
        """
        record = "/content/.snake-rpc-" + uuid.uuid4().hex + ".json"
        allow_idempotent_restart = bool(getattr(self._control_context, "source_delivery", False))
        incomplete_branch = (
            "        _snake_record.unlink(missing_ok=True)\n"
            if allow_idempotent_restart
            else (
                "        raise RuntimeError('operation started without durable completion; '\n"
                "                           'refusing replay')\n"
            )
        )
        guarded = (
            "# SNAKE_RECOVERABLE_RPC\n"
            "import json as _snake_json, os as _snake_os\n"
            "from pathlib import Path as _SnakePath\n"
            f"_snake_record=_SnakePath({record!r})\n"
            "_snake_reused=False\n"
            "if _snake_record.exists():\n"
            "    _snake_saved=_snake_json.loads(_snake_record.read_text())\n"
            "    if _snake_saved.get('status') != 'completed':\n"
            + incomplete_branch
            + "    else:\n"
            "        result=_snake_saved['result']\n"
            "        _snake_reused=True\n"
            "if not _snake_reused:\n"
            "    with _snake_record.open('x') as _snake_handle:\n"
            "        _snake_json.dump({'status':'started'},_snake_handle)\n"
            "        _snake_handle.flush()\n"
            "        _snake_os.fsync(_snake_handle.fileno())\n"
            + "\n".join("    " + line for line in code.splitlines())
            + "\n    _snake_temporary=_snake_record.with_suffix('.tmp')\n"
            "    with _snake_temporary.open('x') as _snake_handle:\n"
            "        _snake_json.dump({'status':'completed','result':result},_snake_handle)\n"
            "        _snake_handle.flush()\n"
            "        _snake_os.fsync(_snake_handle.fileno())\n"
            "    _snake_os.replace(_snake_temporary,_snake_record)\n"
        )
        previous_mutating = getattr(self._control_context, "mutating_rpc", False)
        self._control_context.mutating_rpc = True
        try:
            return self.poll_rpc(guarded, timeout=timeout)
        finally:
            self._control_context.mutating_rpc = previous_mutating

    def recovery_identity(self, timeout: float) -> None:
        """Recheck durable ownership and backend membership before retrying exec."""
        record = json.loads(self.assignment_record.read_text())
        config = json.loads(self.config.read_text()).get(self.session, {})
        endpoint = self.poll_recovery_endpoint
        try:
            # The CLI guard persists str(UUID), while this process retains hex.
            nonce_matches = uuid.UUID(record.get("notebook_hash", "")) == uuid.UUID(
                self.notebook_hash
            )
        except (ValueError, TypeError, AttributeError):
            nonce_matches = False
        if (
            not endpoint
            or record.get("endpoint") != endpoint
            or not nonce_matches
            or config.get("endpoint") != endpoint
        ):
            raise Refused("assignment identity changed during telemetry recovery")
        sessions = self.sessions(timeout=timeout)
        if endpoint not in sessions:
            raise Refused("supervised assignment disappeared during telemetry recovery")
        if sessions[endpoint] != self.session:
            raise Refused("assignment identity changed during telemetry recovery")
        if len(sessions) > ACCOUNT_ASSIGNMENT_CAP:
            raise Refused("account-wide assignment cap exceeded during telemetry recovery")

    def clear_uncertain_if_idle(self, *, deadline: float | None = None) -> str | None:
        """Clear exec_uncertain after a swallowed idempotent cleanup iff kernel is idle."""
        from research.colab_cli.cli_guard import kernel_idle

        if not self.exec_uncertain:
            self.cleanup_uncertain_reason = None
            return None
        control_deadline = getattr(self._control_context, "deadline", math.inf)
        bound = min(
            deadline if deadline is not None else math.inf,
            control_deadline,
            self.deadline if self.deadline is not None else math.inf,
        )
        available = bound - time.monotonic()
        if available <= 0:
            return "transfer/session deadline reached before cleanup idle check"
        try:
            if self.poll_recovery_endpoint and control_deadline == math.inf:
                self.recovery_identity(min(policy.READ_SECONDS, available))
                available = bound - time.monotonic()
                if available <= 0:
                    return "transfer/session deadline reached during cleanup identity check"
            probe_cap = (
                policy.STAGING_CONTROL_SECONDS
                if control_deadline != math.inf
                else policy.WARMUP_PROBE_SECONDS
            )
            with self.operation("recovery-idle"):
                idle = kernel_idle(
                    self.oauth_python,
                    self.config,
                    self.session,
                    timeout=min(probe_cap, available),
                )
        except Exception as exc:
            return f"cleanup idle check failed: {redact(str(exc))[-300:]}"
        if idle and bound - time.monotonic() > 0:
            self.exec_uncertain = False
            self.cleanup_uncertain_reason = None
            return None
        return "kernel remained busy/unknown during cleanup idle check"

    def poll_rpc(self, code: str, timeout: float | None = None, *, mutating: bool = False) -> Any:
        """Retry transient reads on an owned assignment inside a wall-clock window.

        Uncertain execs require fresh backend ownership and independent kernel-idle
        proof before replay. Permanent errors, staging caps and session caps fail
        immediately. The Contents heartbeat continues independently throughout.
        Explicit caller timeouts can only narrow the recovery window.
        """
        from research.colab_cli.cli_guard import kernel_idle

        is_mutating = mutating or getattr(self._control_context, "mutating_rpc", False)
        staging_deadline = getattr(self._control_context, "deadline", math.inf)
        transfer_direction = getattr(self._control_context, "transfer_direction", "upload")
        source_delivery = bool(getattr(self._control_context, "source_delivery", False))
        upload_staging = staging_deadline != math.inf and transfer_direction == "upload"
        extended = bool(self.poll_recovery_endpoint) and not upload_staging
        allowance = (
            self.exec_poll_recovery_seconds
            if extended
            else (policy.SOURCE_RECOVERY_SECONDS if source_delivery else policy.TELEMETRY_SECONDS)
        )
        if timeout is not None:
            allowance = min(allowance, positive(timeout, "poll timeout"))
        recovery_window = (
            policy.SOURCE_RECOVERY_SECONDS if source_delivery else policy.STAGING_RECOVERY_SECONDS
        )
        deadline = min(
            time.monotonic() + allowance,
            self.deadline if self.deadline is not None else math.inf,
            staging_deadline,
            (
                time.monotonic() + max(recovery_window, self.staging_control_seconds())
                if upload_staging
                else math.inf
            ),
        )

        last_exc: BaseException | None = None

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                if time.monotonic() >= staging_deadline:
                    raise Refused(
                        f"total {self._cap_label()} time cap reached during control recovery"
                    ) from last_exc
                raise Refused("deadline reached during telemetry recovery") from last_exc
            return seconds

        def recover_idle() -> None:
            probe = 0
            while True:
                remaining()
                idle = False
                try:
                    if extended:
                        self.recovery_identity(min(policy.READ_SECONDS, remaining()))
                    with self.operation("recovery-idle"):
                        idle = kernel_idle(
                            self.oauth_python,
                            self.config,
                            self.session,
                            timeout=min(
                                (
                                    policy.STAGING_CONTROL_SECONDS
                                    if upload_staging
                                    else policy.READ_SECONDS
                                ),
                                remaining(),
                            ),
                        )
                except Exception as failure:
                    if not policy.transient_error(failure):
                        raise
                if idle:
                    # An expired idle proof must never clear uncertainty.
                    remaining()
                    self.exec_uncertain = False
                    self.cleanup_uncertain_reason = None
                    return
                probe += 1
                if not extended and probe >= policy.ATTEMPTS:
                    raise Refused("kernel remains busy/unknown after telemetry hiccup")
                delay = policy.EXEC_POLL_BACKOFF_SECONDS[min(probe - 1, 4)] if extended else 2
                time.sleep(min(delay, remaining()))

        attempt = 0
        while True:
            remaining()
            if self.exec_uncertain and (
                not is_mutating or self.cleanup_uncertain_reason is not None
            ):
                recover_idle()
            try:
                rpc_seconds = (
                    self.staging_control_seconds()
                    if upload_staging
                    else (policy.RPC_SECONDS if is_mutating else policy.POLL_RPC_SECONDS)
                )
                return self.rpc(code, min(rpc_seconds, remaining()), completion_grace=0)
            except (Refused, OSError, subprocess.SubprocessError) as exc:
                if not self.exec_uncertain or not policy.transient_poll_error(
                    exc, mutating=is_mutating
                ):
                    raise
                last_exc = exc
                attempt += 1
                remaining()
                if not extended and attempt >= policy.ATTEMPTS:
                    raise
                budget_warning(
                    "RPC_EXEC_POLL_RETRY",
                    attempt=attempt,
                    remaining_seconds=max(0, deadline - time.monotonic()),
                    error=redact(str(exc))[-1000:],
                )
                recover_idle()
                delay = (
                    policy.EXEC_POLL_BACKOFF_SECONDS[min(attempt - 1, 4)]
                    if extended
                    else policy.BACKOFF_SECONDS[attempt - 1]
                )
                time.sleep(min(delay, remaining()))


def stop_verified(cli: CLI, endpoint: str) -> None:
    """Cleanup reads retain their budget even after the job deadline expires."""
    previous = cli.cleanup_mode
    cli.cleanup_mode = True
    try:
        _stop_verified(cli, endpoint)
    finally:
        cli.cleanup_mode = previous


def _stop_verified(cli: CLI, endpoint: str) -> None:
    """A stop exit code cannot prove release; independently query the account."""
    errors = []
    for attempt in range(3):
        if attempt:
            try:
                if endpoint not in cli.sessions(timeout=60):
                    return
            except Exception as exc:
                errors.append(redact(repr(exc)))
                continue
        try:
            cli.call("stop", "-s", cli.session, timeout=75)
        except Exception as exc:
            errors.append(redact(repr(exc)))
        # Reissue the stop while listed; transient CLI lookup errors prove nothing.
        if attempt > 0:
            try:
                from research.colab_cli.cli_guard import unassign_endpoint

                if endpoint in cli.sessions(timeout=60):
                    unassign_endpoint(cli.oauth_python, endpoint, timeout=75)
            except Exception as exc:
                errors.append(redact(repr(exc)))
        for _ in range(3):
            try:
                if endpoint not in cli.sessions(timeout=60):
                    return
            except Exception as exc:
                errors.append(redact(repr(exc)))
            time.sleep(2)
    message = f"STOP_UNVERIFIED: assignment {endpoint} remains after 3 attempts: {errors!r}"
    print("\a" + message, file=sys.stderr, flush=True)
    raise Refused(message)


_PERMANENT_EXPORT_MARKERS = (
    "kernel error despite cli exit zero",
    "whole-session deadline reached",
    "assignment identity changed",
    "supervised assignment disappeared",
    "account-wide assignment cap exceeded",
    "previous exec uncertain/busy",
    "download hash mismatch; temporary export rejected",
    "download digest sidecar mismatch",
    "invalid completion marker",
    "immutable export changed",
    "local export publication incomplete",
    "immutable snapshot metadata changed",
    "export exceeds bounded whole-file transfer limit",
    "invalid export digest",
)

_TRANSIENT_EXPORT_MESSAGES = frozenset(
    {
        "deadline reached during telemetry recovery",
        "kernel remains busy/unknown after telemetry hiccup",
        "kernel completion not acknowledged (busy/error/timeout)",
        "read retry budget exhausted",
    }
)


def _cause_chain(exc: BaseException) -> list[BaseException]:
    """Return exc followed by its explicit __cause__ chain without cycles."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__
    return chain


_NON_RETRYABLE_HTTP_4XX_RE = re.compile(
    r"(?:"
    r"\bhttp(?:/\d(?:\.\d)?)?\s+(?:40[0-79]|4[1-9]\d)\b"
    r"|\bhttp(?:status)?\s*error\s*:?\s*(?:40[0-79]|4[1-9]\d)\b"
    r"|\bhttp\s+status(?:\s+code)?\s*[=:]?\s*(?:40[0-79]|4[1-9]\d)\b"
    r"|\b(?:40[0-79]|4[1-9]\d)\s+client\s+error\b"
    r"|\bclient\s+error\s+['\"]?(?:40[0-79]|4[1-9]\d)\b"
    r"|^(?:(?!websocket)[^\n])*\bstatus_code\s*=\s*(?:40[0-79]|4[1-9]\d)\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


def _has_non_retryable_http_4xx(text: str) -> bool:
    """Match non-408 HTTP 4xx response statuses without matching arbitrary 3-digit numbers."""
    return bool(_NON_RETRYABLE_HTTP_4XX_RE.search(text))


def _is_deferrable_periodic_export_error(cli: CLI, exc: BaseException) -> bool:
    """Return whether a mid-run export failure is a typed/subprocess transfer timeout.

    Integrity mismatches, schema/path/limit violations, non-408 HTTP 4xx
    responses, local OS errors, remote Python kernel errors, ownership/guard
    failures, and expired whole-session deadlines always return False so they
    fail at once.
    """
    from research.colab_cli.export_batches import ExportBatchError
    from research.colab_cli.schema import SchemaError
    from research.colab_cli.transfers import (
        TransferError,
        TransferIntegrityError,
        TransferTimeoutError,
    )

    if cli.deadline is not None and time.monotonic() >= cli.deadline:
        return False
    chain = _cause_chain(exc)
    for item in chain:
        if isinstance(item, (TransferIntegrityError, SchemaError, OSError)):
            return False
        if isinstance(item, ExportBatchError) and not isinstance(item.__cause__, TransferError):
            return False
        if _has_non_retryable_http_4xx(str(item)):
            return False
        lower = str(item).lower()
        if any(marker in lower for marker in _PERMANENT_EXPORT_MARKERS):
            return False
    if any(isinstance(item, (TransferTimeoutError, subprocess.TimeoutExpired)) for item in chain):
        return True
    for item in chain:
        message = str(item)
        if message.startswith("total download time cap reached"):
            return True
        if message in _TRANSIENT_EXPORT_MESSAGES or re.fullmatch(
            r"colab (?:download|upload|exec|sessions) operation budget exhausted", message
        ):
            return True
    return False


def _reconcile_periodic_export_uncertainty(cli: CLI, exc: BaseException) -> None:
    """Clear or annotate exec_uncertain after a deferred mid-run export RPC timeout."""
    if not getattr(cli, "exec_uncertain", False):
        return
    reason = (
        cli.clear_uncertain_if_idle()
        if hasattr(cli, "clear_uncertain_if_idle")
        else "cli adapter lacks independent kernel_idle check"
    )
    if getattr(cli, "exec_uncertain", False):
        detail = (
            f"{reason or 'periodic export left exec_uncertain'} "
            f"({type(exc).__name__}: {redact(str(exc))[:240]})"
        )
        cli.cleanup_uncertain_reason = detail


def _verify_published_export(target: Path, size: int, digest: str) -> None:
    """Validate an already-published local export payload, sidecar, and marker."""
    if (
        target.is_symlink()
        or not target.is_file()
        or target.stat().st_size != size
        or sha256(target) != digest
        or not Path(str(target) + ".complete").is_file()
    ):
        raise Refused("immutable export changed")
    sidecar = Path(str(target) + ".sha256")
    try:
        fields = sidecar.read_text(encoding="utf-8").split() if sidecar.is_file() else []
    except UnicodeDecodeError as exc:
        raise Refused("local export publication incomplete") from exc
    if not fields or fields[0] != digest:
        raise Refused("local export publication incomplete")


def collect_exports(
    cli: CLI,
    root: str,
    inventory: list[dict[str, Any]],
    output: Path,
    limit: int,
    *,
    periodic: bool = False,
) -> None:
    """Collect new immutable exports without polling a cumulative inventory per file."""
    from research.colab_cli.export_batches import export_batch, small_batches
    from research.colab_cli.schema import validate_export_inventory
    from research.colab_cli.transfers import transfer_timeout

    validate_export_inventory({}, inventory)
    failures = getattr(cli, "periodic_export_failures", None)
    if failures is None:
        failures = {}
        cli.periodic_export_failures = failures
    if not hasattr(cli, "periodic_export_stalled_cycles"):
        cli.periodic_export_stalled_cycles = 0
    pending = []
    for entry in inventory:
        if entry["size"] > limit:
            raise Refused("export exceeds bounded whole-file transfer limit")
        rel = safe_relative(entry["path"])
        target = output / "exports" / rel
        previous = cli.verified_exports.get(entry["path"])
        if previous is not None:
            if previous != entry:
                raise Refused("immutable snapshot metadata changed")
            continue
        if target.exists() or target.is_symlink():
            # Acceptance observers can prefetch into this output before the
            # main loop. Revalidate that exact triple once; unrelated observer
            # downloads (e.g. resume roundtrips) must not enter this job ledger.
            export_file(cli, root, entry, output, limit)
            cli.verified_exports[entry["path"]] = dict(entry)
            failures.pop(entry["path"], None)
            continue
        pending.append(entry)
    if not pending:
        return

    progressed = False

    def verified(entry: dict[str, Any]) -> None:
        nonlocal progressed
        cli.verified_exports[entry["path"]] = dict(entry)
        failures.pop(entry["path"], None)
        progressed = True

    for batch in small_batches(pending):
        try:
            if len(batch) > 1:
                batch_deadline = (
                    time.monotonic() + transfer_timeout(sum(item["size"] for item in batch))
                    if periodic
                    else None
                )
                export_batch(
                    cli,
                    root,
                    batch,
                    output,
                    limit,
                    on_verified=verified,
                    deadline=batch_deadline,
                )
            else:
                entry = batch[0]
                export_file(cli, root, entry, output, limit)
                verified(entry)
        except Exception as exc:
            if not periodic or not _is_deferrable_periodic_export_error(cli, exc):
                raise
            _reconcile_periodic_export_uncertainty(cli, exc)
            uncollected = [item for item in batch if item["path"] not in cli.verified_exports]
            if not uncollected:
                raise
            cli.periodic_export_stalled_cycles = (
                0 if progressed else cli.periodic_export_stalled_cycles + 1
            )
            exhausted: dict[str, Any] | None = None
            exhausted_attempt = 0
            for item in uncollected:
                attempt = failures.get(item["path"], 0) + 1
                failures[item["path"]] = attempt
                if (
                    attempt >= policy.MAX_PERIODIC_EXPORT_ATTEMPTS
                    or cli.periodic_export_stalled_cycles >= policy.MAX_PERIODIC_EXPORT_ATTEMPTS
                ):
                    if exhausted is None:
                        exhausted = item
                        exhausted_attempt = attempt
                    continue
                budget_warning(
                    "PERIODIC_EXPORT_DEFERRED",
                    path=item["path"],
                    size=item["size"],
                    attempt=attempt,
                    max_attempts=policy.MAX_PERIODIC_EXPORT_ATTEMPTS,
                    stalled_cycles=cli.periodic_export_stalled_cycles,
                    reason=redact(str(exc))[-1000:],
                )
            if exhausted is not None:
                detail = (
                    f"periodic export deferral bound reached for {exhausted['path']} "
                    f"(attempt {exhausted_attempt}/{policy.MAX_PERIODIC_EXPORT_ATTEMPTS}, "
                    f"stalled_cycles {cli.periodic_export_stalled_cycles}): {exc}"
                )
                raise Refused(detail) from exc
            return
        # Transfers already call this throttled maintenance callback. It must
        # never force a full state/log/inventory read for each completed file.
        if cli.renew:
            cli.renew()
    cli.periodic_export_stalled_cycles = 0


def export_file(cli: CLI, root: str, entry: dict[str, Any], output: Path, limit: int) -> None:
    """Download immutable data + digest + marker, verify, publish atomically."""
    from research.colab_cli.transfers import (
        TransferError,
        _contents_call,
        download_file,
        transfer_timeout,
    )

    rel = safe_relative(entry["path"])
    size = entry["size"]
    digest = entry["sha256"]
    if type(size) is not int or not 0 <= size <= limit:
        raise Refused("export exceeds bounded whole-file transfer limit")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise Refused("invalid export digest")
    target = output / "exports" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        _verify_published_export(target, size, digest)
        return
    file_deadline = time.monotonic() + transfer_timeout(size)
    download_scope = (
        cli.download_controls(file_deadline)
        if hasattr(cli, "download_controls")
        else contextlib.nullcontext()
    )
    with (
        download_scope,
        tempfile.TemporaryDirectory(dir=target.parent, prefix=".transfer-") as temp,
    ):
        data = Path(temp) / "data"
        marker = Path(temp) / "complete"
        sidecar = Path(temp) / "sha256"
        try:
            download_file(
                cli,
                root + "/output/" + rel,
                data,
                size,
                renew=cli.renew,
                expected_sha256=digest,
                deadline=file_deadline,
            )
            for suffix, local in ((".sha256", sidecar), (".complete", marker)):
                _contents_call(
                    cli,
                    ("download", "-s", cli.session, root + "/output/" + rel + suffix, str(local)),
                    policy.READ_SECONDS,
                    cli.renew,
                    deadline=min(file_deadline, time.monotonic() + policy.READ_SECONDS),
                )
        except TransferError as exc:
            raise Refused(f"download hash mismatch or transfer failure: {exc}") from exc
        if data.stat().st_size != size or sha256(data) != digest:
            raise Refused("download hash mismatch; temporary export rejected")
        try:
            sidecar_fields = sidecar.read_text(encoding="utf-8").split()
        except UnicodeDecodeError as exc:
            raise Refused("download digest sidecar mismatch") from exc
        if sidecar.stat().st_size > 1024 or not sidecar_fields or sidecar_fields[0] != digest:
            raise Refused("download digest sidecar mismatch")
        if marker.stat().st_size > 4096:
            raise Refused("invalid completion marker")
        # Marker is published last, so interrupted publication is never acknowledged.
        os.replace(data, target)
        os.replace(sidecar, Path(str(target) + ".sha256"))
        os.replace(marker, Path(str(target) + ".complete"))


def _quiesce_retained_lease(retained: dict[str, Any] | None) -> None:
    """Stop and clear any retained lease heartbeat thread on failure or teardown."""
    retained_cli = retained.get("cli") if isinstance(retained, dict) else None
    if retained_cli is not None:
        if hasattr(retained_cli, "stop_lease"):
            retained_cli.stop_lease()
        if hasattr(retained_cli, "_retained_leases"):
            retained_cli._retained_leases.clear()


@contextlib.contextmanager
def _retained_lease_guard(retained: dict[str, Any] | None, kept: list[bool]) -> Iterator[None]:
    """Guarantee retained lease heartbeats stop if Broker.run exits without retaining."""
    try:
        yield
    finally:
        if not kept[0]:
            _quiesce_retained_lease(retained)


def _classify_handoff_pending_records(
    paths: list[Path],
    *,
    intent: Path,
    session: str,
    job: str,
    endpoint: str | None,
    cli: CLI,
    output: Path,
    retained: dict[str, Any] | None,
) -> tuple[list[Path], list[Path]]:
    """Partition pending-*.json files into (own_or_invalid, foreign) under broker.lock."""
    own_outputs: set[Path] = {output.resolve()}
    if isinstance(retained, dict):
        for prev_out in retained.get("outputs", ()):
            if isinstance(prev_out, (str, Path)):
                own_outputs.add(Path(prev_out).resolve())
        handoff_canary = retained.get("handoff_canary")
        if isinstance(handoff_canary, dict) and isinstance(
            handoff_canary.get("receipt_path"), (str, Path)
        ):
            own_outputs.add(Path(handoff_canary["receipt_path"]).resolve().parent)
    retained_intent = (
        Path(retained["intent"]).resolve()
        if isinstance(retained, dict) and isinstance(retained.get("intent"), (str, Path))
        else None
    )
    resolved_intent = intent.resolve()
    own_config = str(cli.config)
    own_assignment_record = str(cli.assignment_record)
    own_notebook_hash = cli.notebook_hash

    own: list[Path] = []
    foreign: list[Path] = []
    for path in paths:
        if path.is_symlink():
            own.append(path)
            continue
        try:
            resolved_path = path.resolve()
            raw_text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except OSError:
            own.append(path)
            continue
        if (
            path == intent
            or resolved_path == resolved_intent
            or (retained_intent is not None and resolved_path == retained_intent)
            or path.name == f"pending-{session}.json"
            or path.name.startswith(f"pending-snake-{job}-")
        ):
            own.append(path)
            continue
        try:
            record = json.loads(raw_text)
        except ValueError:
            own.append(path)
            continue
        if not isinstance(record, dict):
            own.append(path)
            continue
        for str_field in ("session", "endpoint", "config", "assignment_record", "output"):
            if record.get(str_field) is not None and not isinstance(record.get(str_field), str):
                own.append(path)
                break
        else:
            rec_output = record.get("output")
            rec_output_matches = False
            if isinstance(rec_output, str) and rec_output:
                try:
                    rec_output_matches = Path(rec_output).resolve() in own_outputs
                except OSError:
                    rec_output_matches = True
            if (
                record.get("session") == session
                or (bool(endpoint) and record.get("endpoint") == endpoint)
                or record.get("config") == own_config
                or record.get("assignment_record") == own_assignment_record
                or (bool(own_notebook_hash) and record.get("notebook_hash") == own_notebook_hash)
                or rec_output_matches
            ):
                own.append(path)
            else:
                foreign.append(path)
    return own, foreign


def _heartbeat_retained_wait(cli: CLI, retained: dict[str, Any] | None) -> None:
    """Send kernel-free Contents lease PUTs for retained roots during admission wait."""
    completed = (retained or {}).get("completed", [])
    if not completed or not hasattr(cli, "_put_lease"):
        return
    divisor = 2 * len(completed) + 1
    lease_by_root = {
        (item[0], item[1]): float(item[2]) for item in getattr(cli, "_retained_leases", ())
    }
    for old_root, old_gen in completed:
        if getattr(cli, "cleanup_mode", False) or (
            cli.deadline is not None and time.monotonic() >= cli.deadline
        ):
            return
        target_lease = lease_by_root.get((old_root, old_gen), 180.0)
        try:
            timeout = cli.remaining_seconds(
                min(
                    policy.READ_SECONDS,
                    policy.STAGING_HEARTBEAT_SECONDS,
                    max(5.0, target_lease / divisor),
                ),
                staging_control=False,
            )
            cli._put_lease(old_root, old_gen, timeout)
        except Exception:
            # Same contract as CLI.start_lease: a missed heartbeat never extends
            # the session or lease; the remote watchdog remains authoritative.
            pass


class Broker:
    """One account allocator, parallel independently supervised lanes."""

    def __init__(
        self,
        state_dir: Path,
        binary: str,
        observer: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.state_dir = state_dir.expanduser().resolve()
        self.binary = binary
        self.observer = observer
        self.state_dir.mkdir(parents=True, exist_ok=True)
        ACCOUNT_ROOT.mkdir(parents=True, exist_ok=True)
        self.state_dir.chmod(0o700)
        ACCOUNT_ROOT.chmod(0o700)

    def run(self, manifest: dict[str, Any], retained: dict[str, Any] | None = None) -> None:
        kept_retained = [False]
        try:
            handoff_canary = (retained or {}).get("handoff_canary")
            m = (
                validate(manifest, retained_handoff=handoff_canary)
                if handoff_canary is not None
                else validate(manifest)
            )
            # Public release assets are re-checked for every job immediately before
            # this broker can reserve units or request an assignment.
            public_preflight = input_preflight(m)
            job = m["job_id"]
            lane = self.state_dir / job
        except BaseException:
            _quiesce_retained_lease(retained)
            raise
        with (
            _retained_lease_guard(retained, kept_retained),
            locked(ACCOUNT_ROOT / f"lane-{job}.lock", blocking=False),
        ):
            lane.mkdir(exist_ok=False, mode=0o700)
            output = Path(m["output_dir"])
            output.mkdir(parents=True, exist_ok=False)
            write_once(output / "manifest.json", m)
            if public_preflight:
                write_once(output / "public-input-preflight.json", {"inputs": public_preflight})
            staging = output / "staging"
            staging.mkdir()
            from research.colab_cli.source import prepare

            prepare(REPO, m, staging)
            for name in ("runtime.py", "bootstrap.sh", "release.py", "source.py"):
                data = subprocess.check_output(
                    ["git", "show", f"{m['commit']}:research/colab_cli/{name}"],
                    cwd=REPO,
                    timeout=10,
                )
                (staging / name).write_bytes(data)
            if not (staging / "schema-validation.json").is_file():
                raise Refused("preparation did not publish schema-validation sidecar")
            for path in staging.iterdir():
                if path.stat().st_size > m["max_export_bytes"]:
                    from research.colab_cli.failures import ClassifiedFailure, FailureClass

                    detail = "pinned upload exceeds bounded transfer size before allocation"
                    write_once(
                        output / "receipt.json",
                        {
                            "job_id": job,
                            "generation": None,
                            "commit": m["commit"],
                            "manifest_sha256": sha256(output / "manifest.json"),
                            "session": None,
                            "supervisor_sha256": sha256(Path(__file__)),
                            "endpoint": None,
                            "usage_before": None,
                            "usage_after": None,
                            "accounting": None,
                            "elapsed_seconds": 0.0,
                            "terminal": None,
                            "exports": [],
                            "transfers": [],
                            "contents_transfers": [],
                            "cli_calls": [],
                            "control_operations": [],
                            "warmup_seconds": 0.0,
                            "error": detail,
                            "failure_class": FailureClass.UPLOAD_CAP.value,
                            "cleanup_error": None,
                            "status": "INCOMPLETE",
                            "stop_verified": False,
                        },
                    )
                    raise ClassifiedFailure(FailureClass.UPLOAD_CAP, detail)
            generation = uuid.uuid4().hex
            session = f"snake-{job}-{generation[:12]}"
            cli = CLI(self.binary, lane / "sessions.json", session)
            if retained and retained.get("cli"):
                cli = retained["cli"]
                session = cli.session
                # A retained session starts a new job receipt, not a cumulative
                # transfer ledger from the previous link in the chain.
                cli.transfer_records = []
                cli.contents_transfers = []
                cli.call_records = []
                cli.operation_records = []
                cli.verified_exports = {}
                cli.periodic_export_failures = {}
                cli.periodic_export_stalled_cycles = 0
                cli._deferred_remote_cleanups = {}
                cli.warmup_seconds = 0.0
                cli.renew = None
            cli.exec_poll_recovery_seconds = m.get(
                "exec_poll_recovery_seconds", policy.EXEC_POLL_RECOVERY_SECONDS
            )
            started = time.monotonic()
            cli.deadline = min(
                started + m["timeout_minutes"] * 60 - 45, (retained or {}).get("deadline", math.inf)
            )
            cli.priced_deadline = None  # Legacy unit thresholds never bound operations.
            reusing = bool(retained and retained.get("endpoint"))
            reusing_handoff = bool(reusing and handoff_canary is not None)
            endpoint = retained["endpoint"] if reusing else None
            usage_before = None
            accounting = None
            error = None
            failure_class = None
            cleanup = None
            usage_after = None
            terminal = None
            exports = []
            intent = ACCOUNT_ROOT / f"pending-{session}.json"
            active = ACCOUNT_ROOT / f"active-{session}.json"
            holding_admission = [False]
            with contextlib.ExitStack() as admission_lock:
                try:
                    if not reusing_handoff:
                        admission_lock.enter_context(account_locked(cli))
                        holding_admission[0] = True
                        admission_lock.callback(lambda: holding_admission.__setitem__(0, False))
                        if list(ACCOUNT_ROOT.glob("pending-*.json")):
                            raise Refused(
                                "unresolved allocation/stop: reconcile pending records first"
                            )
                    else:
                        completed_retained = (retained or {}).get("completed", [])
                        lease_thread = getattr(cli, "_lease_thread", None)
                        if (
                            completed_retained
                            and hasattr(cli, "start_lease")
                            and (lease_thread is None or not lease_thread.is_alive())
                        ):
                            old_root, old_gen = completed_retained[-1]
                            prev_leases = getattr(cli, "_retained_leases", None)
                            prev_lease = (
                                float(prev_leases[-1][2])
                                if prev_leases
                                else float(m.get("lease_seconds", 180.0))
                            )
                            cli.start_lease(old_root, old_gen, prev_lease)
                        wait_started = time.monotonic()
                        retained_lease_seconds = min(
                            [float(m["lease_seconds"])]
                            + [float(item[2]) for item in getattr(cli, "_retained_leases", ())]
                        )
                        wait_budget = min(
                            RETAINED_HANDOFF_PENDING_WAIT_SECONDS,
                            max(30.0, retained_lease_seconds - 60.0),
                        )
                        deadline_cap = (
                            (cli.deadline - 30.0) if cli.deadline is not None else math.inf
                        )
                        wait_deadline = min(wait_started + wait_budget, deadline_cap)
                        effective_wait_budget = max(0.0, wait_deadline - wait_started)
                        max_wait_polls = (
                            int(
                                math.ceil(
                                    effective_wait_budget / RETAINED_HANDOFF_PENDING_POLL_SECONDS
                                )
                            )
                            + 1
                        )
                        last_wait_heartbeat = [wait_started]

                        def _renew_retained_during_wait() -> None:
                            if time.monotonic() - last_wait_heartbeat[0] >= 30.0:
                                _heartbeat_retained_wait(cli, retained)
                                last_wait_heartbeat[0] = time.monotonic()

                        cli.renew = _renew_retained_during_wait
                        wait_polls = 0
                        try:
                            while True:
                                admission_lock.enter_context(
                                    account_locked(cli, deadline=max(wait_started, wait_deadline))
                                )
                                holding_admission[0] = True
                                admission_lock.callback(
                                    lambda: holding_admission.__setitem__(0, False)
                                )
                                pending_records = sorted(ACCOUNT_ROOT.glob("pending-*.json"))
                                if not pending_records:
                                    if wait_polls > 0:
                                        budget_warning(
                                            "HANDOFF_FOREIGN_PENDING_CLEARED",
                                            job=job,
                                            waited_seconds=round(
                                                time.monotonic() - wait_started, 3
                                            ),
                                            polls=wait_polls,
                                        )
                                    break
                                own_pending, foreign_pending = _classify_handoff_pending_records(
                                    pending_records,
                                    intent=intent,
                                    session=session,
                                    job=job,
                                    endpoint=endpoint,
                                    cli=cli,
                                    output=output,
                                    retained=retained,
                                )
                                if own_pending:
                                    raise Refused(
                                        "unresolved allocation/stop: "
                                        "reconcile pending records first"
                                    )
                                if not foreign_pending:
                                    if wait_polls > 0:
                                        budget_warning(
                                            "HANDOFF_FOREIGN_PENDING_CLEARED",
                                            job=job,
                                            waited_seconds=round(
                                                time.monotonic() - wait_started, 3
                                            ),
                                            polls=wait_polls,
                                        )
                                    break
                                wait_polls += 1
                                now = time.monotonic()
                                if now >= wait_deadline or wait_polls >= max_wait_polls:
                                    names = ", ".join(p.name for p in foreign_pending[:3])
                                    raise Refused(
                                        "unresolved allocation/stop: "
                                        "reconcile pending records first "
                                        f"(foreign pending did not clear within "
                                        f"{effective_wait_budget:.0f}s handoff wait: {names})"
                                    )
                                if wait_polls == 1:
                                    budget_warning(
                                        "HANDOFF_WAITING_FOREIGN_PENDING",
                                        job=job,
                                        pending=[p.name for p in foreign_pending],
                                        wait_budget_seconds=round(effective_wait_budget, 1),
                                    )
                                # Release broker.lock between checks so reconcile_gpu_pending,
                                # Broker.recover, or peer calibration can retire the foreign record.
                                admission_lock.close()
                                _renew_retained_during_wait()
                                delay = min(
                                    RETAINED_HANDOFF_PENDING_POLL_SECONDS,
                                    max(0.0, wait_deadline - time.monotonic()),
                                )
                                if delay > 0:
                                    time.sleep(delay)
                        finally:
                            cli.renew = None
                    version = cli.call("version")
                    if not re.search(r"\b0\.7\.4\b", version):
                        raise Refused("qualified CLI version must be 0.7.4")
                    from research.colab_cli.release import mint_release_credential

                    cli.release_credential = mint_release_credential(
                        cli.oauth_python,
                        endpoint="",
                        min_valid_seconds=m["lease_seconds"] + cli.exec_poll_recovery_seconds + 300,
                        timeout=cli.remaining_seconds(150),
                    )
                    before, hw_before = cli.sessions(include_hardware=True)
                    usage_before = cli.usage()
                    if reusing:
                        if before.get(endpoint) != session:
                            raise Refused("retained assignment vanished; no replacement allocation")
                    if (
                        not reusing
                        and max(len(before), usage_before["assignments"]) >= ACCOUNT_ASSIGNMENT_CAP
                    ):
                        raise Refused(
                            f"account-wide assignment cap {ACCOUNT_ASSIGNMENT_CAP}"
                            " (including notebooks)"
                        )
                    req_hw = m["requirements"]["gpu"].upper()
                    type_cap = ACCOUNT_TYPE_CAPS.get(req_hw)
                    if not reusing and type_cap is not None:
                        unknown_hw = sorted(
                            f"{ep}={hw_before.get(ep, '')!r}"
                            for ep in before
                            if hw_before.get(ep) not in ACCOUNT_TYPE_CAPS
                        )
                        if unknown_hw:
                            raise Refused(
                                "unrecognized or empty hardware label in account sessions: "
                                + ", ".join(unknown_hw)
                            )
                        if sum(1 for ep in before if hw_before.get(ep) == req_hw) >= type_cap:
                            raise Refused(
                                f"account {req_hw} assignment cap {type_cap}"
                                " (including notebooks)"
                            )
                    reservations = [
                        json.loads(p.read_text())
                        for p in ACCOUNT_ROOT.glob("active-*.json")
                        if p != active
                    ]
                    committed = sum(
                        warning_threshold(r.get("unit_cap"), "active.unit_cap", 0)
                        for r in reservations
                    )
                    reserve = max(
                        [m["budget"]["reserve_units"]]
                        + [
                            warning_threshold(r.get("reserve_units"), "active.reserve_units", 0)
                            for r in reservations
                        ]
                    )
                    reserved_cap = (
                        retained["unit_cap"]
                        if retained is not None and retained.get("unit_cap") is not None
                        else m["budget"].get("unit_cap")
                    )
                    if usage_before["balance"] <= 0:
                        budget_warning("BALANCE_DEPLETED", balance=usage_before["balance"])
                    if usage_before["balance"] <= (reserved_cap or 0) + committed + reserve:
                        budget_warning(
                            "BALANCE_BELOW_LEGACY_RESERVATIONS",
                            balance=usage_before["balance"],
                            unit_cap=reserved_cap,
                            committed=committed,
                            reserve=reserve,
                        )
                    from research.colab_cli.accounting import admit_account

                    account_before = {e: n for e, n in before.items() if e != endpoint}
                    measured_before = dict(usage_before)
                    if reusing:
                        measured_before["assignments"] -= 1
                        measured_before["rate"] = max(
                            0.0,
                            measured_before["rate"]
                            - (
                                retained.get("observed_rate_units_per_hour")
                                or retained.get("informational_rate_units_per_hour", 0.0)
                            ),
                        )
                    accounting = admit_account(
                        account_before, measured_before, m["budget"], active_records=reservations
                    )
                    cli.accounting = accounting
                    write_once(
                        output / "accounting-baseline.json", accounting.accounted_assignments()
                    )
                    if not reusing:
                        write_once(
                            intent,
                            {
                                "session": session,
                                "config": str(cli.config),
                                "output": str(output),
                                "before": list(before),
                                "notebook_hash": cli.notebook_hash,
                                "assignment_record": str(cli.assignment_record),
                            },
                        )
                        args = ["new", "-s", session]
                        if m["requirements"]["gpu"] != "cpu":
                            args += ["--gpu", m["requirements"]["gpu"]]
                        cli.call(*args, timeout=policy.ALLOCATION_SECONDS)
                        metadata = json.loads(cli.config.read_text()).get(session, {})
                        endpoint = metadata.get("endpoint")
                        if not endpoint:
                            raise Refused("new allocation identity uncertain; no retry")
                        # First arm the watchdog. Backend identity/concurrency/rate
                        # reconciliation follows immediately in execute().
                        after = {**before, endpoint: session}
                    else:
                        after = before
                    if len(after) > ACCOUNT_ASSIGNMENT_CAP:
                        raise Refused("account concurrency changed during allocation")
                    write_once(
                        lane / "assignment.json",
                        {
                            "session": session,
                            "endpoint": endpoint,
                            "generation": generation,
                            "output": str(output),
                        },
                    )
                    if not reusing:
                        write_once(
                            active,
                            {
                                "session": session,
                                "endpoint": endpoint,
                                "config": str(cli.config),
                                "output": str(output),
                                "unit_cap": reserved_cap,
                                "reserve_units": reserve,
                                "rate_units_per_hour": m["budget"]["rate_units_per_hour"],
                                "priced_rate_units_per_hour": m["budget"]["rate_units_per_hour"],
                                "observed_rate_units_per_hour": None,
                            },
                        )
                    else:
                        record = json.loads(active.read_text())
                        record["unit_cap"] = reserved_cap
                        record["reserve_units"] = m["budget"].get("reserve_units", 0)
                        record["rate_units_per_hour"] = m["budget"]["rate_units_per_hour"]
                        record["priced_rate_units_per_hour"] = m["budget"]["rate_units_per_hour"]
                        replacement = active.with_name(f".reuse-{uuid.uuid4().hex}.json")
                        try:
                            write_once(replacement, record)
                            os.replace(replacement, active)
                        finally:
                            replacement.unlink(missing_ok=True)
                    terminal, exports = self.execute(
                        cli, m, generation, output, started, usage_before, retained, admission_lock
                    )
                except BaseException as exc:
                    from research.colab_cli.failures import classify_exception

                    error = redact(repr(exc))
                    failure_class = classify_exception(exc).value
                    exports = list(cli.verified_exports.values())
                    terminal_path = output / "terminal.json"
                    if terminal is None and terminal_path.is_file():
                        terminal = json.loads(terminal_path.read_text())
                finally:
                    cli.stop_lease()
                    # Recover identity from CLI metadata if allocation returned uncertain.
                    if endpoint is None and cli.config.exists():
                        try:
                            endpoint = (
                                json.loads(cli.config.read_text()).get(session, {}).get("endpoint")
                            )
                        except (ValueError, OSError):
                            pass
                    if endpoint is None and intent.exists():
                        try:
                            from research.colab_cli.cli_guard import recover_assignment

                            if cli.assignment_record.exists():
                                endpoint = json.loads(cli.assignment_record.read_text()).get(
                                    "endpoint"
                                )
                            if not endpoint:
                                endpoint = recover_assignment(cli.oauth_python, cli.notebook_hash)
                        except Exception as exc:
                            cleanup = f"ALLOCATION_UNRESOLVED: {redact(repr(exc))}"
                        if not endpoint:
                            cleanup = cleanup or "ALLOCATION_UNRESOLVED: retained pending record"
                    from research.colab_cli.canary import evidence, is_canary

                    retain_requested = bool(
                        retained is not None and retained.get("retain_after", True)
                    )
                    preverified_canary_evidence: dict[str, Any] | None = None
                    if retain_requested and not error and not cleanup and is_canary(m):
                        preview_receipt = {
                            "job_id": job,
                            "generation": generation,
                            "commit": m["commit"],
                            "manifest_sha256": sha256(output / "manifest.json"),
                            "terminal": terminal,
                            "exports": exports,
                            "transfers": cli.transfer_records,
                        }
                        try:
                            preverified_canary_evidence = evidence(m, preview_receipt, output, REPO)
                        except Exception as exc:
                            error = redact(repr(exc))
                            failure_class = "SUPERVISOR"
                    keep = bool(retain_requested and not error and not cleanup)
                    if not keep:
                        cli.stop_lease()
                        cli._retained_leases.clear()
                    if endpoint and not keep:
                        try:
                            with (
                                contextlib.nullcontext()
                                if holding_admission[0]
                                else account_locked(cli, cleanup=True)
                            ):
                                if not intent.exists():
                                    write_once(
                                        intent,
                                        {
                                            "session": session,
                                            "config": str(cli.config),
                                            "endpoint": endpoint,
                                            "output": str(output),
                                        },
                                    )
                                stop_verified(cli, endpoint)
                                cli.deadline = (
                                    None  # Only read account data after verified release.
                                )
                                cli.priced_deadline = None
                                intent.unlink()
                                active.unlink(missing_ok=True)
                        except BaseException as exc:
                            cleanup = redact(repr(exc))
                        if cleanup is None:
                            try:
                                usage_after = cli.usage()
                            except BaseException as exc:
                                error = error or f"final usage unavailable: {redact(repr(exc))}"
                        if reusing and retained is not None:
                            retained["release_attempted"] = True
                            retained["released"] = cleanup is None
                            retained["release_cleanup_error"] = cleanup
                            retained["usage_after"] = usage_after
                    if keep:
                        kept_retained[0] = True
                        retained.update(
                            cli=cli,
                            endpoint=endpoint,
                            active=active,
                            intent=intent,
                            observed_rate_units_per_hour=accounting.observed_rate_units_per_hour,
                            informational_rate_units_per_hour=accounting.effective_rate,
                        )
                        retained.setdefault("completed", []).append(
                            ("/content/snake-cli/" + generation, generation)
                        )
                        cli._retained_leases.append(
                            (
                                "/content/snake-cli/" + generation,
                                generation,
                                float(m["lease_seconds"]),
                            )
                        )
                        retained.setdefault("outputs", []).append(str(output))
                        if m.get("backup_dir"):
                            retained.setdefault("backups", []).append(
                                (output, m["backup_dir"], job, generation)
                            )
                    if not keep and not cleanup and m.get("backup_dir"):
                        try:
                            self.backup(output, m["backup_dir"], job, generation)
                        except BaseException as exc:
                            error = error or redact(repr(exc))
                    if (error or cleanup) and failure_class is None:
                        from research.colab_cli.failures import classify_exception

                        failure_class = classify_exception(RuntimeError(error or cleanup)).value
                    receipt = {
                        "job_id": job,
                        "generation": generation,
                        "commit": m["commit"],
                        "manifest_sha256": sha256(output / "manifest.json"),
                        "session": session,
                        "supervisor_sha256": sha256(Path(__file__)),
                        "endpoint": endpoint,
                        "usage_before": usage_before,
                        "usage_after": usage_after,
                        "accounting": accounting.receipt() if accounting else None,
                        "elapsed_seconds": time.monotonic() - started,
                        "warmup_seconds": cli.warmup_seconds,
                        "exec_poll_recovery_seconds": cli.exec_poll_recovery_seconds,
                        "exec_poll_recovery_base_seconds": cli.exec_poll_recovery_seconds / 2,
                        "terminal": terminal,
                        "exports": exports,
                        "transfers": cli.transfer_records,
                        "contents_transfers": cli.contents_transfers,
                        "cli_calls": cli.call_records,
                        "control_operations": cli.operation_records,
                        "error": error,
                        "failure_class": failure_class,
                        "cleanup_error": cleanup,
                        "status": (
                            ("COMPLETED_SESSION_RETAINED" if keep else "PASS")
                            if not error and not cleanup
                            else "INCOMPLETE"
                        ),
                        "stop_verified": bool(endpoint and not cleanup and not keep),
                    }
                    if is_canary(m):
                        if preverified_canary_evidence is not None:
                            receipt["canary_evidence"] = preverified_canary_evidence
                        elif receipt["status"] == "PASS":
                            try:
                                receipt["canary_evidence"] = evidence(m, receipt, output, REPO)
                            except Exception as exc:
                                error = redact(repr(exc))
                                receipt.update(
                                    error=error, status="INCOMPLETE", failure_class="SUPERVISOR"
                                )
                    write_once(output / "receipt.json", receipt)
                if error or cleanup:
                    raise Refused(
                        f"INCOMPLETE: {error or cleanup}; receipt: {output / 'receipt.json'}"
                    )

    def calibrate_rate(
        self,
        cli: CLI,
        m: dict[str, Any],
        output: Path,
        started: float,
        retained: dict[str, Any] | None,
        *,
        account_lock_held: bool = False,
    ) -> None:
        """Confirm assignment identity with bounded reads; prices only warn.

        The pending record blocks new broker allocations while this assignment
        is uncalibrated. The armed watchdog is renewed between reads. Existing
        endpoints must remain unchanged: a changed baseline cannot calibrate
        an individual account-rate delta safely.
        """
        tracker = cli.accounting
        original_deadline = cli.deadline
        calibration_started = time.monotonic()
        deadline = min(
            original_deadline,
            calibration_started + RATE_CALIBRATION_SECONDS,
        )
        cli.deadline = deadline
        evidence = {
            "status": "INCOMPLETE",
            "priced_rate_units_per_hour": tracker.own_rate_units_per_hour,
            "observed_rate_units_per_hour": None,
            "timeout_seconds": RATE_CALIBRATION_SECONDS,
            "interval_seconds": RATE_CALIBRATION_INTERVAL_SECONDS,
            "required_stable_reads": RATE_CALIBRATION_STABLE_READS,
            "stability_units_per_hour": RATE_CALIBRATION_STABILITY_UNITS_PER_HOUR,
            "samples": [],
        }
        tracker.calibration = evidence
        stable: list[float] = []
        endpoint = json.loads(cli.config.read_text())[cli.session]["endpoint"]

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise Refused(
                    "provider assignment calibration did not stabilize within bounded window"
                )
            return min(policy.READ_SECONDS, seconds)

        def publish(assignments: dict[str, str], usage: dict[str, float], *, settled: bool) -> None:
            if time.monotonic() >= original_deadline:
                raise Refused("whole-session deadline reached during calibration")
            tracker.confirm_own_assignment(assignments, usage, endpoint, rate_confirmed=settled)
            observed = tracker.observed_rate_units_per_hour
            active = ACCOUNT_ROOT / f"active-{cli.session}.json"
            record = json.loads(active.read_text())
            record["observed_rate_units_per_hour"] = observed
            record["rate_measurement_unavailable"] = observed is None
            if retained is not None and retained.get("endpoint"):
                record["unit_cap"] = (
                    retained["unit_cap"]
                    if retained.get("unit_cap") is not None
                    else m["budget"].get("unit_cap")
                )
                record["reserve_units"] = m["budget"].get("reserve_units", 0)
                record["rate_units_per_hour"] = m["budget"]["rate_units_per_hour"]
                record["priced_rate_units_per_hour"] = m["budget"]["rate_units_per_hour"]
            replacement = active.with_name(f".calibrated-{uuid.uuid4().hex}.json")
            try:
                write_once(replacement, record)
                os.replace(replacement, active)
            finally:
                replacement.unlink(missing_ok=True)
            write_once(output / "usage-allocated.json", usage)
            (ACCOUNT_ROOT / f"pending-{cli.session}.json").unlink(missing_ok=True)
            evidence.update(
                status="PASS" if settled else "WARNING_RATE_UNSTABLE",
                observed_rate_units_per_hour=observed,
                informational_rate_units_per_hour=tracker.effective_rate,
            )

        identity_reads = 0
        try:
            # Count bound also protects against a stalled/test monotonic clock.
            for sample in range(
                int(RATE_CALIBRATION_SECONDS / RATE_CALIBRATION_INTERVAL_SECONDS) + 1
            ):
                if time.monotonic() >= deadline:
                    break
                remaining()
                if (
                    tracker.unit_cap is not None
                    and (time.monotonic() - started) * tracker.own_rate_units_per_hour / 3600
                    >= tracker.unit_cap
                ):
                    budget_warning(
                        "SESSION_UNIT_CAP_REACHED", phase="calibration", unit_cap=tracker.unit_cap
                    )
                if cli.renew:
                    cli.renew()
                with contextlib.nullcontext() if account_lock_held else account_locked(cli):
                    assignments = cli.sessions(timeout=remaining())
                    usage = cli.usage(timeout=remaining())
                    remaining()
                    reading = {
                        "elapsed_seconds": time.monotonic() - calibration_started,
                        "sessions": assignments,
                        "usage": usage,
                    }
                    evidence["samples"].append(reading)
                    write_once(output / f"rate-calibration-{sample:03d}.json", reading)
                    if max(len(assignments), usage["assignments"]) > ACCOUNT_ASSIGNMENT_CAP:
                        raise Refused("account concurrency changed during allocation")
                    if usage["balance"] <= m["budget"]["reserve_units"]:
                        budget_warning(
                            "RESERVE_CROSSED",
                            phase="calibration",
                            balance=usage["balance"],
                            reserve=m["budget"]["reserve_units"],
                        )
                    if endpoint in assignments and assignments[endpoint] != cli.session:
                        raise Refused("allocated assignment identity not confirmed by backend")
                    observed = tracker.calibration_read(assignments, usage, endpoint)
                    identity_reads = identity_reads + 1 if observed is not None else 0
                    if observed is None or observed <= 0:
                        stable = []
                    else:
                        if (
                            stable
                            and abs(observed - stable[0])
                            > RATE_CALIBRATION_STABILITY_UNITS_PER_HOUR + 1e-9
                        ):
                            budget_warning(
                                "CALIBRATION_RATE_VARIATION", samples=[*stable, observed]
                            )
                            stable = []
                        stable.append(observed)
                        stable = stable[-RATE_CALIBRATION_STABLE_READS:]
                    if len(stable) == RATE_CALIBRATION_STABLE_READS:
                        previous = (retained or {}).get("observed_rate_units_per_hour")
                        if (
                            previous is not None
                            and abs(observed - previous) > tracker.rate_tolerance_units_per_hour
                        ):
                            budget_warning(
                                "RETAINED_ASSIGNMENT_RATE_DRIFT",
                                previous=previous,
                                observed=observed,
                            )
                        publish(assignments, usage, settled=True)
                        return
                delay = min(RATE_CALIBRATION_INTERVAL_SECONDS, max(0, deadline - time.monotonic()))
                if delay:
                    time.sleep(delay)
            if identity_reads >= RATE_CALIBRATION_STABLE_READS:
                budget_warning(
                    "CALIBRATION_RATE_UNSTABLE", informational_rate=tracker.own_rate_units_per_hour
                )
                publish(assignments, usage, settled=False)
                return
            raise Refused("provider assignment calibration did not stabilize within bounded window")
        except BaseException as exc:
            evidence["error"] = redact(repr(exc))
            raise
        finally:
            cli.deadline = original_deadline
            write_once(output / "rate-calibration.json", evidence)

    def execute(
        self,
        cli: CLI,
        m: dict[str, Any],
        generation: str,
        output: Path,
        started: float,
        baseline: dict[str, float],
        retained: dict[str, Any] | None = None,
        admission_lock: contextlib.ExitStack | None = None,
    ) -> tuple[Any, list[Any]]:
        """Warm the transport, then arm the watchdog before dependency work."""
        root = "/content/snake-cli/" + generation
        cli.exec_poll_recovery_seconds = m.get(
            "exec_poll_recovery_seconds", policy.EXEC_POLL_RECOVERY_SECONDS
        )
        cli.poll_recovery_endpoint = json.loads(cli.config.read_text())[cli.session]["endpoint"]
        cli.wait_runtime_ready(output)
        startup_context = {"cli": cli, "manifest": m, "output": output}
        if self.observer:
            self.observer("runtime_ready", startup_context)
        with contextlib.nullcontext():
            staging = output / "staging"
            # Runtime code comes from the same pinned commit as the job, never
            # the working tree. Embed its small watchdog in the very first RPC.
            pinned = {}
            for name in ("runtime.py", "bootstrap.sh", "release.py", "source.py"):
                path = staging / name
                pinned[name] = path
            wait_code = (
                "import os,sys,time; from pathlib import Path; "
                "root=Path(sys.argv[1]); "
                "exec(\"while not (root/'ready.json').exists(): time.sleep(0.2)\"); "
                "os.execvp('bash',['bash',str(root/'bootstrap.sh'),str(root),sys.argv[2]])"
            )
            spec = {
                "job_id": m["job_id"],
                "generation": generation,
                "root": root,
                "command": ["python3", "-c", wait_code, root, m["script"]],
                "env": {**m["env"], "COLAB_INPUT_DIR": root + "/inputs", "COLAB_CLI_ROOT": root},
                "timeout_seconds": max(1, cli.deadline - time.monotonic() - 25),
                "lease_seconds": m["lease_seconds"],
                "checkpoint_grace_seconds": 15,
                "max_export_bytes": m["max_export_bytes"],
                "public_inputs": [
                    {key: item[key] for key in ("url", "sha256", "size_bytes", "dest")}
                    for item in m.get("inputs", [])
                    if "url" in item
                ],
                "release_endpoint": json.loads(cli.config.read_text())[cli.session]["endpoint"],
            }
            if retained is not None:
                spec["post_terminal_timeout_seconds"] = max(
                    spec["timeout_seconds"], retained["deadline"] - time.monotonic() - 25
                )
            encoded_runtime = base64.b64encode(pinned["runtime.py"].read_bytes()).decode()
            encoded_release = base64.b64encode(pinned["release.py"].read_bytes()).decode()
            credential_remote = f"/content/snake-cli-{generation}-release.json"

            def upload_credential(
                deadline: float | None = None,
                credential: dict[str, Any] | None = None,
            ) -> None:
                with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
                    source_credential = cli.release_credential if credential is None else credential
                    value = {**source_credential, "endpoint": spec["release_endpoint"]}
                    json.dump(value, handle)
                    handle.flush()
                    from research.colab_cli.transfers import upload_contents

                    upload_contents(cli, Path(handle.name), credential_remote, deadline=deadline)

            upload_credential()
            if self.observer:
                self.observer("first_upload", startup_context)
            completed_roots = [old_root for old_root, _ in (retained or {}).get("completed", [])]
            retained_cred_sync = (
                "import os\n"
                "_raw_cred=(root/'release-credential.json').read_bytes()\n"
                f"for _old in {completed_roots!r}:\n"
                "    _dst=Path(_old)/'release-credential.json'\n"
                "    _tmp=_dst.with_suffix('.rotation.tmp')\n"
                "    with os.fdopen("
                "os.open(str(_tmp),os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb'"
                ") as _f:\n"
                "        os.fchmod(_f.fileno(),0o600)\n"
                "        _f.write(_raw_cred)\n"
                "    _tmp.replace(_dst)\n"
                if completed_roots
                else ""
            )
            lease = {"generation": generation, "renewed_at": time.time()}
            initial = (
                "import base64,json,subprocess,sys,time\nfrom pathlib import Path\n"
                f"root=Path({root!r})\nroot.mkdir(parents=True,exist_ok=False)\n"
                f"(root/'runtime.py').write_bytes(base64.b64decode({encoded_runtime!r}))\n"
                f"(root/'release.py').write_bytes(base64.b64decode({encoded_release!r}))\n"
                f"secret=Path({credential_remote!r})\nsecret.chmod(0o600)\n"
                "secret.replace(root/'release-credential.json')\n"
                + retained_cred_sync
                + f"(root/'spec.json').write_text(json.dumps({spec!r}))\n"
                f"lease={lease!r}\nlease['renewed_at']=time.time()\n"
                "(root/'lease.json').write_text(json.dumps(lease))\n"
                "log=(root/'supervisor.log').open('xb')\n"
                "args=[sys.executable,str(root/'runtime.py'),'--spec',str(root/'spec.json')]\n"
                "p=subprocess.Popen(args,"
                "stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\n"
                "result={'pid':p.pid}"
            )
            # Contents is independent of the kernel: arm renewal before the
            # launch RPC so a slow acknowledgement cannot consume the lease.
            # A PUT before root creation safely returns 404 and is retried at
            # the next heartbeat; it never creates a runtime or kernel job.
            cli.start_lease(root, generation, m["lease_seconds"])
            cli.recoverable_rpc(initial)
            cli.current_root = root
            # Runtime writes state before Popen; wait through file downloads,
            # never by queuing another exec behind an uncertain/busy kernel.
            time.sleep(1)

            renewal = {"at": -math.inf, "state": None}

            def renew(force: bool = False) -> Any:
                # A subprocess per renewal is expensive. Keep network chunks bounded
                # while renewing at most every 30s (well below the 180s minimum lease).
                if not force and time.monotonic() - renewal["at"] < 30:
                    return renewal["state"]
                from research.colab_cli.release import (
                    credential_renewal_due,
                    mint_release_credential,
                )

                # The independent Contents heartbeat covers slow credential
                # work; rotation borrows no time beyond the first real cap.
                # Rotate before entering a long poll so its outage window cannot
                # consume the watchdog's lease/grace/unassignment credential margin.
                if credential_renewal_due(
                    cli.release_credential,
                    "",
                    safety_window_seconds=m["lease_seconds"] + cli.exec_poll_recovery_seconds + 300,
                ):
                    rotated_credential = mint_release_credential(
                        cli.oauth_python,
                        endpoint="",
                        min_valid_seconds=m["lease_seconds"] + cli.exec_poll_recovery_seconds + 300,
                        timeout=cli.remaining_seconds(150),
                    )
                    credential_deadline = time.monotonic() + cli.remaining_seconds(150)
                    upload_credential(credential_deadline, credential=rotated_credential)
                    rotation_cred_sync = (
                        f"root=Path({root!r})\n" + retained_cred_sync if completed_roots else ""
                    )
                    cli.recoverable_rpc(
                        "from pathlib import Path\n"
                        f"p=Path({credential_remote!r})\np.chmod(0o600)\n"
                        f"p.replace(Path({root!r})/'release-credential.json')\n"
                        + rotation_cred_sync
                        + "result=True",
                    )
                    cli.release_credential = rotated_credential
                result = cli.renew_runtime_lease(root, generation, force=force)
                self.renew_retained(cli, retained)
                renewal["at"] = time.monotonic()
                if force:
                    renewal["state"] = result
                return renewal["state"]

            cli.renew = renew
            renew()
            self.calibrate_rate(
                cli, m, output, started, retained, account_lock_held=admission_lock is not None
            )
            # Until calibration is durable, no other lane can observe an active
            # record with an unknown rate. Waiting lanes renew their watchdogs.
            if admission_lock is not None:
                admission_lock.close()
            if self.observer:
                self.observer(
                    "runtime_started",
                    {
                        "cli": cli,
                        "manifest": m,
                        "generation": generation,
                        "root": root,
                        "output": output,
                    },
                )
            from research.colab_cli.transfers import UPLOAD_TOTAL_TIMEOUT_SECONDS, upload_file

            upload_started = time.monotonic()
            upload_deadline = upload_started + UPLOAD_TOTAL_TIMEOUT_SECONDS
            transfer_seconds = 0.0
            source_delivery_seconds = 0.0
            input_transfer_seconds: dict[str, float] = {}

            def stage_upload(path: Path, dest: str, *, deadline: float = upload_deadline) -> None:
                nonlocal transfer_seconds
                started = time.monotonic()
                upload_file(cli, path, dest, renew=renew, deadline=deadline)
                # Include verified-upload hashing, retries and lease renewals,
                # while excluding the runtime's source fetch/install work.
                elapsed = time.monotonic() - started
                transfer_seconds += elapsed
                prefix = root + "/inputs/"
                if dest.startswith(prefix):
                    name = dest[len(prefix) :]
                    if name in input_transfer_seconds:
                        raise Refused("duplicate measured input transfer destination")
                    input_transfer_seconds[name] = elapsed

            local_files = [
                (pinned["bootstrap.sh"], "bootstrap.sh", ""),
                (pinned["source.py"], "source.py", ""),
            ]
            local_files += [
                (Path(i["path"]), "inputs/" + i["dest"], i["sha256"])
                for i in m.get("inputs", [])
                if "path" in i
            ]
            setup_seconds = 0.0
            try:
                checks = {}
                with cli.staging_controls(upload_deadline):
                    setup_started = time.monotonic()
                    parents = sorted(
                        {str(Path(root + "/" + dest).parent) for _, dest, _ in local_files}
                    )
                    with cli.operation("mkdir"):
                        cli.poll_rpc(
                            "# SNAKE_STAGING_PARENTS\nfrom pathlib import Path\n"
                            f"parents={parents!r}\n"
                            "for parent in parents: "
                            "Path(parent).mkdir(parents=True,exist_ok=True)\n"
                            "result=True"
                        )
                    setup_seconds = time.monotonic() - setup_started
                    for path, dest, digest in local_files:
                        if path.stat().st_size > m["max_export_bytes"]:
                            raise Refused("upload exceeds bounded transfer size")
                        digest = digest or sha256(path)
                        stage_upload(path, root + "/" + dest)
                        checks[dest] = digest
                    checks["runtime.py"] = sha256(pinned["runtime.py"])
                    checks["release.py"] = sha256(pinned["release.py"])
                # Download source from GitHub instead of passing every
                # committed evidence blob through ContentsClient. Source fetch
                # gets its own multi-attempt recovery window (G1), while local
                # uploads remain strictly bounded by UPLOAD_TOTAL_TIMEOUT_SECONDS.
                plan = json.loads((staging / "source-plan.json").read_text())
                source_deadline = time.monotonic() + policy.SOURCE_RECOVERY_SECONDS

                def deliver_source(operation: str) -> Any:
                    nonlocal source_delivery_seconds
                    started = time.monotonic()
                    try:
                        with cli.staging_controls(source_deadline, source_delivery=True):
                            renew()
                            with cli.operation("source-" + operation):
                                result = cli.recoverable_rpc(
                                    "# SNAKE_SOURCE_DELIVERY\n"
                                    "import importlib.util\nfrom pathlib import Path\n"
                                    f"root=Path({root!r})\nplan={plan!r}\n"
                                    "s=importlib.util.spec_from_file_location("
                                    "'snake_source',root/'source.py')\n"
                                    "mod=importlib.util.module_from_spec(s)\n"
                                    "s.loader.exec_module(mod)\n"
                                    f"result=mod.{operation}(root,plan)",
                                )
                            renew()
                    finally:
                        source_delivery_seconds += time.monotonic() - started
                    return result

                delivery = deliver_source("fetch")
                if not isinstance(delivery, dict):
                    raise Refused("source delivery returned no identity evidence")
                if delivery.get("transport") == "fallback_required":
                    path = staging / "source.tar.gz"
                    fallback_upload_deadline = min(
                        source_deadline, upload_deadline + source_delivery_seconds
                    )
                    with cli.staging_controls(fallback_upload_deadline):
                        stage_upload(
                            path, root + "/source.tar.gz", deadline=fallback_upload_deadline
                        )
                    checks["source.tar.gz"] = sha256(path)
                    delivery = deliver_source("install_fallback")
                if (
                    not isinstance(delivery, dict)
                    or delivery.get("transport") not in {"github", "fallback"}
                    or delivery.get("commit") != plan["commit"]
                    or delivery.get("tree") != plan["tree"]
                ):
                    raise Refused("source delivery commit/tree identity mismatch")
            except Exception:
                write_once(
                    output / "upload-measurement.json",
                    {
                        "elapsed_seconds": time.monotonic() - upload_started,
                        "transfer_seconds": transfer_seconds,
                        "source_delivery_seconds": source_delivery_seconds,
                        "setup_seconds": setup_seconds,
                        "input_transfer_seconds": input_transfer_seconds,
                        "staging_completed": False,
                    },
                )
                raise
            measurement = {
                "elapsed_seconds": time.monotonic() - upload_started,
                "transfer_seconds": transfer_seconds,
                "source_delivery_seconds": source_delivery_seconds,
                "setup_seconds": setup_seconds,
                "input_transfer_seconds": input_transfer_seconds,
            }
            write_once(output / "upload-measurement.json", measurement)
            write_once(output / "source-delivery.json", delivery)
            write_once(output / "input-hashes.json", checks)
            # A probe's upload/staging bars are admission controls, not a
            # post-success qualification check. Preserve all measurements for
            # diagnosis, then refuse before ready.json releases the child.
            from research.colab_cli.canary import StagingCapError, is_canary, staging_measurement
            from research.colab_cli.failures import ClassifiedFailure, FailureClass

            if is_canary(m):
                try:
                    staging_measurement(m, measurement)
                except StagingCapError as exc:
                    raise ClassifiedFailure(FailureClass.UPLOAD_CAP, str(exc)) from exc
            elif time.monotonic() - upload_started - source_delivery_seconds > (
                UPLOAD_TOTAL_TIMEOUT_SECONDS
            ):
                raise Refused("total upload time cap reached after staging control")
            elif source_delivery_seconds > policy.SOURCE_RECOVERY_SECONDS:
                raise Refused("source delivery recovery window reached after staging control")
            # Hardware admission and process launch are short RPCs. Bootstrap
            # runs in the lease-fenced child, never in the notebook kernel.
            code = (
                "import hashlib, json, os, subprocess, sys, time\n"
                "from pathlib import Path\n"
                f"root=Path({root!r})\nchecks={checks!r}\n"
                "for rel, expected in checks.items():\n"
                "    with (root/rel).open('rb') as f:\n"
                "        assert hashlib.file_digest(f, 'sha256').hexdigest()==expected, rel\n"
                f"assert (os.cpu_count() or 1)>={m['requirements']['min_vcpu']}\n"
                "repo=root/'repo'\nassert repo.is_dir()\n"
                "(root/'ready.json').write_text(json.dumps({'ready':True}))\n"
                "result={'ready':True}"
            )
            # Price and admit substitutions explicitly, before bootstrap or training.
            code = code.replace(
                "(root/'ready.json').write_text(json.dumps({'ready':True}))\n"
                "result={'ready':True}",
                "import shutil\n"
                "gpu={'name':'cpu','kind':'cpu','compute_cap':None}\n"
                "if shutil.which('nvidia-smi'):\n"
                "    q=subprocess.run(['nvidia-smi','--query-gpu=name,compute_cap',"
                "'--format=csv,noheader'],capture_output=True,text=True,timeout=5)\n"
                "    if q.returncode==0 and q.stdout.strip():\n"
                "        name,cap=q.stdout.splitlines()[0].rsplit(',',1)\n"
                "        kind=next((g for g in ['H100','A100','L4','T4'] if g in name),"
                "'G4' if float(cap)>=10 else 'unknown')\n"
                "        gpu={'name':name,'kind':kind,'compute_cap':cap.strip()}\n"
                f"assert gpu['kind'] in {m['requirements']['allowed_gpus']!r},gpu\n"
                "(root/'ready.json').write_text(json.dumps({'ready':True,'hardware':gpu}))\n"
                "result={'ready':True,'hardware':gpu}",
            )
            admitted = cli.recoverable_rpc(code)
            write_once(output / "hardware.json", admitted)
            if self.observer:
                self.observer(
                    "ready",
                    {
                        "cli": cli,
                        "manifest": m,
                        "generation": generation,
                        "root": root,
                        "output": output,
                    },
                )
        exported = cli.verified_exports
        poll = 0
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= m["timeout_minutes"] * 60 - 45:
                raise Refused("whole-session wall cap reached (including setup/export)")
            if (
                m["budget"].get("unit_cap") is not None
                and elapsed * m["budget"]["rate_units_per_hour"] / 3600 >= m["budget"]["unit_cap"]
            ):
                budget_warning(
                    "SESSION_UNIT_CAP_REACHED",
                    job=m["job_id"],
                    elapsed=elapsed,
                    unit_cap=m["budget"]["unit_cap"],
                )
            if poll % 4 == 0:
                with account_locked(cli):
                    current = cli.usage()
                    spend = cli.accounting.check(
                        current,
                        sessions=cli.sessions(),
                        active_records=[
                            json.loads(p.read_text())
                            for p in ACCOUNT_ROOT.glob("active-*.json")
                            if p.name != f"active-{cli.session}.json"
                        ],
                        budget_other_assignments=m["budget"].get("other_assignments"),
                    )
                write_once(output / f"usage-{poll:06d}.json", current)
                write_once(output / f"spend-{poll:06d}.json", spend)
                if spend.get("provider_transition_status") != "OK":
                    print(
                        json.dumps(
                            {
                                "WARNING": "BROKER_TRANSITION_PROVIDER_LAG",
                                "job": m["job_id"],
                                "spend": spend,
                            }
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                if spend.get("balance_crosscheck_status") != "OK":
                    print(
                        json.dumps(
                            {
                                "WARNING": "UNEXPLAINED_ACCOUNT_DEBIT",
                                "job": m["job_id"],
                                "spend": spend,
                            }
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                if current["assignments"] > ACCOUNT_ASSIGNMENT_CAP:
                    raise Refused("account-wide assignment cap exceeded during job")
                if current["balance"] <= m["budget"]["reserve_units"]:
                    budget_warning(
                        "RESERVE_CROSSED",
                        job=m["job_id"],
                        balance=current["balance"],
                        reserve=m["budget"]["reserve_units"],
                    )
            state = renew(force=True)
            write_once(output / f"poll-{poll:06d}.json", state)
            print(
                json.dumps(
                    {
                        "job": m["job_id"],
                        "elapsed": round(elapsed, 1),
                        "status": state.get("state", {}).get("status"),
                        "terminal": bool(state.get("terminal")),
                        "exports": len(
                            (state.get("terminal") or {}).get("exports", state.get("exports", []))
                        ),
                        "job_log_tail": state.get("job_log_tail", "")[-4096:],
                    }
                ),
                flush=True,
            )
            terminal = state.get("terminal")
            if terminal:
                from research.colab_cli.failures import FailureClass, terminal_failure

                failure = terminal_failure(terminal, generation)
                if failure and failure.failure_class == FailureClass.FOREIGN_GENERATION:
                    raise failure
                if not terminal.get("last_traceback_line") and terminal.get("returncode") != 0:
                    terminal = {
                        **terminal,
                        "last_traceback_line": next(
                            (
                                line
                                for line in reversed(state.get("job_log_tail", "").splitlines())
                                if line.strip()
                            ),
                            None,
                        ),
                    }
                # Persist observed completion before any export RPC can fail.
                write_once(output / "terminal.json", terminal)
            inventory = (
                state.get("terminal", {}).get("exports", [])
                if state.get("terminal")
                else state.get("exports", [])
            )
            collect_exports(
                cli,
                root,
                inventory,
                output,
                m["max_export_bytes"],
                periodic=not bool(terminal),
            )
            if terminal:
                from research.colab_cli.schema import SchemaError, validate_export_inventory

                failure = terminal_failure(terminal, generation)
                if failure is not None:
                    raise failure
                try:
                    validate_export_inventory(m, list(exported.values()))
                except SchemaError as exc:
                    raise Refused(str(exc)) from exc
                if self.observer:
                    self.observer(
                        "terminal",
                        {
                            "cli": cli,
                            "manifest": m,
                            "generation": generation,
                            "root": root,
                            "output": output,
                            "terminal": terminal,
                            "exports": list(exported.values()),
                        },
                    )
                return terminal, list(exported.values())
            poll += 1
            time.sleep(15)

    @staticmethod
    def backup(output: Path, backup_dir: str, job: str, generation: str) -> None:
        """Copy only after remote release; hung Drive I/O has a 60-second bound."""
        destination = Path(backup_dir).expanduser() / job / generation
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.colab_cli.backup",
                str(output / "exports"),
                str(destination),
            ],
            cwd=REPO,
            check=True,
            timeout=60,
        )
        write_once(output / "backup.json", {"destination": str(destination), "hash_verified": True})

    @staticmethod
    def renew_retained(cli: CLI, retained: dict[str, Any] | None) -> None:
        """Renew completed-job watchdogs only while approved useful work follows."""
        completed = (retained or {}).get("completed", [])
        if not completed:
            return
        if getattr(cli._control_context, "deadline", math.inf) != math.inf:
            # Staging and export downloads already bound foreground transfers
            # and rotate credentials separately; renew retained watchdogs via
            # Contents PUTs rather than queueing a blocking kernel exec RPC.
            for old_root, generation in completed:
                cli._put_lease(
                    old_root,
                    generation,
                    cli.remaining_seconds(policy.STAGING_HEARTBEAT_SECONDS, staging_control=False),
                )
            return
        for old_root, generation in completed:
            cli.poll_rpc(
                "import json,os,time\nfrom pathlib import Path\n"
                f"p=Path({old_root!r})/'lease.json'\nlease=json.loads(p.read_text())\n"
                f"assert lease['generation']=={generation!r}\n"
                f"credential=Path({getattr(cli, 'current_root', old_root)!r})\n"
                "credential=credential/'release-credential.json'\n"
                "target=p.parent/'release-credential.json'\n"
                "if credential != target:\n"
                "    new=target.with_suffix('.rotation.tmp')\n"
                "    with os.fdopen("
                "os.open(str(new),os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb'"
                ") as _f:\n"
                "        os.fchmod(_f.fileno(),0o600)\n"
                "        _f.write(credential.read_bytes())\n"
                "    new.replace(target)\n"
                "lease['renewed_at']=time.time()\n"
                "temp=p.with_suffix('.renew.tmp')\n"
                "temp.write_text(json.dumps(lease))\ntemp.replace(p)\nresult=True"
            )

    def chain(
        self,
        manifests: list[dict[str, Any]],
        retention_minutes: float,
        retention_units: float | None,
    ) -> None:
        """Keep an obtained H100 only for a finite already-approved job list."""
        jobs = [validate(m) for m in manifests]
        if len(jobs) < 2 or any(m["requirements"]["gpu"] != "H100" for m in jobs):
            raise Refused("chain requires >=2 approved H100 jobs; no hardware fallback")
        if len({m["job_id"] for m in jobs}) != len(jobs):
            raise Refused("duplicate chain job identifiers")
        rate = max(m["budget"]["rate_units_per_hour"] for m in jobs)
        minutes = positive(retention_minutes, "retention_minutes")
        units = warning_threshold(retention_units, "retention_units")
        if sum(m["timeout_minutes"] for m in jobs) > minutes:
            raise Refused("approved chain does not fit wall-clock retention lease")
        if units is not None and minutes * rate / 60 > units:
            budget_warning("RETENTION_UNIT_THRESHOLD", forecast=minutes * rate / 60, units=units)
        started = time.monotonic()
        retained: dict[str, Any] = {"deadline": started + minutes * 60 - 45, "unit_cap": units}
        failure = None
        try:
            for index, m in enumerate(jobs):
                if time.monotonic() - started >= minutes * 60:
                    raise Refused("retention lease elapsed; no further job")
                if index > 0 and retained.get("cli") and retained.get("completed"):
                    prev_cli = retained["cli"]
                    if hasattr(prev_cli, "start_lease"):
                        old_root, old_gen = retained["completed"][-1]
                        prev_leases = getattr(prev_cli, "_retained_leases", None)
                        prev_lease = (
                            float(prev_leases[-1][2])
                            if prev_leases
                            else float(jobs[index - 1].get("lease_seconds", 180.0))
                        )
                        prev_cli.deadline = retained["deadline"]
                        prev_cli.start_lease(old_root, old_gen, prev_lease)
                self.run(m, retained)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if retained.get("cli"):
                cli = retained["cli"]
                if hasattr(cli, "stop_lease"):
                    cli.stop_lease()
                if hasattr(cli, "_retained_leases"):
                    cli._retained_leases.clear()
                release_error = None
                try:
                    with account_locked(cli, cleanup=True):
                        stop_verified(cli, retained["endpoint"])
                        retained["active"].unlink(missing_ok=True)
                        retained["intent"].unlink(missing_ok=True)
                except BaseException as exc:
                    release_error = repr(exc)
                for out in retained["outputs"]:
                    write_once(
                        Path(out) / "session-release.json",
                        {
                            "endpoint": retained["endpoint"],
                            "stop_verified": release_error is None,
                            "error": release_error,
                            "chain_error": repr(failure) if failure else None,
                            "priced_retention_minutes": minutes,
                            "priced_retention_units": units,
                            "elapsed_seconds": time.monotonic() - started,
                        },
                    )
                if release_error and failure is None:
                    raise Refused(release_error)
                if release_error is None:
                    for spec in retained.get("backups", []):
                        self.backup(*spec)

    @staticmethod
    def _run_handoff_prepare(spec: dict[str, Any], canary_receipt_path: Path) -> None:
        """Run the Mac-side job prepare argv inside a bounded, killable process group."""
        import signal

        argv = [
            tok.replace("{canary_receipt}", str(canary_receipt_path))
            for tok in spec["prepare_argv"]
        ]
        prep_env = {
            key: os.environ[key]
            for key in (
                "HOME",
                "PATH",
                "TMPDIR",
                "USER",
                "LOGNAME",
                "LANG",
                "LC_ALL",
                "GIT_INDEX_FILE",
            )
            if key in os.environ
        }
        for key, val in os.environ.items():
            if key.startswith("SNAKE_TEST_"):
                prep_env[key] = val
        prep_env.update(
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMBA_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "OMP_THREAD_LIMIT": "1",
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        proc = subprocess.Popen(
            argv,
            cwd=spec["prepare_cwd"],
            env=prep_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        timed_out = False
        stdout = ""
        try:
            stdout, _ = proc.communicate(timeout=float(spec["prepare_timeout_seconds"]))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                stdout, _ = proc.communicate(timeout=5.0)
            except subprocess.TimeoutExpired:
                if proc.stdout is not None:
                    proc.stdout.close()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            if proc.stdout is not None:
                proc.stdout.close()
            raise
        log_target = spec.get("prepare_log_path")
        if log_target is not None:
            write_once_text(Path(log_target), stdout or "")
        if timed_out:
            raise Refused(
                f"handoff prepare timed out after {spec['prepare_timeout_seconds']}s: "
                f"{redact((stdout or '')[-1000:])}"
            )
        if proc.returncode != 0:
            raise Refused(
                f"handoff prepare failed ({proc.returncode}): {redact((stdout or '')[-1500:])}"
            )

    def handoff_run(self, canary_manifest: dict[str, Any], handoff_spec: dict[str, Any]) -> None:
        """Run a probe canary and hand its live GPU straight to the prepared job on PASS."""
        from research.colab_cli.canary import is_canary

        m1 = validate(canary_manifest)
        if not is_canary(m1):
            raise Refused("canary handoff requires a probe canary primary manifest")
        spec = validate_handoff_spec(handoff_spec)
        canary_output = Path(m1["output_dir"])
        job_output = Path(spec["job_output_dir"])
        resolved_canary_out = canary_output.resolve()
        resolved_job_out = job_output.resolve()
        if (
            resolved_canary_out == resolved_job_out
            or resolved_job_out.is_relative_to(resolved_canary_out)
            or resolved_canary_out.is_relative_to(resolved_job_out)
        ):
            raise Refused(
                "canary handoff requires distinct non-nested canary and job output directories"
            )
        for field_name in ("job_manifest_path", "prepare_log_path", "ops_manifest_target"):
            if spec.get(field_name) is not None:
                resolved_field = Path(spec[field_name]).resolve()
                if resolved_field == resolved_canary_out or resolved_field.is_relative_to(
                    resolved_canary_out
                ):
                    raise Refused(
                        f"handoff {field_name} ({resolved_field}) must not lie inside "
                        f"canary output_dir ({resolved_canary_out})"
                    )
        total_retention_minutes = (
            float(m1["timeout_minutes"])
            + float(spec["prepare_timeout_seconds"]) / 60.0
            + float(spec["max_job_timeout_minutes"])
            + 5.0
        )
        started = time.monotonic()
        retained: dict[str, Any] = {
            "deadline": started + total_retention_minutes * 60.0 - 45.0,
            "retain_after": True,
        }
        phase = "canary"
        canary_passed = False
        job_started = False
        m2_job_id: str | None = None
        failure: BaseException | None = None
        try:
            self.run(m1, retained)
            canary_receipt_path = canary_output / "receipt.json"
            canary_passed = True
            phase = "prepare"
            cli: CLI = retained["cli"]
            old_root, old_gen = retained["completed"][-1]
            cli.deadline = min(
                time.monotonic() + float(spec["prepare_timeout_seconds"]) + 60.0,
                retained["deadline"],
            )
            # Keep the canary root's Contents lease renewed throughout Mac-side
            # prepare, validation, and m2 pre-execute setup until m2's start_lease
            # takes over heartbeating both new_root and _retained_leases.
            prev_lease = (
                float(cli._retained_leases[-1][2])
                if cli._retained_leases
                else float(m1.get("lease_seconds", 180.0))
            )
            cli.start_lease(old_root, old_gen, prev_lease)
            try:
                from research.colab_cli.release import (
                    credential_renewal_due,
                    mint_release_credential,
                )

                # Schema caps lease_seconds <= 600, prepare_timeout_seconds <= 600, and
                # exec_poll_recovery_seconds <= 1200, so min_valid_seconds <= 2100s (< 3600s TTL).
                prepare_safety_seconds = (
                    float(m1["lease_seconds"]) + float(spec["prepare_timeout_seconds"]) + 360.0
                )
                if hasattr(cli, "release_credential") and credential_renewal_due(
                    cli.release_credential,
                    "",
                    safety_window_seconds=prepare_safety_seconds,
                ):
                    rotated = mint_release_credential(
                        cli.oauth_python,
                        endpoint="",
                        min_valid_seconds=max(
                            prepare_safety_seconds,
                            float(m1["lease_seconds"]) + cli.exec_poll_recovery_seconds + 300.0,
                        ),
                        timeout=cli.remaining_seconds(150),
                    )
                    prep_cred_remote = f"/content/snake-cli-{old_gen}-handoff-release.json"
                    with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
                        json.dump({**rotated, "endpoint": retained["endpoint"]}, handle)
                        handle.flush()
                        from research.colab_cli.transfers import upload_contents

                        upload_contents(
                            cli,
                            Path(handle.name),
                            prep_cred_remote,
                            deadline=time.monotonic() + cli.remaining_seconds(150),
                        )
                    cli.recoverable_rpc(
                        "from pathlib import Path\n"
                        f"p=Path({prep_cred_remote!r})\np.chmod(0o600)\n"
                        f"p.replace(Path({old_root!r})/'release-credential.json')\n"
                        "result=True",
                    )
                    cli.release_credential = rotated
                self.renew_retained(cli, retained)
                self._run_handoff_prepare(spec, canary_receipt_path)
                phase = "validate"
                job_manifest_file = Path(spec["job_manifest_path"])
                if not job_manifest_file.is_file():
                    raise Refused(
                        f"handoff prepare did not produce job manifest: {job_manifest_file}"
                    )
                dispatch_txt = job_manifest_file.parent / "DISPATCH.txt"
                if dispatch_txt.is_file():
                    blocked = [
                        line
                        for line in dispatch_txt.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                        if _HANDOFF_BLOCK_RE.search(line) and "live inventory" not in line.lower()
                    ]
                    if blocked:
                        raise Refused(f"{dispatch_txt} has BLOCK/HOLD instructions: {blocked}")
                m2_original_bytes = job_manifest_file.read_bytes()
                m2_raw = json.loads(m2_original_bytes)
                if not isinstance(m2_raw, dict):
                    raise Refused("handoff job manifest must be a JSON object")
                if is_canary(m2_raw):
                    raise Refused("handoff target manifest cannot be a probe canary")
                from tools.ops.packet_supersession import require_current_packet

                try:
                    require_current_packet(
                        m2_raw,
                        job_manifest_file,
                        root=Path(__file__).resolve().parents[2],
                        original_bytes=m2_original_bytes,
                    )
                except ValueError as exc:
                    raise Refused(str(exc)) from exc
                _require_handoff_job_policy(m2_raw)
                if str(m2_raw.get("script", "")).startswith("research/watch6_search_efficacy/"):
                    from research.watch6_search_efficacy.admission import admit as _admit_watch6

                    try:
                        _admit_watch6(m2_raw)
                    except Exception as exc:
                        raise Refused(str(exc)) from exc
                if m2_raw.get("job_id") == m1["job_id"]:
                    raise Refused("handoff job_id must differ from canary job_id")
                if m2_raw.get("commit") != m1["commit"]:
                    raise Refused("handoff job commit differs from canary commit")
                m2_req = m2_raw.get("requirements", {})
                if not isinstance(m2_req, dict) or m2_req.get("gpu") != m1["requirements"]["gpu"]:
                    raise Refused("handoff job GPU differs from canary GPU")
                if m2_req.get("allowed_gpus", [m2_req["gpu"]]) != [m1["requirements"]["gpu"]]:
                    raise Refused("handoff job allowed_gpus differs from canary GPU")
                if (
                    not isinstance(m2_raw.get("output_dir"), str)
                    or Path(m2_raw["output_dir"]).resolve() != job_output.resolve()
                ):
                    raise Refused("handoff job output_dir differs from declared spec")
                m2_timeout = positive(m2_raw.get("timeout_minutes"), "timeout_minutes")
                if m2_timeout > float(spec["max_job_timeout_minutes"]):
                    raise Refused(
                        f"handoff job timeout_minutes ({m2_timeout}) exceeds "
                        f"max_job_timeout_minutes ({spec['max_job_timeout_minutes']})"
                    )
                m2_deadline = time.monotonic() + m2_timeout * 60.0 - 45.0
                retained["deadline"] = min(retained["deadline"], m2_deadline)
                if retained["deadline"] <= time.monotonic():
                    raise Refused("retained session deadline exhausted before handoff job start")
                cli.deadline = retained["deadline"]
                # Reconcile live peers directly from ACCOUNT_ROOT/active-*.json under broker.lock.
                m2_raw = json.loads(json.dumps(m2_raw))
                m2_raw.setdefault("budget", {})["other_assignments"] = {}
                handoff_binding = {
                    "receipt_path": canary_receipt_path,
                    "session": cli.session,
                }
                m2_validated = validate(m2_raw, retained_handoff=handoff_binding)
                m2_job_id = str(m2_validated["job_id"])
                if spec.get("ops_manifest_target") is not None:
                    write_once(Path(spec["ops_manifest_target"]), m2_raw)
                self.renew_retained(cli, retained)
            except BaseException:
                cli.stop_lease()
                raise
            phase = "job"
            job_started = True
            retained["retain_after"] = False
            retained["handoff_canary"] = handoff_binding
            self.run(m2_raw, retained)
            phase = "completed"
        except BaseException as exc:
            failure = exc
            raise
        finally:
            release_error: str | None = None
            usage_after: dict[str, float] | None = None
            stop_is_verified = False
            if retained.get("cli") and retained.get("endpoint"):
                cli = retained["cli"]
                cli.stop_lease()
                cli._retained_leases.clear()
                if retained.get("release_attempted"):
                    release_error = retained.get("release_cleanup_error")
                    usage_after = retained.get("usage_after")
                    stop_is_verified = bool(retained.get("released"))
                else:
                    try:
                        with account_locked(cli, cleanup=True):
                            intent_path: Path = retained["intent"]
                            if not intent_path.exists():
                                write_once(
                                    intent_path,
                                    {
                                        "session": cli.session,
                                        "config": str(cli.config),
                                        "endpoint": retained["endpoint"],
                                        "output": str(canary_output),
                                    },
                                )
                            cli.deadline = None
                            cli.priced_deadline = None
                            stop_verified(cli, retained["endpoint"])
                            intent_path.unlink(missing_ok=True)
                            retained["active"].unlink(missing_ok=True)
                        stop_is_verified = True
                    except BaseException as exc:
                        release_error = redact(repr(exc))
                    if release_error is None:
                        try:
                            usage_after = cli.usage()
                        except BaseException:
                            usage_after = None
            released_receipt_path: Path | None = None
            canary_rcpt_file = canary_output / "receipt.json"
            if retained.get("endpoint") and canary_rcpt_file.is_file():
                write_once(
                    canary_output / "session-release.json",
                    {
                        "endpoint": retained["endpoint"],
                        "stop_verified": stop_is_verified,
                        "error": release_error,
                        "handoff_error": redact(repr(failure)) if failure else None,
                        "handoff_phase": phase,
                        "priced_retention_minutes": total_retention_minutes,
                        "elapsed_seconds": time.monotonic() - started,
                    },
                )
                if canary_passed and stop_is_verified:
                    canary_rcpt_obj = json.loads(canary_rcpt_file.read_text(encoding="utf-8"))
                    released_rcpt = {
                        **canary_rcpt_obj,
                        "status": "PASS",
                        "stop_verified": True,
                        "usage_after": usage_after,
                    }
                    released_receipt_path = canary_output / "receipt-released.json"
                    write_once(released_receipt_path, released_rcpt)
                    for backup_spec in retained.get("backups", []):
                        try:
                            self.backup(*backup_spec)
                        except BaseException as exc:
                            if failure is None:
                                release_error = release_error or redact(repr(exc))
            if canary_output.is_dir():
                job_rcpt_file = job_output / "receipt.json"
                job_status: str | None = None
                terminal_failure_class: str | None = None
                if job_rcpt_file.is_file():
                    try:
                        job_rcpt_data = json.loads(job_rcpt_file.read_text(encoding="utf-8"))
                        job_status = job_rcpt_data.get("status")
                        terminal_failure_class = job_rcpt_data.get("failure_class")
                    except (OSError, ValueError):
                        job_status = None
                elif canary_rcpt_file.is_file() and not canary_passed:
                    try:
                        can_rcpt_data = json.loads(canary_rcpt_file.read_text(encoding="utf-8"))
                        if can_rcpt_data.get("stop_verified") is True:
                            stop_is_verified = True
                        terminal_failure_class = can_rcpt_data.get("failure_class")
                    except (OSError, ValueError):
                        pass
                try:
                    write_once(
                        canary_output / "handoff-result.json",
                        {
                            "schema": CANARY_HANDOFF_RESULT_SCHEMA,
                            "phase": phase,
                            "canary_job_id": m1["job_id"],
                            "canary_output_dir": str(canary_output),
                            "canary_passed": canary_passed,
                            "canary_receipt": (
                                str(canary_rcpt_file) if canary_rcpt_file.is_file() else None
                            ),
                            "canary_released_receipt": (
                                str(released_receipt_path)
                                if released_receipt_path is not None
                                else None
                            ),
                            "job_name": spec["job_name"],
                            "job_id": m2_job_id,
                            "job_started": job_started,
                            "job_output_dir": str(job_output),
                            "job_receipt": str(job_rcpt_file) if job_rcpt_file.is_file() else None,
                            "job_status": job_status,
                            "failure_class": terminal_failure_class,
                            "stop_verified": stop_is_verified,
                            "error": redact(repr(failure)) if failure else release_error,
                        },
                    )
                except BaseException as exc:
                    if failure is None:
                        release_error = release_error or redact(repr(exc))
            if release_error and failure is None:
                raise Refused(release_error)

    def recover(self, pending: Path) -> None:
        """Stop a known broker-owned orphan; never infer identity from hardware."""
        if pending.parent.resolve() != ACCOUNT_ROOT.resolve():
            raise Refused("recovery requires an account broker pending/active record")
        record = json.loads(pending.read_text())
        cli = CLI(self.binary, Path(record["config"]), record["session"])
        with account_locked(cli, cleanup=True):
            metadata = json.loads(cli.config.read_text()) if cli.config.exists() else {}
            recorded_endpoint = metadata.get(cli.session, {}).get("endpoint")
            sessions = cli.sessions()
            endpoint = (
                record.get("endpoint")
                or recorded_endpoint
                or next((e for e, name in sessions.items() if name == record["session"]), None)
            )
            if not endpoint and record.get("assignment_record"):
                assignment_record = Path(record["assignment_record"])
                if assignment_record.exists():
                    endpoint = json.loads(assignment_record.read_text()).get("endpoint")
            if not endpoint and record.get("notebook_hash"):
                from research.colab_cli.cli_guard import recover_assignment

                endpoint = recover_assignment(cli.oauth_python, record["notebook_hash"])
            if not endpoint:
                candidates = sorted(set(sessions) - set(record.get("before", sessions)))
                raise Refused(
                    f"allocation identity uncertain (new endpoints={candidates!r}); "
                    "preserve record for independent reconciliation"
                )
            stop_verified(cli, endpoint)
            write_once(
                Path(record["output"]) / f"recovery-{uuid.uuid4().hex}.json",
                {"endpoint": endpoint, "stop_verified": True},
            )
            pending.unlink()
            (ACCOUNT_ROOT / f"active-{cli.session}.json").unlink(missing_ok=True)
            (ACCOUNT_ROOT / f"pending-{cli.session}.json").unlink(missing_ok=True)

    def status(self) -> dict[str, Any]:
        """Read account and local jobs without allocating or executing kernels."""
        cli = CLI(self.binary, self.state_dir / "status-sessions.json")
        jobs = []
        for lane in sorted(self.state_dir.iterdir()):
            if lane.is_dir():
                record = lane / "assignment.json"
                assignment = json.loads(record.read_text()) if record.exists() else None
                receipt = (
                    Path(assignment["output"]) / "receipt.json"
                    if assignment and assignment.get("output")
                    else None
                )
                jobs.append(
                    {
                        "lane": lane.name,
                        "assignment": assignment,
                        "receipt": (
                            json.loads(receipt.read_text())
                            if receipt and receipt.exists()
                            else None
                        ),
                    }
                )
        return {
            "usage": cli.usage(),
            "sessions": cli.sessions(),
            "jobs": jobs,
            "unresolved": [str(p) for p in ACCOUNT_ROOT.glob("pending-*.json")],
            "active": [json.loads(p.read_text()) for p in ACCOUNT_ROOT.glob("active-*.json")],
        }


def main() -> None:
    """Dispatch explicit manifests; default behavior never spends units."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=ACCOUNT_ROOT / "lanes")
    parser.add_argument("--colab", default=str(Path.home() / ".local/bin/colab"))
    sub = parser.add_subparsers(dest="command", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("manifest", type=Path)
    validate_parser.add_argument("--handoff-spec", type=Path)
    sub.add_parser("run").add_argument("manifest", type=Path)
    sub.add_parser("status")
    sub.add_parser("recover").add_argument("record", type=Path)
    chain = sub.add_parser("chain")
    chain.add_argument("manifests", nargs="+", type=Path)
    chain.add_argument("--retention-minutes", type=float, required=True)
    chain.add_argument("--retention-units", type=float)
    handoff = sub.add_parser("handoff-run")
    handoff.add_argument("manifest", type=Path)
    handoff.add_argument("--handoff-spec", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            validated_manifest = validate(json.loads(args.manifest.read_text()))
            if args.handoff_spec is not None:
                from research.colab_cli.canary import is_canary

                if not is_canary(validated_manifest):
                    raise Refused("canary handoff requires a probe canary primary manifest")
                validated_spec = validate_handoff_spec(json.loads(args.handoff_spec.read_text()))
                canary_out = Path(validated_manifest["output_dir"]).resolve()
                job_out = Path(validated_spec["job_output_dir"]).resolve()
                if (
                    canary_out == job_out
                    or job_out.is_relative_to(canary_out)
                    or canary_out.is_relative_to(job_out)
                ):
                    raise Refused(
                        "canary handoff requires distinct non-nested canary and job "
                        "output directories"
                    )
            print(json.dumps(validated_manifest, indent=2))
        elif args.command == "status":
            print(json.dumps(Broker(args.state_dir, args.colab).status(), indent=2))
        elif args.command == "recover":
            Broker(args.state_dir, args.colab).recover(args.record)
        elif args.command == "chain":
            Broker(args.state_dir, args.colab).chain(
                [json.loads(p.read_text()) for p in args.manifests],
                args.retention_minutes,
                args.retention_units,
            )
        elif args.command == "handoff-run":
            Broker(args.state_dir, args.colab).handoff_run(
                json.loads(args.manifest.read_text()),
                json.loads(args.handoff_spec.read_text()),
            )
        else:
            Broker(args.state_dir, args.colab).run(json.loads(args.manifest.read_text()))
    except (Refused, ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
