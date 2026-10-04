"""Shared helpers: create-only JSON, hashing, git state, power/lid/thermal guard, slots."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from research.frp_v2_20261004 import spec


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    """Replace non-finite floats with ``None`` (the writer uses ``allow_nan=False``)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_new_json(path: str | Path, value: Any) -> None:
    """Create-only JSON write (refuses to overwrite)."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(json_safe(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def git_state() -> Dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(spec.REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty_paths": run("status", "--porcelain")}


def package_hashes() -> Dict[str, str]:
    """sha256 of this package's source files and configs (recorded in every intent)."""
    files = sorted(
        [p for p in spec.HERE.glob("*.py")]
        + [spec.PROTOCOL]
        + [p for p in (spec.HERE / "configs").glob("*.yaml")]
    )
    return {str(p.relative_to(spec.REPO)): sha256_file(p) for p in files if p.is_file()}


# ----------------------------------------------------------------- power, lid, thermal
def on_ac_power() -> bool:
    """``pmset -g batt`` reports AC power (fails closed). The census lane's reader."""
    from research.death_census_v8_20261003.census import on_ac_power as census_ac

    return bool(census_ac())


def lid_open() -> bool:
    """The lid is open per ``ioreg`` AppleClamshellState (fails closed). Census reader."""
    from research.death_census_v8_20261003.census import lid_open as census_lid

    return bool(census_lid())


def thermal_reasons() -> List[str]:
    """``pmset -g therm`` reasons (empty = nominal; fails closed on darwin)."""
    from research.compute.thermal_guard import parse_pmset_therm, read_pmset_therm
    from research.compute.thermal_guard import thermal_reasons as reasons_of

    reading = read_pmset_therm()
    if not reading.get("gated"):
        return []
    if not reading.get("available"):
        return [f"pmset_unavailable: {reading.get('error')}"]
    return reasons_of(parse_pmset_therm(reading["text"]))


def guard_state(
    ac_reader: Callable[[], bool] = on_ac_power,
    lid_reader: Callable[[], bool] = lid_open,
    thermal_reader: Callable[[], List[str]] = thermal_reasons,
) -> Dict[str, Any]:
    """One fail-closed reading: ``power_ok`` (AC and lid) and ``thermal_ok`` separately."""

    def safe(reader: Callable[[], Any], fallback: Any) -> Any:
        try:
            return reader()
        except Exception as exc:  # a reader bug must fail closed, not crash the run
            return fallback(exc)

    ac = bool(safe(ac_reader, lambda exc: False))
    lid = bool(safe(lid_reader, lambda exc: False))
    thermal = list(safe(thermal_reader, lambda exc: [f"thermal_reader_error: {exc!r}"]))
    return {
        "utc": utc_now(),
        "ac_power": ac,
        "lid_open": lid,
        "power_ok": ac and lid,
        "thermal_reasons": thermal,
        "thermal_ok": not thermal,
        "ok": ac and lid and not thermal,
    }


def require_guard_ok(state: Mapping[str, Any]) -> Optional[str]:
    """``None`` when the run may start, else the refusal reason."""
    if not state["ac_power"]:
        return "not on AC power"
    if not state["lid_open"]:
        return "lid is closed (or AppleClamshellState unreadable)"
    if not state["thermal_ok"]:
        return f"thermal guard not ok: {state['thermal_reasons']}"
    return None


# ----------------------------------------------------------------- slot locks
def acquire_slots(count: int, timeout: float, pool: int = spec.SLOT_POOL) -> List[Any]:
    """Hold ``count`` shared CPU slot locks (dev_screen's reader; never creates files)."""
    from research.apex_safety_20260926 import dev_screen

    return dev_screen.acquire_cpu_slots(spec.SLOT_LOCK_ROOT, int(count), float(timeout), pool=pool)


def release_slots(handles: Sequence[Any]) -> None:
    from research.apex_safety_20260926 import dev_screen

    dev_screen.release_cpu_slots(handles)


def design_rows(seeds: Sequence[int]) -> List[Dict[str, Any]]:
    """``dev_screen._design_rows`` (strict balanced rosters) plus each row's ``world_index``
    (the seed's position in ``seeds``, which drives the frozen/mixed slot rotation)."""
    from research.apex_safety_20260926 import dev_screen

    position = {int(seed): index for index, seed in enumerate(seeds)}
    return [
        {**row, "world_index": position[int(row["world_seed"])]}
        for row in dev_screen._design_rows(list(seeds))
    ]


def configure_torch(threads: int = 2) -> None:
    import torch

    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def die(message: str, code: int = 2) -> int:
    print(message, file=sys.stderr)
    return code
