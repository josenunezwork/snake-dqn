#!/usr/bin/env python3
"""FRP-v5-S world namespaces and the fail-closed disjointness preflight (FRP-v5-H's, extended).

Evaluation banks (the Phase R banks, one per training seed 40-47, and the F1 and F4 worlds) are
fresh SHA-prefix banks (``dev_screen.screen_seeds`` recipe) and must be disjoint from every
earlier bank. The check is FRP-v5-H's preflight (v8 census / strict / serving lanes, every
``*DOMAIN*`` / ``*_ID`` literal on every local branch and in this checkout, FRP-v2, FRP-v3 and
FRP-v4 recomputed analytically with their written exclusion files (FRP-v4's B4 subdomain and
smoke banks included), the frp3 strict lanes, LH-1, the frp3 census and serving lanes, E0's
``apex-train-smarter-e0-v1`` / ``-smoke-v1``, every artifact root's saved seeds, seeds 0..999)
plus what FRP-v5-H did not know (README D8):

* **FRP-v5-H, recomputed analytically** with its own functions: every evaluation bank (Phase R
  banks of seeds 30-37 with its amendment-A2 skip, plus the raw unskipped prefix, F1, F4), the
  first ``STREAM_PREFIX`` indices of every training, hazard and fidelity stream, its smoke banks,
  the five ``apex-frp-v5h-*`` domains' first 1000 seeds of every web purpose, and its written
  training-exclusion files (``namespaces`` and ``namespaces-r2``) when present (each sha-verified
  against its own namespace report; absent = recorded, the analytic sets still apply);
* FRP-v5-H's artifact root is scanned like every other root (only this study's own root is
  skipped).

Before anything is written the study's five domains must be registered in the campaign ledger
(entry ``training_bet_frp_v5s2``); ``--register-campaign`` is the loop owner's opt-in helper. The
build reads the ledger and holds one shared CPU slot after the AC / lid / thermal check (Mac only,
never on battery).

Training-world streams (``gate_world.WorldSeedStream``) skip every seed in the written training
exclusion file (prior banks plus every FRP-v5-S evaluation bank).

Usage::

    ./venv/bin/python -m research.frp_v5s2_20261009.namespaces --register-campaign
    ./venv/bin/python -m research.frp_v5s2_20261009.namespaces
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/namespaces/v1"
EXCLUSION_PREFIX = 1000
WEB_PURPOSES = ("watch", "play", "parity", "worlds")
_W = ("worlds",)
# Domains of studies not merged on this branch (rp-bank-long / veto-v9 / growth-ceiling /
# v8 strict web lanes), first 1000 seeds each (the rp-bank-long preflight's table plus the
# v9 soft-k sweep and the RunPod long-horizon / reference banks).
NEWER_DOMAINS: Dict[str, Sequence[str]] = {
    "apex-veto-v8-strict-dev-v1": _W,
    "apex-veto-v8-strict-final-v1": _W,
    "apex-veto-v8-strict-smoke-v1": _W,
    "apex-veto-v8-web-serving-v1": WEB_PURPOSES,
    "apex-veto-v8-web-serving-smoke-v1": WEB_PURPOSES,
    "apex-veto-v8-census-v1": _W,
    "apex-veto-v8-census-smoke-v1": _W,
    "apex-veto-v9-dev-v1": _W,
    "apex-veto-v9-dev-smoke-v1": _W,
    "apex-veto-v9-screen-v1": _W,
    "apex-veto-v9-screen-smoke-v1": _W,
    "apex-veto-v9-softk-dev-v1": _W,
    "apex-veto-v9-softk-dev-smoke-v1": _W,
    "apex-growth-ceiling-v1": _W,
    "apex-growth-ceiling-smoke-v1": _W,
    "apex-v8-reference-bank-20261003": _W,
    "apex-v8-long-horizon-20261003": _W,
    # LH-1 (lh1-screen branch, research/longh_screen/jobs.py): shared calibration banks.
    "apex-lh1-calibration-v1": _W,
    "apex-lh1-calibration-smoke-v1": _W,
    # LH-1's screen of frp3-s12 (lh1-screen branch, jobs.screen_domain("frp3-s12")).
    "apex-lh1-screen-frp3-s12-v1": _W,
    "apex-lh1-screen-frp3-s12-smoke-v1": _W,
    # frp3 death census (census-frp3 branch) and frp3 serving lanes (frp3-serving branch).
    "apex-frp3-census-v1": _W,
    "apex-frp3-census-smoke-v1": _W,
    "frp3-checkpoint-web-serving-v1": WEB_PURPOSES,
    "frp3-checkpoint-web-serving-smoke-v1": WEB_PURPOSES,
}
# frp3 strict lanes (sequential strict template recipe ``uint32_seed(domain, i)``).
FRP3_STRICT_DOMAINS = ("apex-frp3-strict-dev-v1", "apex-frp3-strict-final-v1")
FRP3_STRICT_PREFIX = 2000
CAMPAIGN_ENTRY = "training_bet_frp_v5s2"  # created when the ledger has neither entry below
COORDINATOR_ENTRY = "frp_v5s2"  # the coordinator's own progress entry (if present, it is used)
SLOT_TIMEOUT_SECONDS = 600.0
# A JSON key names seeds when it contains "seed" (the census lane's observed-seed rule; a
# superset of the rp-bank-long scan keys). Over-exclusion is the safe direction here.
SCAN_KEY_FRAGMENT = "seed"
SCAN_MAX_BYTES = 8 << 20
_LITERAL = re.compile(
    r"^\s*[A-Z0-9_]*(?:DOMAIN|_ID)[A-Z0-9_]*\s*=\s*\"([a-z0-9][a-z0-9./-]*-v\d+)\"", re.M
)
# Branch scan (LH-1's rule, widened to _ID names): any lower-case domain-like literal.
_BRANCH_LITERAL = re.compile(
    r"^\s*[A-Z0-9_]*(?:DOMAIN|_ID)[A-Z0-9_]*\s*=\s*\"([a-z0-9][a-z0-9./_-]*)\"", re.M
)


# ----------------------------------------------------------------- the FRP banks
def bank(domain: str, purpose: str, count: int) -> List[int]:
    """``dev_screen.screen_seeds(count, domain, purpose)`` (collision-checked)."""
    from research.apex_safety_20260926 import dev_screen

    return dev_screen.screen_seeds(int(count), domain, purpose)


def eval_bank(seed: int, worlds: Optional[int] = None) -> List[int]:
    """Training seed ``k``'s own Phase R world bank (32 worlds, each played in all 3 mixes): the
    ``dev_screen.screen_seeds`` recipe over raw indices 0, 1, ... minus the pre-declared
    pre-declared collision skips (``spec.EVAL_BANK_SKIPPED_INDICES``; none unless the preflight
    finds a collision and the README is amended)."""
    from research.apex_safety_20260926 import dev_screen

    count = spec.EVAL_WORLDS_PER_MIX if worlds is None else int(worlds)
    skip = set(spec.EVAL_BANK_SKIPPED_INDICES.get(int(seed), ()))
    indices = [i for i in range(count + len(skip)) if i not in skip][:count]
    seeds = [dev_screen.uint32_seed(spec.EVAL_DOMAIN, f"seed{int(seed)}", i) for i in indices]
    if len(set(seeds)) != len(seeds):
        raise ValueError("eval bank seed collision inside the namespace; stop, no repair")
    return seeds


def eval_banks() -> Dict[str, List[int]]:
    """Every FRP-v5-S evaluation bank (must be fresh and pairwise disjoint)."""
    banks: Dict[str, List[int]] = {}
    for seed in spec.SEEDS:
        banks[f"eval/seed{seed}"] = eval_bank(seed)
    banks["fidelity/f1"] = bank(spec.FIDELITY_DOMAIN, "f1", spec.F1_WORLDS_PER_MIX)
    banks["fidelity/f4"] = bank(spec.FIDELITY_DOMAIN, "f4", spec.F4_WORLDS)
    return banks


def stream_purposes() -> List[tuple]:
    """``(domain, purpose)`` of every training-like stream (reported only)."""
    purposes: List[tuple] = []
    for seed in spec.SEEDS:  # both arms of a seed share its stream
        template = spec.train_purpose(seed)
        purposes.extend(
            (spec.TRAIN_DOMAIN, template.format(actor_id=a)) for a in range(spec.NUM_ACTORS)
        )
    purposes.extend(
        (spec.HAZARD_DOMAIN, spec.hazard_purpose().format(actor_id=a))
        for a in range(spec.NUM_ACTORS)
    )
    purposes.extend(
        (spec.FIDELITY_DOMAIN, name)
        for name in (
            "f3",
            "f3s",
            "f4-unused",
            "f4s-unused",
            "f5",
            "f5-v8",
            "f6",
            *(f"f7/{arm}/actor0" for arm in spec.ARMS),
        )
    )
    return purposes


def stream_prefixes(prefix: int = spec.STREAM_PREFIX) -> Dict[str, List[int]]:
    """The first ``prefix`` raw indices of every training-like stream (reported only)."""
    from src.training.gate_world import uint32_seed

    out: Dict[str, List[int]] = {}
    for domain, purpose in stream_purposes():
        out[f"{domain}/{purpose}[0:{prefix}]"] = [
            uint32_seed(domain, purpose, i) for i in range(int(prefix))
        ]
    return out


# ----------------------------------------------------------------- earlier banks
def repo_domain_literals(root: Path = REPO / "research") -> List[str]:
    """Every ``*DOMAIN*`` / ``*_ID`` = "<name>-v<k>" literal under ``research/`` (not FRP's)."""
    found: set = set()
    for path in sorted(Path(root).rglob("*.py")):
        if spec.HERE in path.parents:
            continue
        found.update(_LITERAL.findall(path.read_text(encoding="utf-8", errors="replace")))
    return sorted(found - set(spec.FRP_DOMAINS))


def branch_domain_literals(repo: Path = REPO) -> List[str]:
    """``*DOMAIN*`` / ``*_ID`` literals under ``research/`` on every local branch (fail closed)."""
    import subprocess

    refs = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found: set = set()
    for ref in refs:
        done = subprocess.run(
            ["git", "-C", str(repo), "grep", "-h", "-E", "DOMAIN|_ID", ref, "--", "research"],
            capture_output=True,
            text=True,
        )
        if done.returncode not in (0, 1):  # 1 = no match
            raise RuntimeError(f"git grep failed on {ref}: {done.stderr.strip()}")
        found.update(_BRANCH_LITERAL.findall(done.stdout))
    if not found:
        raise RuntimeError("no domain literal found on any branch (git grep broken?)")
    return sorted(found - set(spec.FRP_DOMAINS))


def campaign_entry_name(ledger: Mapping[str, Any]) -> str:
    """The ledger key FRP-v5-S's namespaces live under: ``training_bet_frp_v5s2`` if present, else
    the coordinator's ``frp_v5s2`` if present, else ``training_bet_frp_v5s2`` (created)."""
    for name in (CAMPAIGN_ENTRY, COORDINATOR_ENTRY):
        if name in ledger:
            return name
    return CAMPAIGN_ENTRY


def campaign_fragment() -> Dict[str, Any]:
    """What the campaign ledger's FRP-v5-S entry must carry (its namespaces)."""
    return {
        "namespaces": {
            "recipe": "uint32 big-endian prefix of sha256('<domain>|<purpose>|<index>')",
            "domains": list(spec.FRP_DOMAINS),
            "excludes": "every earlier bank (namespaces.py): FRP-v5-H's preflight sets "
            "(FRP-v2/v3/v4 banks, streams and exclusion files, E0's domains, ...) plus FRP-v5-H's "
            "banks, streams, smoke banks, apex-frp-v5h-* domains and written exclusion files, plus "
            "FRP-v5-S's (superseded) banks, training / hazard / fidelity streams, smoke banks, "
            "apex-frp-v5s-* domains, written exclusion file and saved seeds",
        }
    }


def campaign_entry_skeleton() -> Dict[str, Any]:
    """The entry ``--register-campaign`` creates when the ledger has no FRP-v5-S entry."""
    return {
        "status": "REGISTERED_NAMESPACES_2026-10-07",
        "date": "2026-10-07",
        "decider": "research loop owner (user's standing authority, 2026-10-07)",
        "design": "FRP-v5-S2 (FRP-v5-S re-registered with fresh worlds, same rule; user decision "
        "2026-10-07): sight widening S (E0's six inputs, 67-D, zero-column warm start) "
        "vs dose-matched control C (FRP-v5-H arm C recipe) under the recorded horizon switch, "
        "60k updates, seeds 40-47 per arm, trained on the Mac; Phase R vs frp3-s12 + v8 with a "
        "champion reference cell (decision rule pre-registered in "
        "research/frp_v5s2_20261009/README.md; decision rule identical to FRP-v5-S's)",
        **campaign_fragment(),
    }


def campaign_registration(path: Path = spec.CAMPAIGN_PATH) -> Dict[str, Any]:
    """The ledger entry's registration of every FRP domain (read-only; raises if missing)."""
    ledger = common.read_json(path)
    name = campaign_entry_name(ledger)
    entry = ledger.get(name)
    if not isinstance(entry, Mapping):
        raise ValueError(
            f"{path} has no {name!r} entry; the loop owner runs "
            "'python -m research.frp_v5s2_20261009.namespaces --register-campaign' first"
        )
    text = json.dumps(entry)
    missing = [d for d in spec.FRP_DOMAINS if d not in text]
    if missing:
        raise ValueError(
            f"{path} entry {name!r} does not register {missing}; the loop owner adds "
            f"{json.dumps(campaign_fragment())} to it before this preflight"
        )
    return {
        "path": str(path),
        "sha256": common.sha256_file(path),
        "entry": name,
        "status": entry.get("status"),
        "domains_registered": list(spec.FRP_DOMAINS),
    }


def register_campaign(path: Path = spec.CAMPAIGN_PATH) -> Dict[str, Any]:
    """The loop owner's opt-in step: register FRP-v5-S's namespaces in the campaign ledger.

    Adds only the ``namespaces`` key to the ledger's FRP-v3 entry (:func:`campaign_entry_name`:
    ``training_bet_frp_v5s2``, else the coordinator's ``frp_v5s2``; refuses if it already has a
    different one), and creates ``training_bet_frp_v5s2`` (:func:`campaign_entry_skeleton`) only
    when the ledger has neither.
    Every other entry and the ledger's formatting (2-space indent, key order, trailing newline
    or not) are kept, the file is replaced atomically, and the edit is refused if the file
    changed while it was being made. A ledger that already registers every domain is left
    untouched.
    """
    import hashlib
    import os
    import tempfile

    path = Path(path)
    raw = path.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    ledger = json.loads(raw.decode("utf-8"))
    name = campaign_entry_name(ledger)
    entry = ledger.get(name)
    fragment = campaign_fragment()
    if entry is None and name not in ledger:
        ledger[name] = campaign_entry_skeleton()
    elif not isinstance(entry, dict):
        raise ValueError(f"{path} entry {name!r} is not an object")
    elif "namespaces" in entry:
        if entry["namespaces"] != fragment["namespaces"]:
            raise ValueError(f"{name}.namespaces exists and differs; edit it by hand")
        return {"changed": False, **campaign_registration(path)}
    else:
        entry["namespaces"] = fragment["namespaces"]
    text = json.dumps(ledger, indent=2) + ("\n" if raw.endswith(b"\n") else "")
    descriptor, temporary = tempfile.mkstemp(prefix=".campaign-", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            raise RuntimeError(f"{path} changed during the edit; nothing was written")
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return {"changed": True, "sha256_before": before, **campaign_registration(path)}


def domain_prefixes(table: Mapping[str, Sequence[str]]) -> Dict[str, List[int]]:
    from src.training.gate_world import uint32_seed

    return {
        f"{domain}/{purpose}[0:{EXCLUSION_PREFIX}]": [
            uint32_seed(domain, purpose, i) for i in range(EXCLUSION_PREFIX)
        ]
        for domain, purposes in sorted(table.items())
        for purpose in purposes
    }


def _collect(value: Any, out: set, under: bool = False) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _collect(item, out, under or SCAN_KEY_FRAGMENT in str(key))
    elif isinstance(value, list):
        for item in value:
            _collect(item, out, under)
    elif under and isinstance(value, int) and not isinstance(value, bool):
        out.add(int(value))


_KEY = rb'"[^"\\]*seed[^"\\]*"'
_SCALAR = re.compile(_KEY + rb"\s*:\s*(\d+)")
_LIST = re.compile(_KEY + rb"\s*:\s*\[([0-9,\s]*)\]")
_OPEN_LIST = re.compile(_KEY + rb"\s*:\s*\[([0-9,\s]*)\Z")  # a list cut off at EOF
_CHUNK = 64 << 20
_OVERLAP = 1 << 16


def scan_large_json(path: Path) -> set:
    """Seeds of an oversized JSON file by a streaming regex (no full parse).

    Matches ``"<key containing seed>": <int>`` and ``"<key containing seed>": [<ints>]``
    (flat int lists, also one cut off at the end of a truncated file, whose last number may
    be partial: over-exclusion is the safe direction); chunks overlap by 64 KiB so a match
    is never split.
    Nested lists under a seed key are not reached (the parsed scan has the same rule only
    for small files), so this is a superset-leaning best effort, reported as such.
    """
    found: set = set()
    with Path(path).open("rb") as stream:
        tail = b""
        while True:
            block = stream.read(_CHUNK)
            if not block:
                break
            data = tail + block
            for match in _SCALAR.finditer(data):
                found.add(int(match.group(1)))
            for match in _LIST.finditer(data):
                found.update(int(v) for v in re.findall(rb"\d+", match.group(1)))
            tail = data[-_OVERLAP:]
    for match in _OPEN_LIST.finditer(tail):  # truncated file: keep what the list has
        found.update(int(v) for v in re.findall(rb"\d+", match.group(1)))
    return found


def scan_artifacts(
    root: Path = spec.ARTIFACTS, skip: Iterable[Path] = (spec.ARTIFACT_ROOT,)
) -> Dict[str, Any]:
    """Saved seeds of every JSON file under every artifact root but ``skip``.

    Files <= 8 MiB are parsed; larger ones, and files that do not parse (truncated or
    otherwise invalid JSON), are scanned with :func:`scan_large_json` (listed under
    ``regex_fallback``); only a file that cannot be read at all is skipped (and reported).
    """
    skip_resolved = [Path(p).resolve() for p in skip]
    out: Dict[str, Any] = {}
    for base in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        if any(base.resolve() == s or s in base.resolve().parents for s in skip_resolved):
            continue
        seeds: set = set()
        files = 0
        large = 0
        fallback: List[str] = []
        skipped: List[str] = []
        for path in sorted(base.rglob("*.json")):
            resolved = path.resolve()
            if any(resolved.is_relative_to(s) for s in skip_resolved):
                continue
            try:
                if path.stat().st_size > SCAN_MAX_BYTES:
                    seeds |= scan_large_json(path)
                    large += 1
                    files += 1
                    continue
                raw = path.read_bytes()
            except OSError:
                skipped.append(f"unreadable: {path}")
                continue
            files += 1
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                seeds |= scan_large_json(path)
                fallback.append(str(path))
                continue
            _collect(data, seeds)
        out[base.name] = {
            "files": files,
            "large_files_regex_scanned": large,
            "regex_fallback": fallback,
            "seeds": sorted(seeds),
            "skipped": skipped,
        }
    return out


def frp_v2_exclusions(
    v2_dir: Path = spec.FRP_V2_NAMESPACE_DIR,
) -> Dict[str, List[int]]:
    """FRP-v2's banks, streams, smoke banks and written exclusion file (read-only; fail closed).

    FRP-v2's real purposes (``seed<k>``, ``f1``, ``actor<i>`` ...) are not in the web-purpose
    prefixes the literal scan reaches, so its banks are recomputed analytically here with its own
    functions, plus the exclusion file it wrote (sha256 verified against its namespace report):
    the union of every bank known to FRP-v2 when it ran. A missing file raises (no silent
    skip).
    """
    from research.frp_v2_20261004 import namespaces as v2ns
    from research.frp_v2_20261004 import spec as v2spec

    sets: Dict[str, List[int]] = {}
    for name, seeds in v2ns.eval_banks().items():
        sets[f"frp-v2 bank {name}"] = [int(v) for v in seeds]
    for name, seeds in v2ns.stream_prefixes().items():
        sets[f"frp-v2 stream {name}"] = [int(v) for v in seeds]
    for phase in ("1", "2", "ext"):
        for seed in (0, 1):
            purpose = f"phase{phase}/seed{seed}"
            sets[f"frp-v2 smoke {purpose}"] = bank(v2spec.SMOKE_DOMAIN, purpose, 2)
    report = common.read_json(Path(v2_dir) / v2spec.NAMESPACE_REPORT_NAME)
    exclusions = Path(v2_dir) / v2spec.EXCLUSIONS_NAME
    recorded = report["training_exclusions"]["sha256"]
    if common.sha256_file(exclusions) != recorded:
        raise ValueError(f"{exclusions} does not hash to FRP-v2's namespace report")
    values = json.loads(exclusions.read_text(encoding="utf-8"))
    sets["frp-v2 training exclusion file"] = [int(v) for v in values]
    return sets


def frp_v3_exclusions(
    v3_dir: Path = spec.FRP_V3_NAMESPACE_DIR,
) -> Dict[str, List[int]]:
    """FRP-v3's banks, streams, smoke banks and written exclusion file (read-only; fail closed),
    recomputed with FRP-v3's own functions (like :func:`frp_v2_exclusions`)."""
    from research.frp_v3_20261005 import evaluate as v3eval
    from research.frp_v3_20261005 import namespaces as v3ns
    from research.frp_v3_20261005 import spec as v3spec

    sets: Dict[str, List[int]] = {}
    for name, seeds in v3ns.eval_banks().items():
        sets[f"frp-v3 bank {name}"] = [int(v) for v in seeds]
    for name, seeds in v3ns.stream_prefixes().items():
        sets[f"frp-v3 stream {name}"] = [int(v) for v in seeds]
    for seed in v3eval.SMOKE_SEEDS:
        sets[f"frp-v3 smoke R/seed{seed}"] = bank(
            v3spec.SMOKE_DOMAIN, f"R/seed{int(seed)}", v3eval.SMOKE_WORLDS_PER_MIX
        )
    report = common.read_json(Path(v3_dir) / v3spec.NAMESPACE_REPORT_NAME)
    exclusions = Path(v3_dir) / v3spec.EXCLUSIONS_NAME
    recorded = report["training_exclusions"]["sha256"]
    if common.sha256_file(exclusions) != recorded:
        raise ValueError(f"{exclusions} does not hash to FRP-v3's namespace report")
    values = json.loads(exclusions.read_text(encoding="utf-8"))
    sets["frp-v3 training exclusion file"] = [int(v) for v in values]
    return sets


def frp3_strict_exclusions(prefix: int = FRP3_STRICT_PREFIX) -> Dict[str, List[int]]:
    """The frp3 strict lanes' first ``prefix`` worlds (the strict template's recipe)."""
    from research.sequential_strict_template.sequential_runner import seed_bank

    return {
        f"{domain}[0:{prefix}] (frp3 strict, template recipe)": seed_bank(domain, prefix)
        for domain in FRP3_STRICT_DOMAINS
    }


def frp_v4_exclusions(v4_dir: Path = spec.FRP_V4_NAMESPACE_DIR) -> Dict[str, Any]:
    """FRP-v4's banks and streams recomputed with its own functions, its domains' web-purpose
    prefixes, and its written exclusion file when present (sha-verified; fail closed if it
    exists but does not hash to FRP-v4's report). Returns ``{"sets", "exclusion_file"}``."""
    from research.frp_v4_20261007 import namespaces as v4ns
    from research.frp_v4_20261007 import spec as v4spec

    sets: Dict[str, List[int]] = {}
    for name, seeds in v4ns.eval_banks().items():
        sets[f"frp-v4 bank {name}"] = [int(v) for v in seeds]
    for name, seeds in v4ns.stream_prefixes().items():
        sets[f"frp-v4 stream {name}"] = [int(v) for v in seeds]
    from research.frp_v4_20261007 import evaluate as v4eval

    for seed in v4eval.SMOKE_SEEDS:
        sets[f"frp-v4 smoke R/seed{seed}"] = bank(
            v4spec.SMOKE_DOMAIN, f"R/seed{int(seed)}", v4eval.SMOKE_WORLDS_PER_MIX
        )
    for name, seeds in domain_prefixes(
        {domain: WEB_PURPOSES for domain in v4spec.FRP_DOMAINS}
    ).items():
        sets[f"frp-v4 domain {name}"] = seeds
    exclusions = Path(v4_dir) / v4spec.EXCLUSIONS_NAME
    report_path = Path(v4_dir) / v4spec.NAMESPACE_REPORT_NAME
    record: Dict[str, Any] = {"path": str(exclusions), "present": exclusions.is_file()}
    if exclusions.is_file():
        report = common.read_json(report_path)
        recorded = report["training_exclusions"]["sha256"]
        if common.sha256_file(exclusions) != recorded:
            raise ValueError(f"{exclusions} does not hash to FRP-v4's namespace report")
        values = json.loads(exclusions.read_text(encoding="utf-8"))
        sets["frp-v4 training exclusion file"] = [int(v) for v in values]
        record["sha256"] = recorded
        record["count"] = len(values)
    return {"sets": sets, "exclusion_file": record}


def frp_v5h_exclusions(
    namespace_dirs: Sequence[Path] = spec.FRP_V5H_NAMESPACE_DIRS,
) -> Dict[str, Any]:
    """FRP-v5-H's banks, streams, smoke banks and domains recomputed with its own functions, and
    its written exclusion files when present (each sha-verified against the namespace report in
    the same directory; fail closed if one exists but does not hash). Returns ``{"sets",
    "exclusion_files"}``."""
    from research.apex_safety_20260926 import dev_screen
    from research.frp_v5h_20261008 import evaluate as v5heval
    from research.frp_v5h_20261008 import namespaces as v5hns
    from research.frp_v5h_20261008 import spec as v5hspec

    sets: Dict[str, List[int]] = {}
    for name, seeds in v5hns.eval_banks().items():
        sets[f"frp-v5h bank {name}"] = [int(v) for v in seeds]
    for seed in v5hspec.SEEDS:  # the raw prefix too (A2's skipped index included)
        skip = len(v5hspec.EVAL_BANK_SKIPPED_INDICES.get(int(seed), ()))
        sets[f"frp-v5h raw bank eval/seed{seed}"] = dev_screen.screen_seeds(
            v5hspec.EVAL_WORLDS_PER_MIX + skip, v5hspec.EVAL_DOMAIN, f"seed{int(seed)}"
        )
    for name, seeds in v5hns.stream_prefixes().items():
        sets[f"frp-v5h stream {name}"] = [int(v) for v in seeds]
    for seed in v5heval.SMOKE_SEEDS:
        sets[f"frp-v5h smoke R/seed{seed}"] = bank(
            v5hspec.SMOKE_DOMAIN, f"R/seed{int(seed)}", v5heval.SMOKE_WORLDS_PER_MIX
        )
    if tuple(v5hspec.FRP_DOMAINS) != tuple(spec.FRP_V5H_DOMAINS):
        raise ValueError("FRP-v5-H's domains differ from the ones this study pins")
    for name, seeds in domain_prefixes(
        {domain: WEB_PURPOSES for domain in spec.FRP_V5H_DOMAINS}
    ).items():
        sets[f"frp-v5h domain {name}"] = seeds
    records = []
    for directory in namespace_dirs:
        exclusions = Path(directory) / v5hspec.EXCLUSIONS_NAME
        report_path = Path(directory) / v5hspec.NAMESPACE_REPORT_NAME
        record: Dict[str, Any] = {"path": str(exclusions), "present": exclusions.is_file()}
        if exclusions.is_file():
            report = common.read_json(report_path)
            recorded = report["training_exclusions"]["sha256"]
            if common.sha256_file(exclusions) != recorded:
                raise ValueError(f"{exclusions} does not hash to FRP-v5-H's namespace report")
            values = json.loads(exclusions.read_text(encoding="utf-8"))
            sets[f"frp-v5h training exclusion file {Path(directory).name}"] = [
                int(v) for v in values
            ]
            record["sha256"] = recorded
            record["count"] = len(values)
        records.append(record)
    return {"sets": sets, "exclusion_files": records}


def frp_v5s_exclusions(
    namespace_dir: Path = spec.FRP_V5S_NAMESPACE_DIR,
    root: Path = spec.FRP_V5S_ROOT,
) -> Dict[str, Any]:
    """Everything FRP-v5-S (superseded; fidelity NOT_PASSED) defined or played, recomputed with its
    own functions: its evaluation banks (Phase R seeds 40-47, F1, F4), the first
    ``STREAM_PREFIX`` indices of every training, **hazard** and fidelity stream, its smoke banks,
    its five domains' web-purpose prefixes, and its written training-exclusion file (required;
    sha-verified against its namespace report). Fail closed if FRP-v5-S's hazard check played
    more worlds per actor than the recomputed stream prefix can hold. (Its artifact root is also
    scanned by :func:`scan_artifacts` like every other root.) Returns ``{"sets",
    "exclusion_file", "hazard_episodes"}``."""
    from research.frp_v5s_20261009 import evaluate as v5seval
    from research.frp_v5s_20261009 import namespaces as v5sns
    from research.frp_v5s_20261009 import spec as v5sspec

    if v5sspec.STUDY_ID != spec.FRP_V5S_STUDY_ID:
        raise ValueError("research/frp_v5s_20261009 is not FRP-v5-S's package")
    if tuple(v5sspec.FRP_DOMAINS) != tuple(spec.FRP_V5S_DOMAINS):
        raise ValueError("FRP-v5-S's domains differ from the ones this study pins")
    if set(spec.FRP_DOMAINS) & set(v5sspec.FRP_DOMAINS):
        raise ValueError("this study reuses an FRP-v5-S domain")
    sets: Dict[str, List[int]] = {}
    for name, seeds in v5sns.eval_banks().items():
        sets[f"frp-v5s bank {name}"] = [int(v) for v in seeds]
    for name, seeds in v5sns.stream_prefixes().items():
        sets[f"frp-v5s stream {name}"] = [int(v) for v in seeds]
    for seed in v5seval.SMOKE_SEEDS:
        sets[f"frp-v5s smoke R/seed{seed}"] = bank(
            v5sspec.SMOKE_DOMAIN, f"R/seed{int(seed)}", v5seval.SMOKE_WORLDS_PER_MIX
        )
    for name, seeds in domain_prefixes(
        {domain: WEB_PURPOSES for domain in spec.FRP_V5S_DOMAINS}
    ).items():
        sets[f"frp-v5s domain {name}"] = seeds
    exclusions = Path(namespace_dir) / v5sspec.EXCLUSIONS_NAME
    report = common.read_json(Path(namespace_dir) / v5sspec.NAMESPACE_REPORT_NAME)
    recorded = report["training_exclusions"]["sha256"]
    if common.sha256_file(exclusions) != recorded:
        raise ValueError(f"{exclusions} does not hash to FRP-v5-S's namespace report")
    values = json.loads(exclusions.read_text(encoding="utf-8"))
    sets["frp-v5s training exclusion file"] = [int(v) for v in values]
    excluded = set(int(v) for v in values)
    # FRP-v5-S's hazard check ran (46 deaths / 300k frames): its result must be there (fail
    # closed). Its other fidelity streams played a handful of worlds each, far inside the
    # recomputed prefix, and are also covered by the artifact scan of its root.
    from src.training.gate_world import uint32_seed

    hazard = Path(root) / "fidelity" / "hazard" / "result.json"
    if not hazard.is_file():
        raise FileNotFoundError(f"FRP-v5-S's hazard result {hazard} is missing")
    result = common.read_json(hazard)
    rows = result.get("per_actor") or []
    if len(rows) != v5sspec.NUM_ACTORS:
        raise ValueError(f"{hazard} has {len(rows)} actors, not {v5sspec.NUM_ACTORS}")
    episodes: Dict[str, int] = {}
    for row in rows:
        actor = int(row["actor_id"])
        played = sum(int(v) for v in row["by_mix"]["episodes"].values())
        purpose = v5sspec.hazard_purpose().format(actor_id=actor)
        usable = sum(
            1
            for i in range(v5sspec.STREAM_PREFIX)
            if uint32_seed(v5sspec.HAZARD_DOMAIN, purpose, i) not in excluded
        )
        # +1: an episode cut by the frame budget still drew its world
        if played + 1 > usable:
            raise ValueError(
                f"FRP-v5-S hazard actor {actor} played {played} worlds; the recomputed "
                f"prefix holds only {usable} usable seeds"
            )
        episodes[purpose] = played
    return {
        "sets": sets,
        "exclusion_file": {"path": str(exclusions), "sha256": recorded, "count": len(values)},
        "hazard_episodes": episodes,
    }


def prior_exclusions(scan_root: Path = spec.ARTIFACTS) -> Dict[str, Any]:
    """Every earlier bank we can enumerate: ``{"sets": name -> seeds, "scan": stats}``."""
    from research.apex_veto_v8_serving_20261003 import serving_run as v8serve
    from research.apex_veto_v8_strict_20261003 import spec as v8spec
    from research.death_census_v8_20261003 import census

    sets: Dict[str, List[int]] = dict(v8spec.excluded_seeds())
    for domain in v8spec.NAMESPACES.values():
        sets[f"{domain}/worlds[0:{v8spec.EXCLUSION_PREFIX}] (v8 strict bank)"] = bank(
            domain, "worlds", v8spec.EXCLUSION_PREFIX
        )
    sets.update(v8serve.v8_strict_observed_seeds())
    sets.update(census.extra_exclusions("__frp_v5s2__"))
    sets.update(frp_v2_exclusions())
    sets.update(frp_v3_exclusions())
    v4 = frp_v4_exclusions()
    sets.update(v4["sets"])
    v5h = frp_v5h_exclusions()
    sets.update(v5h["sets"])
    v5s = frp_v5s_exclusions()
    sets.update(v5s["sets"])
    sets.update(frp3_strict_exclusions())
    literals = sorted(set(repo_domain_literals()) | set(branch_domain_literals()))
    table: Dict[str, Sequence[str]] = {name: WEB_PURPOSES for name in literals}
    for name, purposes in NEWER_DOMAINS.items():
        table[name] = tuple(dict.fromkeys([*table.get(name, ()), *purposes]))
    for name in (*spec.E0_DOMAINS, *spec.FRP_V5H_DOMAINS, *spec.FRP_V5S_DOMAINS):
        table[name] = tuple(dict.fromkeys([*table.get(name, ()), *WEB_PURPOSES]))
    sets.update(domain_prefixes(table))
    scanned = scan_artifacts(scan_root)
    for name, row in scanned.items():
        sets[f"saved:{name}"] = row["seeds"]
    sets["small-integer-seeds-0-999"] = list(range(1000))
    return {
        "sets": sets,
        "frp_v4_exclusion_file": v4["exclusion_file"],
        "frp_v5h_exclusion_files": v5h["exclusion_files"],
        "frp_v5s_exclusion_file": v5s["exclusion_file"],
        "frp_v5s_hazard_episodes": v5s["hazard_episodes"],
        "repo_domain_literals": literals,
        "scan": {
            name: {
                "files": row["files"],
                "large_files_regex_scanned": row["large_files_regex_scanned"],
                "regex_fallback": row.get("regex_fallback", []),
                "seeds": len(row["seeds"]),
                "skipped": row["skipped"],
            }
            for name, row in scanned.items()
        },
    }


def disjointness(
    banks: Mapping[str, Sequence[int]],
    excluded: Mapping[str, Sequence[int]],
    census_check: Optional[Any] = None,
) -> Dict[str, Any]:
    """Each bank vs every exclusion set, vs each other, and (optional) the census check."""
    union: set = set()
    for values in excluded.values():
        union |= set(int(v) for v in values)
    report: Dict[str, Any] = {"banks": {}, "cross_bank_overlap": {}}
    names = list(banks)
    for name in names:
        seeds = [int(s) for s in banks[name]]
        hits = {
            label: sorted(set(seeds) & set(int(v) for v in values))
            for label, values in excluded.items()
        }
        row: Dict[str, Any] = {
            "count": len(seeds),
            "distinct": len(set(seeds)),
            "overlaps": {k: v for k, v in hits.items() if v},
        }
        if census_check is not None:
            census = census_check(seeds, name)
            row["census_disjoint"] = bool(census.get("disjoint"))
        report["banks"][name] = row
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = sorted(set(banks[a]) & set(banks[b]))
            if overlap:
                report["cross_bank_overlap"][f"{a}|{b}"] = overlap
    report["excluded_seed_total"] = len(union)
    report["exclusion_sets_checked"] = len(excluded)
    report["disjoint"] = bool(
        all(
            not row["overlaps"]
            and row["count"] == row["distinct"]
            and row.get("census_disjoint", True)
            for row in report["banks"].values()
        )
        and not report["cross_bank_overlap"]
    )
    return report


def stream_report(streams: Mapping[str, Sequence[int]], training_exclusions: set) -> Dict[str, Any]:
    """How many raw stream indices the actors will skip (reported, never a failure)."""
    return {
        name: {
            "checked": len(values),
            "skipped": sum(1 for v in values if v in training_exclusions),
        }
        for name, values in streams.items()
    }


def build(
    out_dir: Path,
    scan_root: Path = spec.ARTIFACTS,
    campaign: Path = spec.CAMPAIGN_PATH,
    power: Optional[Mapping[str, Any]] = None,
) -> int:
    """Write the namespace report and the training exclusion file (create-only)."""
    from research.death_census_v8_20261003 import census

    out_dir = Path(out_dir)
    if out_dir.exists():
        return common.die(f"refusing: {out_dir} already exists (create-only)")
    try:
        registration = campaign_registration(campaign)
    except (OSError, ValueError) as exc:
        return common.die(f"refusing: {exc}")
    started = time.monotonic()
    prior = prior_exclusions(scan_root)
    banks = eval_banks()
    report = disjointness(
        banks, prior["sets"], census_check=lambda seeds, name: census.disjointness(seeds, name)
    )
    exclusions = set()
    for values in prior["sets"].values():
        exclusions |= set(int(v) for v in values)
    for values in banks.values():
        exclusions |= set(int(v) for v in values)
    streams = stream_report(stream_prefixes(), exclusions)
    out_dir.mkdir(parents=True)
    exclusions_path = out_dir / spec.EXCLUSIONS_NAME
    with exclusions_path.open("x", encoding="utf-8") as stream:
        json.dump(sorted(exclusions), stream)
    document = {
        "schema": SCHEMA,
        "authority": spec.AUTHORITY,
        "created_utc": common.utc_now(),
        "git": common.git_state(),
        "package": common.package_hashes(),
        "recipe": "uint32 big-endian prefix of sha256('<domain>|<purpose>|<index>')",
        "domains": list(spec.FRP_DOMAINS),
        "banks": {name: list(values) for name, values in banks.items()},
        "disjointness": report,
        "campaign_registration": registration,
        "repo_domain_literals": prior["repo_domain_literals"],
        "newer_domains": {k: list(v) for k, v in NEWER_DOMAINS.items()},
        "e0_domains": list(spec.E0_DOMAINS),
        "frp_v4_exclusion_file": prior["frp_v4_exclusion_file"],
        "frp_v5h_domains": list(spec.FRP_V5H_DOMAINS),
        "frp_v5h_exclusion_files": prior["frp_v5h_exclusion_files"],
        "frp_v5s_domains": list(spec.FRP_V5S_DOMAINS),
        "frp_v5s_exclusion_file": prior["frp_v5s_exclusion_file"],
        "frp_v5s_hazard_episodes": prior["frp_v5s_hazard_episodes"],
        "artifact_scan": prior["scan"],
        "training_exclusions": {
            "path": str(exclusions_path),
            "sha256": common.sha256_file(exclusions_path),
            "count": len(exclusions),
            "rule": "prior banks union every FRP evaluation bank; gate-world streams skip them",
        },
        "training_streams": streams,
        "seconds": time.monotonic() - started,
        "power": dict(power or {}),
    }
    common.write_new_json(out_dir / spec.NAMESPACE_REPORT_NAME, document)
    print(
        json.dumps(
            {
                "disjoint": report["disjoint"],
                "excluded_seed_total": report["excluded_seed_total"],
                "training_exclusions_sha256": document["training_exclusions"]["sha256"],
                "report": str(out_dir / spec.NAMESPACE_REPORT_NAME),
            }
        )
    )
    return 0 if report["disjoint"] else 1


def load_namespace_report(out_dir: Path = spec.NAMESPACE_DIR) -> Dict[str, Any]:
    """The written report, re-verified: disjoint, and the exclusion file still hashes."""
    report = common.read_json(Path(out_dir) / spec.NAMESPACE_REPORT_NAME)
    if not report["disjointness"]["disjoint"]:
        raise ValueError("the namespace report is not disjoint; no FRP run may use it")
    meta = report["training_exclusions"]
    if common.sha256_file(meta["path"]) != meta["sha256"]:
        raise ValueError("training exclusion file changed after the namespace report")
    for name, values in eval_banks().items():
        if report["banks"].get(name) != values:
            raise ValueError(f"bank {name} differs from the reported namespace")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=spec.NAMESPACE_DIR)
    parser.add_argument("--scan-root", type=Path, default=spec.ARTIFACTS)
    parser.add_argument("--campaign", type=Path, default=spec.CAMPAIGN_PATH)
    parser.add_argument(
        "--print-campaign-fragment",
        action="store_true",
        help="print what the ledger entry must carry and exit (no side effects)",
    )
    parser.add_argument(
        "--register-campaign",
        action="store_true",
        help="loop owner only (memo step 1): add the fragment to the ledger entry and exit",
    )
    args = parser.parse_args(argv)
    if args.print_campaign_fragment:
        try:
            name = campaign_entry_name(common.read_json(args.campaign))
        except (OSError, ValueError):
            name = CAMPAIGN_ENTRY
        print(json.dumps({name: campaign_fragment()}, indent=1))
        return 0
    if args.register_campaign:
        try:
            print(json.dumps(register_campaign(args.campaign)))
        except (OSError, ValueError, RuntimeError) as exc:
            return common.die(f"refusing: {exc}")
        return 0
    if common.podenv.on_cloud():
        return common.die("refusing: the namespace preflight runs on the Mac (local branches)")
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        return common.die(f"refusing: {refusal} (Mac compute never runs on battery)")
    slots = common.acquire_slots(1, SLOT_TIMEOUT_SECONDS)
    try:
        return build(
            args.out_dir,
            args.scan_root,
            args.campaign,
            power={"guard_at_start": state},
        )
    finally:
        common.release_slots(slots)


if __name__ == "__main__":
    raise SystemExit(main())
