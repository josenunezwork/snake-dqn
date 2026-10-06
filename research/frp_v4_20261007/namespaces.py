#!/usr/bin/env python3
"""FRP-v4 world namespaces and the fail-closed disjointness preflight (FRP-v3's, extended).

Evaluation banks (the Phase R banks, one per training seed, and the F1 and F4 worlds) are fresh
SHA-prefix banks (``dev_screen.screen_seeds`` recipe) and must be disjoint from every earlier
bank, FRP-v2's, FRP-v3's and LH-1's included, and the frp3 strict, serving and census lanes.
The check reuses FRP-v2's preflight pattern and the
existing preflights, and adds what they do not know:

* the v8 death census's ``disjointness`` (v8 serving lane seed report, v8 strict package
  exclusions, v7/v5/v2 serving lanes, trap-horizon and web-serving domains);
* the v8 strict package's ``excluded_seeds`` (earlier domains, challenger namespaces, strict
  pilot observed seeds, 0..999, saved v7/v8 seeds) and its banks / observed seeds;
* the first 1000 seeds (``worlds`` and the web purposes) of every ``*DOMAIN*`` / ``*_ID``
  string literal under ``research/`` in this checkout **and on every local branch** (``git
  grep`` over ``refs/heads``, so an unmerged study is covered whatever the run order), plus
  :data:`NEWER_DOMAINS` (domains of studies not merged on this branch, including LH-1's
  calibration domains);
* **FRP-v2, recomputed analytically** (its web-purpose prefixes are not its real purposes): every
  evaluation bank (Phase 1, Phase 2, extension, F1, F4), the first :data:`spec.STREAM_PREFIX`
  indices of every training / hazard / fidelity stream, its smoke banks, and its written training
  exclusion file (sha-verified against its namespace report);
* every integer saved under a seed key in every JSON file of every artifact root (the
  rp-bank-long scan, extended to all roots), except this study's own root; files over 8 MiB
  and files that do not parse (e.g. truncated) are scanned by a regex instead of skipped;
* **FRP-v3, recomputed analytically** the same way (its evaluation banks, training / hazard /
  fidelity stream prefixes, Phase R smoke banks) plus its written training exclusion file
  (sha-verified against its namespace report);
* the frp3 strict lanes (``apex-frp3-strict-dev-v1`` / ``-final-v1``, the strict template's
  recipe, first 2000) and the frp3 death census / serving domains (:data:`NEWER_DOMAINS`);
* the banks against each other.

On the Mac the preflight is the only FRP-v4 step that runs locally for minutes (it must read the
local branches and artifacts). The Mac is off AC power: ``--battery-approval "<user's chat
approval, with its date>"`` lets it start on battery (lid and thermal still checked); the note
is recorded in the report.

Before anything is written the study's five domains must be registered in the campaign ledger
(``spec.CAMPAIGN_PATH``, entry ``training_bet_frp_v4``), so disjointness rests on registration
rather than on run order; ``--print-campaign-fragment`` prints the entry's ``namespaces``
fragment; ``--register-campaign`` is the loop owner's opt-in helper that adds it (creating the
entry when the ledger has none; only that key, formatting kept, atomic, refused if the ledger
changes meanwhile). The build itself only reads the ledger and holds one shared CPU slot after
the AC / lid / thermal check.

Training-world streams (``gate_world.WorldSeedStream``) skip every seed in the written training
exclusion file (prior banks plus every FRP-v3 evaluation bank), so a training world can never be
an evaluation world; their first :data:`spec.STREAM_PREFIX` indices are reported (overlaps there
are skipped, not failures).

Usage::

    ./venv/bin/python -m research.frp_v4_20261007.namespaces --out-dir \\
        /Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v3-20261005/namespaces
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

from research.frp_v4_20261007 import common, spec  # noqa: E402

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
CAMPAIGN_ENTRY = "training_bet_frp_v4"  # created when the ledger has neither entry below
COORDINATOR_ENTRY = "frp_v4"  # the coordinator's own progress entry (if present, it is used)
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
    """Training seed ``k``'s own Phase R world bank (32 worlds, each played in all 3 mixes)."""
    return bank(
        spec.EVAL_DOMAIN,
        f"seed{int(seed)}",
        spec.EVAL_WORLDS_PER_MIX if worlds is None else worlds,
    )


def eval_banks() -> Dict[str, List[int]]:
    """Every FRP-v3 evaluation bank (must be fresh and pairwise disjoint)."""
    banks: Dict[str, List[int]] = {}
    for seed in spec.SEEDS:
        banks[f"eval/seed{seed}"] = eval_bank(seed)
    banks["fidelity/f1"] = bank(spec.FIDELITY_DOMAIN, "f1", spec.F1_WORLDS_PER_MIX)
    banks["fidelity/f4"] = bank(spec.FIDELITY_DOMAIN, "f4", spec.F4_WORLDS)
    return banks


def stream_purposes() -> List[tuple]:
    """``(domain, purpose)`` of every training-like stream (reported only)."""
    purposes: List[tuple] = []
    for arm in spec.ARMS:
        for seed in spec.SEEDS:
            template = spec.train_purpose(seed, arm)
            purposes.extend(
                (spec.TRAIN_DOMAIN, template.format(actor_id=a)) for a in range(spec.NUM_ACTORS)
            )
    purposes.extend(
        (spec.HAZARD_DOMAIN, spec.hazard_purpose().format(actor_id=a))
        for a in range(spec.NUM_ACTORS)
    )
    purposes.extend(
        (spec.FIDELITY_DOMAIN, name)
        for name in ("f3", "f4-unused", "f5", "f5-v8", "f6", "b4cap/actor0")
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
    """The ledger key FRP-v4's namespaces live under: ``training_bet_frp_v4`` if the ledger has
    it, else the coordinator's own ``frp_v4`` entry if it has that (so the ledger does not end
    up with two FRP-v4 records), else ``training_bet_frp_v4`` (created)."""
    for name in (CAMPAIGN_ENTRY, COORDINATOR_ENTRY):
        if name in ledger:
            return name
    return CAMPAIGN_ENTRY


def campaign_fragment() -> Dict[str, Any]:
    """What the campaign ledger's FRP-v3 entry must carry (its namespaces)."""
    return {
        "namespaces": {
            "recipe": "uint32 big-endian prefix of sha256('<domain>|<purpose>|<index>')",
            "domains": list(spec.FRP_DOMAINS),
            "excludes": "every earlier bank (namespaces.py), incl. FRP-v2's and FRP-v3's banks "
            "and streams, LH-1's calibration domains, the frp3 strict / serving lanes and "
            "apex-frp3-census-v1 / apex-frp3-census-smoke-v1",
        }
    }


def campaign_entry_skeleton() -> Dict[str, Any]:
    """The entry ``--register-campaign`` creates when the ledger has no FRP-v4 entry."""
    return {
        "status": "REGISTERED_NAMESPACES_2026-10-07",
        "date": "2026-10-07",
        "decider": "user decision 2026-10-06 (FRP-v4 approved with arms R4 and B4)",
        "design": "FRP-v4: second fine-tune round of FRP-v3 arm M3's recipe from frp3-s12 (R4, "
        "seeds 20-24, +60k updates; decision arm) and B4 (death-length cap 10, H20000; "
        "measurement only); Phase R vs frp3-s12 + v8 with a champion reference cell (decision "
        "rule pre-registered in research/frp_v4_20261007/README.md); RunPod pods only",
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
            "'python -m research.frp_v4_20261007.namespaces --register-campaign' first"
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
    """The loop owner's opt-in step: register FRP-v3's namespaces in the campaign ledger.

    Adds only the ``namespaces`` key to the ledger's FRP-v3 entry (:func:`campaign_entry_name`:
    ``training_bet_frp_v4``, else the coordinator's ``frp_v4``; refuses if it already has a
    different one), and creates ``training_bet_frp_v4`` (:func:`campaign_entry_skeleton`) only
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
    sets.update(census.extra_exclusions("__frp_v4__"))
    sets.update(frp_v2_exclusions())
    sets.update(frp_v3_exclusions())
    sets.update(frp3_strict_exclusions())
    literals = sorted(set(repo_domain_literals()) | set(branch_domain_literals()))
    table: Dict[str, Sequence[str]] = {name: WEB_PURPOSES for name in literals}
    for name, purposes in NEWER_DOMAINS.items():
        table[name] = tuple(dict.fromkeys([*table.get(name, ()), *purposes]))
    sets.update(domain_prefixes(table))
    scanned = scan_artifacts(scan_root)
    for name, row in scanned.items():
        sets[f"saved:{name}"] = row["seeds"]
    sets["small-integer-seeds-0-999"] = list(range(1000))
    return {
        "sets": sets,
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
    parser.add_argument("--battery-approval", default=None)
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
    note = (args.battery_approval or "").strip()
    if not state["ac_power"] and not note:
        return common.die(
            'refusing: not on AC power; pass --battery-approval "<the user\'s approval, dated>" '
            "(the user's 2026-10-06 rule: no Mac compute off AC beyond seconds)"
        )
    if not state["lid_open"] or not state["thermal_ok"]:
        return common.die(f"refusing: lid or thermal not ok: {state}")
    slots = common.acquire_slots(1, SLOT_TIMEOUT_SECONDS)
    try:
        return build(
            args.out_dir,
            args.scan_root,
            args.campaign,
            power={"guard_at_start": state, "battery_approval": note or None},
        )
    finally:
        common.release_slots(slots)


if __name__ == "__main__":
    raise SystemExit(main())
