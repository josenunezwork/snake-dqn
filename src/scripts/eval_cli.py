"""Shared evaluation CLI and strict-promotion protocol helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, List, Mapping, MutableMapping, Sequence

import numpy as np

STRICT_PROMOTION_REQUEST_VERSION = "strict-promotion-request/v1"
STRICT_PROMOTION_FINAL_RECEIPT_VERSION = "strict-promotion-final-receipt/v1"
STRICT_SERVING_READINESS_VERSION = "strict-serving-readiness/v1"
PROMOTION_PROFILE_NAME = "promotion-v2-watch-rect"
_HASH = re.compile(r"^[0-9a-f]{64}$")
_SEED_TOKEN = re.compile(r"^(?P<start>\d+)(?:-(?P<end>\d+))?$")
_NAMESPACES = frozenset({"pilot", "training", "development", "shakedown", "final", "serving"})


class StrictPromotionError(ValueError):
    """A protocol declaration cannot carry strict promotion authority."""


def parse_seed_list(value: str) -> List[int]:
    """Parse comma/range seeds into an ordered, unique explicit list."""
    seeds: List[int] = []
    seen = set()
    for raw_token in value.split(","):
        token = raw_token.strip()
        if not token:
            continue
        match = _SEED_TOKEN.match(token)
        if match is None:
            raise argparse.ArgumentTypeError(
                f"invalid seed {token!r}: expected a non-negative integer (e.g. '3') "
                "or an inclusive range (e.g. '0-15')"
            )
        start = int(match.group("start"))
        end = match.group("end")
        expanded = (start,) if end is None else range(start, int(end) + 1)
        if end is not None and int(end) < start:
            raise argparse.ArgumentTypeError(
                f"invalid seed range {token!r}: end {end} is before start {start}"
            )
        for seed in expanded:
            if seed in seen:
                raise argparse.ArgumentTypeError(
                    f"duplicate seed {seed}: each world seed may appear only once"
                )
            seen.add(seed)
            seeds.append(seed)
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch for one deterministic rollout."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_strict_promotion_arguments(parser: argparse.ArgumentParser) -> None:
    """Add opt-in strict request/final-receipt paths to an evaluator parser."""
    group = parser.add_argument_group("strict promotion (versioned protocol)")
    group.add_argument("--strict-promotion-request", metavar="PATH")
    group.add_argument("--strict-promotion-receipt", metavar="PATH")


def canonical_json_bytes(value: Any) -> bytes:
    """Stable JSON bytes for local identity binding; this is not a signature."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    except (TypeError, ValueError) as exc:
        raise StrictPromotionError(f"value is not finite canonical JSON: {exc}") from exc


def _exact(raw: Any, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != expected:
        actual = set(raw) if isinstance(raw, Mapping) else set()
        raise StrictPromotionError(
            f"{label} has missing={sorted(expected - actual)!r}, extra={sorted(actual - expected)!r}"
        )
    return raw


def _hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise StrictPromotionError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StrictPromotionError(f"{label} must be finite")
    return float(value)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StrictPromotionError(f"{label} must be a positive integer")
    return value


def _json_object(path: str | Path, label: str) -> tuple[Mapping[str, Any], str]:
    def pairs(items: Sequence[tuple[str, Any]]) -> MutableMapping[str, Any]:
        output: MutableMapping[str, Any] = {}
        for key, value in items:
            if key in output:
                raise StrictPromotionError(f"{label} has duplicate JSON key {key!r}")
            output[key] = value
        return output

    def constant(value: str) -> None:
        raise StrictPromotionError(f"{label} contains non-finite JSON constant {value}")

    source = Path(path).expanduser().resolve(strict=True)
    bytes_ = source.read_bytes()
    try:
        value = json.loads(bytes_.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError, StrictPromotionError) as exc:
        raise StrictPromotionError(f"cannot parse {label}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise StrictPromotionError(f"{label} must contain a JSON object")
    return value, hashlib.sha256(bytes_).hexdigest()


def load_strict_promotion_request(path: str | Path) -> Mapping[str, Any]:
    """Load an exact-key request and run its pure preflight validation."""
    request, _ = _json_object(path, "strict promotion request")
    return preflight_strict_promotion_request(request)


def strict_request_sha256(request: Mapping[str, Any]) -> str:
    """Return the digest of a validated request declaration."""
    preflight_strict_promotion_request(request)
    return hashlib.sha256(canonical_json_bytes(request)).hexdigest()


def _role(raw: Any, label: str) -> str:
    return _hash(_exact(raw, {"sha256"}, label)["sha256"], f"{label}.sha256")


def _source(raw: Any) -> None:
    raw = _exact(raw, {"clean", "closure_sha256", "sources"}, "evaluator_source")
    if raw["clean"] is not True:
        raise StrictPromotionError("strict promotion requires a clean evaluator source closure")
    if not isinstance(raw["sources"], Mapping) or not raw["sources"]:
        raise StrictPromotionError("evaluator source manifest must be non-empty")
    for path, digest in raw["sources"].items():
        if not isinstance(path, str) or not path:
            raise StrictPromotionError("evaluator source path must be non-empty")
        _hash(digest, f"source {path}")
    expected = hashlib.sha256(
        canonical_json_bytes(dict(sorted(raw["sources"].items())))
    ).hexdigest()
    if _hash(raw["closure_sha256"], "evaluator source closure") != expected:
        raise StrictPromotionError("evaluator source closure does not bind the exact manifest")


def _profile(raw: Any) -> str:
    raw = _exact(raw, {"descriptor", "sha256"}, "profile")
    descriptor = _exact(
        raw["descriptor"],
        {
            "name",
            "evaluator_version",
            "world",
            "world_digest",
            "runtime",
            "runtime_digest",
            "scored_horizon",
            "observation_progress_horizon",
            "metric_version",
            "anchor_version",
            "learn",
            "legacy_diagnostic",
        },
        "profile descriptor",
    )
    _exact(
        descriptor["world"],
        {
            "width",
            "height",
            "segment_size",
            "wall_thickness",
            "arena_type",
            "mechanics_version",
            "num_snakes",
            "max_frames",
            "initial_food",
            "max_food",
            "min_boost_length",
            "boost_length_cost_frames",
            "frame_rate",
            "max_length",
            "starvation_max_frames",
            "arena_radius",
            "arena_center_x",
            "arena_center_y",
            "max_capacity",
            "kill_scale",
            "death_value",
            "normalization",
        },
        "profile effective world",
    )
    _exact(
        descriptor["runtime"],
        {"mode", "training", "respawn", "hero_terminal", "population_floor", "reset_strategy"},
        "profile runtime",
    )
    if (
        _hash(descriptor["world_digest"], "profile world_digest")
        != hashlib.sha256(canonical_json_bytes(descriptor["world"])).hexdigest()
        or _hash(descriptor["runtime_digest"], "profile runtime_digest")
        != hashlib.sha256(canonical_json_bytes(descriptor["runtime"])).hexdigest()
    ):
        raise StrictPromotionError("profile world/runtime digest does not bind its descriptor")
    if descriptor["name"] != PROMOTION_PROFILE_NAME:
        raise StrictPromotionError("strict promotion requires promotion-v2-watch-rect")
    if descriptor["scored_horizon"] != 5000 or descriptor["observation_progress_horizon"] != 5000:
        raise StrictPromotionError("strict promotion requires 5000 scored/progress frames")
    if descriptor["learn"] is not False or descriptor["legacy_diagnostic"] is not False:
        raise StrictPromotionError("strict promotion requires non-legacy learn=False")
    if not isinstance(descriptor["world"], Mapping) or (
        descriptor["world"].get("arena_type"),
        descriptor["world"].get("mechanics_version"),
        descriptor["world"].get("frame_rate"),
    ) != ("rectangular", 2, 1):
        raise StrictPromotionError(
            "strict promotion requires rectangular mechanics-v2 frame_rate=1"
        )
    required_runtime = {
        "mode": "watch",
        "training": False,
        "respawn": True,
        "hero_terminal": True,
        "population_floor": False,
        "reset_strategy": "manual",
    }
    if descriptor["runtime"] != required_runtime:
        raise StrictPromotionError("strict promotion requires the exact Watch runtime contract")
    digest = _hash(raw["sha256"], "profile.sha256")
    if hashlib.sha256(canonical_json_bytes(descriptor)).hexdigest() != digest:
        raise StrictPromotionError("profile sha256 does not bind descriptor bytes")
    return digest


def _readiness(raw: Any, candidate: str, profile: str) -> None:
    raw = _exact(
        raw,
        {
            "schema_version",
            "status",
            "candidate_sha256",
            "profile_sha256",
            "episodes",
            "episode_receipts",
        },
        "serving_readiness",
    )
    if raw["schema_version"] != STRICT_SERVING_READINESS_VERSION or raw["status"] != "passed":
        raise StrictPromotionError("serving readiness must be a passed versioned bundle")
    if raw["candidate_sha256"] != candidate or raw["profile_sha256"] != profile:
        raise StrictPromotionError("serving readiness is not candidate/profile-bound")
    if (
        raw["episodes"] != 50
        or not isinstance(raw["episode_receipts"], list)
        or len(raw["episode_receipts"]) != 50
    ):
        raise StrictPromotionError("serving readiness requires exactly 50 episode receipts")
    for i, entry in enumerate(raw["episode_receipts"]):
        entry = _exact(entry, {"episode", "status"}, "serving episode receipt")
        if entry["episode"] != i or entry["status"] != "passed":
            raise StrictPromotionError("serving readiness has an incomplete episode receipt")


def _rosters(raw: Any, mixes: set[str], final_seeds: Sequence[int], opponents: set[str]) -> None:
    if not isinstance(raw, list) or not raw:
        raise StrictPromotionError("materialized_rosters must be non-empty")
    found = set()
    by_mix: dict[str, list[Mapping[str, Any]]] = {mix: [] for mix in mixes}
    for entry in raw:
        entry = _exact(entry, {"mix", "seed", "opponent_sha256s"}, "materialized roster")
        mix, seed, slots = entry["mix"], entry["seed"], entry["opponent_sha256s"]
        if mix not in mixes or seed not in final_seeds or (mix, seed) in found:
            raise StrictPromotionError(
                "rosters must have one row for each declared final mix/world"
            )
        if (
            not isinstance(slots, list)
            or not slots
            or any(_hash(x, "roster hash") not in opponents for x in slots)
        ):
            raise StrictPromotionError("roster slots must name declared opponents")
        found.add((mix, seed))
        by_mix[mix].append(entry)
    if found != {(mix, seed) for mix in mixes for seed in final_seeds}:
        raise StrictPromotionError("all final rosters must be predeclared")
    for mix, rows in by_mix.items():
        counts = {digest: 0 for digest in opponents}
        size = len(rows[0]["opponent_sha256s"])
        for row in rows:
            if len(row["opponent_sha256s"]) != size:
                raise StrictPromotionError(f"mix {mix} has unequal roster slots")
            for digest in row["opponent_sha256s"]:
                counts[digest] += 1
        if max(counts.values()) != min(counts.values()):
            raise StrictPromotionError(f"mix {mix} does not balance opponent identities")


def preflight_strict_promotion_request(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Purely validate the frozen pre-final-worlds design; performs no writes."""
    request = _exact(
        request,
        {
            "schema_version",
            "candidate",
            "incumbent",
            "opponents",
            "evaluator_source",
            "profile",
            "mixes",
            "seed_namespaces",
            "pilot",
            "calibration",
            "behavioral_bands",
            "serving_readiness",
            "e0_input_receipt",
            "materialized_rosters",
        },
        "strict promotion request",
    )
    if request["schema_version"] != STRICT_PROMOTION_REQUEST_VERSION:
        raise StrictPromotionError("unsupported strict promotion request version")
    candidate, incumbent = _role(request["candidate"], "candidate"), _role(
        request["incumbent"], "incumbent"
    )
    if candidate == incumbent:
        raise StrictPromotionError("candidate and incumbent hashes must differ")
    if not isinstance(request["opponents"], list) or not request["opponents"]:
        raise StrictPromotionError("opponents must be non-empty")
    opponents = [_role(x, "opponent") for x in request["opponents"]]
    if len(opponents) != len(set(opponents)):
        raise StrictPromotionError("declared opponent hashes must be unique")
    _source(request["evaluator_source"])
    profile = _profile(request["profile"])
    e0 = _exact(request["e0_input_receipt"], {"sha256"}, "e0_input_receipt")
    _hash(e0["sha256"], "e0_input_receipt.sha256")
    mixes = request["mixes"]
    if (
        not isinstance(mixes, list)
        or len(mixes) != 3
        or len(set(mixes)) != 3
        or any(not isinstance(x, str) or not x for x in mixes)
    ):
        raise StrictPromotionError("strict promotion requires exactly three named mixes")
    namespaces = _exact(request["seed_namespaces"], set(_NAMESPACES), "seed_namespaces")
    all_seeds: set[int] = set()
    for name in _NAMESPACES:
        seeds = namespaces[name]
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in seeds)
            or len(seeds) != len(set(seeds))
            or all_seeds.intersection(seeds)
        ):
            raise StrictPromotionError(
                "seed namespaces must be non-empty, unique, and disjoint after selection"
            )
        all_seeds.update(seeds)
    pilot = _exact(
        request["pilot"],
        {"method_version", "required_final_worlds", "mde", "power", "alpha"},
        "pilot",
    )
    if not isinstance(pilot["method_version"], str) or not pilot["method_version"]:
        raise StrictPromotionError("pilot method_version is required")
    if (
        _finite(pilot["power"], "pilot.power") != 0.8
        or _finite(pilot["alpha"], "pilot.alpha") != 0.05
    ):
        raise StrictPromotionError("pilot must declare 80% power and alpha .05")
    _finite(pilot["mde"], "pilot.mde")
    if len(namespaces["final"]) < max(
        40, _positive_int(pilot["required_final_worlds"], "pilot.required_final_worlds")
    ):
        raise StrictPromotionError("final worlds below strict floor/pilot requirement")
    calibration = _exact(request["calibration"], {"source", "absolute_delta_ni"}, "calibration")
    if (
        not isinstance(calibration["source"], Mapping)
        or not calibration["source"]
        or _finite(calibration["absolute_delta_ni"], "absolute_delta_ni") < 0
    ):
        raise StrictPromotionError("calibration source/margin is incomplete")
    bands = request["behavioral_bands"]
    if not isinstance(bands, list) or not bands:
        raise StrictPromotionError("required behavioral bands must be non-empty")
    for band in bands:
        band = _exact(band, {"probe", "lower", "upper", "calibration"}, "behavioral band")
        if (
            not isinstance(band["probe"], str)
            or not band["probe"]
            or band["calibration"] in (None, "unimplemented")
        ):
            raise StrictPromotionError("unimplemented/null behavioral probe blocks readiness")
        if _finite(band["lower"], "band.lower") > _finite(band["upper"], "band.upper"):
            raise StrictPromotionError("behavioral band has reversed bounds")
    _readiness(request["serving_readiness"], candidate, profile)
    _rosters(request["materialized_rosters"], set(mixes), namespaces["final"], set(opponents))
    return request


def validate_e0_input_receipt(path: str | Path, request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Bind a post-snapshot E0 receipt's actual immutable bytes to the request."""
    preflight_strict_promotion_request(request)
    receipt, digest = _json_object(path, "E0 input receipt")
    if digest != request["e0_input_receipt"]["sha256"]:
        raise StrictPromotionError("E0 input receipt bytes differ from frozen request hash")
    return receipt


def build_strict_final_receipt(
    request: Mapping[str, Any], result: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Build a bound final receipt. Authority is derived by the stats consumer."""
    preflight_strict_promotion_request(request)
    result = _exact(result, {"raw_world_artifact_sha256", "statistics"}, "strict final result")
    statistics = _exact(result["statistics"], {"rule_version", "results"}, "statistics")
    if (
        not isinstance(statistics["rule_version"], str)
        or not statistics["rule_version"]
        or not isinstance(statistics["results"], Mapping)
    ):
        raise StrictPromotionError("statistics rule/results are required")
    decision = statistics["results"]
    mix_order = request["mixes"]
    superiority = decision.get("superiority") if isinstance(decision, Mapping) else None
    noninferiority = (
        decision.get("scripted_noninferiority") if isinstance(decision, Mapping) else None
    )
    authority = bool(
        decision.get("decision_method") == "strict-promotion-v1"
        and decision.get("valid") is True
        and decision.get("passes") is True
        and isinstance(superiority, Mapping)
        and superiority.get("valid") is True
        and superiority.get("passes") is True
        and superiority.get("mix_order") == mix_order
        and isinstance(superiority.get("per_mix"), Mapping)
        and set(superiority["per_mix"]) == set(mix_order)
        and isinstance(superiority.get("adjusted_p_values"), Mapping)
        and set(superiority["adjusted_p_values"]) == set(mix_order)
        and isinstance(superiority.get("successful_mixes"), list)
        and len(superiority["successful_mixes"]) >= 2
        and isinstance(noninferiority, Mapping)
        and noninferiority.get("valid") is True
        and noninferiority.get("passes") is True
        and noninferiority.get("absolute_delta_ni") == request["calibration"]["absolute_delta_ni"]
        and noninferiority.get("lower_bound") > -request["calibration"]["absolute_delta_ni"]
    )
    return {
        "schema_version": STRICT_PROMOTION_FINAL_RECEIPT_VERSION,
        "strict_request_sha256": strict_request_sha256(request),
        "e0_input_receipt_sha256": request["e0_input_receipt"]["sha256"],
        "raw_world_artifact_sha256": _hash(
            result["raw_world_artifact_sha256"], "raw world artifact"
        ),
        "candidate_sha256": request["candidate"]["sha256"],
        "incumbent_sha256": request["incumbent"]["sha256"],
        "opponent_sha256s": [x["sha256"] for x in request["opponents"]],
        "profile_sha256": request["profile"]["sha256"],
        "materialized_rosters": request["materialized_rosters"],
        "serving_readiness": request["serving_readiness"],
        "statistics": statistics,
        "strict_authority": authority,
    }


def write_strict_final_receipt(
    path: str | Path, request: Mapping[str, Any], result: Mapping[str, Any]
) -> Path:
    """Atomically create a new final receipt, never replacing an old artifact."""
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"strict final receipt already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=".strict-receipt-", suffix=".json", dir=destination.parent
    )
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(canonical_json_bytes(build_strict_final_receipt(request, result)) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp_path, destination)
        except FileExistsError as exc:
            raise FileExistsError(f"strict final receipt already exists: {destination}") from exc
    finally:
        temp_path.unlink(missing_ok=True)
    return destination
