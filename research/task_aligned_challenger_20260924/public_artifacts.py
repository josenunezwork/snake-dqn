"""Explicit, create-only producers for a separately admitted public challenge.

Importing this module performs no model, game, artifact or numerical work. The
controller authenticates the frozen intent/source closure and owns instrumentation,
resource limits, process isolation and final strict authority. These functions do
not select checkpoints, generate world seeds, or replace the strict consumer.
"""

from __future__ import annotations

import hashlib
from copy import deepcopy
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

MIXES = ("frozen", "scripted", "mixed")
HORIZON = 5000
_SERVING_INVOKED = False
ORIGINAL_6102 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def json_native(value: Any) -> Any:
    """Return detached JSON-native data; reject non-JSON or nonfinite values."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _write(path: Path, value: Any) -> dict[str, str]:
    """Create once; a failed/partial attempt cannot be silently retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest()}


def read_frozen_intent(path: str | Path, expected_sha256: str) -> dict[str, Any]:
    """Authenticate the controller's admitted intent bytes, without any models."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("frozen intent byte identity changed")
    value = json.loads(payload)
    _settings(value)
    return value


def resolve_captured_producer(
    intent: Mapping[str, Any], capture: Mapping[str, Any]
) -> dict[str, Any]:
    """Resolve only declared null hashes from the admitted five-path byte capture.

    The original frozen intent is never changed. The controller saves and binds
    this derived object before freeze_inputs and uses it verbatim in later stages.
    No candidate, incumbent, pool path/order, seed, config or criterion is selected.
    """
    result = deepcopy(dict(intent))
    producer = result["producer"]
    roles = [producer["incumbent"], *producer["checkpoint_pool"], producer["candidate"]]
    paths = [str(Path(row["path"]).expanduser().resolve()) for row in roles]
    snapshots = capture["checkpoint_snapshots"]
    captured = {str(Path(row["source_path"]).expanduser().resolve()): row for row in snapshots}
    if (
        capture["status"] != "PASS"
        or len(producer["checkpoint_pool"]) != 4
        or len(snapshots) != 5
        or len(captured) != 5
        or set(captured) != set(paths)
    ):
        raise ValueError("capture does not cover the exact declared five checkpoint paths")
    expected_roles = [{"kind": "checkpoint", "reference": path} for path in paths]
    if capture["source_agents"] != expected_roles:
        raise ValueError("capture reordered or substituted declared source roles")
    for role, path in zip(roles, paths):
        captured_sha = captured[path]["sha256"]
        if (
            not isinstance(captured_sha, str)
            or len(captured_sha) != 64
            or any(c not in "0123456789abcdef" for c in captured_sha)
        ):
            raise ValueError("capture has invalid byte digest")
        if role["sha256"] is not None and role["sha256"] != captured_sha:
            raise ValueError("capture differs from a known frozen byte identity")
        role["sha256"] = captured_sha
    result["producer_resolution"] = {
        "schema_version": "task-aligned-captured-producer/v1",
        "original_producer_sha256": _digest(intent["producer"]),
        "resolved_producer_sha256": _digest(producer),
        "capture_snapshots_sha256": _digest(snapshots),
        "rule": "replace-only-declared-null-checkpoint-hashes-by-exact-source-path",
    }
    _settings(result)
    return result


def _settings(intent: Mapping[str, Any]) -> Mapping[str, Any]:
    p = intent["producer"]
    if p["candidate"]["sha256"] != ORIGINAL_6102:
        raise ValueError("only the original frozen 6102 endpoint is admitted")
    ns = p["seed_namespaces"]
    for name, count in (
        ("development", 16),
        ("pilot", 16),
        ("final", 120),
        ("serving", 50),
        ("shakedown", 4),
    ):
        if len(ns[name]) != count or len(set(ns[name])) != count:
            raise ValueError(f"wrong fixed {name} seed count")
    profile = p["profile"]["descriptor"]
    if (
        profile["scored_horizon"] != HORIZON
        or profile["observation_progress_horizon"] != HORIZON
        or profile["world"]["num_snakes"] != 6
        or profile["world"]["max_capacity"] != 10400
        or _digest(profile) != p["profile"]["digest"]
    ):
        raise ValueError("wrong declared S6/H5000/capacity10400 profile")
    plan = p["serving_plan"]
    if (
        len(plan) != 50
        or [r["serving_seed"] for r in plan] != ns["serving"]
        or [r["mode"] for r in plan].count("watch") != 1
        or [r["mode"] for r in plan].count("play") != 49
        or len({r["episode_id"] for r in plan}) != 50
    ):
        raise ValueError("serving plan must freeze one Watch and 49 Play episodes")
    return p


def _design(p: Mapping[str, Any]) -> dict[str, Any]:
    from src.evaluation.strict_promotion import scripted_agent

    anchors = [scripted_agent("greedy_food"), scripted_agent("random_safe")]
    pool = [{"kind": "checkpoint", "sha256": x["sha256"]} for x in p["checkpoint_pool"]]
    rules = [
        {
            "slot": slot,
            "eligible_member_sha256s": (
                [x["sha256"] for x in pool] if slot % 2 else [anchors[1]["sha256"]]
            ),
        }
        for slot in range(1, 6)
    ]
    return {
        "checkpoint_pool": pool,
        "scripted_anchors": anchors,
        "roster_design": {"mixes": list(MIXES), "roster_width": 5, "mixed_slot_rules": rules},
    }


def _rosters(p: Mapping[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    from src.evaluation.strict_promotion import materialize_rosters

    d = _design(p)
    return materialize_rosters(
        final_world_seeds=seeds,
        roster_width=5,
        checkpoint_pool=d["checkpoint_pool"],
        scripted_anchors=d["scripted_anchors"],
        mixed_slot_rules=d["roster_design"]["mixed_slot_rules"],
    )


def freeze_inputs(
    intent: Mapping[str, Any], capture: Mapping[str, Any], out: Path, ledger: Any
) -> dict[str, Any]:
    """Use the admitted five-checkpoint capture; snapshot only the YAML config.

    Capture bytes are reauthenticated here (one separately counted read per unique
    snapshot). Candidate metadata is then read/deserialized once by the reviewed
    serving loader. No model/network or game is constructed here.
    """
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation.artifacts import EvaluationArtifacts, evaluator_provenance
    from src.evaluation.protocol import EvaluationProfile
    from src.model.obs_spec import RASTER31V3_CONTRACT
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from web.backend.session import _load_checkpoint_once, _validate_v3_serving_checkpoint

    p = _settings(intent)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with ledger.phase("freeze-inputs"):
        snapshots = capture["checkpoint_snapshots"]
        roles = [p["incumbent"], *p["checkpoint_pool"], p["candidate"]]
        expected = {str(Path(x["path"]).resolve()): x["sha256"] for x in roles}
        if capture["status"] != "PASS" or len(snapshots) != len(expected):
            raise ValueError("capture is incomplete")
        if {x["source_path"]: x["sha256"] for x in snapshots} != expected:
            raise ValueError("capture differs from the declared original paths/identities")
        lookup = {}
        for row in snapshots:
            payload = Path(row["snapshot_path"]).read_bytes()
            if (
                len(payload) != row["size_bytes"]
                or hashlib.sha256(payload).hexdigest() != row["sha256"]
            ):
                raise ValueError("captured checkpoint changed")
            lookup[row["sha256"]] = ["checkpoint", row["snapshot_path"]]
        artifacts = EvaluationArtifacts(out / "config")
        config = artifacts.snapshot_config(p["config"]["path"])
        if config.sha256 != p["config"]["sha256"]:
            raise ValueError("declared config changed")
        effective = load_and_initialize_config(config.snapshot_path)
        profile = evaluation_profile_for_name("promotion-v2-watch-rect", HORIZON)
        if {"descriptor": profile.descriptor(), "digest": profile.digest} != p["profile"]:
            raise ValueError("resolved YAML does not realize the declared profile")
        EvaluationProfile.from_descriptor(p["profile"]["descriptor"])
        candidate_path = lookup[p["candidate"]["sha256"]][1]
        _, blob, sha = _load_checkpoint_once(candidate_path)
        if sha != ORIGINAL_6102:
            raise ValueError("candidate bytes changed after capture")
        metadata = _validate_v3_serving_checkpoint(blob, sha, candidate_path)
        if metadata["effective_world_digest"] != profile.descriptor()["world_digest"]:
            raise ValueError("native deployment does not match resolved YAML")
        lifecycle = metadata["_validated_lifecycle_fields"]
        candidate_contracts = {
            key: metadata[key]
            for key in ("model_head_digest", "run_provenance_digest", "effective_world_digest")
        }
        candidate_contracts.update(
            {
                "source_runtime": {
                    "descriptor": metadata["runtime_contract"],
                    "digest": metadata["runtime_contract_digest"],
                },
                "episode_lifecycle": {
                    "descriptor": lifecycle["episode_lifecycle_contract"],
                    "digest": lifecycle["episode_lifecycle_contract_digest"],
                    "compatibility": lifecycle["episode_lifecycle_compatibility"],
                },
                "policy_source": {
                    "descriptor": lifecycle["policy_source_contract"],
                    "digest": lifecycle["policy_source_contract_digest"],
                },
            }
        )
        contract = {
            "observation": {
                "descriptor": RASTER31V3_CONTRACT.semantic_dict(),
                "digest": RASTER31V3_CONTRACT.digest,
            },
            "action": {
                "descriptor": metadata["action_mask_contract"],
                "digest": metadata["action_mask_contract_digest"],
            },
            "deployment_profile_digest": profile.digest,
            "source_closure_sha256": p["evaluator_source"]["closure_sha256"],
            "plan": {
                "schema_version": "strict-serving-plan/v1",
                "frame_limit": HORIZON,
                "watch_completion": "external-horizon",
                "play_completion": "human-terminal-or-external-horizon",
                "episodes": p["serving_plan"],
            },
            "candidate_contracts": candidate_contracts,
        }
        repo = Path(__file__).resolve().parents[2]
        source = evaluator_provenance(
            repo / "src/scripts/tournament_eval.py",
            [repo / x for x in p["evaluator_source"]["source_manifest"]],
        )
        declared = p["evaluator_source"]
        if (
            source["sha256"] != declared["evaluator_sha256"]
            or source["source_manifest"] != declared["source_manifest"]
            or source["git"]["commit"] != declared["git_commit"]
            or source["git"]["dirty"]
        ):
            raise ValueError("E0 requires the declared clean source commit/closure")
        effective_json = asdict(effective)
        effective_json["provided_fields"] = sorted(effective_json["provided_fields"])
        e0 = {
            "artifact_version": "evaluation-input-snapshot-v1",
            "checkpoint_digest_algorithm": "sha256",
            "checkpoint_snapshots": snapshots,
            "config": {**config.receipt(), "effective": effective_json},
            "evaluator": source,
            "source_agents": [{"kind": "checkpoint", "reference": x["path"]} for x in roles],
            "evaluation_profile": p["profile"],
        }
        result = {
            "e0": _write(out / "e0.json", e0),
            "specs": lookup,
            "config_path": config.snapshot_path,
            "config_sha256": config.sha256,
            "profile": p["profile"],
            "serving_contract": contract,
            "producer_sha256": _digest(p),
        }
        result = json_native(result)
        _write(out / "inputs.json", result)
        return result


def _activate(intent: Mapping[str, Any], inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    p = _settings(intent)
    if inputs["producer_sha256"] != _digest(p):
        raise ValueError("input bundle is not bound to this frozen producer plan")
    if (
        hashlib.sha256(Path(inputs["config_path"]).read_bytes()).hexdigest()
        != inputs["config_sha256"]
    ):
        raise ValueError("frozen config bytes changed")
    load_and_initialize_config(inputs["config_path"])
    actual = evaluation_profile_for_name("promotion-v2-watch-rect", HORIZON)
    if actual.digest != p["profile"]["digest"]:
        raise ValueError("current config differs from frozen world")
    return p


def _roll(
    intent: Mapping[str, Any],
    inputs: Mapping[str, Any],
    roster: Mapping[str, Any],
    role: str,
    ledger: Any,
    out: Path,
) -> dict[str, Any]:
    from src.evaluation.protocol import EvaluationProfile
    from src.evaluation.strict_promotion import _expected_world_identity, scripted_agent
    from src.scripts.tournament_eval import rollout

    p = _settings(intent)
    lookup = {k: tuple(v) for k, v in inputs["specs"].items()}
    for name in ("greedy_food", "random_safe"):
        lookup[scripted_agent(name)["sha256"]] = ("scripted", name)
    identity = _expected_world_identity(roster)
    label = f"{role}-{roster['mix']}-{roster['world_seed']}"
    record = ledger.call_episode(
        label,
        lambda: rollout(
            lookup[p[role]["sha256"]],
            [lookup[x["member_sha256"]] for x in roster["slots"]],
            HORIZON,
            roster["world_seed"],
            profile=EvaluationProfile.from_descriptor(p["profile"]["descriptor"]),
            world_identity=identity,
            mix_id=roster["mix"],
        ),
    )
    _write(out / f"{label}.json", record)
    return record


def run_development(
    intent: Mapping[str, Any], inputs: Mapping[str, Any], out: Path, ledger: Any
) -> dict[str, Any]:
    """Execute D16 incumbent-only worlds and the existing calibration formulas."""
    p = _activate(intent, inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with ledger.phase("development"):
        rows = [
            {
                "mix": r["mix"],
                "world_seed": r["world_seed"],
                "checkpoint_sha256": p["incumbent"]["sha256"],
                "record": _roll(intent, inputs, r, "incumbent", ledger, out / "records"),
            }
            for r in _rosters(p, p["seed_namespaces"]["development"])
        ]
        source = _digest({"records": rows})
        means = {
            m: sum(x["record"]["mass_integral"] for x in rows if x["mix"] == m) / 16 for m in MIXES
        }
        if any(x <= 0 for x in means.values()):
            _write(out / "stop.json", {"status": "STOP", "reason": "nonpositive_reference_mean"})
            raise ValueError("fraction calibration needs positive reference mass in all mixes")
        bands = []
        for mix in MIXES:
            survival = sum(x["record"]["survival_fraction"] for x in rows if x["mix"] == mix) / 16
            bands.append(
                {
                    "name": f"survival-{mix}",
                    "metric": "survival_fraction",
                    "subject": "candidate",
                    "mix_scope": [mix],
                    "reducer": "mean",
                    "denominator": "candidate_final_world_records",
                    "lower": survival - 0.02,
                    "upper": survival + 1.0,
                    "bound_source_sha256": source,
                    "calibration_method": "reference-mean-plus-offsets/v1",
                    "lower_offset": -0.02,
                    "upper_offset": 1.0,
                }
            )
        value = {
            "schema_version": "strict-calibration/v1",
            "reference_source_sha256": source,
            "reference_checkpoint_sha256": p["incumbent"]["sha256"],
            "profile_digest": p["profile"]["digest"],
            "source_closure_sha256": p["evaluator_source"]["closure_sha256"],
            "seed_namespace": "development",
            "seeds": p["seed_namespaces"]["development"],
            "effect_derivation_method": "positive-reference-mean-fraction/v1",
            "absolute_delta_ni_fraction": 0.05,
            "mde_fraction_by_mix": {m: 0.1 for m in MIXES},
            "reference_records": rows,
            "absolute_delta_ni": means["scripted"] * 0.05,
            "mde_by_mix": {m: means[m] * 0.1 for m in MIXES},
            "behavioral_bands": bands,
        }
        return {"artifact": _write(out / "calibration.json", value), "value": value}


def run_pilot(
    intent: Mapping[str, Any],
    inputs: Mapping[str, Any],
    calibration: Mapping[str, Any],
    out: Path,
    ledger: Any,
) -> dict[str, Any]:
    """Run P16 pairs; existing strict sizing decides N once, with a hard 120 stop."""
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts.eval_stats import (
        PAIRED_DELTA_PILOT_FAMILY_ALPHA,
        PAIRED_DELTA_PILOT_METHOD,
        PAIRED_DELTA_PILOT_POWER,
        paired_delta_pilot_size,
    )

    p = _activate(intent, inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with ledger.phase("pilot"):
        pairs = []
        for r in _rosters(p, p["seed_namespaces"]["pilot"]):
            records = {
                role: _roll(intent, inputs, r, role, ledger, out / "records")
                for role in ("candidate", "incumbent")
            }
            pairs.append(
                {
                    "mix": r["mix"],
                    "world_seed": r["world_seed"],
                    "world_identity": _expected_world_identity(r),
                    **{f"{role}_mass_integral": v["mass_integral"] for role, v in records.items()},
                }
            )
        value = {
            "schema_version": "strict-paired-pilot/v1",
            "candidate_sha256": p["candidate"]["sha256"],
            "incumbent_sha256": p["incumbent"]["sha256"],
            "profile_digest": p["profile"]["digest"],
            "source_closure_sha256": p["evaluator_source"]["closure_sha256"],
            "metric_version": p["profile"]["descriptor"]["metric_version"],
            "sizing_method": PAIRED_DELTA_PILOT_METHOD,
            "declared_per_mix_power": PAIRED_DELTA_PILOT_POWER,
            "family_alpha": PAIRED_DELTA_PILOT_FAMILY_ALPHA,
            "mde_by_mix": calibration["value"]["mde_by_mix"],
            "pairs": pairs,
        }
        sizing = paired_delta_pilot_size(
            {
                m: [
                    x["candidate_mass_integral"] - x["incumbent_mass_integral"]
                    for x in pairs
                    if x["mix"] == m
                ]
                for m in MIXES
            },
            value["mde_by_mix"],
        )
        count = max(40, sizing["required_final_worlds"])
        result = {
            "artifact": _write(out / "pilot.json", value),
            "value": value,
            "sizing": sizing,
            "final_n": count,
            "status": "PASS" if count <= 120 else "STOP",
        }
        _write(out / "sizing.json", {k: v for k, v in result.items() if k != "value"})
        return result


def run_serving(
    intent: Mapping[str, Any],
    inputs: Mapping[str, Any],
    episode: Mapping[str, Any],
    out: Path,
    ledger: Any,
    *,
    shakedown: bool = False,
) -> dict[str, Any]:
    """Execute ONE serving episode in this fresh child; never call twice per process."""
    from src.evaluation.serving_episode import ServingEpisodeSpec, write_serving_episode_receipt

    p = _activate(intent, inputs)
    if shakedown:
        index = {"watch": 2, "play": 3}[episode["mode"]]
        if episode["serving_seed"] != p["seed_namespaces"]["shakedown"][index]:
            raise ValueError("undeclared qualification serving seed")
    elif dict(episode) not in p["serving_plan"]:
        raise ValueError("serving episode differs from frozen plan")
    global _SERVING_INVOKED
    if _SERVING_INVOKED:
        raise RuntimeError("serving requires a fresh process for every attempted episode")
    _SERVING_INVOKED = True
    Path(out).mkdir(parents=True, exist_ok=False)
    path = Path(out) / "receipt.json"
    spec = ServingEpisodeSpec(
        **episode,
        checkpoint_path=Path(inputs["specs"][ORIGINAL_6102][1]),
        expected_candidate_sha256=ORIGINAL_6102,
        profile_digest=p["profile"]["digest"],
        source_closure_sha256=p["evaluator_source"]["closure_sha256"],
        frame_limit=HORIZON,
    )
    with ledger.phase("serving-" + episode["episode_id"]):
        code = ledger.call_episode(
            episode["episode_id"], lambda: write_serving_episode_receipt(path, spec)
        )
        if code:
            raise RuntimeError(f"serving failed; preserved receipt: {path}")
        return {
            "episode_id": episode["episode_id"],
            "serving_seed": episode["serving_seed"],
            "receipt_path": str(path.resolve()),
            "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def assemble_serving_bundle(
    intent: Mapping[str, Any], inputs: Mapping[str, Any], receipts: list[dict[str, Any]], out: Path
) -> dict[str, Any]:
    """Bind all 50 fresh-process receipts; strict consumer validates their contents."""
    p = _settings(intent)
    if [(r["episode_id"], r["serving_seed"]) for r in receipts] != [
        (r["episode_id"], r["serving_seed"]) for r in p["serving_plan"]
    ]:
        raise ValueError("serving references do not cover the exact frozen order")
    for row in receipts:
        if (
            hashlib.sha256(Path(row["receipt_path"]).read_bytes()).hexdigest()
            != row["receipt_sha256"]
        ):
            raise ValueError("serving receipt bytes changed")
    contract = inputs["serving_contract"]
    value = {
        "schema_version": "strict-serving-bundle/v1",
        "candidate_sha256": ORIGINAL_6102,
        "profile_digest": p["profile"]["digest"],
        "action_contract_digest": contract["action"]["digest"],
        "observation_contract_digest": contract["observation"]["digest"],
        "source_closure_sha256": p["evaluator_source"]["closure_sha256"],
        "episodes": receipts,
    }
    return {"artifact": _write(Path(out) / "serving.json", value), "value": value}


def build_final_request(
    intent: Mapping[str, Any],
    inputs: Mapping[str, Any],
    calibration: Mapping[str, Any],
    pilot: Mapping[str, Any],
    serving: Mapping[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Write v3 request; public freeze_strict_request remains the sole admission path."""
    from src.evaluation.strict_promotion import _request

    p = _settings(intent)
    n = pilot["final_n"]
    if pilot["status"] != "PASS" or not 40 <= n <= 120:
        raise ValueError("pilot exceeds the fixed final budget; no resampling")
    namespaces = dict(p["seed_namespaces"])
    namespaces["final"] = namespaces["final"][:n]
    cal = calibration["value"]
    value = {
        "schema_version": "strict-promotion-request/v3",
        "engine": "live",
        "candidate": {"kind": "checkpoint", "sha256": ORIGINAL_6102},
        "incumbent": {"kind": "checkpoint", "sha256": p["incumbent"]["sha256"]},
        **_design(p),
        "evaluator_source": p["evaluator_source"],
        "profile": p["profile"],
        "seed_namespaces": namespaces,
        "seed_provenance": p["seed_provenance"],
        "artifact_bindings": {
            "e0": inputs["e0"]["sha256"],
            "pilot": pilot["artifact"]["sha256"],
            "calibration": calibration["artifact"]["sha256"],
            "serving": serving["artifact"]["sha256"],
        },
        "calibration": {k: cal[k] for k in ("absolute_delta_ni", "mde_by_mix", "behavioral_bands")},
        "serving_contract": inputs["serving_contract"],
        "materialized_rosters": _rosters(p, namespaces["final"]),
    }
    _request(value)
    return {"artifact": _write(Path(out) / "request.json", value), "value": value}


def run_shakedown(
    intent: Mapping[str, Any], out: Path, ledger: Any, *, inputs: Mapping[str, Any]
) -> dict[str, Any]:
    """Execute twelve public rollout attempts; Watch/Play are separate children.

    The controller calls run_serving(shakedown=True) in two additional fresh
    instrumented processes. ledger.parity_probe observes existing calls only;
    it never adds model queries. This stage does not claim the complete 14-game
    qualification or make a behavioral/promotion decision.
    """
    p = _activate(intent, inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with ledger.phase("shakedown"):
        indices = intent.get("remaining_qualification", {}).get("shakedown_seed_indices", [0, 1])
        if "remaining_qualification" in intent and indices != [2, 3]:
            raise ValueError(
                "Remaining qualification must retire indices0/1 and share2/3 with serving"
            )
        selected = [p["seed_namespaces"]["shakedown"][index] for index in indices]
        for roster in _rosters(p, selected):
            for role in ("candidate", "incumbent"):
                _roll(intent, inputs, roster, role, ledger, out / "records")
        result = {
            "status": "PASS",
            "episodes": 12,
            "seed_indices": indices,
            "coverage": (
                "shared-world-interface-qualification"
                if "remaining_qualification" in intent
                else "original-interface-qualification"
            ),
            "purpose": "rollout bridge qualification only; separate Watch/Play receipts required",
        }
        _write(out / "shakedown.json", result)
        return result
