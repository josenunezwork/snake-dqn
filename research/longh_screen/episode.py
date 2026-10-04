"""Play ONE LH-1 episode (SIMD, or live for the calibration's parity check) -> entry dict.

The SIMD path is the gate's ``run_simd_eval(vector61=True, vector61_forward="rowwise")``
with the arm's hero veto, the strict balanced roster and the world identity of the strict
producer, plus three read-only seams from :mod:`research.longh_screen.recorder` (frame
observer, prefix tee, policy registry). A ``growth`` arm additionally runs inside
``growth.growth_capture`` exactly as the growth-ceiling study played it (its own frame
recorder included), so arm T is that study's arm, not a re-implementation.

The live path (incumbent only, calibration) is the screens' ``tournament_eval.rollout`` with
the live v7/v8 hook installed through ``dev_screen.hero_veto_installer``, plus the prefix
tee on ``tournament_eval``'s accumulator (for the live H5000 prefix and the wall time at
frame ``prefix_frames``).

Every entry is validated against its own record before it is returned (frames observed,
mass integral, death flag, veto method and provenance, prefix consistency).
"""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from typing import Any, Dict, List, Mapping, Optional

from research.longh_screen import arms as arms_mod
from research.longh_screen.recorder import (
    LH1Recorder,
    hero_veto_snapshot,
    prefix_tee,
    vector61_policy_registry,
)

VECTOR61_FORWARD = "rowwise"


def normalize(value: Any) -> Any:
    """JSON round-trip (records are saved that way; ``allow_nan=False``)."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def roster_row(ep: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "world_seed": int(ep["world_seed"]),
        "mix": ep["mix"],
        "slots": [{"member_sha256": s} for s in ep["roster_member_sha256s"]],
    }


def _prefix_block(
    tees: List[Any], horizon: int, prefix_frames: int, started: float
) -> Optional[Dict[str, Any]]:
    """The tee's inner H``prefix_frames`` result (``None`` when the episode is not longer)."""
    if len(tees) != 1:
        raise RuntimeError(f"expected one evaluation accumulator, saw {len(tees)}")
    tee = tees[0]
    if prefix_frames >= horizon:
        if tee.prefix is not None:
            raise RuntimeError("a prefix accumulator exists for a non-nested episode")
        return None
    if tee.prefix is None or tee.prefix_clock is None:
        raise RuntimeError("the prefix accumulator did not complete")
    return {
        "frames": prefix_frames,
        "record": normalize(tee.prefix.result()),
        "wall_seconds_at_prefix": tee.prefix_clock - started,
    }


def play_simd(
    ep: Mapping[str, Any],
    arm: Mapping[str, Any],
    lookup: Mapping[str, Any],
    profile: Any,
    *,
    prefix_frames: int,
    stride: int,
    monitor: Any = None,
) -> Dict[str, Any]:
    """Play one SIMD episode of ``arm`` on ``ep``'s world; return the validated entry."""
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.simd_env import eval_engine
    from src.simd_env.vector61_policy import vector61_provenance

    horizon = int(ep["horizon"])
    if horizon != int(profile.scored_horizon):
        raise ValueError("episode horizon differs from the profile's scored horizon")
    seed = int(ep["world_seed"])
    row = roster_row(ep)
    roster = [lookup[s] for s in ep["roster_member_sha256s"]]
    hero = lookup[arms_mod.checkpoint_sha256(arm)]
    variant, lam, ref = arms_mod.veto_triplet(arm)
    method = arms_mod.arm_method(arm)
    provenance = vector61_provenance(VECTOR61_FORWARD, variant or False, lam, ref)
    started = time.perf_counter()
    with ExitStack() as stack:
        observers: List[Any] = []
        growth_recorder = None
        if arm["kind"] == "growth":
            from research.growth_ceiling_20261003 import growth

            growth_recorder = growth.GrowthRecorder(1, horizon)
            stack.enter_context(growth.growth_capture(arm["growth_arm"], growth_recorder))
            observers.append(growth_recorder.observe_frame)
        policies = stack.enter_context(vector61_policy_registry())
        tees = stack.enter_context(prefix_tee(eval_engine, prefix_frames))

        def on_prefix() -> Dict[str, Any]:
            return {
                **hero_veto_snapshot(policies, variant),
                "wall_seconds": time.perf_counter() - started,
            }

        recorder = LH1Recorder(stride, horizon, prefix_frames, on_prefix=on_prefix, monitor=monitor)
        observers.append(recorder)

        def observe(payload: Mapping[str, Any]) -> None:
            for observer in observers:
                observer(payload)

        records = eval_engine.run_simd_eval(
            hero,
            roster,
            horizon,
            [seed],
            profile=profile,
            opponent_specs_by_world={seed: roster},
            world_identities={seed: _expected_world_identity(row)},
            mix_id=ep["mix"],
            frame_observer=observe,
            vector61=True,
            hero_safety_veto=variant or False,
            vector61_forward=VECTOR61_FORWARD,
            hero_safety_veto_lambda=lam,
            hero_safety_veto_reference_lambda=ref,
        )
        prefix = _prefix_block(tees, horizon, prefix_frames, started)
    wall = time.perf_counter() - started
    record = normalize(records[0])
    captured = recorder.result()
    # --- validation against the record (fail closed) ---
    if captured["frames_observed"] != horizon:
        raise RuntimeError(f"observer saw {captured['frames_observed']} of {horizon} frames")
    if growth_recorder is not None and growth_recorder.frames_observed != horizon:
        raise RuntimeError("the growth recorder did not see every frame")
    if int(record["seed"]) != seed:
        raise RuntimeError("record seed differs from the episode")
    if record.get("vector61_policy") != normalize(provenance):
        raise RuntimeError(f"vector61 provenance differs: {record.get('vector61_policy')}")
    probe = record.get("probes", {}).get("safety_veto")
    if (probe or {}).get("method") != method and not (method is None and probe is None):
        raise RuntimeError(f"hero veto method {probe and probe.get('method')} != {method}")
    trajectory = captured["trajectory"]
    if trajectory["final"]["mass_sum"] / horizon != float(record["mass_integral"]):
        raise RuntimeError("observer mass sum differs from the record's mass integral")
    if (trajectory["death_frame"] is not None) != (int(record["deaths"]) >= 1):
        raise RuntimeError("observer death differs from the record")
    if prefix is not None:
        observed = captured["prefix_observer"]
        if observed["mass_sum"] / prefix_frames != float(prefix["record"]["mass_integral"]):
            raise RuntimeError("prefix tee mass differs from the observer's prefix mass")
        if (observed["death_frame"] is not None) != (int(prefix["record"]["deaths"]) >= 1):
            raise RuntimeError("prefix tee death differs from the observer's prefix death")
    return {
        "arm_spec": dict(arm),
        "mix": ep["mix"],
        "world_index": int(ep["world_index"]),
        "world_seed": seed,
        "roster_member_sha256s": list(ep["roster_member_sha256s"]),
        "hero_sha256": arms_mod.checkpoint_sha256(arm),
        "horizon": horizon,
        "engine": "simd",
        "safety_veto_method": method,
        "record": record,
        "trajectory": trajectory,
        "hazard": captured["hazard"],
        "hazard_split": captured["hazard_split"],
        "pre_post_mass_mismatch": captured["pre_post_mass_mismatch"],
        "prefix": prefix,
        "prefix_observer": normalize(captured["prefix_observer"]),
        "wall_seconds": wall,
    }


def play_live(
    ep: Mapping[str, Any],
    arm: Mapping[str, Any],
    lookup: Mapping[str, Any],
    profile: Any,
    *,
    prefix_frames: int,
    monitor: Any = None,
    monitor_every: int = 50,
) -> Dict[str, Any]:
    """Play one live-engine episode of a vector61 ``arm`` (the calibration's parity check).

    ``monitor`` (the shard's AC/lid ``SafetyMonitor``) is polled every ``monitor_every``
    frames through the prefix tee, as the SIMD recorder does, so a live episode pauses
    mid-episode too. The pause seconds before the prefix and in total are recorded so the
    live cost ratio (K4) is computed on active time.
    """
    from research.apex_safety_20260926 import dev_screen as ds
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts import tournament_eval

    if arm["kind"] != "vector61":
        raise ValueError("live episodes are defined for vector61 arms only")
    horizon = int(ep["horizon"])
    if horizon != int(profile.scored_horizon):
        raise ValueError("episode horizon differs from the profile's scored horizon")
    seed = int(ep["world_seed"])
    row = roster_row(ep)
    roster = [lookup[s] for s in ep["roster_member_sha256s"]]
    hero = lookup[arms_mod.checkpoint_sha256(arm)]
    install = arms_mod.live_installer(arm)
    method = arms_mod.arm_method(arm)
    if monitor_every < 1:
        raise ValueError("monitor_every must be >= 1")
    paused0 = float(monitor.paused_seconds) if monitor is not None else 0.0
    paused_at_prefix: List[float] = []

    def paused() -> float:
        return float(monitor.paused_seconds) - paused0 if monitor is not None else 0.0

    def on_frame(frame: int) -> None:
        if frame == prefix_frames:
            paused_at_prefix.append(paused())
        if monitor is not None and frame % monitor_every == 0:
            monitor.wait_if_unsafe()

    started = time.perf_counter()
    with ExitStack() as stack:
        installed = stack.enter_context(ds.hero_veto_installer(install))
        tees = stack.enter_context(prefix_tee(tournament_eval, prefix_frames, on_frame=on_frame))
        record = tournament_eval.rollout(
            hero,
            roster,
            horizon,
            seed,
            profile=profile,
            world_identity=_expected_world_identity(row),
            mix_id=ep["mix"],
            hero_safety_veto=install is not None,
        )
        prefix = _prefix_block(tees, horizon, prefix_frames, started)
    wall = time.perf_counter() - started
    if prefix is not None:
        prefix["paused_seconds_at_prefix"] = paused_at_prefix[0] if paused_at_prefix else None
    record = normalize(record)
    if int(record["seed"]) != seed:
        raise RuntimeError("record seed differs from the episode")
    probe = record.get("probes", {}).get("safety_veto")
    if (probe or {}).get("method") != method and not (method is None and probe is None):
        raise RuntimeError(f"hero veto method {probe and probe.get('method')} != {method}")
    diagnostics = getattr(installed[-1], "diagnostics_record", None) if installed else None
    return {
        "arm_spec": dict(arm),
        "mix": ep["mix"],
        "world_index": int(ep["world_index"]),
        "world_seed": seed,
        "roster_member_sha256s": list(ep["roster_member_sha256s"]),
        "hero_sha256": arms_mod.checkpoint_sha256(arm),
        "horizon": horizon,
        "engine": "live",
        "safety_veto_method": method,
        "record": record,
        "veto_diagnostics": normalize(diagnostics()) if callable(diagnostics) else None,
        "prefix": prefix,
        "wall_seconds": wall,
        "paused_seconds": paused(),
    }
