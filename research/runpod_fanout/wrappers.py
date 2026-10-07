"""Registry of Tier-1 episode wrappers the fan-out runner may execute (pure data).

A wrapper names an existing screen/sweep harness whose ``ScreenSpec`` decides the arm's
veto and the entry schema; :mod:`research.runpod_fanout.episode` builds it and calls the
harness's own ``dev_screen.run_episode`` (live) so the records equal a local screen's.
Strict gates and serving qualification are deliberately absent and are refused by name
(:data:`research.runpod_fanout.jobspec` checks ``forbidden_name_fragments``).

``spec`` is ``(module, factory)``: ``factory`` is ``"make_spec"`` (called as
``make_spec(module.DOMAIN, {})``), ``"build_spec:<lambda>"`` (``build_spec(DOMAIN, lam, {})``)
or ``"SPEC"`` (the module attribute). ``simd`` maps arm -> ``(variant, lambda,
reference_lambda)`` for ``engine: simd``; a wrapper without it is live-only.

Optional keys (absent = the defaults every original wrapper keeps; the names follow the
``rp-bank-long`` branch so the two extensions merge cleanly):

* ``engines``: engines this wrapper may run (default :data:`jobspec.ENGINES`).
* ``max_horizon``: largest allowed horizon (default :data:`jobspec.MAX_HORIZON` = 5000).
* ``kind: "unit"``: one job episode is one STUDY UNIT of up to ``max_unit_worlds`` worlds
  played in ONE batched call by the study's own code (``module.run_unit_episode(spec,
  ckpt_dir)``); the episode carries a ``unit`` object (see :mod:`.jobspec`) and its record
  is a bundle of the study's own per-world entries. ``heroes`` maps arm -> the study's hero
  label, ``tiers`` the allowed study tiers. The job-level key (``<arm>-<mix>-<world_seed>``)
  uses the unit's FIRST world, so every arm and control of the same world batch shares one
  world unit (:mod:`.platform_rule`): one worker, one CPU model.
* ``seconds_model``: ``{"fixed", "per_world_frame"}`` pod-equivalent seconds of one episode
  (``fixed + per_world_frame x horizon x worlds``) replacing the policy's per-episode
  estimate for this wrapper (planning, job timeouts).
"""

from __future__ import annotations

from typing import Any, Dict

# Scripted anchors (src.evaluation.strict_promotion.scripted_agent; pinned by a test).
SCRIPTED_SHA256 = {
    "e1202f168b09b1b5ca94dbdcfafb511206595f834b9af8110afaee06de78dd41": "greedy_food",
    "ae30b423bef16f0cf99eae0322b6f19cf1eb1f24d2cf4c8c207a7551ffc045e4": "random_safe",
}
HERO_SHA256 = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"

FRP_V3_PHASE_R = "frp-v3-phase-r-v1"

_V8_SIMD = {"A": ("v7", 4.0, None), "C": ("v7", 4.0, None)}
_V8_SIMD.update({"B": ("v8", 8.0, 4.0), "D": ("v8", 8.0, 4.0)})

WRAPPERS: Dict[str, Dict[str, Any]] = {
    "apex-veto-v8-screen-v1": {
        "module": "research.apex_veto_v8_screen_20261002.screen",
        "spec": "make_spec",
        "arms": ("A", "B", "C", "D"),
        "simd": _V8_SIMD,
        "tier": "tier1",
    },
    "apex-veto-v7-screen-v1": {
        "module": "research.apex_veto_v7_screen_20261002.screen",
        "spec": "build_spec:4.0",
        "arms": ("A", "B", "C", "D"),
        "simd": None,
        "tier": "tier1",
    },
    "apex-veto-v8-dev-v1": {
        "module": "research.apex_veto_v8_lambda_sweep_20261002.sweep",
        "spec": "SPEC",
        "arms": ("A", "H400", "H800", "H1600", "R"),
        "simd": None,
        "tier": "tier1",
    },
    "apex-veto-v7-dev-v1": {
        "module": "research.apex_veto_v7_lambda_sweep_20261002.sweep",
        "spec": "SPEC",
        "arms": ("A", "L100", "L200", "L400", "R"),
        "simd": None,
        "tier": "tier1",
    },
    # FRP-v3 Phase R (Tier-1 screen, owner decision 2026-10-05: train on the Mac, Phase R on
    # RunPod serverless). One episode = one frp-v3 ``evaluate.Unit`` (one hero, one seed, one
    # mix, <= 8 worlds, nested H10000 with the exact H5000 prefix, or a direct-H5000 prefix
    # control), played by frp-v3's own ``evaluate.run_unit`` with v8(8) on both arms on the
    # SIMD engine; the record bundles the frp-v3 entries (research/frp_v3_phaser_rp).
    FRP_V3_PHASE_R: {
        "module": "research.frp_v3_phaser_rp.unit_episode",
        "kind": "unit",
        "arms": ("INC", "M60", "M30"),
        "heroes": {"INC": "incumbent", "M60": "M3@60000", "M30": "M3@30000"},
        "tiers": (1, 2),
        "simd": None,
        "engines": ("simd",),
        "max_horizon": 10000,
        "max_unit_worlds": 8,
        # Pod-equivalent seconds (the serverless planner multiplies by episode_time_factor
        # 1.5): 3.0 x the Mac's measured cost, i.e. a serverless estimate of 4.5 x the Mac
        # per slot (measured: SIMD v8 H10000 one world, EPYC 7352 median 146 s vs the Mac's
        # ~35 s = 4.1x; EPYC 9254 1.7x). Mac: FRP-v2 Phase 2 (same units) nested 8-world
        # H10000 mean 255.5 s, direct H5000 controls 17.6 s -> 1.74 + 0.003172 s/world-frame.
        "seconds_model": {"fixed": 15.0, "per_world_frame": 0.0095},
        "tier": "tier1",
    },
}
