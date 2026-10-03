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

Optional keys (absent = the defaults every original wrapper keeps):

* ``domain``: the world-seed domain :mod:`research.runpod_fanout.jobgen` uses when no
  ``--domain`` is given (default: the module's ``DOMAIN``). Fresh banks set their own so
  their worlds cannot silently reuse the screen's namespace.
* ``engines``: engines this wrapper may run (default :data:`jobspec.ENGINES`).
* ``max_horizon``: largest allowed horizon (default :data:`jobspec.MAX_HORIZON` = 5000).
  Only the profile's ``scored_horizon`` changes; the pinned H5000 profile is untouched.
* ``trajectory_stride``: SIMD only. Adds ``entry["trajectory"]``, the hero's mass,
  segment count and cumulative food/boost/kill/mass-lost counters every ``stride``
  frames, captured read-only through ``run_simd_eval``'s ``frame_observer`` seam.
"""

from __future__ import annotations

from typing import Any, Dict

# Scripted anchors (src.evaluation.strict_promotion.scripted_agent; pinned by a test).
SCRIPTED_SHA256 = {
    "e1202f168b09b1b5ca94dbdcfafb511206595f834b9af8110afaee06de78dd41": "greedy_food",
    "ae30b423bef16f0cf99eae0322b6f19cf1eb1f24d2cf4c8c207a7551ffc045e4": "random_safe",
}
HERO_SHA256 = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"

_V8_SIMD = {"A": ("v7", 4.0, None), "C": ("v7", 4.0, None)}
_V8_SIMD.update({"B": ("v8", 8.0, 4.0), "D": ("v8", 8.0, 4.0)})
# Released v8 (lambda 8, diagnostic reference lambda 4) and v7 (lambda 4) as in the v8 screen.
_V8_ARM = ("v8", 8.0, 4.0)
_V7_ARM = ("v7", 4.0, None)
REFBANK_DOMAIN = "apex-v8-reference-bank-20261003"
LONGH_DOMAIN = "apex-v8-long-horizon-20261003"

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
    # V8 reference bank (Tier-1 diagnostic): B = released v8, A = v7, paired on shared
    # worlds; fresh domain (research/v8_refbank_longh_20261003/preflight.py checks it).
    "apex-veto-v8-refbank-v1": {
        "module": "research.apex_veto_v8_screen_20261002.screen",
        "spec": "make_spec",
        "arms": ("A", "B"),
        "simd": {"A": _V7_ARM, "B": _V8_ARM},
        "tier": "tier1",
        "domain": REFBANK_DOMAIN,
        "engines": ("simd",),
    },
    # V8 long horizon (Tier-1 diagnostic): released v8 only, H up to 20000, trajectories.
    "apex-veto-v8-longh-v1": {
        "module": "research.apex_veto_v8_screen_20261002.screen",
        "spec": "make_spec",
        "arms": ("B",),
        "simd": {"B": _V8_ARM},
        "tier": "tier1",
        "domain": LONGH_DOMAIN,
        "engines": ("simd",),
        "max_horizon": 20000,
        "trajectory_stride": 50,
    },
}
