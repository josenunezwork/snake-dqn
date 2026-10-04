"""LH-1 arm specifications: the fixed incumbent and pluggable candidates (pure + file checks).

An arm spec is a JSON object, stored verbatim in the job file and the intent:

``{"kind": "vector61", ...}`` -- a vector61 (Apex) checkpoint served on the SIMD engine
with rowwise bit-exact forwards, optionally behind a hero safety veto:

* ``checkpoint_sha256`` (required) and ``checkpoint_path`` (required unless the sha256 is
  one of the roster pool's pinned checkpoints, ``dev_screen.POOL``); the file is copied
  into the run directory and its sha256 is re-verified before any episode;
* ``veto``: ``null`` or ``{"variant": "v2"|"v5"|"v7"|"v8", "lambda": ..,
  "reference_lambda": ..}`` exactly as ``run_simd_eval`` resolves it
  (``resolve_safety_veto_spec``). A future variant (for example FRP-v2's v8x) becomes
  usable here once the SIMD engine resolves it; nothing in LH-1 changes.
* ``description``: free text.

``{"kind": "growth", "growth_arm": "T"|"G"|"N"|"H", "description": ..}`` -- the
growth-ceiling study's arm (``research/growth_ceiling_20261003/growth.py``): the champion
behind the released v8(lambda 8) veto (no reference diagnostic, as that study ran it), with
the arm's Q-row transform. The calibration's positive control is ``T``.

The incumbent of every LH-1 screen is fixed: the champion behind v8(lambda 8) with the
diagnostic reference v7(lambda 4), as the v8 screen, reference bank and long-horizon bank
ran it (the reference diagnostic never changes an action).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

CHAMPION_NAME = "champion_a5_freespace_20260621.pth"
CHAMPION_SHA256 = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"
ARM_KINDS = ("vector61", "growth")
LABEL_RE = re.compile(r"^[A-Z][A-Z0-9]{0,7}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
INCUMBENT_LABEL = "I"

INCUMBENT: Dict[str, Any] = {
    "kind": "vector61",
    "description": "released incumbent: champion A5 + v8 space-and-head veto (lambda 8), "
    "diagnostic reference v7 (lambda 4)",
    "checkpoint_sha256": CHAMPION_SHA256,
    "checkpoint_path": None,
    "veto": {"variant": "v8", "lambda": 8.0, "reference_lambda": 4.0},
}
V7_ARM: Dict[str, Any] = {
    "kind": "vector61",
    "description": "previous incumbent: champion A5 + v7 space-preference veto (lambda 4)",
    "checkpoint_sha256": CHAMPION_SHA256,
    "checkpoint_path": None,
    "veto": {"variant": "v7", "lambda": 4.0, "reference_lambda": None},
}
T_ARM: Dict[str, Any] = {
    "kind": "growth",
    "description": "growth-ceiling arm T (food-first among v8-safe moves) behind v8 (lambda 8)",
    "growth_arm": "T",
}
VECTOR61_KEYS = {"kind", "description", "checkpoint_sha256", "checkpoint_path", "veto"}
GROWTH_KEYS = {"kind", "description", "growth_arm"}
VETO_KEYS = {"variant", "lambda", "reference_lambda"}


def pool_sha256s() -> Dict[str, str]:
    """sha256 -> file name of the pinned roster pool (``dev_screen.POOL``)."""
    from research.apex_safety_20260926 import dev_screen as ds

    return {sha: name for name, sha in ds.POOL}


def veto_triplet(arm: Mapping[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """``(variant, lambda, reference_lambda)`` the arm's hero veto runs with."""
    if arm["kind"] == "growth":
        from research.growth_ceiling_20261003 import growth

        return growth.VARIANT, float(growth.LAMBDA), None
    veto = arm.get("veto")
    if veto is None:
        return None, None, None
    lam = veto.get("lambda")
    ref = veto.get("reference_lambda")
    return (
        str(veto["variant"]),
        None if lam is None else float(lam),
        None if ref is None else float(ref),
    )


def veto_spec(arm: Mapping[str, Any]) -> Any:
    """The resolved ``SafetyVetoSpec`` (``None`` = no veto); raises on an invalid veto."""
    from src.simd_env.vector61_policy import resolve_safety_veto_spec

    variant, lam, ref = veto_triplet(arm)
    if variant is None:
        return None
    return resolve_safety_veto_spec(variant, lam, ref)


def checkpoint_sha256(arm: Mapping[str, Any]) -> str:
    return CHAMPION_SHA256 if arm["kind"] == "growth" else str(arm["checkpoint_sha256"])


def validate_arm(arm: Any) -> List[str]:
    """Problems with an arm spec's shape (no file access; empty = valid shape)."""
    if not isinstance(arm, Mapping) or arm.get("kind") not in ARM_KINDS:
        return [f"arm kind must be one of {ARM_KINDS}"]
    errors: List[str] = []
    if not isinstance(arm.get("description"), str) or not arm["description"].strip():
        errors.append("description must be a non-empty string")
    if arm["kind"] == "growth":
        from research.growth_ceiling_20261003 import growth

        if set(arm) != GROWTH_KEYS:
            errors.append(f"growth arm keys must be exactly {sorted(GROWTH_KEYS)}")
        if arm.get("growth_arm") not in growth.ARMS:
            errors.append(f"growth_arm must be one of {sorted(growth.ARMS)}")
        return errors
    if set(arm) != VECTOR61_KEYS:
        errors.append(f"vector61 arm keys must be exactly {sorted(VECTOR61_KEYS)}")
        return errors
    sha = arm["checkpoint_sha256"]
    if not isinstance(sha, str) or not SHA_RE.match(sha):
        errors.append("checkpoint_sha256 must be a lowercase sha256")
    path = arm["checkpoint_path"]
    if path is None:
        if sha not in pool_sha256s():
            errors.append("checkpoint_path is required for a checkpoint outside the roster pool")
    elif not isinstance(path, str) or not path:
        errors.append("checkpoint_path must be null or a path string")
    veto = arm["veto"]
    if veto is not None:
        if not isinstance(veto, Mapping) or set(veto) != VETO_KEYS:
            errors.append(f"veto must be null or an object with keys {sorted(VETO_KEYS)}")
        else:
            try:
                veto_spec(arm)
            except (TypeError, ValueError) as exc:
                errors.append(f"veto does not resolve: {exc}")
    return errors


def arm_method(arm: Mapping[str, Any]) -> Optional[str]:
    """The veto method string the hero's probe must carry (``None`` without a veto)."""
    spec = veto_spec(arm)
    return None if spec is None else spec.method


def checkpoint_source(arm: Mapping[str, Any], checkpoint_dir: Path) -> Path:
    """Where the arm's checkpoint is read from before it is snapshotted."""
    sha = checkpoint_sha256(arm)
    pool = pool_sha256s()
    if arm["kind"] == "growth" or arm.get("checkpoint_path") is None:
        return Path(checkpoint_dir) / pool[sha]
    return Path(arm["checkpoint_path"])


def live_installer(arm: Mapping[str, Any]) -> Any:
    """The live hero veto installer for a vector61 arm (``None`` = no veto).

    v7/v8 use the live hooks the screens install (``install_space_preference_veto`` /
    ``install_space_and_head_veto``); other variants are not offered on the live engine
    here (LH-1 runs on SIMD; live episodes exist only for the calibration's parity check).
    """
    if arm["kind"] != "vector61":
        raise ValueError("live episodes are defined for vector61 arms only")
    variant, lam, ref = veto_triplet(arm)
    if variant is None:
        return None
    if variant == "v7":
        from src.evaluation.safety_veto_v7 import install_space_preference_veto

        return lambda hero: install_space_preference_veto(hero, lam)
    if variant == "v8":
        from src.evaluation.safety_veto_v8 import install_space_and_head_veto

        return lambda hero: install_space_and_head_veto(hero, lam, reference_lambda=ref)
    raise ValueError(f"no live installer for veto variant {variant!r}")
