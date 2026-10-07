#!/usr/bin/env python3
"""FRP-v5-H step 0 for both arms.

* **C** (control): the served incumbent frp3-s12, read in place and re-verified (FRP-v4's step 0;
  never rewritten).
* **H5** (horizon bundle): ``write`` builds frp3-s12 with ``value_stream.2`` and
  ``advantage_stream.2`` (weights and biases, online and target state dicts) multiplied by
  :data:`spec.H5_HEAD_FACTOR` (2.0) and the learner contract's gamma rebased to 0.995 in every
  contract location the resume validator reads (``rebase_checkpoint.set_in_apex_config``). x2 is
  exact in binary floating point, so the dueling Q is exactly ``2 x Q_frp3`` on every input, every
  greedy argmax is unchanged, and v8's range-normalised ``(q - max) / max(|max - min|, 1e-6)`` is
  unchanged except for raw Q ranges below 5e-7 (F1' checks step-0 decision identity directly). The
  source's optimizer state is dropped: the file only seeds a weights-only resume (fresh Adam,
  target = online). Gamma itself is applied by the run's config (actors and learner); the
  rebased contract key is required because ``ApexLearner.load_state_dict`` validates the
  checkpoint's gamma against the config on every resume (weights-only included). Other stale
  metadata copied from frp3-s12 (``apex_recipe.gamma`` 0.99, ``*.target_update_freq`` 2500) is
  not read by the weights-only resume or the eval loaders; the manifest records it.

Verification before writing (fail closed): the source hashes to frp3-s12's sha256 and declares
the 61/512/6/3/0.99 contract; every non-head tensor is unchanged and every head tensor equals
``2 x source``; ``torch.equal(Q_new, 2 x Q_old)`` batched and row-wise on a fixed probe set with
identical argmax; after writing, the eval loader reproduces it and every contract location reads
gamma 0.995. Output is create-only (``<out-dir>`` must not exist) with ``manifest.json``.

Usage::

    ./venv/bin/python -m research.frp_v5h_20261008.step0 write
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, Optional, Sequence  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5h_20261008 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/step0-h5/v1"
STATE_KEYS = ("dqn_state_dict", "target_dqn_state_dict")
PROBE_SEED = 20261004  # FRP-v2/v3/v4's probe seed
PROBE_RANDOM = 4096
SLOT_TIMEOUT_SECONDS = 600.0


def contract_problems(checkpoint: Dict[str, Any], arm: str) -> list:
    problems = []
    for key, expected in spec.contract(arm).items():
        value = checkpoint.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"{key}={value!r} (expected {expected})")
    return problems


def contract_locations_gamma(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """gamma in every contract location the resume validator may read (missing -> absent)."""
    out: Dict[str, Any] = {"top": checkpoint.get("gamma")}
    if isinstance(checkpoint.get("apex_config"), dict):
        out["apex_config"] = checkpoint["apex_config"].get("gamma")
    if isinstance(checkpoint.get("config"), dict) and "gamma" in checkpoint["config"]:
        out["config"] = checkpoint["config"].get("gamma")
    return out


def load_step0(checkpoint_dir: Optional[Path] = None, arm: str = spec.ARM_C) -> Dict[str, Any]:
    """``{"checkpoint": {"path", "sha256"}, "contract", "provenance", ...}`` of ``arm``'s step 0,
    re-verified (raises)."""
    import torch

    if arm == spec.ARM_H5:
        manifest = load_h5_manifest()
        path = Path(manifest["checkpoint"]["path"])
        digest = manifest["checkpoint"]["sha256"]
        rescale = f"value/advantage output layers x{spec.H5_HEAD_FACTOR} (step0.py manifest)"
    else:
        path = spec.step0_path(checkpoint_dir, arm=spec.ARM_C)
        if not path.is_file():
            raise FileNotFoundError(f"step-0 checkpoint {path} is missing")
        digest = common.sha256_file(path)
        if digest != spec.STEP0_SHA256:
            raise ValueError(
                f"step-0 checkpoint {path} hashes to {digest}, not {spec.STEP0_SHA256}"
            )
        rescale = "none (frp3-s12 already carries the 0.25 head / reward scale)"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    problems = contract_problems(blob, arm)
    if problems:
        raise ValueError(f"{arm} step-0 contract: {problems}")
    if "dqn_state_dict" not in blob:
        raise ValueError("step-0 checkpoint has no dqn_state_dict")
    return {
        "arm": arm,
        "checkpoint": {"path": str(path), "sha256": digest},
        "contract": {k: blob.get(k) for k in spec.CONTRACT},
        "provenance": dict(spec.STEP0_PROVENANCE),
        "rescale": rescale,
    }


def load_h5_manifest(step0_dir: Path = spec.STEP0_DIR) -> Dict[str, Any]:
    """The H5 step-0 manifest, re-verified (checkpoint still hashes to the manifest sha)."""
    manifest = common.read_json(Path(step0_dir) / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    if path != spec.step0_path(arm=spec.ARM_H5):
        raise ValueError(f"H5 step-0 path {path} is not {spec.step0_path(arm=spec.ARM_H5)}")
    if common.sha256_file(path) != manifest["checkpoint"]["sha256"]:
        raise ValueError(f"H5 step-0 checkpoint {path} no longer matches its manifest")
    if manifest["source"]["sha256"] != spec.FRP3_SHA256:
        raise ValueError("H5 step-0 manifest's source is not frp3-s12")
    if float(manifest["factor"]) != spec.H5_HEAD_FACTOR:
        raise ValueError("H5 step-0 manifest's head factor is not 2.0")
    if float(manifest["gamma"]) != spec.GAMMAS[spec.ARM_H5]:
        raise ValueError("H5 step-0 manifest's gamma is not 0.995")
    return manifest


def rescale_checkpoint(source: Dict[str, Any], factor: float = spec.H5_HEAD_FACTOR) -> Dict:
    """A deep copy of ``source`` with the head tensors of every state dict scaled and the
    contract gamma rebased (``rebase_checkpoint.set_in_apex_config``)."""
    from src.scripts.rebase_checkpoint import set_in_apex_config

    out = copy.deepcopy(source)
    for key in STATE_KEYS:
        if key not in out:
            continue
        for name in spec.HEAD_KEYS:
            out[key][name] = out[key][name] * factor
    out.pop("optimizer_state_dict", None)
    set_in_apex_config(out, "gamma", float(spec.GAMMAS[spec.ARM_H5]))
    return out


def probe_states(input_size: int):
    """A fixed probe set: N(0,1), U(-1,1), zeros, ones, +-4 extremes (FRP-v2/v3/v4's probe)."""
    import torch

    generator = torch.Generator().manual_seed(PROBE_SEED)
    normal = torch.randn(PROBE_RANDOM, input_size, generator=generator)
    uniform = torch.rand(PROBE_RANDOM, input_size, generator=generator) * 2.0 - 1.0
    fixed = torch.stack(
        [
            torch.zeros(input_size),
            torch.ones(input_size),
            torch.full((input_size,), 4.0),
            torch.full((input_size,), -4.0),
        ]
    )
    return torch.cat([normal, uniform, fixed]).float()


def verify(source: Dict[str, Any], scaled: Dict[str, Any], factor: float) -> Dict[str, Any]:
    """Tensor-level and Q-level exactness checks (raises on any failure)."""
    import torch

    from src.model.apex_network import ApexNetwork

    tensors_checked = 0
    for key in STATE_KEYS:
        if key not in source:
            continue
        for name, value in source[key].items():
            expected = value * factor if name in spec.HEAD_KEYS else value
            if not torch.equal(scaled[key][name], expected):
                raise ValueError(f"{key}.{name} is not the expected (scaled) tensor")
            tensors_checked += 1
    dims = (spec.CONTRACT["input_size"], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"])
    old_net, new_net = ApexNetwork(*dims), ApexNetwork(*dims)
    old_net.load_state_dict(source["dqn_state_dict"])
    new_net.load_state_dict(scaled["dqn_state_dict"])
    old_net.eval()
    new_net.eval()
    states = probe_states(dims[0])
    with torch.no_grad():
        q_old = old_net(states)
        q_new = new_net(states)
        rowwise_equal = all(
            torch.equal(new_net(states[i : i + 1]), old_net(states[i : i + 1]) * factor)
            for i in range(0, states.shape[0], 97)
        )
    batched_equal = bool(torch.equal(q_new, q_old * factor))
    argmax_equal = bool(torch.equal(q_new.argmax(dim=1), q_old.argmax(dim=1)))
    if not (batched_equal and rowwise_equal and argmax_equal):
        raise ValueError(
            f"Q is not exactly {factor} x the source (batched={batched_equal}, "
            f"rowwise={rowwise_equal}, argmax={argmax_equal})"
        )
    q_range = (q_old.max(dim=1).values - q_old.min(dim=1).values).min()
    gammas = contract_locations_gamma(scaled)
    if any(float(v) != spec.GAMMAS[spec.ARM_H5] for v in gammas.values()):
        raise ValueError(f"contract gamma not rebased everywhere: {gammas}")
    return {
        "tensors_checked": tensors_checked,
        "probe_states": int(states.shape[0]),
        "probe_seed": PROBE_SEED,
        "q_batched_equal_scaled": batched_equal,
        "q_rowwise_equal_scaled": rowwise_equal,
        "argmax_identical": argmax_equal,
        "max_abs_q_source": float(q_old.abs().max()),
        "min_q_range_source": float(q_range),
        "contract_gamma_locations": gammas,
    }


def verify_eval_loader(path: Path, source: Dict[str, Any], factor: float) -> Dict[str, Any]:
    """The eval loader reads the written file to the same scaled network."""
    import torch

    from src.model.apex_network import ApexNetwork
    from src.scripts.tournament_eval import build_policy_from_checkpoint

    policy = build_policy_from_checkpoint(str(path))
    dims = (spec.CONTRACT["input_size"], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"])
    old_net = ApexNetwork(*dims)
    old_net.load_state_dict(source["dqn_state_dict"])
    old_net.eval()
    states = probe_states(dims[0])
    with torch.no_grad():
        equal = bool(torch.equal(policy.dqn(states), old_net(states) * factor))
    if not equal:
        raise ValueError("the eval loader does not reproduce 2 x the source Q")
    return {"eval_loader_q_equal_scaled": equal}


def write_step0(source_path: Path, out_dir: Path) -> int:
    """Rescale, rebase, verify and write the H5 step-0 checkpoint (the caller holds a slot)."""
    import torch

    torch.set_num_threads(1)
    source_sha = common.sha256_file(source_path)
    if source_sha != spec.FRP3_SHA256:
        return common.die(f"source sha256 {source_sha} is not frp3-s12 {spec.FRP3_SHA256}")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    problems = contract_problems(source, spec.ARM_C)
    if problems:
        return common.die(f"source contract mismatch: {problems}")
    scaled = rescale_checkpoint(source, spec.H5_HEAD_FACTOR)
    scaled["frp_v5h_step0"] = {
        "factor": spec.H5_HEAD_FACTOR,
        "head_keys": list(spec.HEAD_KEYS),
        "gamma": spec.GAMMAS[spec.ARM_H5],
        "parent": {"name": spec.FRP3_NAME, "sha256": source_sha},
        "optimizer_state_dropped": True,
    }
    checks = verify(source, scaled, spec.H5_HEAD_FACTOR)
    if contract_problems(scaled, spec.ARM_H5):
        return common.die(f"H5 checkpoint contract wrong: {contract_problems(scaled, spec.ARM_H5)}")
    out_dir.mkdir(parents=True)
    path = out_dir / spec.H5_STEP0_NAME
    with path.open("xb") as stream:
        torch.save(scaled, stream)
    sha = common.sha256_file(path)
    with (out_dir / f"{spec.H5_STEP0_NAME}.sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha}  {spec.H5_STEP0_NAME}\n")
    checks.update(verify_eval_loader(path, source, spec.H5_HEAD_FACTOR))
    reread = torch.load(path, map_location="cpu", weights_only=False)
    if contract_problems(reread, spec.ARM_H5):
        raise ValueError("written H5 checkpoint does not carry the H5 contract")
    manifest = {
        "schema": SCHEMA,
        "created_utc": common.utc_now(),
        "git": common.git_state(),
        "source": {"path": str(Path(source_path).resolve()), "sha256": source_sha},
        "checkpoint": {"path": str(path), "sha256": sha},
        "factor": spec.H5_HEAD_FACTOR,
        "gamma": spec.GAMMAS[spec.ARM_H5],
        "head_keys": list(spec.HEAD_KEYS),
        "contract": {k: reread.get(k) for k in spec.CONTRACT},
        "stale_metadata_not_read": {
            "apex_recipe.gamma": (reread.get("apex_recipe") or {}).get("gamma"),
            "apex_config.target_update_freq": (reread.get("apex_config") or {}).get(
                "target_update_freq"
            ),
            "config.target_update_freq": (reread.get("config") or {}).get("target_update_freq"),
            "note": "copied from frp3-s12; not read by the weights-only resume or eval loaders",
        },
        "verification": checks,
    }
    common.write_new_json(out_dir / "manifest.json", manifest)
    print(f"[frp-v5h] H5 step-0 checkpoint {path} sha256 {sha}: {checks}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write", help="write the H5 step-0 checkpoint (create-only)")
    write.add_argument("--out-dir", type=Path, default=spec.STEP0_DIR)
    sub.add_parser("verify", help="re-verify both arms' step 0")
    args = parser.parse_args(argv)
    if args.command == "verify":
        for arm in spec.ARMS:
            print(arm, load_step0(arm=arm)["checkpoint"])
        return 0
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        return common.die(f"refusing: {out_dir} already exists (create-only)")
    if out_dir.resolve() != spec.STEP0_DIR.resolve():
        return common.die(f"refusing: the H5 step 0 lives at {spec.STEP0_DIR}")
    source = spec.step0_path(arm=spec.ARM_C)
    if common.sha256_file(source) != spec.FRP3_SHA256:
        return common.die(f"{source} is not frp3-s12")
    with common.guarded_slots(1, SLOT_TIMEOUT_SECONDS):
        return write_step0(source, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
