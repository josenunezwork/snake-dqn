#!/usr/bin/env python3
"""FRP-v5-S step 0 for both arms (README "Step 0"; owner decision D2).

* **C** (control): its config's existing step 0, read in place and sha-verified: switch OFF ->
  frp3-s12 (``saved_snakes/frp3_m3_s12_u60000_20261005.pth``); switch ON -> FRP-v5-H's H5 step 0
  (``frp-v5h-20261008/step0/frp3_s12_head2_gamma0995.pth``, re-verified through FRP-v5-H's own
  manifest loader). Never rewritten.
* **S** (sight): ``write`` builds ``widen(C's step 0)`` with
  ``src.scripts.widen_input.widen_checkpoint_for_sight``: 6 zero columns appended to
  ``feature_layer.0.weight`` of the online and target state dicts (61 -> 67), every other tensor
  untouched, ``input_size`` 67 in every contract location, a ``state_layout`` key, optimizer state
  and memories dropped (weights-only resume: fresh Adam, target = online), reward contract kept.

Verification before writing (fail closed): the source hashes to C's pinned sha256 and carries C's
contract under the recorded switch; every non-first-layer tensor is ``torch.equal`` to the source
(online and target); first-layer columns 0-60 equal, 61-66 exactly 0.0; the S contract (input_size
67 everywhere, gamma per switch, n-step 3, hidden 512, output 6); ``torch.equal(Q_S(x67),
Q_C(x61))`` and identical argmax, row-wise (batch 1, contiguous: the live call shape) and batched
(256), on (a) EVERY E0 recorded decision state with its recorded six inputs (``x61 = state``,
``x67 = concat(state, float32(s))``) and (b) a fixed random probe set (seed 20261009, 4096 rows,
random sight columns in [0, 2]). After writing, ``tournament_eval.build_policy_from_checkpoint``
and ``InferenceAgent.from_checkpoint`` load the file as 67-D and reproduce the same Q on a probe
subset. Output is create-only (``<out-dir>`` must not exist) with ``manifest.json``.

Usage::

    ./venv/bin/python -m research.frp_v5s2_20261009.step0 write
    ./venv/bin/python -m research.frp_v5s2_20261009.step0 verify
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, Optional, Sequence, Tuple  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/step0-s/v1"
STATE_KEYS = ("dqn_state_dict", "target_dqn_state_dict")
FIRST_LAYER = "feature_layer.0.weight"
PROBE_SEED = 20261009
PROBE_ROWS = 4096
PROBE_SIGHT_RANGE = (0.0, 2.0)
BATCH = 256
LOADER_PROBE_ROWS = 512
SLOT_TIMEOUT_SECONDS = 600.0


class Step0Error(ValueError):
    """A step-0 checkpoint does not verify."""


# ----------------------------------------------------------------- contracts
def contract_problems(checkpoint: Dict[str, Any], arm: str, switch: str) -> list:
    problems = []
    for key, expected in spec.contract(arm, switch).items():
        value = checkpoint.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"{key}={value!r} (expected {expected})")
    return problems


def contract_locations(checkpoint: Dict[str, Any], key: str) -> Dict[str, Any]:
    """``key`` in every contract location the resume validator may read (absent -> omitted)."""
    out: Dict[str, Any] = {"top": checkpoint.get(key)}
    for blob in ("apex_config", "config"):
        if isinstance(checkpoint.get(blob), dict) and key in checkpoint[blob]:
            out[blob] = checkpoint[blob].get(key)
    return out


# ----------------------------------------------------------------- C's step 0 (read in place)
def c_step0_path(switch: str) -> Path:
    return spec.step0_path(spec.ARM_C, switch)


def verify_c_source(path: Path, switch: str) -> str:
    """C's step 0 under ``switch``: hashes to the pinned sha (ON: also FRP-v5-H's manifest)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"C step-0 checkpoint {path} is missing")
    digest = common.sha256_file(path)
    if digest != spec.c_step0_sha256(switch):
        raise Step0Error(f"C step 0 {path} hashes to {digest}, not {spec.c_step0_sha256(switch)}")
    if switch == spec.SWITCH_ON:
        from research.frp_v5h_20261008.step0 import load_h5_manifest

        manifest = load_h5_manifest(spec.V5H_H5_STEP0_DIR)
        if manifest["checkpoint"]["sha256"] != spec.V5H_H5_STEP0_SHA256:
            raise Step0Error("FRP-v5-H's H5 step-0 manifest does not record the pinned sha256")
        if Path(manifest["checkpoint"]["path"]).resolve() != path.resolve():
            raise Step0Error("FRP-v5-H's H5 step-0 manifest names another file")
    return digest


def load_s_manifest(switch: str, step0_dir: Path = spec.STEP0_DIR) -> Dict[str, Any]:
    """S's step-0 manifest, re-verified (raises)."""
    manifest = common.read_json(Path(step0_dir) / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    expected = Path(step0_dir) / spec.S_STEP0_NAMES[switch]
    if path != expected:
        raise Step0Error(f"S step-0 path {path} is not {expected} (switch {switch})")
    if common.sha256_file(path) != manifest["checkpoint"]["sha256"]:
        raise Step0Error(f"S step-0 checkpoint {path} no longer matches its manifest")
    if manifest.get("switch", {}).get("value") != switch:
        raise Step0Error("S step-0 manifest was written under another switch value")
    if manifest["source"]["sha256"] != spec.c_step0_sha256(switch):
        raise Step0Error("S step-0 manifest's source is not C's step 0")
    return manifest


def load_step0(
    arm: str, switch_doc: Dict[str, Any], step0_dir: Path = spec.STEP0_DIR
) -> Dict[str, Any]:
    """``{"arm", "checkpoint": {"path", "sha256"}, "contract", ...}`` of ``arm``'s step 0 under
    the recorded switch, re-verified (raises)."""
    import torch

    switch = switch_doc["value"]
    if arm == spec.ARM_C:
        path = c_step0_path(switch)
        digest = verify_c_source(path, switch)
        note = "frp3-s12 in place" if switch == spec.SWITCH_OFF else "FRP-v5-H H5 step 0 in place"
    elif arm == spec.ARM_S:
        manifest = load_s_manifest(switch, step0_dir)
        if manifest["switch"].get("sha256") != switch_doc["sha256"]:
            raise Step0Error("S step 0 was written under another horizon switch record")
        path = Path(manifest["checkpoint"]["path"])
        digest = manifest["checkpoint"]["sha256"]
        note = "widen(C's step 0): zero columns 61-66 (step0.py manifest)"
    else:
        raise ValueError(f"unknown arm {arm!r}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    problems = contract_problems(blob, arm, switch)
    if problems:
        raise Step0Error(f"{arm} step-0 contract under switch {switch}: {problems}")
    if "dqn_state_dict" not in blob:
        raise Step0Error("step-0 checkpoint has no dqn_state_dict")
    return {
        "arm": arm,
        "switch": switch,
        "checkpoint": {"path": str(path), "sha256": digest},
        "contract": {k: blob.get(k) for k in spec.CONTRACT},
        # The frp3-s12 citation plus the file actually read (owner requirement: under switch ON
        # C's step 0 is FRP-v5-H's H5 step 0, not frp3-s12 itself).
        "provenance": {
            **dict(spec.STEP0_PROVENANCE),
            "file_read": {"path": str(path), "sha256": digest},
            "derived_from": (
                "frp3-s12"
                if arm == spec.ARM_C and switch == spec.SWITCH_OFF
                else (
                    "FRP-v5-H H5 step 0 (frp3-s12 heads x2, gamma 0.995)"
                    if arm == spec.ARM_C
                    else "widen(C's step 0)"
                )
            ),
        },
        "note": note,
    }


# ----------------------------------------------------------------- widening and its verification
def widen(source: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A deep copy of ``source`` widened for sight (``widen_checkpoint_for_sight``)."""
    from src.scripts.widen_input import widen_checkpoint_for_sight

    out = copy.deepcopy(source)
    summary = widen_checkpoint_for_sight(out)
    return out, summary


def verify_tensors(source: Dict[str, Any], widened: Dict[str, Any]) -> Dict[str, Any]:
    """Every non-first-layer tensor equal; first layer 0-60 equal, 61-66 exactly 0 (raises)."""
    import torch

    start, end = spec.SIGHT_COLUMNS
    checked = 0
    for key in STATE_KEYS:
        if key not in source:
            continue
        if set(widened.get(key) or {}) != set(source[key]):
            raise Step0Error(f"{key}: tensor names differ")
        for name, value in source[key].items():
            new = widened[key][name]
            if name == FIRST_LAYER:
                if tuple(new.shape) != (value.shape[0], end):
                    raise Step0Error(f"{key}.{name} has shape {tuple(new.shape)}")
                if not torch.equal(new[:, :start], value):
                    raise Step0Error(f"{key}.{name} columns 0-{start - 1} differ from the source")
                if not torch.equal(new[:, start:end], torch.zeros_like(new[:, start:end])):
                    raise Step0Error(f"{key}.{name} sight columns {start}-{end - 1} are not 0.0")
            elif not torch.equal(new, value):
                raise Step0Error(f"{key}.{name} differs from the source")
            checked += 1
    if not checked:
        raise Step0Error("no state dict was checked")
    return {"tensors_checked": checked}


def verify_widened_contract(widened: Dict[str, Any], switch: str) -> Dict[str, Any]:
    """S's contract under ``switch``: input_size 67 everywhere, gamma per switch (raises)."""
    problems = contract_problems(widened, spec.ARM_S, switch)
    sizes = contract_locations(widened, "input_size")
    gammas = contract_locations(widened, "gamma")
    if any(v is None or int(v) != spec.INPUT_SIZES[spec.ARM_S] for v in sizes.values()):
        problems.append(f"input_size locations {sizes}")
    if any(v is None or float(v) != spec.gamma(switch) for v in gammas.values()):
        problems.append(f"gamma locations {gammas}")
    if problems:
        raise Step0Error(f"S contract under switch {switch}: {problems}")
    return {"input_size_locations": sizes, "gamma_locations": gammas}


def networks(source_sd: Dict[str, Any], widened_sd: Dict[str, Any]):
    """``(Q_C, Q_S)`` eval-mode ApexNetworks (61 and 67 wide; hidden / output from the dicts)."""
    from src.model.apex_network import ApexNetwork

    hidden = int(source_sd[FIRST_LAYER].shape[0])
    output = int(source_sd["advantage_stream.2.bias"].shape[0])
    old = ApexNetwork(spec.INPUT_SIZES[spec.ARM_C], hidden, output)
    new = ApexNetwork(spec.INPUT_SIZES[spec.ARM_S], hidden, output)
    old.load_state_dict(source_sd)
    new.load_state_dict(widened_sd)
    old.eval()
    new.eval()
    return old, new


def compare_q(old: Any, new: Any, x61: Any, sight: Any, batch: int = BATCH) -> Dict[str, Any]:
    """``torch.equal(Q_S(x67), Q_C(x61))`` and argmax, row-wise (batch 1) and batched.

    ``x61`` (N, 61) and ``sight`` (N, 6) are float32 arrays; ``x67 = concat(x61, sight)``.
    Returns counts; ``exact`` is True iff every row and every batch matched bitwise."""
    import numpy as np
    import torch

    a = np.ascontiguousarray(np.asarray(x61, dtype=np.float32))
    s = np.ascontiguousarray(np.asarray(sight, dtype=np.float32))
    if a.ndim != 2 or a.shape[1] != 61 or s.shape != (a.shape[0], 6):
        raise ValueError(f"expected (N, 61) and (N, 6) arrays, got {a.shape} and {s.shape}")
    x_c = torch.from_numpy(a)
    x_s = torch.from_numpy(np.ascontiguousarray(np.concatenate([a, s], axis=1)))
    rows = int(a.shape[0])
    row_bad = arg_row_bad = batch_bad = arg_batch_bad = 0
    first_bad: Optional[int] = None
    with torch.no_grad():
        for i in range(rows):
            q_c = old(x_c[i : i + 1].contiguous())
            q_s = new(x_s[i : i + 1].contiguous())
            if not torch.equal(q_c, q_s):
                row_bad += 1
                first_bad = i if first_bad is None else first_bad
            if not torch.equal(q_c.argmax(dim=1), q_s.argmax(dim=1)):
                arg_row_bad += 1
        batches = 0
        for start in range(0, rows, int(batch)):
            q_c = old(x_c[start : start + int(batch)])
            q_s = new(x_s[start : start + int(batch)])
            batches += 1
            if not torch.equal(q_c, q_s):
                batch_bad += 1
            if not torch.equal(q_c.argmax(dim=1), q_s.argmax(dim=1)):
                arg_batch_bad += 1
    return {
        "rows": rows,
        "rowwise_q_mismatches": row_bad,
        "rowwise_argmax_mismatches": arg_row_bad,
        "batch_size": int(batch),
        "batches": batches,
        "batched_q_mismatches": batch_bad,
        "batched_argmax_mismatches": arg_batch_bad,
        "first_mismatch_row": first_bad,
        "exact": not (row_bad or arg_row_bad or batch_bad or arg_batch_bad) and rows > 0,
    }


def random_probe(rows: int = PROBE_ROWS, seed: int = PROBE_SEED):
    """The fixed probe set: x61 ~ U(-1, 1), sight ~ U(0, 2), float32 (numpy seed 20261009)."""
    import numpy as np

    gen = np.random.default_rng(int(seed))
    x61 = gen.uniform(-1.0, 1.0, (int(rows), 61)).astype(np.float32)
    sight = gen.uniform(*PROBE_SIGHT_RANGE, (int(rows), 6)).astype(np.float32)
    return x61, sight


def load_e0_states(samples_dir: Path = spec.E0_SAMPLES_DIR, limit: Optional[int] = None):
    """E0's recorded decision states: ``(state (N, 61) float32, s (N, 6) -> float32, files)``,
    batch files in ``e0.load_samples``'s order (sorted ``batches/batch-*.npz``)."""
    import numpy as np

    files = sorted((Path(samples_dir) / "batches").glob("batch-*.npz"))
    if not files:
        raise FileNotFoundError(f"no E0 batch files under {samples_dir}")
    states, sights = [], []
    taken = 0
    for path in files:
        with np.load(path) as z:
            state = np.asarray(z["state"], dtype=np.float32)
            s = np.asarray(z["s"], dtype=np.float64).astype(np.float32)
        if state.shape[1] != 61 or s.shape[1] != 6:
            raise ValueError(f"{path}: unexpected shapes {state.shape} / {s.shape}")
        states.append(state)
        sights.append(s)
        taken += len(state)
        if limit is not None and taken >= int(limit):
            break
    x61 = np.concatenate(states)
    sight = np.concatenate(sights)
    if limit is not None:
        x61, sight = x61[: int(limit)], sight[: int(limit)]
    return x61, sight, [str(p) for p in files]


def verify_q_sets(
    source: Dict[str, Any],
    widened: Dict[str, Any],
    e0: Optional[Tuple[Any, Any]] = None,
    probe: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """Q exactness on the E0 states (``e0``, required by ``write``) and the random probe."""
    old, new = networks(source["dqn_state_dict"], widened["dqn_state_dict"])
    out: Dict[str, Any] = {}
    if e0 is not None:
        out["e0_recorded_states"] = compare_q(old, new, *e0)
    x61, sight = probe if probe is not None else random_probe()
    out["random_probe"] = {
        "seed": PROBE_SEED,
        "sight_range": list(PROBE_SIGHT_RANGE),
        **compare_q(old, new, x61, sight),
    }
    # Review nit: F1s and Phase R run at 2 threads; repeat both sets at 2 threads too.
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        if e0 is not None:
            out["e0_recorded_states_2_threads"] = compare_q(old, new, *e0)
        out["random_probe_2_threads"] = compare_q(old, new, x61, sight)
    finally:
        torch.set_num_threads(threads)
    if not all(row["exact"] for row in out.values()):
        raise Step0Error(f"Q_S(x67) is not bitwise Q_C(x61): {out}")
    return out


def verify_loaders(path: Path, source: Dict[str, Any], rows: int = LOADER_PROBE_ROWS):
    """The eval loader and the inference agent load ``path`` as 67-D and reproduce Q_C."""
    import numpy as np
    import torch

    from src.model.apex_network import ApexNetwork
    from src.model.inference_agent import InferenceAgent
    from src.scripts.tournament_eval import build_policy_from_checkpoint

    source_sd = source["dqn_state_dict"]
    old = ApexNetwork(
        spec.INPUT_SIZES[spec.ARM_C],
        int(source_sd[FIRST_LAYER].shape[0]),
        int(source_sd["advantage_stream.2.bias"].shape[0]),
    )
    old.load_state_dict(source_sd)
    old.eval()  # Q_C
    x61, sight = random_probe()
    x61, sight = x61[: int(rows)], sight[: int(rows)]
    x67 = torch.from_numpy(np.ascontiguousarray(np.concatenate([x61, sight], axis=1)))
    with torch.no_grad():
        q_c = old(torch.from_numpy(np.ascontiguousarray(x61)))
    policy = build_policy_from_checkpoint(str(path))
    agent = InferenceAgent.from_checkpoint(str(path), device=torch.device("cpu"))
    with torch.no_grad():
        q_policy = policy.dqn.eval()(x67)
        q_agent = agent.network(x67)
    out = {
        "eval_loader_input_size": int(policy.input_size),
        "inference_agent_input_size": int(agent.input_size),
        "eval_loader_q_equal": bool(torch.equal(q_policy, q_c)),
        "inference_agent_q_equal": bool(torch.equal(q_agent, q_c)),
        "rows": int(rows),
    }
    if not (
        out["eval_loader_input_size"] == 67
        and out["inference_agent_input_size"] == 67
        and out["eval_loader_q_equal"]
        and out["inference_agent_q_equal"]
    ):
        raise Step0Error(f"the loaders do not reproduce the widened step 0: {out}")
    return out


def verify_widening(
    source: Dict[str, Any],
    widened: Dict[str, Any],
    switch: str,
    e0: Optional[Tuple[Any, Any]] = None,
    probe: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """Every pre-write check (raises :class:`Step0Error`)."""
    problems = contract_problems(source, spec.ARM_C, switch)
    if problems:
        raise Step0Error(f"source contract mismatch under switch {switch}: {problems}")
    out = {**verify_tensors(source, widened)}
    out["contract"] = verify_widened_contract(widened, switch)
    out["q"] = verify_q_sets(source, widened, e0, probe)
    return out


def stale_metadata(blob: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata copied from the source that the weights-only resume and the loaders ignore."""
    recipe = blob.get("apex_recipe") or {}
    observation = recipe.get("observation_contract") if isinstance(recipe, dict) else None
    return {
        "apex_recipe.observation_contract": observation,
        "apex_recipe.gamma": recipe.get("gamma") if isinstance(recipe, dict) else None,
        "apex_config.target_update_freq": (blob.get("apex_config") or {}).get("target_update_freq"),
        "config.target_update_freq": (blob.get("config") or {}).get("target_update_freq"),
        "note": "copied from C's step 0 (apex_recipe's observation contract still says "
        "vector61 / 61); not read by the weights-only resume or the eval loaders",
    }


def write_step0(
    source_path: Path,
    out_dir: Path,
    switch_doc: Dict[str, Any],
    samples_dir: Path = spec.E0_SAMPLES_DIR,
) -> int:
    """Widen, verify and write S's step-0 checkpoint (the caller holds a slot)."""
    import torch

    torch.set_num_threads(1)
    switch = switch_doc["value"]
    try:
        source_sha = verify_c_source(source_path, switch)
    except (Step0Error, FileNotFoundError, KeyError, ValueError) as exc:
        return common.die(f"refusing: {exc}")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    widened, summary = widen(source)
    widened["frp_v5s2_step0"] = {
        "sight_columns": list(spec.SIGHT_COLUMNS),
        "parent": {"path": str(source_path), "sha256": source_sha},
        "switch": {"value": switch, "sha256": switch_doc["sha256"]},
        "optimizer_state_dropped": True,
    }
    x61, sight, files = load_e0_states(samples_dir)
    checks = verify_widening(source, widened, switch, e0=(x61, sight))
    out_dir.mkdir(parents=True)
    name = spec.S_STEP0_NAMES[switch]
    path = out_dir / name
    with path.open("xb") as stream:
        torch.save(widened, stream)
    sha = common.sha256_file(path)
    with (out_dir / f"{name}.sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha}  {name}\n")
    reread = torch.load(path, map_location="cpu", weights_only=False)
    verify_tensors(source, reread)
    verify_widened_contract(reread, switch)
    checks["loaders"] = verify_loaders(path, source)
    manifest = {
        "schema": SCHEMA,
        "created_utc": common.utc_now(),
        "git": common.git_state(),
        "switch": {"path": switch_doc["path"], "sha256": switch_doc["sha256"], "value": switch},
        "source": {"path": str(Path(source_path).resolve()), "sha256": source_sha},
        "checkpoint": {"path": str(path), "sha256": sha},
        "widening": summary,
        "contract": {k: reread.get(k) for k in spec.CONTRACT},
        "state_layout": reread.get("state_layout"),
        "e0_samples": {
            "dir": str(samples_dir),
            "files": len(files),
            "rows_compared": int(len(x61)),
        },
        "stale_metadata_not_read": stale_metadata(reread),
        "torch": {"version": torch.__version__, "threads": torch.get_num_threads()},
        "verification": checks,
    }
    common.write_new_json(out_dir / "manifest.json", manifest)
    print(f"[frp-v5s2] S step-0 checkpoint {path} sha256 {sha} ({len(x61)} E0 states exact)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    from research.frp_v5s2_20261009.switch import SwitchError, load_switch

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write", help="write S's step-0 checkpoint (create-only)")
    write.add_argument("--out-dir", type=Path, default=spec.STEP0_DIR)
    sub.add_parser("verify", help="re-verify both arms' step 0 under the recorded switch")
    args = parser.parse_args(argv)
    try:
        switch_doc = load_switch()
    except SwitchError as exc:
        return common.die(f"refusing: {exc}")
    if args.command == "verify":
        for arm in spec.ARMS:
            print(arm, load_step0(arm, switch_doc)["checkpoint"])
        return 0
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        return common.die(f"refusing: {out_dir} already exists (create-only)")
    if out_dir.resolve() != spec.STEP0_DIR.resolve():
        return common.die(f"refusing: the S step 0 lives at {spec.STEP0_DIR}")
    source = c_step0_path(switch_doc["value"])
    with common.guarded_slots(1, SLOT_TIMEOUT_SECONDS):
        return write_step0(source, out_dir, switch_doc)


if __name__ == "__main__":
    raise SystemExit(main())
