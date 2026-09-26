"""Synthetic contract for the stdlib strict-pilot audit (design item E).

Every evidence tree is fabricated under tmp_path with the real record/calibration/
pilot/sizing field names. No saved study evidence, checkpoint, model or game is
read or run; ``src.scripts.eval_stats`` is used only as the cross-check oracle.
"""

import ast
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from research.task_aligned_challenger_20260924 import strict_pilot_audit as spa
from src.scripts import eval_stats

MIXES = spa.MIXES
DEV_SEEDS = list(range(1000, 1016))
PILOT_SEEDS = list(range(2000, 2016))
DEV_BASE = {"frozen": 3.5, "scripted": 2.0, "mixed": 2.75}
PATTERN = [(-1.0) ** i * (1.0 + 0.1 * i) for i in range(16)]
SCRIPT = Path(spa.__file__)
INCUMBENT = spa.APEX_INCUMBENT


def _write(path: Path, value) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(payload)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest()}


def _identity(mix: str, seed: int) -> dict:
    hashes = [hashlib.sha256(f"{mix}-{seed}-{i}".encode()).hexdigest() for i in range(5)]
    return {
        "seed_namespace": "evaluation-world/v1",
        "seed": seed,
        "mix_id": mix,
        "ordered_slot_content_hashes": hashes,
        "roster_id": spa.digest({"slots": hashes}),
    }


def _record(mix: str, seed: int, mass: float, survival: float) -> dict:
    return {
        "deaths": 1,
        "denominators": {"alive_frames": 441, "decision_frames": 442, "scored_frames": 5000},
        "evaluation_profile_digest": spa.PROFILE_DIGEST,
        "kills": 0,
        "mass_integral": mass,
        "max_mass": 75.0,
        "mean_mass_alive": 40.0,
        "probes": {"death_cause": "self", "food_eaten": 76},
        "seed": seed,
        "survival_fraction": survival,
        "world_identity": _identity(mix, seed),
    }


def _dev_mass(mix: str, i: int, offsets: dict) -> float:
    return DEV_BASE[mix] + offsets.get(mix, 0.0) + 0.01 * i


def _pilot_masses(mix: str, scale: dict) -> tuple[list, list]:
    inc = [1.5 + 0.03 * i for i in range(16)]
    cand = [x + scale.get(mix, 0.01) * p for x, p in zip(inc, PATTERN)]
    return inc, cand


def _stage_files(stage_dir: Path, stage: str, episodes: int, overrides: dict) -> None:
    counters = {
        "episodes": episodes,
        "frames_completed": 5000 * episodes,
        "lifecycle_frames": 5000 * episodes,
        "optimizer_updates": 0,
        "checkpoint_saves": 0,
        "model_forwards": 1000,
    }
    counters.update(overrides)
    caps = {**counters, "optimizer_updates": 0, "checkpoint_saves": 0, "model_forwards": 9999}
    physical = {"counters": counters, "caps": caps, "status": "PASS", "error": None}
    _write(stage_dir / "physical-report.json", physical)
    artifacts = []
    for path in sorted(stage_dir.rglob("*.json")):
        relative = path.relative_to(stage_dir).as_posix()
        if relative.startswith("producer/") or relative == "physical-report.json":
            artifacts.append(
                {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
    report = {
        "schema_version": 1,
        "stage_id": stage,
        "status": "PASS",
        "counters": counters,
        "details": {},
        "artifacts": artifacts,
    }
    _write(stage_dir / "report.json", report)


def build(tmp_path: Path, *, offsets=None, scale=None, dev_counters=None, pilot=True) -> Path:
    """Write a consistent producer tree exactly as run_development/run_pilot shape it."""
    offsets, scale = offsets or {}, scale or {}
    root = tmp_path / "pilot-v1"
    dev = root / "output" / "development"
    rows = []
    for mix in MIXES:
        for i, seed in enumerate(DEV_SEEDS):
            record = _record(mix, seed, _dev_mass(mix, i, offsets), 0.1 + 0.001 * i)
            _write(dev / "producer" / "records" / f"incumbent-{mix}-{seed}.json", record)
            rows.append(
                {"mix": mix, "world_seed": seed, "checkpoint_sha256": INCUMBENT, "record": record}
            )
    means = {
        m: sum(r["record"]["mass_integral"] for r in rows if r["mix"] == m) / 16 for m in MIXES
    }
    if any(x <= 0 for x in means.values()):
        _write(
            dev / "producer" / "stop.json",
            {"status": "STOP", "reason": "nonpositive_reference_mean"},
        )
        _stage_files(dev, "development", 48, dev_counters or {})
        report = json.loads((dev / "report.json").read_text())
        (dev / "report.json").unlink()
        _write(dev / "failure.json", {**report, "status": "FAIL"})
        return root
    source = spa.digest({"records": rows})
    bands = []
    for mix in MIXES:
        survival = sum(r["record"]["survival_fraction"] for r in rows if r["mix"] == mix) / 16
        bands.append(
            {
                "name": f"survival-{mix}",
                "metric": "survival_fraction",
                "subject": "candidate",
                "mix_scope": [mix],
                "reducer": "mean",
                "lower": survival - 0.02,
                "upper": survival + 1.0,
                "bound_source_sha256": source,
            }
        )
    calibration = {
        "schema_version": "strict-calibration/v1",
        "reference_source_sha256": source,
        "reference_checkpoint_sha256": INCUMBENT,
        "profile_digest": spa.PROFILE_DIGEST,
        "source_closure_sha256": spa.SOURCE_CLOSURE,
        "seed_namespace": "development",
        "seeds": DEV_SEEDS,
        "absolute_delta_ni_fraction": 0.05,
        "mde_fraction_by_mix": {m: 0.1 for m in MIXES},
        "reference_records": rows,
        "absolute_delta_ni": means["scripted"] * 0.05,
        "mde_by_mix": {m: means[m] * 0.1 for m in MIXES},
        "behavioral_bands": bands,
    }
    _write(dev / "producer" / "calibration.json", calibration)
    _stage_files(dev, "development", 48, dev_counters or {})
    if pilot:
        _build_pilot(root, calibration["mde_by_mix"], scale)
    return root


def _build_pilot(root: Path, mde: dict, scale: dict, pilot_counters=None) -> None:
    stage = root / "output" / "pilot"
    records = stage / "producer" / "records"
    pairs = []
    for mix in MIXES:
        inc, cand = _pilot_masses(mix, scale)
        for i, seed in enumerate(PILOT_SEEDS):
            masses = {"candidate": cand[i], "incumbent": inc[i]}
            for role, mass in masses.items():
                _write(records / f"{role}-{mix}-{seed}.json", _record(mix, seed, mass, 0.2))
            pairs.append(
                {
                    "mix": mix,
                    "world_seed": seed,
                    "world_identity": _identity(mix, seed),
                    **{f"{role}_mass_integral": v for role, v in masses.items()},
                }
            )
    value = {
        "schema_version": "strict-paired-pilot/v1",
        "candidate_sha256": spa.ORIGINAL_6102,
        "incumbent_sha256": INCUMBENT,
        "profile_digest": spa.PROFILE_DIGEST,
        "source_closure_sha256": spa.SOURCE_CLOSURE,
        "sizing_method": eval_stats.PAIRED_DELTA_PILOT_METHOD,
        "declared_per_mix_power": eval_stats.PAIRED_DELTA_PILOT_POWER,
        "family_alpha": eval_stats.PAIRED_DELTA_PILOT_FAMILY_ALPHA,
        "mde_by_mix": mde,
        "pairs": pairs,
    }
    artifact = _write(stage / "producer" / "pilot.json", value)
    sizing = _oracle_sizing(pairs, mde)
    count = max(40, sizing["required_final_worlds"])
    result = {
        "artifact": artifact,
        "sizing": sizing,
        "final_n": count,
        "status": "PASS" if count <= 120 else "STOP",
    }
    _write(stage / "producer" / "sizing.json", result)
    _stage_files(stage, "pilot", 96, pilot_counters or {})


def _oracle_sizing(pairs: list, mde: dict) -> dict:
    return eval_stats.paired_delta_pilot_size(
        {
            m: [
                x["candidate_mass_integral"] - x["incumbent_mass_integral"]
                for x in pairs
                if x["mix"] == m
            ]
            for m in MIXES
        },
        mde,
    )


def _oracle_final_n(frozen_scale: float) -> int:
    mde = {m: (sum(_dev_mass(m, i, {}) for i in range(16)) / 16) * 0.1 for m in MIXES}
    deltas = {}
    for mix in MIXES:
        inc, cand = _pilot_masses(mix, {"frozen": frozen_scale})
        deltas[mix] = [c - i for c, i in zip(cand, inc)]
    return max(40, eval_stats.paired_delta_pilot_size(deltas, mde)["required_final_worlds"])


def _scale_for(target: int) -> float:
    """Smallest frozen delta scale (bisection) whose oracle final N reaches ``target``."""
    low, high = 0.01, 10.0
    assert _oracle_final_n(low) < target <= _oracle_final_n(high)
    for _ in range(80):
        mid = (low + high) / 2
        if _oracle_final_n(mid) >= target:
            high = mid
        else:
            low = mid
    return high


def _run(root: Path) -> tuple[int, dict]:
    out = root / "output" / "audit"
    code = spa.main(["--root", str(root), "--out", str(out)])
    name = "report.json" if code == 0 else "failure.json"
    return code, json.loads((out / name).read_text())


def _edit(path: Path, change) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def _fails(root: Path, fragment: str) -> None:
    code, value = _run(root)
    assert code == 1 and value["status"] == "FAIL", value
    assert fragment in value["error"], value["error"]


# --- agreement ---


def test_consistent_tree_passes_with_recomputed_values(tmp_path):
    root = build(tmp_path)
    code, report = _run(root)
    assert code == 0, report
    assert report["status"] == "PASS"
    assert report["producer_outcome"] == spa.OUTCOME_PILOT_PASS
    assert report["non_claims"]["retry_authorized"] is False
    assert report["non_claims"]["promotion"] is False
    sizing = json.loads((root / "output/pilot/producer/sizing.json").read_text())
    assert report["pilot"]["final_n"] == sizing["final_n"] == 40
    cal = json.loads((root / "output/development/producer/calibration.json").read_text())
    for mix in MIXES:
        assert math.isclose(report["development"]["mde_by_mix"][mix], cal["mde_by_mix"][mix])
    assert report["development"]["stage"]["artifacts_verified"] == 50
    assert report["pilot"]["stage"]["artifacts_verified"] == 99


def test_cli_isolated_subprocess_exit_codes(tmp_path):
    root = build(tmp_path)
    out = root / "output" / "audit"
    args = [sys.executable, "-I", str(SCRIPT), "--root", str(root), "--out", str(out)]
    done = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "report.json").read_text())["status"] == "PASS"
    bad = build(tmp_path / "bad")
    _edit(bad / "output/pilot/producer/sizing.json", lambda v: v.update(final_n=41))
    out = bad / "output" / "audit"
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--root", str(bad), "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 1
    assert json.loads((out / "failure.json").read_text())["status"] == "FAIL"
    assert not (out / "report.json").exists()


def test_audit_imports_only_stdlib():
    tree = ast.parse(SCRIPT.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    allowed = {"__future__", "argparse", "hashlib", "json", "math", "re", "sys", "pathlib"}
    assert names <= allowed | {"typing"}, names


def test_development_stop_outcome(tmp_path):
    root = build(tmp_path, offsets={"scripted": -5.0})
    code, report = _run(root)
    assert code == 0, report
    assert report["producer_outcome"] == spa.OUTCOME_DEV_STOP
    assert "pilot" not in report


def test_pilot_after_development_stop_fails(tmp_path):
    root = build(tmp_path, offsets={"scripted": -5.0})
    (root / "output/pilot/producer").mkdir(parents=True)
    _fails(root, "pilot ran after a development stop")


# --- tamper detection ---


def _rebind(stage_dir: Path, keep=lambda relative: True) -> None:
    """Recompute a stage report's artifact rows after a deliberate, consistent tamper."""
    report = json.loads((stage_dir / "report.json").read_text())
    report["artifacts"] = [
        {"path": rel, "sha256": hashlib.sha256((stage_dir / rel).read_bytes()).hexdigest()}
        for rel in sorted(
            path.relative_to(stage_dir).as_posix() for path in stage_dir.rglob("*.json")
        )
        if (rel.startswith("producer/") or rel == "physical-report.json") and keep(rel)
    ]
    (stage_dir / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


# --- compared pair identity ---


@pytest.mark.parametrize(
    "relative, change, fragment",
    [
        (
            "pilot/producer/pilot.json",
            lambda v: v.update(candidate_sha256="c" * 64),
            "is not ORIGINAL 6102",
        ),
        (
            "pilot/producer/pilot.json",
            lambda v: v.update(incumbent_sha256="e" * 64),
            "pilot incumbent differs from the development calibration reference",
        ),
        (
            "pilot/producer/pilot.json",
            lambda v: v.update(profile_digest="f" * 64),
            "pilot profile_digest differs from calibration",
        ),
        (
            "pilot/producer/pilot.json",
            lambda v: v.update(source_closure_sha256="f" * 64),
            "pilot source_closure_sha256 differs from calibration",
        ),
        (
            "development/producer/calibration.json",
            lambda v: v.update(profile_digest="f" * 64),
            "calibration profile_digest",
        ),
        (
            "development/producer/calibration.json",
            lambda v: v.update(source_closure_sha256="f" * 64),
            "calibration source closure",
        ),
        (
            "pilot/producer/records/incumbent-frozen-2004.json",
            lambda v: v.update(evaluation_profile_digest="f" * 64),
            "evaluation_profile_digest is not the pinned profile",
        ),
    ],
)
def test_detects_wrong_compared_pair_or_profile(tmp_path, relative, change, fragment):
    root = build(tmp_path)
    _edit(root / "output" / relative, change)
    for stage in ("development", "pilot"):
        _rebind(root / "output" / stage)
    _fails(root, fragment)


def test_detects_calibration_on_a_different_incumbent(tmp_path):
    """A consistent calibration of the wrong reference (rows included) still fails."""
    root = build(tmp_path)

    def swap(value):
        value["reference_checkpoint_sha256"] = spa.ORIGINAL_6102
        for row in value["reference_records"]:
            row["checkpoint_sha256"] = spa.ORIGINAL_6102

    _edit(root / "output/development/producer/calibration.json", swap)
    _rebind(root / "output" / "development")
    _fails(root, "is not the Apex incumbent")


# --- report coverage of the recomputed evidence ---


def test_detects_empty_artifact_lists(tmp_path):
    root = build(tmp_path)
    for stage in ("development", "pilot"):
        _rebind(root / "output" / stage, keep=lambda relative: False)
    _fails(root, "do not cover exactly the producer evidence")


def test_detects_consistent_tamper_with_dropped_report_rows(tmp_path):
    root = build(tmp_path)
    pilot = root / "output" / "pilot"
    _rebind(pilot, keep=lambda relative: not relative.startswith("producer/records/cand"))
    _fails(root, "unlisted ['producer/records/candidate-frozen-2000.json'")


def test_detects_unlisted_extra_producer_file(tmp_path):
    root = build(tmp_path)
    _write(root / "output/pilot/producer/notes.json", {"extra": True})
    _fails(root, "unlisted ['producer/notes.json']")


def test_detects_partial_frames_in_a_completed_stage(tmp_path):
    root = build(tmp_path, pilot=False)
    cal = json.loads((root / "output/development/producer/calibration.json").read_text())
    _build_pilot(root, cal["mde_by_mix"], {}, pilot_counters={"frames_completed": 1})
    _fails(root, "pilot: frames_completed 1 != 480000 for a completed stage")
    dev = build(tmp_path / "dev", dev_counters={"lifecycle_frames": 239_999})
    _fails(dev, "development: lifecycle_frames 239999 != 240000")


def test_detects_tampered_record_mass(tmp_path):
    root = build(tmp_path)
    path = root / "output/pilot/producer/records/candidate-mixed-2003.json"
    _edit(path, lambda v: v.update(mass_integral=v["mass_integral"] + 0.5))
    _fails(root, "candidate mass differs from its record")


def test_detects_tampered_development_mass(tmp_path):
    root = build(tmp_path)
    path = root / "output/development/producer/records/incumbent-frozen-1004.json"
    _edit(path, lambda v: v.update(mass_integral=v["mass_integral"] + 0.5))
    _fails(root, "differs from its file")


def test_detects_tampered_calibration_mde(tmp_path):
    root = build(tmp_path)
    path = root / "output/development/producer/calibration.json"
    _edit(path, lambda v: v["mde_by_mix"].update(frozen=v["mde_by_mix"]["frozen"] * 1.001))
    _fails(root, "calibration mde_by_mix[frozen] mismatch")


def test_detects_missing_pair(tmp_path):
    root = build(tmp_path)
    (root / "output/pilot/producer/records/incumbent-scripted-2007.json").unlink()
    _fails(root, "incumbent/scripted has 15 records")


def test_detects_missing_pilot_pair_row(tmp_path):
    root = build(tmp_path)
    _edit(root / "output/pilot/producer/pilot.json", lambda v: v["pairs"].pop(5))
    _fails(root, "pilot pair count")


def test_detects_duplicate_world(tmp_path):
    root = build(tmp_path)
    records = root / "output/pilot/producer/records"
    donor = json.loads((records / "candidate-frozen-2001.json").read_text())

    def clone(value):
        value["world_identity"] = donor["world_identity"]

    _edit(records / "candidate-frozen-2002.json", clone)
    _fails(root, "world_identity seed differs")
    root = build(tmp_path / "second")
    records = root / "output/pilot/producer/records"
    (records / "candidate-frozen-2015.json").unlink()
    donor = json.loads((records / "candidate-frozen-2014.json").read_text())
    _write(records / "candidate-frozen-2014x.json", donor)
    _fails(root, "unexpected file in records")


def test_detects_mismatched_pair_worlds(tmp_path):
    root = build(tmp_path)
    path = root / "output/pilot/producer/records/candidate-mixed-2009.json"

    def reroster(value):
        slots = list(reversed(value["world_identity"]["ordered_slot_content_hashes"]))
        value["world_identity"]["ordered_slot_content_hashes"] = slots
        value["world_identity"]["roster_id"] = spa.digest({"slots": slots})

    _edit(path, reroster)
    _fails(root, "pair (mixed, 2009) worlds")


def test_detects_wrong_required_n(tmp_path):
    root = build(tmp_path)
    path = root / "output/pilot/producer/sizing.json"
    _edit(path, lambda v: v["sizing"]["per_mix"]["frozen"].update(recommended_n=41))
    _fails(root, "sizing N for frozen")


def test_detects_nonzero_optimizer_updates(tmp_path):
    root = build(tmp_path, dev_counters={"optimizer_updates": 1})
    _fails(root, "optimizer_updates must be 0")


def test_detects_wrong_episode_count(tmp_path):
    root = build(tmp_path, dev_counters={"episodes": 47})
    _fails(root, "episodes 47 != 48")


def test_detects_overlapping_seed_pools(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PILOT_SEEDS", list(range(1010, 1026)))
    root = build(tmp_path)
    _fails(root, "development and pilot seeds overlap")


# --- 120/121 boundary ---


@pytest.fixture(scope="module")
def boundary_scales():
    return {target: _scale_for(target) for target in (120, 121)}


def test_boundary_scales_hit_exact_counts(boundary_scales):
    assert _oracle_final_n(boundary_scales[120]) == 120
    assert _oracle_final_n(boundary_scales[121]) == 121


def test_boundary_120_passes_and_121_stops(tmp_path, boundary_scales):
    at_cap = build(tmp_path / "a", scale={"frozen": boundary_scales[120]})
    code, report = _run(at_cap)
    assert code == 0, report
    assert report["pilot"]["final_n"] == 120
    assert report["producer_outcome"] == spa.OUTCOME_PILOT_PASS
    over = build(tmp_path / "b", scale={"frozen": boundary_scales[121]})
    code, report = _run(over)
    assert code == 0, report
    assert report["pilot"]["final_n"] == 121
    assert report["producer_outcome"] == spa.OUTCOME_PILOT_STOP


def test_boundary_wrong_status_detected(tmp_path, boundary_scales):
    over = build(tmp_path / "b", scale={"frozen": boundary_scales[121]})
    _edit(over / "output/pilot/producer/sizing.json", lambda v: v.update(status="PASS"))
    _fails(over, "sizing status 'PASS'")
    at_cap = build(tmp_path / "a", scale={"frozen": boundary_scales[120]})
    _edit(at_cap / "output/pilot/producer/sizing.json", lambda v: v.update(status="STOP"))
    _fails(at_cap, "sizing status 'STOP'")


# --- independent Student-t and sizing versus eval_stats ---


@pytest.mark.parametrize("df", [1, 2, 3, 5, 10, 15, 39, 40, 79, 119, 500])
@pytest.mark.parametrize("probability", [1e-4, 0.05 / 3, 0.05, 0.2, 0.45])
def test_t_isf_matches_eval_stats(df, probability):
    ours = spa.t_isf(probability, df)
    oracle = eval_stats.student_t_isf(probability, df)
    assert math.isclose(ours, oracle, rel_tol=1e-12), (ours, oracle)
    assert math.isclose(spa.t_sf(ours, df), probability, rel_tol=1e-9)


@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.5, 1.0, 1.3, 2.0, 2.4, 2.9, 3.1, 4.0, 6.5])
def test_required_count_matches_eval_stats(ratio):
    alpha = eval_stats.PAIRED_DELTA_PILOT_FAMILY_ALPHA / eval_stats.PAIRED_DELTA_PILOT_MIXES
    ours = spa.required_count(ratio * 2.0, 2.0)
    oracle = eval_stats._paired_delta_required_count(ratio * 2.0, 2.0, alpha)
    assert ours == oracle


def test_full_sizing_matches_eval_stats_on_grid():
    for k in (0.05, 0.4, 0.9, 1.7, 2.6):
        deltas = {m: [k * (j + 1) * p for p in PATTERN] for j, m in enumerate(MIXES)}
        mde = {m: 0.35 for m in MIXES}
        oracle = eval_stats.paired_delta_pilot_size(deltas, mde)
        for m in MIXES:
            sd = spa.sample_sd(deltas[m])
            row = oracle["per_mix"][m]
            assert math.isclose(sd, row["paired_delta_std"], rel_tol=1e-12)
            assert spa.required_count(sd, mde[m]) == row["recommended_n"]


def test_existing_verdict_is_never_overwritten(tmp_path):
    root = build(tmp_path)
    assert _run(root)[0] == 0
    out = root / "output" / "audit"
    before = (out / "report.json").read_bytes()
    assert spa.main(["--root", str(root), "--out", str(out)]) == 2
    assert (out / "report.json").read_bytes() == before
    assert not (out / "failure.json").exists()
