"""Independent stdlib audit of strict-challenge development + pilot evidence.

Run as ``python -I strict_pilot_audit.py --root <pilot-v1> --out <pilot-v1>/output/audit``.
It imports only the standard library (never torch, numpy, ``src`` or any
``research`` producer) and reads only JSON under ``output/development`` and
``output/pilot``: the producer records/calibration/stop/pilot/sizing files, the
stage ``report.json`` and the ledger ``physical-report.json``. It recomputes the
development calibration and the paired pilot sizing from the raw episode
records with its own Student-t implementation, then writes ``report.json``
(status PASS, exit 0) or ``failure.json`` (status FAIL, exit 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

MIXES = ("frozen", "scripted", "mixed")
WORLDS_PER_MIX = 16
HORIZON = 5000
STAGES = {
    "development": {"episodes": 48, "frames": 240_000, "roles": ("incumbent",)},
    "pilot": {"episodes": 96, "frames": 480_000, "roles": ("candidate", "incumbent")},
}
ZERO_COUNTERS = ("optimizer_updates", "checkpoint_saves")
FRAME_COUNTERS = ("frames_completed", "lifecycle_frames")
MDE_FRACTION = 0.1
NI_FRACTION = 0.05
SURVIVAL_LOWER_OFFSET = -0.02
SURVIVAL_UPPER_OFFSET = 1.0
SIZING_METHOD = "paired-delta-t-marginal-v1"
FAMILY_ALPHA = 0.05
PLANNING_ALPHA = FAMILY_ALPHA / 3
POWER = 0.8
FLOOR = 40
MAX_FINAL_WORLDS = 120
REL_TOL = 1e-9
WORLD_NAMESPACE = "evaluation-world/v1"
RECORD_NAME = re.compile(r"^(candidate|incumbent)-(frozen|scripted|mixed)-(0|[1-9][0-9]*)\.json$")
# Compared pair and evaluation identity, pinned from the sealed admission-v4 intent
# (sha256 8bda18fb...) whose resolved producer the numeric stages consume.
ORIGINAL_6102 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"
APEX_INCUMBENT = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"
PROFILE_DIGEST = "d396d3ed93e3a264d050674887eb47e59de67d3c6696c2c41fa5f8b145ea0e8b"
SOURCE_CLOSURE = "d2aabb4e907c0c17eb78ff9ae35f18bb4c4871510d7a9e15381aff198ce97e3b"
OUTCOME_DEV_STOP = "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE"
OUTCOME_PILOT_STOP = "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"
OUTCOME_PILOT_PASS = "PILOT_PASS_FINAL_NOT_AUTHORIZED"
NON_CLAIMS = {
    "final_bank_run": False,
    "promotion": False,
    "gameplay_superiority_claim": False,
    "retry_authorized": False,
}

_FPMIN = 1e-300
_EPS = 3e-14
_MAX_ITER = 20_000


class AuditError(Exception):
    """A single failed audit check; the message names the violated contract."""


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def close(actual: Any, expected: Any) -> bool:
    """Finite-float agreement with |a-b| <= 1e-9 * max(1, |b|)."""
    if not (_real(actual) and _real(expected)):
        return False
    return abs(actual - expected) <= REL_TOL * max(1.0, abs(expected))


def _real(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def digest(value: Any) -> str:
    """Compact sorted-key SHA-256, the producer's ``_digest`` convention."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def load(path: Path) -> tuple[Any, str]:
    """Return strict JSON (NaN/Infinity rejected) and the SHA-256 of its bytes."""
    check(path.is_file() and not path.is_symlink(), f"missing regular file {path}")
    payload = path.read_bytes()

    def _reject(token: str) -> Any:
        raise AuditError(f"nonfinite JSON constant {token} in {path}")

    try:
        value = json.loads(payload, parse_constant=_reject)
    except ValueError as error:
        raise AuditError(f"invalid JSON in {path}: {error}") from error
    return value, hashlib.sha256(payload).hexdigest()


# --- Student-t, written from scratch (Lentz continued fraction + bisection) ---


def _beta_cf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= _FPMIN else _FPMIN)
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            c = 1.0 + aa / c
            d = 1.0 / (d if abs(d) >= _FPMIN else _FPMIN)
            c = c if abs(c) >= _FPMIN else _FPMIN
            step = d * c
            h *= step
        if abs(step - 1.0) <= _EPS:
            return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def reg_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b) for a, b > 0 and x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _beta_cf(a, b, x) / a
    else:
        value = 1.0 - front * _beta_cf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, value))


def t_sf(t: float, df: float) -> float:
    """One-sided Student-t survival P(T > t)."""
    if t == 0.0:
        return 0.5
    tail = reg_beta(df / (df + t * t), df / 2.0, 0.5) / 2.0
    return tail if t > 0.0 else 1.0 - tail


def t_isf(probability: float, df: float) -> float:
    """Positive t with P(T > t) = probability, bisected to adjacent binary64 floats."""
    check(0.0 < probability < 0.5 and df > 0.0, "t_isf needs 0 < p < 0.5 and df > 0")
    low, high = 0.0, 1.0
    while t_sf(high, df) > probability:
        high *= 2.0
        check(math.isfinite(high), "could not bracket Student-t inverse")
    while True:
        mid = (low + high) / 2.0
        if mid in (low, high):
            return high
        if t_sf(mid, df) > probability:
            low = mid
        else:
            high = mid


def required_count(delta_sd: float, mde: float, alpha: float = PLANNING_ALPHA) -> int:
    """Upward-only fixed point n = ceil(((t_{1-a,n-1} + t_{power,n-1}) * sd / mde)^2)."""
    if delta_sd == 0.0:
        return FLOOR
    ratio, count = delta_sd / mde, FLOOR
    for _ in range(10_000):
        critical = t_isf(alpha, count - 1) + t_isf(1.0 - POWER, count - 1)
        following = max(FLOOR, int(math.ceil((critical * ratio) ** 2)))
        if following <= count:
            return count
        count = following
    raise ArithmeticError("paired sizing fixed point did not converge")


def sample_sd(values: list[float]) -> float:
    check(len(values) >= 2, "sample SD needs at least two values")
    mu = sum(values) / len(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


# --- episode records ---


def load_records(producer: Path, roles: tuple[str, ...]) -> dict[tuple[str, str, int], dict]:
    """Load ``records/<role>-<mix>-<seed>.json``; identity from name, seed and world_identity."""
    folder = producer / "records"
    check(folder.is_dir() and not folder.is_symlink(), f"missing records folder {folder}")
    records: dict[tuple[str, str, int], dict] = {}
    for path in sorted(folder.iterdir()):
        match = RECORD_NAME.match(path.name)
        check(match is not None, f"unexpected file in records: {path.name}")
        role, mix, seed = match.group(1), match.group(2), int(match.group(3))
        check(role in roles, f"record role {role!r} is not allowed in {producer.parent.name}")
        record, _ = load(path)
        check(isinstance(record, dict), f"{path.name}: record must be an object")
        identity = record.get("world_identity")
        check(isinstance(identity, dict), f"{path.name}: missing world_identity")
        check(record.get("seed") == seed, f"{path.name}: record seed differs from file name")
        check(identity.get("seed") == seed, f"{path.name}: world_identity seed differs")
        check(identity.get("mix_id") == mix, f"{path.name}: world_identity mix differs")
        check(identity.get("seed_namespace") == WORLD_NAMESPACE, f"{path.name}: namespace")
        slots = identity.get("ordered_slot_content_hashes")
        check(isinstance(slots, list) and len(slots) == 5, f"{path.name}: roster must have 5")
        check(identity.get("roster_id") == digest({"slots": slots}), f"{path.name}: roster_id")
        for field in ("mass_integral", "survival_fraction"):
            check(_real(record.get(field)), f"{path.name}: {field} must be a finite real")
        check(
            record.get("evaluation_profile_digest") == PROFILE_DIGEST,
            f"{path.name}: evaluation_profile_digest is not the pinned profile",
        )
        scored = (record.get("denominators") or {}).get("scored_frames")
        check(scored == HORIZON, f"{path.name}: scored_frames must be {HORIZON}")
        records[(role, mix, seed)] = record
    counts = {(r, m): 0 for r in roles for m in MIXES}
    for role, mix, _ in records:
        counts[(role, mix)] += 1
    for (role, mix), count in counts.items():
        check(count == WORLDS_PER_MIX, f"{role}/{mix} has {count} records, need {WORLDS_PER_MIX}")
    seeds = {
        (r, m): {s for rr, mm, s in records if (rr, mm) == (r, m)} for r in roles for m in MIXES
    }
    reference = seeds[(roles[0], MIXES[0])]
    check(all(s == reference for s in seeds.values()), "seed sets differ across mixes or roles")
    for role in roles:
        worlds = {
            json.dumps(v["world_identity"], sort_keys=True)
            for (rr, _, _), v in records.items()
            if rr == role
        }
        check(len(worlds) == len(MIXES) * WORLDS_PER_MIX, f"duplicate world among {role} records")
    return records


# --- stage ledger / report ---


def stage_evidence(root: Path, stage: str, *, expect_pass: bool) -> dict:
    """Check physical-report counters and, if present, the stage report + artifacts."""
    spec = STAGES[stage]
    stage_dir = root / "output" / stage
    physical, _ = load(stage_dir / "physical-report.json")
    counters = physical.get("counters")
    check(isinstance(counters, dict), f"{stage}: physical-report has no counters")
    for key in ZERO_COUNTERS:
        check(counters.get(key) == 0, f"{stage}: counter {key} must be 0, got {counters.get(key)}")
    check(
        counters.get("episodes") == spec["episodes"],
        f"{stage}: episodes {counters.get('episodes')} != {spec['episodes']}",
    )
    for key in FRAME_COUNTERS:
        value = counters.get(key)
        check(
            _real(value) and 0 <= value <= spec["frames"],
            f"{stage}: {key} {value} exceeds {spec['frames']}",
        )
        # rollout always steps the full horizon, so a completed stage is exact.
        check(
            not expect_pass or value == spec["frames"],
            f"{stage}: {key} {value} != {spec['frames']} for a completed stage",
        )
    caps = physical.get("caps")
    if isinstance(caps, dict):
        for key, value in counters.items():
            if key in caps:
                check(value <= caps[key], f"{stage}: counter {key} {value} exceeds cap {caps[key]}")
    report_path = stage_dir / "report.json"
    summary = {"physical_status": physical.get("status"), "counters": counters}
    if expect_pass:
        check(physical.get("status") == "PASS", f"{stage}: physical ledger status is not PASS")
        report, _ = load(report_path)
        check(report.get("schema_version") == 1, f"{stage}: report schema_version must be 1")
        check(report.get("stage_id") == stage, f"{stage}: report stage_id mismatch")
        check(report.get("status") == "PASS", f"{stage}: stage report status is not PASS")
        if "counters" in report:
            check(report["counters"] == counters, f"{stage}: report counters != physical")
        artifacts = report.get("artifacts")
        check(isinstance(artifacts, list), f"{stage}: report artifacts must be a list")
        listed: dict[str, str] = {}
        for item in artifacts:
            relative = str(item.get("path", ""))
            # Only producer files and the ledger report are in this audit's read scope.
            if not (relative.startswith("producer/") or relative == "physical-report.json"):
                continue
            check(relative not in listed, f"{stage}: report lists {relative} twice")
            target = (stage_dir / relative).resolve()
            check(
                target.is_relative_to(stage_dir.resolve()) and target.is_file(),
                f"{stage}: report artifact {relative!r} is not a stage file",
            )
            _, sha = load(target)
            check(sha == item.get("sha256"), f"{stage}: artifact {relative} hash differs")
            listed[relative] = sha
        # The report must bind every file this audit recomputes from, not a subset.
        present = {"physical-report.json"} | {
            path.relative_to(stage_dir).as_posix()
            for path in (stage_dir / "producer").rglob("*")
            if path.is_file() or path.is_symlink()
        }
        check(
            set(listed) == present,
            f"{stage}: report artifacts do not cover exactly the producer evidence: "
            f"unlisted {sorted(present - set(listed))}, missing {sorted(set(listed) - present)}",
        )
        summary["artifact_sha256"] = listed
        summary["report_status"] = report["status"]
        summary["artifacts_verified"] = len(listed)
    else:
        check(
            not report_path.exists() or load(report_path)[0].get("status") != "PASS",
            f"{stage}: a stopped stage must not carry a PASS report",
        )
    return summary


# --- development calibration ---


def audit_development(root: Path) -> dict:
    """Recompute D16 reference means, MDEs, NI margin and survival bands."""
    producer = root / "output" / "development" / "producer"
    records = load_records(producer, ("incumbent",))
    means = {
        m: mean([r["mass_integral"] for (_, mix, _), r in records.items() if mix == m])
        for m in MIXES
    }
    seeds = sorted({seed for _, _, seed in records})
    stop_path, calibration_path = producer / "stop.json", producer / "calibration.json"
    base = {"records": len(records), "reference_means": means, "seeds": seeds}
    if any(value <= 0 for value in means.values()):
        stop, _ = load(stop_path)
        check(
            stop == {"status": "STOP", "reason": "nonpositive_reference_mean"},
            "development stop.json does not match the nonpositive-reference stop",
        )
        check(not calibration_path.exists(), "a stopped development must not write calibration")
        return {
            **base,
            "outcome": OUTCOME_DEV_STOP,
            "stage": stage_evidence(root, "development", expect_pass=False),
        }
    check(not stop_path.exists(), "stop.json present although every reference mean is positive")
    cal, cal_sha = load(calibration_path)
    check(cal.get("schema_version") == "strict-calibration/v1", "calibration schema_version")
    check(cal.get("seed_namespace") == "development", "calibration seed_namespace")
    reference = cal.get("reference_checkpoint_sha256")
    check(
        reference == APEX_INCUMBENT and reference != ORIGINAL_6102,
        f"calibration reference_checkpoint_sha256 {reference!r} is not the Apex incumbent",
    )
    check(cal.get("profile_digest") == PROFILE_DIGEST, "calibration profile_digest")
    check(cal.get("source_closure_sha256") == SOURCE_CLOSURE, "calibration source closure")
    listed = cal.get("seeds")
    check(isinstance(listed, list) and len(listed) == WORLDS_PER_MIX, "calibration seeds count")
    check(sorted(listed) == seeds, "calibration seeds differ from the record seeds")
    rows = cal.get("reference_records")
    check(isinstance(rows, list) and len(rows) == len(records), "calibration reference_records")
    for row in rows:
        key = ("incumbent", row.get("mix"), row.get("world_seed"))
        check(key in records, f"calibration row {key} has no record file")
        check(row.get("record") == records[key], f"calibration row {key} differs from its file")
        check(
            row.get("checkpoint_sha256") == cal.get("reference_checkpoint_sha256"),
            f"calibration row {key} names a different checkpoint",
        )
    check(len({(r["mix"], r["world_seed"]) for r in rows}) == len(rows), "duplicate rows")
    source = digest({"records": rows})
    check(cal.get("reference_source_sha256") == source, "reference_source_sha256 mismatch")
    check(cal.get("absolute_delta_ni_fraction") == NI_FRACTION, "NI fraction changed")
    check(cal.get("mde_fraction_by_mix") == {m: MDE_FRACTION for m in MIXES}, "MDE fraction")
    mde = {m: means[m] * MDE_FRACTION for m in MIXES}
    ni = means["scripted"] * NI_FRACTION
    check(set(cal.get("mde_by_mix") or {}) == set(MIXES), "calibration mde_by_mix mixes")
    for m in MIXES:
        check(close(cal["mde_by_mix"][m], mde[m]), f"calibration mde_by_mix[{m}] mismatch")
    check(close(cal.get("absolute_delta_ni"), ni), "calibration absolute_delta_ni mismatch")
    bands = cal.get("behavioral_bands")
    check(isinstance(bands, list) and len(bands) == len(MIXES), "behavioral_bands count")
    survival = {}
    for m, band in zip(MIXES, bands):
        survival[m] = mean(
            [r["survival_fraction"] for (_, mix, _), r in records.items() if mix == m]
        )
        check(band.get("name") == f"survival-{m}", f"band name for {m}")
        check(band.get("metric") == "survival_fraction", f"band metric for {m}")
        check(band.get("mix_scope") == [m], f"band mix_scope for {m}")
        check(band.get("bound_source_sha256") == source, f"band source for {m}")
        check(close(band.get("lower"), survival[m] + SURVIVAL_LOWER_OFFSET), f"band lower {m}")
        check(close(band.get("upper"), survival[m] + SURVIVAL_UPPER_OFFSET), f"band upper {m}")
    stage = stage_evidence(root, "development", expect_pass=True)
    check(
        stage["artifact_sha256"].get("producer/calibration.json") == cal_sha,
        "development report does not bind the audited calibration",
    )
    return {
        **base,
        "outcome": "CALIBRATED",
        "calibration_sha256": cal_sha,
        "reference_checkpoint_sha256": reference,
        "profile_digest": cal["profile_digest"],
        "source_closure_sha256": cal["source_closure_sha256"],
        "mde_by_mix": mde,
        "absolute_delta_ni": ni,
        "survival_means": survival,
        "stage": stage,
    }


# --- paired pilot sizing ---


def audit_pilot(root: Path, development: dict) -> dict:
    """Re-pair P16 records, recompute per-mix delta SD, required N and PASS/STOP."""
    producer = root / "output" / "pilot" / "producer"
    records = load_records(producer, ("candidate", "incumbent"))
    seeds = sorted({seed for _, _, seed in records})
    check(not set(seeds) & set(development["seeds"]), "development and pilot seeds overlap")
    pilot, pilot_sha = load(producer / "pilot.json")
    check(pilot.get("schema_version") == "strict-paired-pilot/v1", "pilot schema_version")
    check(pilot.get("sizing_method") == SIZING_METHOD, "pilot sizing_method")
    check(pilot.get("declared_per_mix_power") == POWER, "pilot declared power")
    check(pilot.get("family_alpha") == FAMILY_ALPHA, "pilot family alpha")
    check(
        pilot.get("candidate_sha256") == ORIGINAL_6102,
        f"pilot candidate_sha256 {pilot.get('candidate_sha256')!r} is not ORIGINAL 6102",
    )
    check(
        pilot.get("incumbent_sha256") == development["reference_checkpoint_sha256"],
        "pilot incumbent differs from the development calibration reference",
    )
    for key in ("profile_digest", "source_closure_sha256"):
        check(pilot.get(key) == development[key], f"pilot {key} differs from calibration")
    mde = pilot.get("mde_by_mix")
    check(isinstance(mde, dict) and set(mde) == set(MIXES), "pilot mde_by_mix mixes")
    for m in MIXES:
        check(close(mde[m], development["mde_by_mix"][m]), f"pilot mde[{m}] != calibration")
    pairs = pilot.get("pairs")
    check(isinstance(pairs, list) and len(pairs) == len(records) // 2, "pilot pair count")
    check(len({(p.get("mix"), p.get("world_seed")) for p in pairs}) == len(pairs), "dup pairs")
    deltas: dict[str, list[float]] = {m: [] for m in MIXES}
    for pair in pairs:
        mix, seed = pair.get("mix"), pair.get("world_seed")
        cand, inc = records.get(("candidate", mix, seed)), records.get(("incumbent", mix, seed))
        check(cand is not None and inc is not None, f"pair ({mix}, {seed}) lacks a record")
        check(cand["world_identity"] == inc["world_identity"], f"pair ({mix}, {seed}) worlds")
        check(pair.get("world_identity") == inc["world_identity"], f"pair ({mix}, {seed}) id")
        for role, record in (("candidate", cand), ("incumbent", inc)):
            check(
                pair.get(f"{role}_mass_integral") == record["mass_integral"],
                f"pair ({mix}, {seed}) {role} mass differs from its record",
            )
        deltas[mix].append(cand["mass_integral"] - inc["mass_integral"])
    per_mix = {}
    for m in MIXES:
        check(len(deltas[m]) == WORLDS_PER_MIX, f"pilot mix {m} has {len(deltas[m])} pairs")
        sd = sample_sd(deltas[m])
        per_mix[m] = {
            "n": len(deltas[m]),
            "paired_delta_std": sd,
            "mde": mde[m],
            "recommended_n": required_count(sd, mde[m]),
        }
    final_n = max(FLOOR, max(row["recommended_n"] for row in per_mix.values()))
    status = "PASS" if final_n <= MAX_FINAL_WORLDS else "STOP"
    sizing_file, sizing_sha = load(producer / "sizing.json")
    check(sizing_file.get("status") == status, f"sizing status {sizing_file.get('status')!r}")
    check(sizing_file.get("final_n") == final_n, f"sizing final_n {sizing_file.get('final_n')}")
    check((sizing_file.get("artifact") or {}).get("sha256") == pilot_sha, "sizing pilot hash")
    sizing = sizing_file.get("sizing") or {}
    check(sizing.get("method") == SIZING_METHOD, "sizing method")
    check(close(sizing.get("planning_alpha_per_mix"), PLANNING_ALPHA), "sizing planning alpha")
    check(sizing.get("minimum_final_worlds") == FLOOR, "sizing floor")
    check(sizing.get("required_final_worlds") == final_n, "sizing required_final_worlds")
    for m in MIXES:
        row = (sizing.get("per_mix") or {}).get(m) or {}
        check(row.get("n") == per_mix[m]["n"], f"sizing n for {m}")
        check(row.get("recommended_n") == per_mix[m]["recommended_n"], f"sizing N for {m}")
        check(close(row.get("paired_delta_std"), per_mix[m]["paired_delta_std"]), f"sd {m}")
        check(close(row.get("mde"), per_mix[m]["mde"]), f"sizing mde for {m}")
    outcome = OUTCOME_PILOT_PASS if status == "PASS" else OUTCOME_PILOT_STOP
    stage = stage_evidence(root, "pilot", expect_pass=True)
    bound = stage["artifact_sha256"]
    check(bound.get("producer/pilot.json") == pilot_sha, "pilot report does not bind pilot.json")
    check(bound.get("producer/sizing.json") == sizing_sha, "pilot report does not bind sizing")
    return {
        "records": len(records),
        "seeds": seeds,
        "pilot_sha256": pilot_sha,
        "sizing_sha256": sizing_sha,
        "candidate_sha256": pilot["candidate_sha256"],
        "incumbent_sha256": pilot["incumbent_sha256"],
        "per_mix": per_mix,
        "final_n": final_n,
        "status": status,
        "outcome": outcome,
        "stage": stage,
    }


# --- entry point ---


def audit(root: Path) -> dict:
    development = audit_development(root)
    pilot_dir = root / "output" / "pilot"
    if development["outcome"] == OUTCOME_DEV_STOP:
        check(not (pilot_dir / "producer").exists(), "pilot ran after a development stop")
        return {"producer_outcome": OUTCOME_DEV_STOP, "development": development}
    pilot = audit_pilot(root, development)
    return {"producer_outcome": pilot["outcome"], "development": development, "pilot": pilot}


def _emit(out: Path, name: str, value: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / name).open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    base = {"schema_version": 1, "root": str(args.root), "non_claims": NON_CLAIMS}
    if any((args.out / name).exists() for name in ("report.json", "failure.json")):
        print(f"strict pilot audit refused: {args.out} already holds a verdict", file=sys.stderr)
        return 2
    try:
        result = audit(args.root)
    except (
        AuditError,
        ArithmeticError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        AttributeError,
    ) as error:
        _emit(args.out, "failure.json", {**base, "status": "FAIL", "error": str(error)})
        print(f"strict pilot audit FAIL: {error}", file=sys.stderr)
        return 1
    _emit(args.out, "report.json", {**base, "status": "PASS", **result})
    print(f"strict pilot audit PASS: {result['producer_outcome']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
