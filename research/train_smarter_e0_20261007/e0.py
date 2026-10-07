#!/usr/bin/env python3
"""E0 sight premise probe (Tier-0 diagnostic; rule pre-registered in README.md).

Plays served frp3-s12 + v8 on the bit-exact SIMD engine (the frp3 death census's exact
configuration: H10000 LH-1 profile, strict balanced rosters, three mixes) on the fresh domain
:data:`DOMAIN`, and at every hero decision with ``frame % 25 == 0`` and ``L >= 150`` records,
read-only, the 61 inputs the policy acted on, frp3's 256-D ``feature_layer`` output, the 6 S
features of memo §3.2 and the static closure counts of memo §2.1. ``analyze`` then fits the two
L2 logistic models (baseline vs augmented) with world-grouped 5-fold CV and applies the
pre-registered rule with a world-clustered bootstrap.

Commands::

  e0.py register-campaign            # loop owner: add the train_smarter_e0 ledger entry
  e0.py namespaces                   # fail-closed disjointness report (1 slot, ~5 min)
  caffeinate -dimsu env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
      $P research/train_smarter_e0_20261007/e0.py run
  e0.py analyze                      # pure; writes <root>/result.json

Smoke: ``run --smoke --out <scratch> --worlds-per-mix 2 --frames 600``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TRAP = REPO / "research" / "trap_horizon_20261001"
if str(TRAP) not in sys.path:
    sys.path.insert(0, str(TRAP))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from research.death_census_frp3_20261006 import census as cz  # noqa: E402
from research.trap_horizon_20261001 import diagnose as base  # noqa: E402

SCHEMA = "train-smarter-e0/v1"
AUTHORITY = "tier-0 development diagnostic (non-authoritative; not a screen, not gate evidence)"
DOMAIN = "apex-train-smarter-e0-v1"
SMOKE_DOMAIN = "apex-train-smarter-e0-smoke-v1"
NAMESPACE = "worlds"
WORLDS_PER_MIX = 67  # 201 episodes
HORIZON = 10000
SAMPLE_EVERY = 25
MIN_LENGTH = 150
LABEL_FRAMES = 300
CENSOR_FROM = HORIZON - LABEL_FRAMES  # decisions with f >= 9700 are excluded
SUBSET = (300, 900)
MIN_EVENTS = 40
FOLDS = 5
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261007
THRESHOLD = 0.02
GRID_CELLS = 145 * 83
LENGTH_BANDS = ((150, 299), (300, 599), (600, 899), (900, 1199), (1200, 10**9))
BATCH_WORLDS = 5
ARTIFACTS = cz.ARTIFACTS
DEFAULT_ROOT = ARTIFACTS / "train-smarter-20261007" / "e0" / "run-v1"
CAMPAIGN_PATH = ARTIFACTS / "ongoing-research-20260913" / "campaign.json"
CAMPAIGN_ENTRY = "train_smarter_e0"
REQUIRED_ENV = {"SNAKE_DQN_DEVICE": "cpu", "OMP_NUM_THREADS": "2"}
S_NAMES = ("log_length", "move_left", "move_straight", "move_right", "tail_reachable", "own_free")
NO_COUNT = -2  # action not evaluated (masked out)


# ---------------------------------------------------------------------------
# S features and static closure (pure; memo §2.1 / §3.2, README definitions)
# ---------------------------------------------------------------------------
def tail_reachable(world: Any, state: Any, slack: int = base.TAIL_SLACK) -> int:
    """1 iff the tail-aware search from the head (uncapped; README A1) reaches the tail."""
    body = state.body
    if len(body) < 2:
        return 1
    cap = GRID_CELLS + 1
    release = base.own_release(state, slack)
    tail = body[-1]
    start = body[0]
    seen = {start}
    queue = deque([(start, 0)])
    count = 0
    blocked, in_bounds = world.blocked, world.in_bounds
    while queue and count < cap:
        (gx, gy), dist = queue.popleft()
        count += 1
        if (gx, gy) == tail:
            return 1
        for nb in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
            if nb in seen or nb in blocked or not in_bounds(nb):
                continue
            when = release.get(nb)
            if when is not None and dist + 1 < when:
                continue
            seen.add(nb)
            queue.append((nb, dist + 1))
    return 0


def own_free(world: Any, state: Any) -> float:
    """Own-component free cells / L, capped at 2 (static; whole own body is wall)."""
    length = max(1, int(state.length))
    count = base._region_count(world, state, len(state.body) + 1, 2 * length + 1)
    return float(min(max(count - 1, 0) / length, 2.0))


def action_counts(world: Any, state: Any, mask: Sequence[bool]) -> List[int]:
    """Tail-aware count (limit L) after each action: normal moves always, boost if legal.

    -1 = the move dies at once; :data:`NO_COUNT` = a masked boost move (not evaluated).
    """
    length = max(1, int(state.length))
    out: List[int] = []
    for action in range(6):
        if action >= 3 and not bool(mask[action]):
            out.append(NO_COUNT)
            continue
        nxt, _how = base.step_hero(world, state, action)
        out.append(-1 if nxt is None else int(base.tail_aware_count(world, nxt, length)))
    return out


def s_features(world: Any, state: Any, counts: Sequence[int]) -> np.ndarray:
    length = max(1, int(state.length))
    moves = [0.0 if c < 0 else min(c / length, 1.0) for c in counts[:3]]
    return np.asarray(
        [
            math.log(length) / math.log(GRID_CELLS),
            *moves,
            float(tail_reachable(world, state)),
            own_free(world, state),
        ],
        dtype=np.float64,
    )


def closed(counts: Sequence[int], mask: Sequence[bool], length: int) -> bool:
    """Memo §2.1 static closure: every masked-legal action gives a count < L (or dies)."""
    legal = [c for a, c in enumerate(counts) if bool(mask[a]) and c != NO_COUNT]
    return bool(legal) and all(c < int(length) for c in legal)


# ---------------------------------------------------------------------------
# Capture (read-only wrappers; originals run first, results unchanged)
# ---------------------------------------------------------------------------
class Sampler:
    def __init__(
        self, envs: int, monitor: Optional[cz.SafetyMonitor], min_length: int = MIN_LENGTH
    ) -> None:
        self.envs = int(envs)
        self.min_length = int(min_length)
        self.monitor = monitor
        self.sim: Any = None
        self.meta: Optional[Dict[str, Any]] = None
        self.rows: List[Dict[str, Any]] = []
        self.death_frame: Dict[int, int] = {}
        self.frames_observed = 0
        self.decisions_seen = 0

    def world_state(self, sim: Any, env: int, slot: int) -> Tuple[Any, Any]:
        others = [
            cz._ordered_cells(sim, env, s)
            for s in range(int(sim.S))
            if s != slot and bool(sim.alive[env, s])
        ]
        snap = {
            "body": cz._ordered_cells(sim, env, slot),
            "length": int(sim.length[env, slot]),
            "direction": int(sim.direction[env, slot]),
            "boost_frames": int(sim.boost_frames[env, slot]),
            "others": np.concatenate(others) if others else np.zeros((0, 2), np.int64),
            "food": np.asarray(list(sim.food_cells[env]), dtype=np.int64).reshape(-1, 2),
        }
        return base.world_and_state(snap, self.meta)

    def capture(self, policy: Any, sim: Any, slots: np.ndarray, masked_q: Any, mask: Any) -> None:
        import torch

        if self.sim is None:
            self.sim = sim
            self.meta = {
                "grid_width": int(sim.grid_w),
                "grid_height": int(sim.grid_h),
                "min_boost_length": int(sim.cfg.min_boost_length),
                "boost_cost_frames": int(sim.cfg.boost_length_cost_frames),
                "trail_food": bool(sim.v2),
            }
        elif sim is not self.sim:
            raise RuntimeError("one sampler per run_simd_eval call")
        slots_arr = np.asarray(slots, dtype=np.int64).reshape(-1, 2)
        pick = np.flatnonzero(np.isin(slots_arr[:, 1], list(policy.veto_slots)))
        self.decisions_seen += len(pick)
        take = [
            i
            for i in pick
            if int(sim.frame[slots_arr[i, 0]]) % SAMPLE_EVERY == 0
            and int(sim.length[slots_arr[i, 0], slots_arr[i, 1]]) >= self.min_length
        ]
        if not take:
            return
        rows = slots_arr[take]
        states, _exact = policy.runtime.selection(rows)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
            feats = policy.network.feature_layer(x).cpu().numpy().astype(np.float32)
        q_all = masked_q.cpu().numpy()
        mask_all = np.asarray(mask, dtype=bool)
        for j, i in enumerate(take):
            env, slot = int(slots_arr[i, 0]), int(slots_arr[i, 1])
            world, state = self.world_state(sim, env, slot)
            counts = action_counts(world, state, mask_all[i])
            self.rows.append(
                {
                    "env": env,
                    "frame": int(sim.frame[env]),
                    "length": int(state.length),
                    "state": np.asarray(states[j], np.float32),
                    "feat": feats[j],
                    "s": s_features(world, state, counts),
                    "counts": np.asarray(counts, np.int32),
                    "mask": mask_all[i].copy(),
                    "q": np.asarray(q_all[i], np.float32),
                }
            )

    def observe_frame(self, payload: Mapping[str, Any]) -> None:
        self.frames_observed += 1
        if self.monitor is not None:
            self.monitor.wait_if_unsafe()


_ACTIVE: List[Sampler] = []


@contextmanager
def sampling(sampler: Sampler) -> Iterator[Sampler]:
    from src.simd_env.batch_sim import BatchSim
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    original_apply = Vector61SimdPolicy._apply_veto
    original_resolve = BatchSim.__dict__["_resolve_collisions"]

    def apply(self, sim, slots, masked_q, mask, actions):  # type: ignore[no-untyped-def]
        out = original_apply(self, sim, slots, masked_q, mask, actions)
        if self.veto_slots:
            if self.veto_variant != cz.VARIANT:
                raise RuntimeError(f"E0 expects the v8 hero veto, got {self.veto_variant}")
            sampler.capture(self, sim, slots, masked_q, mask)
        return out

    def resolve(self):  # type: ignore[no-untyped-def]
        result = original_resolve(self)
        if self is sampler.sim:
            cause = result[0]
            active = self._active_envs()
            for env in np.flatnonzero(self.alive[:, 0] & (cause[:, 0] != 0) & active):
                sampler.death_frame.setdefault(int(env), int(self.frame[env]))
        return result

    if _ACTIVE:
        raise RuntimeError("E0 sampling is not re-entrant")
    _ACTIVE.append(sampler)
    Vector61SimdPolicy._apply_veto = apply
    BatchSim._resolve_collisions = resolve
    try:
        yield sampler
    finally:
        Vector61SimdPolicy._apply_veto = original_apply
        BatchSim._resolve_collisions = original_resolve
        _ACTIVE.clear()


# ---------------------------------------------------------------------------
# Namespaces (fail closed) and campaign registration
# ---------------------------------------------------------------------------
def world_seeds(domain: str, count: int) -> List[int]:
    from research.apex_safety_20260926 import dev_screen as ds

    return ds.screen_seeds(int(count), domain, NAMESPACE)


def campaign_fragment() -> Dict[str, Any]:
    return {
        "namespaces": {
            "recipe": "uint32 big-endian prefix of sha256('<domain>|<purpose>|<index>')",
            "domains": [DOMAIN, SMOKE_DOMAIN],
            "purposes": [NAMESPACE],
            "excludes": "every bank FRP-v4's preflight enumerates (incl. FRP-v4's own banks and "
            "streams, LH-1, frp3 census/strict/serving) + all-branch literals + every artifact "
            "root's saved seeds",
        }
    }


def register_campaign(path: Path = CAMPAIGN_PATH) -> Dict[str, Any]:
    raw = path.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    ledger = json.loads(raw.decode("utf-8"))
    fragment = campaign_fragment()
    entry = ledger.get(CAMPAIGN_ENTRY)
    if entry is not None:
        if entry.get("namespaces") != fragment["namespaces"]:
            raise ValueError(f"{CAMPAIGN_ENTRY}.namespaces exists and differs")
        return {"changed": False}
    for name, other in ledger.items():
        doms = (
            (other or {}).get("namespaces", {}).get("domains", [])
            if isinstance(other, dict)
            else []
        )
        if set(doms) & {DOMAIN, SMOKE_DOMAIN}:
            raise ValueError(f"domain already registered under {name}")
    ledger[CAMPAIGN_ENTRY] = {
        "status": "REGISTERED (Tier-0 diagnostic, non-authoritative)",
        "date": "2026-10-07",
        "study": "E0 sight premise probe (train-smarter memo rev 2 §5.2; branch train-smarter-e0)",
        **fragment,
    }
    text = json.dumps(ledger, indent=2) + ("\n" if raw.endswith(b"\n") else "")
    fd, tmp = tempfile.mkstemp(prefix=".campaign-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            raise RuntimeError(f"{path} changed during the edit; nothing was written")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return {"changed": True, "sha256_before": before}


def registered(path: Path = CAMPAIGN_PATH) -> bool:
    entry = json.loads(path.read_text()).get(CAMPAIGN_ENTRY)
    return isinstance(entry, dict) and entry.get("namespaces") == campaign_fragment()["namespaces"]


def exclusion_sets(root: Path) -> Dict[str, Any]:
    """FRP-v4's prior_exclusions with every artifact root scanned (FRP-v4's included, E0's own
    root skipped), plus FRP-v4's own banks and stream prefixes; own domains filtered out."""
    from research.apex_veto_v8_serving_20261003 import serving_run as v8serve
    from research.apex_veto_v8_strict_20261003 import spec as v8spec
    from research.death_census_v8_20261003 import census as v8census
    from research.frp_v4_20261007 import namespaces as v4

    sets: Dict[str, List[int]] = dict(v8spec.excluded_seeds())
    for dom in v8spec.NAMESPACES.values():
        sets[f"{dom}/worlds[0:{v8spec.EXCLUSION_PREFIX}] (v8 strict bank)"] = v4.bank(
            dom, "worlds", v8spec.EXCLUSION_PREFIX
        )
    sets.update(v8serve.v8_strict_observed_seeds())
    sets.update(v8census.extra_exclusions("__train_smarter_e0__"))
    sets.update(v4.frp_v2_exclusions())
    sets.update(v4.frp_v3_exclusions())
    sets.update(v4.frp3_strict_exclusions())
    own = {DOMAIN, SMOKE_DOMAIN}
    literals = sorted((set(v4.repo_domain_literals()) | set(v4.branch_domain_literals())) - own)
    table: Dict[str, Sequence[str]] = {name: v4.WEB_PURPOSES for name in literals}
    for name, purposes in v4.NEWER_DOMAINS.items():
        table[name] = tuple(dict.fromkeys([*table.get(name, ()), *purposes]))
    from research.frp_v4_20261007 import spec as v4spec

    for dom in v4spec.FRP_DOMAINS:
        table[dom] = tuple(dict.fromkeys([*table.get(dom, ()), *v4.WEB_PURPOSES]))
    sets.update(v4.domain_prefixes(table))
    for name, seeds in v4.eval_banks().items():
        sets[f"frp-v4 bank {name}"] = [int(v) for v in seeds]
    for name, seeds in v4.stream_prefixes().items():
        sets[f"frp-v4 stream {name}"] = [int(v) for v in seeds]
    scanned = v4.scan_artifacts(ARTIFACTS, skip=(root.parent,))
    for name, row in scanned.items():
        sets[f"saved:{name}"] = row["seeds"]
    sets["small-integer-seeds-0-999"] = list(range(1000))
    return {
        "sets": sets,
        "literals": literals,
        "scan": {k: {kk: vv for kk, vv in v.items() if kk != "seeds"} for k, v in scanned.items()},
    }


def namespaces_main(args: argparse.Namespace) -> int:
    from research.apex_safety_20260926 import dev_screen as ds

    root = args.root.resolve()
    path = root / "namespaces" / "namespace_report.json"
    if path.exists():
        print(f"refusing: {path} exists (create-only)", file=sys.stderr)
        return 2
    if not registered():
        print(f"refusing: {DOMAIN} not registered ({CAMPAIGN_ENTRY})", file=sys.stderr)
        return 2
    if not (cz.on_ac_power() and cz.lid_open()):
        print("refusing: not on AC power or lid closed", file=sys.stderr)
        return 2
    slots = ds.acquire_cpu_slots(cz.SLOT_ROOT, 1, float(args.slot_timeout), pool=cz.SLOT_POOL)
    try:
        started = time.monotonic()
        seeds = world_seeds(DOMAIN, WORLDS_PER_MIX)
        prior = exclusion_sets(root)
        mine = set(seeds)
        overlaps = {
            k: sorted(mine & set(int(v) for v in vals)) for k, vals in prior["sets"].items()
        }
        overlaps = {k: v for k, v in overlaps.items() if v}
        census = cz.disjointness(seeds, DOMAIN)
        disjoint = not overlaps and len(mine) == len(seeds) and bool(census["disjoint"])
        report = {
            "schema_version": f"{SCHEMA}/namespaces",
            "domain": DOMAIN,
            "namespace": NAMESPACE,
            "seeds": seeds,
            "exclusion_sets_checked": len(prior["sets"]),
            "excluded_seed_total": len(set().union(*[set(v) for v in prior["sets"].values()])),
            "branch_and_repo_literals": prior["literals"],
            "artifact_scan": prior["scan"],
            "frp3_census_check_disjoint": bool(census["disjoint"]),
            "overlaps": overlaps,
            "disjoint": disjoint,
            "seconds": time.monotonic() - started,
            "git": base._git(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        cz.write_new_json(path, report)
        print(json.dumps({"disjoint": disjoint, "overlaps": overlaps, "report": str(path)}))
        return 0 if disjoint else 1
    finally:
        ds.release_cpu_slots(slots)


def verify_namespaces(root: Path, seeds: Sequence[int]) -> Dict[str, Any]:
    path = root / "namespaces" / "namespace_report.json"
    if not path.is_file():
        raise SystemExit(f"namespace report missing: {path}")
    report = json.loads(path.read_text())
    if report["domain"] != DOMAIN or [int(s) for s in report["seeds"]] != list(seeds):
        raise SystemExit("namespace report does not name this domain / seed list")
    if not report["disjoint"]:
        raise SystemExit(f"namespace report not disjoint: {report['overlaps']}")
    if not registered():
        raise SystemExit("campaign registration missing")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


# ---------------------------------------------------------------------------
# Run (one CPU slot)
# ---------------------------------------------------------------------------
def run_refusal(args: argparse.Namespace) -> Optional[str]:
    if args.smoke:
        if args.out is None:
            return "--smoke needs --out (scratch)"
    else:
        if (
            args.out is not None
            or args.frames is not None
            or args.worlds_per_mix != WORLDS_PER_MIX
            or args.min_length != MIN_LENGTH
        ):
            return "--out/--frames/--worlds-per-mix/--min-length are smoke-only"
        if base._git()["dirty_paths"]:
            return "working tree is dirty (the real run starts from a clean commit)"
    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        return f"environment must have {REQUIRED_ENV}, got {wrong}"
    if not cz.on_ac_power():
        return "not on AC power"
    if not cz.lid_open():
        return "lid closed (or unreadable)"
    return None


def run_main(args: argparse.Namespace, argv: Optional[Sequence[str]]) -> int:
    refusal = run_refusal(args)
    if refusal:
        print(f"refusing: {refusal}", file=sys.stderr)
        return 2
    out = (args.out if args.smoke else args.root / "sim").resolve()
    if out.exists():
        print(f"refusing: {out} exists (create-only)", file=sys.stderr)
        return 2
    from research.apex_safety_20260926 import dev_screen as ds

    slots = ds.acquire_cpu_slots(cz.SLOT_ROOT, 1, float(args.slot_timeout), pool=cz.SLOT_POOL)
    try:
        return _run(args, out, argv, Path(slots[0].name).name)
    finally:
        ds.release_cpu_slots(slots)


def _run(args: argparse.Namespace, out: Path, argv: Optional[Sequence[str]], slot: str) -> int:
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from research.apex_safety_20260926 import dev_screen as ds
    from research.compute.thermal_guard import ThermalGuard, admit_next_episode
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation import safety_veto_v8
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.simd_env.eval_engine import run_simd_eval
    from src.simd_env.vector61_policy import vector61_provenance
    from web.backend import safety_veto_serving as serving
    from web.backend import served_checkpoint as served

    started = time.monotonic()
    if serving.VARIANT_RELEASED_DEFAULT != cz.VARIANT or float(serving.V8_LAMBDA) != cz.LAMBDA:
        raise SystemExit("released Watch veto is not v8(lambda=8)")
    if served.FRP3_S12_SHA256 != cz.FRP3_SHA256 or served.CHECKPOINT_RELEASED_DEFAULT != "frp3-s12":
        raise SystemExit("served registry does not name frp3-s12 (eec144bf) as the default")
    domain = SMOKE_DOMAIN if args.smoke else DOMAIN
    horizon = int(args.frames) if (args.smoke and args.frames) else HORIZON
    seeds = world_seeds(domain, int(args.worlds_per_mix))
    ns_report = None if args.smoke else verify_namespaces(args.root.resolve(), seeds)
    if ds.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise SystemExit("deployment config bytes differ from dev_screen.CONFIG_SHA256")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(ds.PROFILE_NAME, ds.HORIZON)
    if profile.digest != ds.PROFILE_DIGEST:
        raise SystemExit("resolved profile digest differs from dev_screen.PROFILE_DIGEST")
    if horizon != ds.HORIZON:
        from dataclasses import replace

        profile = replace(profile, scored_horizon=horizon)
    if horizon == HORIZON and profile.digest != cz.PROFILE_DIGEST_H10000:
        raise SystemExit("H10000 profile digest differs from the LH-1 pin")
    method = safety_veto_v8.method_for(cz.LAMBDA)
    provenance = vector61_provenance(cz.VECTOR61_FORWARD, cz.VARIANT, cz.LAMBDA)
    design = ds._design_rows(seeds)
    out.mkdir(parents=True)
    (out / "batches").mkdir()
    log = cz.EventLog(out / "events.jsonl")
    monitor = cz.SafetyMonitor(max_pause=float(args.max_pause_seconds), log=log).start()
    guard = ThermalGuard(ac_reader=cz.on_ac_power)
    snapshots = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, out)
    source = ds.DEFAULT_CHECKPOINT_DIR / cz.FRP3_NAME
    if ds.sha256_file(source) != cz.FRP3_SHA256:
        raise SystemExit(f"{source} does not hash to the pinned frp3-s12 sha256")
    import shutil

    copy = out / "checkpoints" / f"{cz.FRP3_SHA256}.pth"
    shutil.copyfile(source, copy)
    if ds.sha256_file(copy) != cz.FRP3_SHA256:
        raise SystemExit("frp3 snapshot copy changed during copy")
    snapshots[cz.FRP3_SHA256] = str(copy)
    lookup = ds.agent_lookup(snapshots)
    hero = lookup[cz.FRP3_SHA256]
    cz.write_new_json(
        out / "intent.json",
        {
            "schema_version": SCHEMA,
            "authority": AUTHORITY,
            "argv": list(sys.argv if argv is None else argv),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "git": base._git(),
            "smoke": bool(args.smoke),
            "worlds": {"domain": domain, "namespace": NAMESPACE, "seeds": seeds},
            "namespace_report": ns_report,
            "profile": {"digest": profile.digest, "horizon": horizon},
            "hero": {"name": cz.FRP3_NAME, "sha256": cz.FRP3_SHA256},
            "veto": {"variant": cz.VARIANT, "lambda": cz.LAMBDA, "method": method},
            "engine": {"vector61_forward": cz.VECTOR61_FORWARD, "provenance": provenance},
            "sampling": {
                "every": SAMPLE_EVERY,
                "min_length": int(args.min_length),
                "label_frames": LABEL_FRAMES,
            },
            "checkpoint_snapshots": snapshots,
            "compute": {
                "slot": slot,
                "slot_pool": cz.SLOT_POOL,
                "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                "torch_intraop": torch.get_num_threads(),
                "thermal_guard": guard.config(),
            },
        },
    )
    log({"event": "start", "slot": slot, **monitor.state})

    def admit(stage: str) -> None:
        monitor.wait_if_unsafe()
        ok, reason, _ = admit_next_episode(
            guard,
            backoff_seconds=float(args.thermal_backoff_seconds),
            max_backoffs=int(args.thermal_max_backoffs),
            seconds_left=lambda: math.inf,
            budget_seconds=0.0,
            log=log,
            sleep=time.sleep,
        )
        if not ok:
            log({"event": "stop", "stage": stage, "reason": reason})
            raise RuntimeError(f"{stage}: {reason}")

    episodes: List[Dict[str, Any]] = []
    batch_index = 0
    for mix in ds.MIXES:
        rows = [r for r in design if r["mix"] == mix]
        for batch in cz.chunks(rows, BATCH_WORLDS):
            admit(f"sim {mix}")
            bseeds = [int(r["world_seed"]) for r in batch]
            rosters = {
                int(r["world_seed"]): [lookup[s["member_sha256"]] for s in r["slots"]]
                for r in batch
            }
            identities = {int(r["world_seed"]): _expected_world_identity(r) for r in batch}
            sampler = Sampler(len(batch), monitor, int(args.min_length))
            t0 = time.monotonic()
            with sampling(sampler):
                records = run_simd_eval(
                    hero,
                    rosters[bseeds[0]],
                    horizon,
                    bseeds,
                    profile=profile,
                    opponent_specs_by_world=rosters,
                    world_identities=identities,
                    mix_id=mix,
                    frame_observer=sampler.observe_frame,
                    vector61=True,
                    hero_safety_veto=cz.VARIANT,
                    vector61_forward=cz.VECTOR61_FORWARD,
                    hero_safety_veto_lambda=cz.LAMBDA,
                )
            wall = time.monotonic() - t0
            guard.record_episode(mix, wall / max(1, len(batch)))
            if sampler.frames_observed != horizon:
                raise RuntimeError(f"observer saw {sampler.frames_observed} of {horizon} frames")
            for env, record in enumerate(records):
                seed = bseeds[env]
                if int(record["seed"]) != seed:
                    raise RuntimeError(f"record seed {record['seed']} != {seed}")
                probe = record["probes"]["safety_veto"]
                if probe["method"] != method:
                    raise RuntimeError(f"hero veto is not v8(8): {probe['method']}")
                if record.get("vector61_policy") != dict(provenance):
                    raise RuntimeError("unexpected SIMD provenance")
                died = float(record["deaths"]) >= 1
                if died != (env in sampler.death_frame):
                    raise RuntimeError(f"death capture differs from the record: {mix}-{seed}")
                episodes.append(
                    {
                        "mix": mix,
                        "world_seed": seed,
                        "world_index": seeds.index(seed),
                        "batch": batch_index,
                        "env": env,
                        "died": died,
                        "death_cause": record["probes"].get("death_cause") if died else None,
                        "death_frame": sampler.death_frame.get(env),
                        "mass_integral": record["mass_integral"],
                        "survival_fraction": record["survival_fraction"],
                        "veto_decisions": int(probe["counters"]["decisions"]),
                    }
                )
            rs = sampler.rows
            np.savez_compressed(
                out / "batches" / f"batch-{batch_index:03d}.npz",
                mix=np.asarray([mix] * len(rs)),
                world_seed=np.asarray([bseeds[r["env"]] for r in rs], np.int64),
                env=np.asarray([r["env"] for r in rs], np.int64),
                frame=np.asarray([r["frame"] for r in rs], np.int64),
                length=np.asarray([r["length"] for r in rs], np.int64),
                state=np.asarray([r["state"] for r in rs], np.float32).reshape(len(rs), -1),
                feat=np.asarray([r["feat"] for r in rs], np.float32).reshape(len(rs), -1),
                s=np.asarray([r["s"] for r in rs], np.float64).reshape(len(rs), -1),
                counts=np.asarray([r["counts"] for r in rs], np.int32).reshape(len(rs), -1),
                mask=np.asarray([r["mask"] for r in rs], bool).reshape(len(rs), -1),
                q=np.asarray([r["q"] for r in rs], np.float32).reshape(len(rs), -1),
            )
            log(
                {
                    "event": "batch_done",
                    "batch": batch_index,
                    "mix": mix,
                    "seeds": bseeds,
                    "samples": len(rs),
                    "wall_seconds": wall,
                }
            )
            print(
                json.dumps({"batch": batch_index, "mix": mix, "samples": len(rs), "wall": wall}),
                flush=True,
            )
            batch_index += 1
    cz.write_new_json(out / "episodes.json", episodes)
    for sha, path in snapshots.items():
        if ds.sha256_file(Path(path)) != sha:
            raise RuntimeError(f"checkpoint snapshot {path} changed during the run")
    cz.write_new_json(
        out / "done.json",
        {
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - started,
            "episodes": len(episodes),
            "safety_pauses": monitor.pauses,
            "safety_paused_seconds": monitor.paused_seconds,
        },
    )
    monitor.stop()
    log({"event": "done"})
    return 0


# ---------------------------------------------------------------------------
# Analysis (pure)
# ---------------------------------------------------------------------------
def load_samples(sim_dir: Path) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    episodes = json.loads((sim_dir / "episodes.json").read_text())
    parts: Dict[str, List[np.ndarray]] = {}
    for path in sorted((sim_dir / "batches").glob("batch-*.npz")):
        with np.load(path) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(v) for k, v in parts.items()}
    return data, episodes


def label(data: Mapping[str, np.ndarray], episodes: Sequence[Mapping[str, Any]]) -> Dict:
    """``y`` (1 = self death within [f, f+300)), ``keep`` and ``episode`` ids per sample."""
    index = {(e["mix"], int(e["world_seed"])): i for i, e in enumerate(episodes)}
    n = len(data["frame"])
    y = np.zeros(n, np.int8)
    keep = np.ones(n, bool)
    ep = np.zeros(n, np.int64)
    for i in range(n):
        e_id = index[(str(data["mix"][i]), int(data["world_seed"][i]))]
        ep[i] = e_id
        e = episodes[e_id]
        f = int(data["frame"][i])
        if f >= CENSOR_FROM:
            keep[i] = False
            continue
        if e["died"]:
            d = int(e["death_frame"])
            if d < f:
                raise ValueError(f"sample after death: {e['mix']}-{e['world_seed']} f={f} d={d}")
            if d < f + LABEL_FRAMES:
                if e["death_cause"] == "self":
                    y[i] = 1
                else:
                    keep[i] = False
    return {"y": y, "keep": keep, "episode": ep}


def fit_logistic(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Any]:
    """L2 logistic (sum log-loss + 0.5||w||^2, intercept free) on standardised X."""
    import torch

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = torch.tensor((X - mu) / sd, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b],
        lr=1.0,
        max_iter=1000,
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():  # type: ignore[no-untyped-def]
        opt.zero_grad()
        z = Z @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, t, reduction="sum")
        loss = loss + 0.5 * (w * w).sum()
        loss.backward()
        return loss

    last = math.inf
    for _ in range(20):
        loss = float(opt.step(closure).detach())
        if abs(last - loss) < 1e-9 * max(1.0, abs(loss)):
            break
        last = loss
    return mu, sd, (w.detach().numpy().copy(), float(b.detach()))


def predict(model: Tuple[np.ndarray, np.ndarray, Any], X: np.ndarray) -> np.ndarray:
    mu, sd, (w, b) = model
    return ((X - mu) / sd) @ w + b


def oof_scores(X: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    out = np.zeros(len(y))
    for k in range(FOLDS):
        test = fold == k
        model = fit_logistic(X[~test], y[~test])
        out[test] = predict(model, X[test])
    return out


class WeightedAuc:
    """AUC with ties = 1/2 for per-sample weights; the sort is done once."""

    def __init__(self, score: np.ndarray, y: np.ndarray) -> None:
        order = np.argsort(score, kind="mergesort")
        s = score[order]
        self.order = order
        self.y = y[order].astype(bool)
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        self.starts = starts

    def __call__(self, w: np.ndarray) -> float:
        ww = w[self.order]
        pos = np.where(self.y, ww, 0.0)
        neg = np.where(self.y, 0.0, ww)
        pg = np.add.reduceat(pos, self.starts)
        ng = np.add.reduceat(neg, self.starts)
        below = np.cumsum(ng) - ng
        denom = pos.sum() * neg.sum()
        return float((pg * (below + 0.5 * ng)).sum() / denom) if denom > 0 else float("nan")


def _num(value: float) -> Optional[float]:
    return float(value) if math.isfinite(value) else None


def bootstrap_diff(
    base_s: np.ndarray, aug_s: np.ndarray, y: np.ndarray, world: np.ndarray, n_worlds: int
) -> Dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    a_base, a_aug = WeightedAuc(base_s, y), WeightedAuc(aug_s, y)
    ones = np.ones(len(y))
    point = a_aug(ones) - a_base(ones)
    reps = np.empty(BOOTSTRAP)
    for r in range(BOOTSTRAP):
        counts = np.bincount(rng.integers(0, n_worlds, n_worlds), minlength=n_worlds)
        w = counts[world].astype(np.float64)
        reps[r] = a_aug(w) - a_base(w)
    finite = reps[np.isfinite(reps)]
    ok = len(finite) >= 2
    return {
        "auc_baseline": _num(a_base(ones)),
        "auc_augmented": _num(a_aug(ones)),
        "diff": _num(point),
        "lower90": float(np.percentile(finite, 10)) if ok else None,
        "upper90": float(np.percentile(finite, 90)) if ok else None,
        "replicates": int(len(finite)),
        "replicates_dropped_no_positive_or_negative": int(BOOTSTRAP - len(finite)),
        "replicate_mean": float(finite.mean()) if ok else None,
        "replicate_sd": float(finite.std(ddof=1)) if ok else None,
    }


def decide(subsets: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(subsets.values())
    enough = all(r["events"] >= MIN_EVENTS and r["lower90"] is not None for r in rows)
    go = enough and all(r["lower90"] > THRESHOLD for r in rows)
    no = enough and all(r["upper90"] < THRESHOLD for r in rows)
    status = "GO-S" if go else ("NO-S" if no else "UNDECIDED")
    return {"status": status, "events_ok": enough}


def analyze(sim_dir: Path) -> Dict[str, Any]:
    data, episodes = load_samples(sim_dir)
    lab = label(data, episodes)
    keep = lab["keep"]
    y = lab["y"][keep].astype(np.int64)
    ep = lab["episode"][keep]
    seeds = sorted({int(e["world_seed"]) for e in episodes})
    windex = {s: i for i, s in enumerate(seeds)}
    world = np.asarray([windex[int(s)] for s in data["world_seed"][keep]], np.int64)
    fold = world % FOLDS
    X_base = np.concatenate([data["state"][keep], data["feat"][keep]], axis=1).astype(np.float64)
    X_aug = np.concatenate([X_base, data["s"][keep]], axis=1)
    base_s = oof_scores(X_base, y, fold)
    aug_s = oof_scores(X_aug, y, fold)
    length = data["length"][keep]
    subsets: Dict[str, Dict[str, Any]] = {}
    for name, sel in (
        ("all", np.ones(len(y), bool)),
        (f"L_{SUBSET[0]}_{SUBSET[1]}", (length >= SUBSET[0]) & (length <= SUBSET[1])),
    ):
        events = len({int(e) for e in ep[sel & (y == 1)]})
        row = bootstrap_diff(base_s[sel], aug_s[sel], y[sel], world[sel], len(seeds))
        row.update({"decisions": int(sel.sum()), "positives": int(y[sel].sum()), "events": events})
        subsets[name] = row
    # Descriptive: static-closure base rate by length band (memo review S2).
    counts, mask = data["counts"], data["mask"]
    is_closed = np.asarray(
        [closed(counts[i], mask[i], int(data["length"][i])) for i in range(len(counts))]
    )
    no_death_ep = np.asarray([not episodes[int(e)]["died"] for e in lab["episode"]])
    base_rate: Dict[str, Any] = {}
    for lo, hi in LENGTH_BANDS:
        band = (data["length"] >= lo) & (data["length"] <= hi)
        row = {}
        for name, sel in (
            ("y1", band & keep & (lab["y"] == 1)),
            ("y0", band & keep & (lab["y"] == 0)),
            ("no_death_episode", band & no_death_ep),
        ):
            row[name] = {
                "decisions": int(sel.sum()),
                "closed_share": float(is_closed[sel].mean()) if sel.any() else None,
            }
        base_rate[f"{lo}-{hi if hi < 10**9 else 'up'}"] = row
    causes: Dict[str, int] = {}
    for e in episodes:
        if e["died"]:
            causes[str(e["death_cause"])] = causes.get(str(e["death_cause"]), 0) + 1
    return {
        "schema_version": f"{SCHEMA}/result",
        "authority": AUTHORITY,
        "rule": "README.md (memo rev 2 §5.2 verbatim)",
        "decision": decide(subsets),
        "subsets": subsets,
        "samples": {
            "total": int(len(keep)),
            "kept": int(keep.sum()),
            "excluded": int((~keep).sum()),
            "features_baseline": int(X_base.shape[1]),
            "features_augmented": int(X_aug.shape[1]),
        },
        "episodes": {
            "total": len(episodes),
            "deaths_by_cause": causes,
            "self_deaths": causes.get("self", 0),
        },
        "closure_base_rate": base_rate,
        "s_feature_names": list(S_NAMES),
    }


def analyze_main(args: argparse.Namespace) -> int:
    root = args.out if args.out is not None else args.root
    sim = root.resolve() if args.out is not None else (root / "sim").resolve()
    if not (sim / "done.json").is_file():
        print(f"refusing: {sim} has no done.json (INCOMPLETE)", file=sys.stderr)
        return 2
    dest = (args.root.resolve() / "result.json") if args.out is None else sim / "result.json"
    if dest.exists():
        print(f"refusing: {dest} exists (create-only)", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    result = analyze(sim)
    result["analysis_seconds"] = time.monotonic() - t0
    result["git"] = base._git()
    cz.write_new_json(dest, result)
    print(json.dumps({"decision": result["decision"], "subsets": result["subsets"]}, indent=1))
    return 0


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("register-campaign")
    ns = sub.add_parser("namespaces")
    ns.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ns.add_argument("--slot-timeout", type=float, default=600.0)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--out", type=Path, default=None)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--worlds-per-mix", type=int, default=WORLDS_PER_MIX)
    run.add_argument("--frames", type=int, default=None)
    run.add_argument("--min-length", type=int, default=MIN_LENGTH)
    run.add_argument("--slot-timeout", type=float, default=7200.0)
    run.add_argument("--max-pause-seconds", type=float, default=3600.0)
    run.add_argument("--thermal-backoff-seconds", type=float, default=60.0)
    run.add_argument("--thermal-max-backoffs", type=int, default=5)
    an = sub.add_parser("analyze")
    an.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    an.add_argument("--out", type=Path, default=None, help="smoke sim dir")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.command == "register-campaign":
        print(json.dumps(register_campaign()))
        return 0
    if args.command == "namespaces":
        return namespaces_main(args)
    if args.command == "analyze":
        return analyze_main(args)
    return run_main(args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
