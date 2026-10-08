#!/usr/bin/env python3
"""Diagnostic replay (docs/research/mac_pod_divergence_diag_2026-10-07.md) of FRP-v5-S2 identity unit-0 (incumbent, s40, frozen) on the Mac.

Mirrors research.pod_phaser.identity.run_side (config, profile, snapshots, design rows,
evaluate.run_unit with the study's engine settings) WITHOUT slots/key/create-only outputs.
Writes sha256 of each entry's canonical JSON (identity.canonical, seconds stripped) and,
with --instrument, per-decision float32 margins + float64 flip tests for every
vector61 row (hero and opponents).

Usage: replay_tie.py --worlds target|all --out DIR [--instrument] [--threads 1] [--horizon N]
Env: FORCE=frame:slot:action forces one decision (counterfactual); dump.json holds the
float32/float64 Q rows of frame 3997 slot 3 (the tied opponent decision).
"""
import os, sys, argparse, json, hashlib, time, copy

p = argparse.ArgumentParser()
p.add_argument("--worlds", choices=("target", "all"), default="target")
p.add_argument("--out", required=True)
p.add_argument("--instrument", action="store_true")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--horizon", type=int, default=10000)
a = p.parse_args()
os.environ.update({"SNAKE_DQN_DEVICE": "cpu", "OMP_NUM_THREADS": str(a.threads),
                   "MKL_NUM_THREADS": str(a.threads), "OPENBLAS_NUM_THREADS": str(a.threads),
                   "VECLIB_MAXIMUM_THREADS": str(a.threads)})
REPO = os.environ.get("DIAG_REPO", "/Users/josenunez/.codex/worktrees/frp-v5s2-phaser-rp/snake-dqn")  # checkout of 3861eb9
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np  # noqa
import torch  # noqa
import dataclasses  # noqa
from research.pod_phaser import profile as profiles, identity as idm  # noqa

TARGET = 1628800207
prof = profiles.get("frp-v5s2-20261009")
common, ev, spec = prof.mod("common"), prof.mod("evaluate"), prof.spec
from research.apex_safety_20260926 import dev_screen as ds  # noqa
from src.core.config_loader import load_and_initialize_config  # noqa
from src.scripts.tournament_eval import evaluation_profile_for_name  # noqa

assert common.sha256_file(ds.DEFAULT_CONFIG) == ds.CONFIG_SHA256
common.configure_torch(a.threads)
load_and_initialize_config(str(ds.DEFAULT_CONFIG))
base = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
assert base.digest == spec.PROFILE_DIGEST
nested, control = idm.plan_units(prof)[0]
assert nested.hero == "incumbent" and nested.mix == "frozen"
worlds = idm.identity_worlds(prof)
snapdir = os.environ.get("DIAG_SNAP") or "/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v5s2-20261009/pods/identity/3861eb9ac568/snap/unit-0/checkpoints"
snapshots = {}
for fn in os.listdir(snapdir):
    sha = fn[:-4]
    pth = os.path.join(snapdir, fn)
    assert common.sha256_file(pth) == sha, fn
    snapshots[sha] = pth
sha = spec.INCUMBENT_SHA256
lookup = ds.agent_lookup(snapshots)
rows = {(r["mix"], int(r["world_seed"])): r for r in common.design_rows(worlds)}
unit = nested if a.worlds == "all" else dataclasses.replace(nested, worlds=(TARGET,))
if a.horizon != 10000:
    unit = dataclasses.replace(unit, horizon=a.horizon, prefix=min(5000, a.horizon))

log = []
DUMP = {3997: {3}}
DUMPED = []
FORCE = tuple(int(x) for x in os.environ["FORCE"].split(":")) if os.environ.get("FORCE") else None
if a.instrument:
    from src.simd_env import vector61_policy as vp
    from src.training.action_mask import INVALID_Q_VALUE

    def margin(qrow, m):
        v = np.sort(qrow[m].astype(np.float64))[::-1]
        return float(v[0] - v[1]) if len(v) > 1 else float("inf")

    def actions(self, masks, sim, slots):
        del masks
        slots = np.asarray(slots, dtype=np.int64).reshape(-1, 2)
        states, exact = self.runtime.selection(slots)
        if states.shape[1] > self.input_size:
            states = states[:, : self.input_size]
        mask = exact.copy()
        mask[~mask.any(axis=1), : vp.NUM_DIRECTIONS] = True
        q = self.q_values(states)
        if not hasattr(self, "_net64"):
            self._net64 = copy.deepcopy(self.network).double().eval()
        with torch.no_grad():
            x64 = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float64))
            q64 = torch.stack([self._net64(x64[i].unsqueeze(0)).squeeze() for i in range(len(x64))]) if len(x64) else None
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        masked = torch.where(mask_t, q, torch.full_like(q, INVALID_Q_VALUE))
        act = masked.argmax(dim=1).cpu().numpy().astype(np.int64)
        q32 = q.cpu().numpy()
        q64n = q64.cpu().numpy() if q64 is not None else None
        masked64 = np.where(mask, q64n, INVALID_Q_VALUE)
        act64 = masked64.argmax(axis=1)
        out = act.copy()
        for i, (e, s_) in enumerate(slots.tolist()):
            if int(sim.frame[e]) in DUMP and s_ in DUMP[int(sim.frame[e])]:
                DUMPED.append({"frame": int(sim.frame[e]), "slot": s_, "ckpt": os.path.basename(self.checkpoint_path), "q32": [float(v) for v in q32[i]], "q32_hex": [float(v).hex() for v in q32[i]], "q64": [float(v) for v in q64n[i]], "mask": [bool(b) for b in mask[i]], "state_sha": hashlib.sha256(np.ascontiguousarray(states[i]).tobytes()).hexdigest()})
            if FORCE and int(sim.frame[e]) == FORCE[0] and s_ == FORCE[1]:
                act[i] = FORCE[2]; out[i] = FORCE[2]
        if self.veto_slots:
            out = self._apply_veto(sim, slots, masked, mask, act)
        for i, (e, s) in enumerate(slots.tolist()):
            rec = {"frame": int(sim.frame[e]), "env": e, "slot": s, "hero": bool(s in self.veto_slots),
                   "m32": margin(q32[i], mask[i]), "dq": float(np.max(np.abs(q32[i] - q64n[i]))),
                   "a32": int(act[i]), "a64": int(act64[i]), "final": int(out[i])}
            log.append(rec)
        if self.veto_slots:
            # float64 flip test on the full v8 decision (fresh hook = stateless check)
            pick = np.flatnonzero(np.isin(slots[:, 1], list(self.veto_slots)))
            rows_ = slots[pick]
            counts = self.runtime.decision_free_space(sim, rows_)
            cap, need = vp.veto_threshold(sim.length[rows_[:, 0], rows_[:, 1]])
            grid = (int(self.runtime.featurizer.gw), int(self.runtime.featurizer.gh))
            for j, (e, s) in enumerate(rows_.tolist()):
                i = int(pick[j])
                hero, roster = vp.sim_row_roster(sim, e, s, grid, counts[j], int(cap[j]))
                f32, _ = vp.live_veto_hook(self.veto_spec).decide(hero, roster, list(map(float, masked[i].tolist())), [bool(b) for b in mask[i]], int(act[i]))
                f64, _ = vp.live_veto_hook(self.veto_spec).decide(hero, roster, list(map(float, masked64[i].tolist())), [bool(b) for b in mask[i]], int(act64[i]))
                # nudge test: perturb q32 by +-4 float32 ulps per entry (both signs per action)
                flips = 0
                for k in range(6):
                    if not mask[i][k]:
                        continue
                    for sgn in (1, -1):
                        qq = q32[i].astype(np.float32).copy()
                        for _ in range(4):
                            qq[k] = np.nextafter(qq[k], np.float32(sgn * np.inf))
                        mq = np.where(mask[i], qq, INVALID_Q_VALUE)
                        b = int(np.argmax(mq))
                        fn, _ = vp.live_veto_hook(self.veto_spec).decide(hero, roster, [float(v) for v in mq], [bool(bb) for bb in mask[i]], b)
                        flips += int(fn != int(out[i]))
                log[-len(slots) + i].update({"v8_fresh32": int(f32), "v8_64": int(f64), "ulp4_flips": flips})
        return np.clip(out, 0, vp.NUM_ACTIONS - 1)

    vp.Vector61SimdPolicy.actions = actions

t0 = time.time()
entries, wall = ev.run_unit(unit, ("checkpoint", snapshots[sha]), rows, lookup, base)
res = {"threads": a.threads, "worlds": list(unit.worlds), "wall": wall, "hashseed": os.environ.get("PYTHONHASHSEED"),
       "torch_threads": torch.get_num_threads(), "entries": {}}
for entry in entries:
    entry["hero_sha256"] = sha
    name = ev.record_name(entry)
    clean = idm.strip_seconds(dict(entry))
    res["entries"][name] = {
        "digest": hashlib.sha256(idm.canonical(clean)).hexdigest(),
        "fields": {k: hashlib.sha256(idm.canonical({"v": v})).hexdigest() for k, v in sorted(clean.items())},
        "death": entry["frame_stats"]["death"],
        "mass": entry["record"].get("final_mass", entry["record"].get("mass")),
    }
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1, sort_keys=True)
json.dump(entries, open(os.path.join(a.out, "entries.json"), "w"), sort_keys=True, default=str)
json.dump(DUMPED, open(os.path.join(a.out, "dump.json"), "w"), indent=1)
if log:
    with open(os.path.join(a.out, "decisions.jsonl"), "w") as fh:
        for r in log:
            fh.write(json.dumps(r) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "entries"}), {n: e["digest"][:16] for n, e in res["entries"].items()})
