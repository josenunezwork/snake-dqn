"""FRP-v4 study budget lanes (README G5): R4 $14 hard stop, B4 $8 cap, B4 balance floor $36.

Ledger: ``spec.PODS_ROOT/ledger.json`` (fcntl lock ``ledger.lock``, atomic rewrite). It sits
on top of the account-level ``research.runpod_fanout.ledger.SharedLedger`` (the runner base
class still reserves every pod there too); this one only knows the study's two lanes.

* **Baseline**: the account balance read at the FIRST confirmed study pod launch; never changed.
* **Pod rows** ``{name, id, lane, stage, usd_per_hr, created, until, deleted, settled_usd}``.
  A live pod is counted at its full reservation ``rate x (until - created + 60) / 3600 x 1.02``;
  a deleted one at ``settled_usd`` (``rate x (deleted - created + 60) / 3600 x 1.02``).
* **reserve(lane, rate, until)** is allowed iff (a) the lane is not stopped; (b) lane settled +
  every live pod of the lane + the new one <= the lane cap; (c) the balance drop since baseline
  ``delta <= R4 cap + B4 cap``; (d) per lane, the drop attributed to it ``delta - (the other
  lane's settled + live reservations)`` (a lower bound on this lane's spend) plus this lane's
  live reservations plus the new one <= the lane cap; (e) B4 needs ``balance >= 36``.
* **Balance stop** (``balance_stops``): a lane whose attributed drop (the same lower bound) has
  passed its cap, or both lanes when ``delta`` passed the sum of the caps. The caller raises
  the pods' stop flag, deletes
  the lane's pods and calls :meth:`mark_stopped`; new pods of a stopped lane are refused until
  the owner records a review (:meth:`review`, CLI ``--lane-stop-reviewed "<note>"``).
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

from research.frp_v4_20261007 import spec

SCHEMA = "frp-v4-lanes/v1"
SAFETY = 1.02
SLACK_SECONDS = 60.0
EPS = 1e-9


def reservation(rate: float, created: float, until: float) -> float:
    return SAFETY * float(rate) * (max(0.0, float(until) - float(created)) + SLACK_SECONDS) / 3600.0


class Lanes:
    def __init__(
        self,
        path: Optional[Path] = None,
        caps: Optional[Mapping[str, float]] = None,
        b4_floor: float = spec.B4_MIN_BALANCE_USD,
        clock: Callable[[], float] = time.time,
    ):
        self.path = Path(path or (spec.PODS_ROOT / "ledger.json"))
        self.lock_path = self.path.with_name(self.path.stem + ".lock")
        self.caps = dict(caps or spec.LANE_CAPS_USD)
        self.b4_floor = float(b4_floor)
        self.clock = clock

    # ------------------------------------------------------------ storage
    def empty(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "study_id": spec.STUDY_ID,
            "caps_usd": dict(self.caps),
            "b4_min_balance_usd": self.b4_floor,
            "baseline_balance": None,
            "baseline_utc": None,
            "lanes": {lane: {"stopped": None, "reviews": []} for lane in self.caps},
            "pods": {},
        }

    @contextmanager
    def locked(self, write: bool = True) -> Iterator[Dict[str, Any]]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else self.empty()
                if state.get("schema") != SCHEMA:
                    raise ValueError(f"{self.path}: unknown ledger schema")
                if state.get("caps_usd") != self.caps:
                    raise ValueError("lane caps differ from the ledger's (pre-registered)")
                yield state
                if write:
                    tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                    with tmp.open("w") as fh:
                        fh.write(json.dumps(state, indent=1, sort_keys=True))
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self.empty()
        with self.locked(write=False) as state:
            return json.loads(json.dumps(state))

    # ------------------------------------------------------------ accounting
    @staticmethod
    def pod_committed(pod: Mapping[str, Any]) -> float:
        if pod.get("deleted") is not None:
            return float(pod.get("settled_usd") or 0.0)
        return reservation(pod["usd_per_hr"], pod["created"], pod["until"])

    @staticmethod
    def pod_accrued(pod: Mapping[str, Any], now: float) -> float:
        if pod.get("deleted") is not None:
            return float(pod.get("settled_usd") or 0.0)
        end = min(float(now), float(pod["until"]))
        return reservation(pod["usd_per_hr"], pod["created"], end)

    def totals(self, state: Mapping[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        now = self.clock() if now is None else now
        out = {}
        for lane in self.caps:
            pods = [p for p in state["pods"].values() if p["lane"] == lane]
            settled = sum(float(p.get("settled_usd") or 0.0) for p in pods if p.get("deleted"))
            live = sum(self.pod_committed(p) for p in pods if p.get("deleted") is None)
            accrued = sum(self.pod_accrued(p, now) for p in pods)
            out[lane] = {
                "cap_usd": self.caps[lane],
                "settled_usd": round(settled, 5),
                "live_reserved_usd": round(live, 5),
                "committed_usd": round(settled + live, 5),
                "accrued_usd": round(accrued, 5),
                "headroom_usd": round(self.caps[lane] - settled - live, 5),
                "live_pods": sorted(p["name"] for p in pods if p.get("deleted") is None),
                "stopped": (state["lanes"].get(lane) or {}).get("stopped"),
            }
        return out

    def other(self, lane: str) -> str:
        (other,) = [x for x in self.caps if x != lane]
        return other

    def attributed(self, state: Mapping[str, Any], lane: str, balance: float, now: float) -> float:
        """Balance drop since baseline that the other lane cannot explain: ``delta - (other
        lane's settled + live reservations)``, a lower bound on this lane's spend (the other
        lane can have spent at most what it committed)."""
        base = state.get("baseline_balance")
        if base is None:
            return 0.0
        delta = float(base) - float(balance)
        return delta - self.totals(state, now)[self.other(lane)]["committed_usd"]

    def check(
        self,
        state: Mapping[str, Any],
        lane: str,
        rate: float,
        until: float,
        balance: float,
        now: float,
    ) -> Optional[str]:
        if lane not in self.caps:
            return f"unknown lane {lane}"
        stopped = (state["lanes"].get(lane) or {}).get("stopped")
        if stopped:
            return f"lane {lane} is stopped ({stopped.get('reason')}); --lane-stop-reviewed needed"
        if lane == spec.ARM_B4 and float(balance) < self.b4_floor:
            return f"B4 needs balance >= {self.b4_floor:.2f}; balance is {float(balance):.2f}"
        t = self.totals(state, now)[lane]
        new = reservation(rate, now, until)
        cap = self.caps[lane]
        if t["committed_usd"] + new > cap + EPS:
            return (
                f"lane {lane} cap: committed {t['committed_usd']:.3f} + new {new:.3f} > "
                f"cap {cap:.2f}"
            )
        base = state.get("baseline_balance")
        if base is not None:
            delta = float(base) - float(balance)
            total = sum(self.caps.values())
            if delta > total + EPS:
                return f"balance drop {delta:.3f} since baseline > both lane caps {total:.2f}"
            attr = self.attributed(state, lane, balance, now)
            if attr + t["live_reserved_usd"] + new > cap + EPS:
                return (
                    f"lane {lane} balance check: attributed drop {attr:.3f} + live "
                    f"{t['live_reserved_usd']:.3f} + new {new:.3f} > cap {cap:.2f}"
                )
        return None

    # ------------------------------------------------------------ mutations
    def reserve(
        self,
        lane: str,
        stage: str,
        name: str,
        rate: float,
        until: float,
        balance: float,
        confirm: bool = True,
    ) -> Optional[str]:
        """Atomically check and reserve a pod; returns a refusal reason or None. The first
        confirmed reservation fixes the baseline balance."""
        now = self.clock()
        with self.locked() as state:
            if name in state["pods"]:
                return f"pod name {name} already in the study ledger"
            why = self.check(state, lane, rate, until, balance, now)
            if why or not confirm:
                return why
            if state.get("baseline_balance") is None:
                state["baseline_balance"] = float(balance)
                state["baseline_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
            state["pods"][name] = {
                "name": name,
                "id": None,
                "lane": lane,
                "stage": stage,
                "usd_per_hr": float(rate),
                "created": now,
                "until": float(until),
                "deleted": None,
                "settled_usd": None,
            }
            return None

    def bind(self, name: str, pod_id: str, rate: float) -> None:
        with self.locked() as state:
            pod = state["pods"][name]
            pod["id"] = str(pod_id)
            pod["usd_per_hr"] = max(float(rate), float(pod["usd_per_hr"]))

    def release(self, name: str, deleted: Optional[float] = None, absent: bool = False) -> None:
        """Mark a pod deleted; ``absent`` (a refused create) settles it at $0."""
        with self.locked() as state:
            pod = state["pods"].get(name)
            if pod is None or pod.get("deleted") is not None:
                return
            end = self.clock() if deleted is None else float(deleted)
            pod["deleted"] = end
            pod["settled_usd"] = (
                0.0 if absent else round(reservation(pod["usd_per_hr"], pod["created"], end), 5)
            )

    def mark_stopped(self, lane: str, reason: str) -> None:
        with self.locked() as state:
            state["lanes"].setdefault(lane, {"stopped": None, "reviews": []})
            state["lanes"][lane]["stopped"] = {
                "reason": str(reason),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())),
            }

    def review(self, lane: str, note: str) -> bool:
        """The owner's review re-opens a stopped lane (recorded); False if it was not stopped."""
        if not str(note or "").strip():
            raise ValueError("a review needs a note")
        with self.locked() as state:
            row = state["lanes"].setdefault(lane, {"stopped": None, "reviews": []})
            if not row.get("stopped"):
                return False
            row["reviews"].append(
                {"stopped": row["stopped"], "note": str(note), "utc": time.time()}
            )
            row["stopped"] = None
            return True

    # ------------------------------------------------------------ stops
    def balance_stops(self, balance: float) -> List[Dict[str, Any]]:
        """Lanes whose balance stop has tripped (not yet marked) with the reason."""
        now = self.clock()
        state = self.read()
        base = state.get("baseline_balance")
        if base is None:
            return []
        delta = float(base) - float(balance)
        out = []
        total = sum(self.caps.values())
        for lane, cap in self.caps.items():
            if (state["lanes"].get(lane) or {}).get("stopped"):
                continue
            attr = self.attributed(state, lane, balance, now)
            if delta > total + EPS:
                out.append({"lane": lane, "reason": f"balance drop {delta:.3f} > caps {total:.2f}"})
            elif attr > cap + EPS:
                out.append(
                    {
                        "lane": lane,
                        "reason": f"lane {lane} attributed drop {attr:.3f} > cap {cap:.2f}",
                    }
                )
        return out

    def live_pods(self, lane: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            p
            for p in self.read()["pods"].values()
            if p.get("deleted") is None and (lane is None or p["lane"] == lane)
        ]
