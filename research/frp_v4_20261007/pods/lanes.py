"""FRP-v4 study budget lanes (README G5): R4 $14 hard stop, B4 $8 cap, B4 balance floor $36.

Ledger: ``spec.PODS_ROOT/ledger.json`` (fcntl lock ``ledger.lock``, atomic rewrite). It sits
on top of the account-level ``research.runpod_fanout.ledger.SharedLedger`` (the runner base
class still reserves every pod there too); this one only knows the study's two lanes.

JSON keys::

    baseline_balance, baseline_utc, baseline_epoch          set once (first confirmed launch or
                                                            ``podrun baseline``), reset only by
                                                            ``podrun rebaseline`` (``rebaselines``)
    lanes.<R4|B4>.stopped {reason, utc} | null, .reviews [...], .floor_checked {balance, utc}
    pods.<pod name> {name, id, lane, stage, usd_per_hr, created, until, deleted, settled_usd,
                     missing_since}
        created = epoch of the reservation, taken just before the create call; id = the RunPod
        pod id once the create returned (null = refused / unknown create).

* A live pod is committed at its full reservation ``rate x (until - created + 60)/3600 x 1.02``
  and its *remaining* reservation is ``rate x (until - now + 60)/3600 x 1.02``; a deleted one
  counts ``settled_usd`` (``rate x (deleted - created + 60)/3600 x 1.02``, or 0 when the create
  was confirmed absent).
* **reserve(lane, rate, until)** is allowed iff (a) the lane is not stopped; (b) lane committed
  + the new pod <= the lane cap; (c) the balance has not RISEN above baseline + $1 (a top-up:
  ``podrun rebaseline`` first) and the drop ``delta = baseline - balance <= R4 cap + B4 cap``;
  (d) the drop attributed to the lane, ``delta - other lane's committed`` (a lower bound on this
  lane's spend; it already contains the accrued part of this lane's live pods), plus this lane's
  REMAINING live reservations plus the new pod <= the lane cap; (e) B4's FIRST launch needs
  ``balance >= 36`` (recorded in ``lanes.B4.floor_checked`` once that pod's create succeeded;
  then only the $8 cap). A balance above ``baseline - accounted spend (settled + accrued live)
  + $1`` is a top-up and locks launches until ``podrun rebaseline``.
* **Balance stop** (``balance_stops``): a lane whose attributed drop has passed its cap, or both
  lanes when ``delta`` passed the sum of the caps. The caller raises the pods' stop flag, deletes
  the lane's pods and calls :meth:`mark_stopped`; every runner of a stopped lane aborts (it reads
  the flag every loop) and new pods are refused until the owner records a review.
* **Claims** (``pods.<name>.claims {live, once}``, from ``stages.Stage.claims``): reserve refuses
  a pod whose live key is held by a pod that may exist (one pod per fidelity stage, training
  seed or Phase R shard at a time) or whose once key is held by a pod that may have existed
  (one pod per Phase R shard attempt, ever). Checked under the ledger lock.
* Reservations are released only for pods confirmed absent (a definite create refusal, a delete
  the runner confirmed, or :meth:`reconcile`: absent from two GET /pods listings >= 60 s apart).
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from research.frp_v4_20261007 import spec

SCHEMA = "frp-v4-lanes/v1"
SAFETY = 1.02
SLACK_SECONDS = 60.0
EPS = 1e-9
TOPUP_TOLERANCE_USD = 1.0
ABSENT_CONFIRM_SECONDS = 60.0
NAME_PREFIX = "rpf-frp4-"


def reservation(rate: float, created: float, until: float) -> float:
    return SAFETY * float(rate) * (max(0.0, float(until) - float(created)) + SLACK_SECONDS) / 3600.0


def utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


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
            "baseline_epoch": None,
            "rebaselines": [],
            "lanes": {
                lane: {"stopped": None, "reviews": [], "floor_checked": None} for lane in self.caps
            },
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

    @staticmethod
    def lane_row(state: Dict[str, Any], lane: str) -> Dict[str, Any]:
        row = state["lanes"].setdefault(lane, {})
        row.setdefault("stopped", None)
        row.setdefault("reviews", [])
        row.setdefault("floor_checked", None)
        return row

    # ------------------------------------------------------------ accounting
    @staticmethod
    def pod_committed(pod: Mapping[str, Any]) -> float:
        if pod.get("deleted") is not None:
            return float(pod.get("settled_usd") or 0.0)
        return reservation(pod["usd_per_hr"], pod["created"], pod["until"])

    @staticmethod
    def pod_remaining(pod: Mapping[str, Any], now: float) -> float:
        if pod.get("deleted") is not None:
            return 0.0
        return reservation(pod["usd_per_hr"], min(float(now), float(pod["until"])), pod["until"])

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
            out[lane] = {
                "cap_usd": self.caps[lane],
                "settled_usd": round(settled, 5),
                "live_reserved_usd": round(live, 5),
                "live_remaining_usd": round(sum(self.pod_remaining(p, now) for p in pods), 5),
                "committed_usd": round(settled + live, 5),
                "accrued_usd": round(sum(self.pod_accrued(p, now) for p in pods), 5),
                "headroom_usd": round(self.caps[lane] - settled - live, 5),
                "live_pods": sorted(p["name"] for p in pods if p.get("deleted") is None),
                "stopped": (state["lanes"].get(lane) or {}).get("stopped"),
                "floor_checked": (state["lanes"].get(lane) or {}).get("floor_checked"),
            }
        return out

    def other(self, lane: str) -> str:
        (other,) = [x for x in self.caps if x != lane]
        return other

    def attributed(self, state: Mapping[str, Any], lane: str, balance: float, now: float) -> float:
        """Balance drop since baseline that the other lane cannot explain: ``delta - (other
        lane's settled + live reservations)``, a lower bound on this lane's spend."""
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
        row = state["lanes"].get(lane) or {}
        if row.get("stopped"):
            return (
                f"lane {lane} is stopped ({row['stopped'].get('reason')}); "
                '--lane-stop-reviewed "<note>" --confirm needed'
            )
        if lane == spec.ARM_B4 and not row.get("floor_checked"):
            if float(balance) < self.b4_floor:
                return (
                    f"B4's first launch needs balance >= {self.b4_floor:.2f}; it is {balance:.2f}"
                )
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
            topup = self.topup_problem(state, balance, now)
            if topup:
                return topup
            delta = float(base) - float(balance)
            total = sum(self.caps.values())
            if delta > total + EPS:
                return f"balance drop {delta:.3f} since baseline > both lane caps {total:.2f}"
            attr = self.attributed(state, lane, balance, now)
            if attr + t["live_remaining_usd"] + new > cap + EPS:
                return (
                    f"lane {lane} balance check: attributed drop {attr:.3f} + remaining live "
                    f"{t['live_remaining_usd']:.3f} + new {new:.3f} > cap {cap:.2f}"
                )
        return None

    def expected_balance(self, state: Mapping[str, Any], now: float) -> Optional[float]:
        """Baseline minus everything both lanes have accounted (settled + accrued live)."""
        base = state.get("baseline_balance")
        if base is None:
            return None
        return float(base) - sum(t["accrued_usd"] for t in self.totals(state, now).values())

    def topup_problem(
        self, state: Mapping[str, Any], balance: float, now: Optional[float] = None
    ) -> Optional[str]:
        """A balance above (baseline - accounted spend) + $1 is a top-up: launches stay locked
        until ``podrun rebaseline`` (the spend already accounted is kept)."""
        now = self.clock() if now is None else now
        expected = self.expected_balance(state, now)
        if expected is None or float(balance) <= expected + TOPUP_TOLERANCE_USD:
            return None
        return (
            f"balance {float(balance):.2f} is above baseline - accounted spend = {expected:.2f} "
            '+ $1 (a top-up?): run podrun rebaseline --confirm --note "<user top-up note>"'
        )

    def _record_floor(self, state: Dict[str, Any], pod: Mapping[str, Any]) -> None:
        """B4's floor counts as checked once its first pod EXISTS (a create succeeded)."""
        if pod.get("lane") != spec.ARM_B4:
            return
        row = self.lane_row(state, spec.ARM_B4)
        if not row.get("floor_checked"):
            row["floor_checked"] = {
                "balance": pod.get("balance_at_reserve"),
                "utc": utc(self.clock()),
                "pod": pod["name"],
            }

    # ------------------------------------------------------------ mutations
    @staticmethod
    def row_claims(pod: Mapping[str, Any]) -> Dict[str, List[str]]:
        """A row's recorded claims; rows written before claims existed derive them from their
        stage name (``stages.legacy_claims``)."""
        claims = pod.get("claims")
        if claims is None:
            from research.frp_v4_20261007.pods import stages

            claims = stages.legacy_claims(pod.get("stage", ""), pod.get("name", ""))
        return {"live": list(claims.get("live") or []), "once": list(claims.get("once") or [])}

    @classmethod
    def held_claims(cls, state: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
        """``{"live": {key: pod}, "once": {key: pod}}``: live keys of every pod that may exist
        (not deleted: live, or an unknown create), once keys of every pod that may have
        existed (bound to an id, or not deleted). A create proven absent holds nothing."""
        out: Dict[str, Dict[str, str]] = {"live": {}, "once": {}}
        for name, pod in state["pods"].items():
            live = pod.get("deleted") is None
            existed = live or bool(pod.get("id"))
            claims = cls.row_claims(pod)
            if live:
                out["live"].update({k: name for k in claims["live"]})
            if existed:
                out["once"].update({k: name for k in claims["once"]})
        return out

    def claim_conflict(
        self, state: Mapping[str, Any], claims: Optional[Mapping[str, Sequence[str]]]
    ) -> Optional[str]:
        if not claims:
            return None
        held = self.held_claims(state)
        for kind in ("live", "once"):
            clash = sorted(k for k in claims.get(kind) or [] if k in held[kind])
            if clash:
                return (
                    f"claim conflict: {clash[:4]} already held by {held[kind][clash[0]]} "
                    f"({kind}: {'one pod at a time' if kind == 'live' else 'never repeated'})"
                )
        return None

    def reserve(
        self,
        lane: str,
        stage: str,
        name: str,
        rate: float,
        until: float,
        balance: float,
        confirm: bool = True,
        claims: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> Optional[str]:
        """Atomically check and reserve a pod; returns a refusal reason or None. The first
        confirmed reservation fixes the baseline balance (and B4's floor check). ``claims``
        (``Stage.claims``) are checked against every other row under the same lock, so two
        runners can never both hold one training seed or one Phase R shard (attempt)."""
        now = self.clock()
        with self.locked() as state:
            if name in state["pods"]:
                return f"pod name {name} already in the study ledger"
            why = self.claim_conflict(state, claims) or self.check(
                state, lane, rate, until, balance, now
            )
            if why or not confirm:
                return why
            if state.get("baseline_balance") is None:
                state["baseline_balance"] = float(balance)
                state["baseline_utc"], state["baseline_epoch"] = utc(now), now
            state["pods"][name] = {
                "balance_at_reserve": float(balance),
                "name": name,
                "id": None,
                "lane": lane,
                "stage": stage,
                "usd_per_hr": float(rate),
                "created": now,
                "until": float(until),
                "deleted": None,
                "settled_usd": None,
                "missing_since": None,
                "claims": {
                    "live": sorted((claims or {}).get("live") or []),
                    "once": sorted((claims or {}).get("once") or []),
                },
            }
            return None

    def bind(self, name: str, pod_id: str, rate: float) -> None:
        with self.locked() as state:
            pod = state["pods"][name]
            pod["id"] = str(pod_id)
            pod["usd_per_hr"] = max(float(rate), float(pod["usd_per_hr"]))
            self._record_floor(state, pod)

    def release(self, name: str, deleted: Optional[float] = None, absent: bool = False) -> None:
        """Mark a pod deleted (confirmed gone); ``absent``: the create made nothing ($0)."""
        with self.locked() as state:
            pod = state["pods"].get(name)
            if pod is None or pod.get("deleted") is not None:
                return
            end = self.clock() if deleted is None else float(deleted)
            pod["deleted"] = end
            pod["settled_usd"] = (
                0.0 if absent else round(reservation(pod["usd_per_hr"], pod["created"], end), 5)
            )

    def set_baseline(self, balance: float, note: str = "") -> bool:
        """Set the baseline if none is set yet (e.g. before seeding); False if already set."""
        now = self.clock()
        with self.locked() as state:
            if state.get("baseline_balance") is not None:
                return False
            state["baseline_balance"] = float(balance)
            state["baseline_utc"], state["baseline_epoch"] = utc(now), now
            state.setdefault("rebaselines", []).append(
                {"kind": "initial", "balance": float(balance), "note": note, "utc": utc(now)}
            )
            return True

    def rebaseline(self, balance: float, note: str) -> Dict[str, Any]:
        """After a top-up: baseline := balance + every lane's accrued spend, so the drop since
        the new baseline still carries what each lane has already spent."""
        if not str(note or "").strip():
            raise ValueError("rebaseline needs the user's top-up note")
        now = self.clock()
        with self.locked() as state:
            accrued = sum(t["accrued_usd"] for t in self.totals(state, now).values())
            old = state.get("baseline_balance")
            new = round(float(balance) + accrued, 5)
            state["baseline_balance"] = new
            state["baseline_utc"], state["baseline_epoch"] = utc(now), now
            row = {
                "old": old,
                "new": new,
                "balance": float(balance),
                "accrued_usd": accrued,
                "note": str(note),
                "utc": utc(now),
            }
            state.setdefault("rebaselines", []).append(row)
            return row

    def mark_stopped(self, lane: str, reason: str) -> None:
        with self.locked() as state:
            self.lane_row(state, lane)["stopped"] = {
                "reason": str(reason),
                "utc": utc(self.clock()),
            }

    def stopped(self, lane: str) -> Optional[Dict[str, Any]]:
        return (self.read()["lanes"].get(lane) or {}).get("stopped")

    def review(self, lane: str, note: str) -> bool:
        """The owner's review re-opens a stopped lane (recorded); False if it was not stopped."""
        if not str(note or "").strip():
            raise ValueError("a review needs a note")
        with self.locked() as state:
            row = self.lane_row(state, lane)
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

    def reconcile(self, rp: Any) -> Dict[str, Any]:
        """Square the ledger with GET /pods: bind ids of listed unknown creates, release rows
        absent from two listings >= 60 s apart (only then), report untracked frp4 pods."""
        listed = rp.list_pods()
        by_id = {str(p.get("id")): p for p in listed}
        by_name = {str(p.get("name")): p for p in listed}
        now = self.clock()
        out: Dict[str, List[str]] = {"bound": [], "released": [], "missing": [], "untracked": []}
        with self.locked() as state:
            known_ids = {str(p.get("id")) for p in state["pods"].values() if p.get("id")}
            for name, pod in state["pods"].items():
                if pod.get("deleted") is not None:
                    continue
                present = (pod.get("id") and str(pod["id"]) in by_id) or (
                    not pod.get("id") and name in by_name
                )
                if present:
                    if not pod.get("id"):
                        pod["id"] = str(by_name[name]["id"])
                        self._record_floor(state, pod)
                        out["bound"].append(name)
                    pod["missing_since"] = None
                    continue
                first = pod.get("missing_since")
                if first is None:
                    pod["missing_since"] = now
                    out["missing"].append(name)
                elif now - float(first) >= ABSENT_CONFIRM_SECONDS:
                    end = min(float(first), float(pod["until"]))
                    pod["deleted"] = end
                    pod["settled_usd"] = (
                        round(reservation(pod["usd_per_hr"], pod["created"], end), 5)
                        if pod.get("id")
                        else 0.0
                    )
                    out["released"].append(name)
                else:
                    out["missing"].append(name)
            for p in listed:
                name = str(p.get("name"))
                if name.startswith(NAME_PREFIX) and str(p.get("id")) not in known_ids:
                    if name not in state["pods"]:
                        out["untracked"].append(f"{p.get('id')}:{name}")
        return out
