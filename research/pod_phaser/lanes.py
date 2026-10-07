"""The study's one budget lane with a balance-delta hard stop (addendum P1 section 7).

A fork of FRP-v4's two-lane ledger for ONE lane (FRP-v5-H: ``V5H``, $10). Ledger:
``<study>/pods/ledger.json`` (fcntl lock ``ledger.lock``, atomic rewrite). It sits on top of the
account-level ``research.runpod_fanout.ledger.SharedLedger`` (the runner base class reserves
every pod there too, which enforces the project cap and the account floor).

* A live pod is committed at its full reservation ``rate x (until - created + 60)/3600 x 1.02``;
  its *remaining* reservation is ``rate x (until - now + 60)/3600 x 1.02``; a deleted pod counts
  ``settled_usd`` (``rate x (deleted - created + 60)/3600 x 1.02``, 0 for a create proven absent).
* **The attributed drop** = ``(baseline - balance) - others``, where ``others`` is what pods of
  OTHER studies' runs accrued since the baseline, read from the account-level shared ledger.
  Only runs whose job id starts with one of the profile's ``other_study_job_prefixes`` (e.g.
  ``frp4-``) are subtracted, at their ledger rate without margin; seeding pods and anything not
  attributed count as this lane's (fail safe: the stop trips early, never late).
* **reserve(rate, until, balance)** is allowed iff (a) the lane is not stopped; (b) committed +
  the new pod <= cap; (c) once a baseline exists: no top-up (a balance above baseline minus
  accounted spend + $1 locks launches until ``rebaseline``), and attributed drop + this lane's
  remaining live reservations + the new pod <= cap.
* **Balance stop** (``balance_stops``): the attributed drop has passed the cap. The caller
  raises the pods' stop flag, deletes the lane's pods and calls :meth:`mark_stopped`; every
  runner aborts (it reads the flag every loop) and new pods are refused until a review.
* **Claims** (``pods.<name>.claims {live, once}``, from ``stages.Stage.claims``): a live key is
  held while a pod holding it may exist; a once key forever once a pod holding it may have
  existed (one pod per Phase R shard attempt, ever). Checked under the ledger lock.
* Reservations are released only for pods confirmed absent.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from research.pod_phaser.profile import StudyProfile

SCHEMA = "pod-phaser-lane/v1"
SAFETY = 1.02
SLACK_SECONDS = 60.0
EPS = 1e-9
TOPUP_TOLERANCE_USD = 1.0
ABSENT_CONFIRM_SECONDS = 60.0


def reservation(rate: float, created: float, until: float) -> float:
    return SAFETY * float(rate) * (max(0.0, float(until) - float(created)) + SLACK_SECONDS) / 3600.0


def utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def overlap_hours(start: float, end: float, lo: float, hi: float) -> float:
    return max(0.0, min(float(end), float(hi)) - max(float(start), float(lo))) / 3600.0


def shared_ledger_others(
    policy: Mapping[str, Any],
    prefixes: Sequence[str],
    listing_fn: Optional[Callable[[], Optional[set]]] = None,
) -> Callable[[float, float], float]:
    """``others(since, now)``: a LOWER bound on what pods of runs whose job id starts with
    ``prefixes`` cost in ``[since, now]`` (shared ledger, read-only), so this lane's attributed
    drop is never under-counted:

    * only rows bound to a real pod id (a create that never surfaced costs nothing here);
    * a deleted row counts its recorded ``cost`` pro rata to the overlap (never more than
      ``rate x overlap``; no cost recorded = 0);
    * a live row counts ``rate x overlap`` only while its pod id is in the current ``GET /pods``
      listing (``listing_fn``; no listing = live rows count 0). A dead runner's row or a late
      reconcile therefore never inflates the subtraction. A live row that drops out of the listing
      keeps counting up to the last listing it was in (so one stale runner row, or a pod that just
      vanished, does not shift its whole accrual onto this lane). A failed listing RAISES (callers
      skip that balance check / refuse a launch; it is never read as "no other pods")."""
    seen: Dict[str, float] = {}

    def others(since: float, now: float) -> float:
        if not prefixes:
            return 0.0
        path = Path(policy["artifacts_root"]) / "runpod-fanout" / "ledger-v2.json"
        if not path.exists():
            return 0.0
        from research.runpod_fanout.ledger import SharedLedger

        with SharedLedger(policy).locked(write=False) as state:
            runs = json.loads(json.dumps(state.get("runs") or {}))
        listed: Optional[set] = None
        total = 0.0
        for run in runs.values():
            if not str(run.get("job_id", "")).startswith(tuple(prefixes)):
                continue
            for pod in (run.get("pods") or {}).values():
                if pod.get("kind") == "serverless" or not pod.get("pod_id"):
                    continue  # not a pod / never bound: never subtracted (fail safe)
                created = float(pod.get("created") or now)
                rate = float(pod["rate"])
                if pod.get("deleted") is not None:
                    end = min(float(pod["deleted"]), float(pod["until"]))
                    span = max(end - created, 1.0) / 3600.0
                    hours = overlap_hours(created, end, since, now)
                    cost = float(pod.get("cost") or 0.0)
                    total += min(rate * hours, cost * hours / span)
                    continue
                if listed is None:
                    listed = set(listing_fn() or ()) if listing_fn is not None else set()
                pid = str(pod["pod_id"])
                if pid in listed:
                    seen[pid] = float(now)
                last = seen.get(pid)
                if last is not None:
                    end = min(last, float(now), float(pod["until"]))
                    total += rate * overlap_hours(created, end, since, now)
        return total

    return others


class Lanes:
    """One lane (the profile's) with the FRP-v4 ledger mechanics."""

    def __init__(
        self,
        profile: StudyProfile,
        path: Optional[Path] = None,
        cap: Optional[float] = None,
        clock: Callable[[], float] = time.time,
        others_fn: Optional[Callable[[float, float], float]] = None,
    ):
        self.profile = profile
        self.lane = profile.lane
        self.path = Path(path or (profile.pods_root / "ledger.json"))
        self.lock_path = self.path.with_name(self.path.stem + ".lock")
        self.cap = float(profile.lane_cap_usd if cap is None else cap)
        # P1 E3: the balance-delta hard stop may trip below the reservation cap
        stop = getattr(profile, "balance_stop_usd", None)
        self.stop_usd = self.cap if stop is None else min(self.cap, float(stop))
        self._cap_raise = False
        self.clock = clock
        self.others_fn = others_fn or (lambda since, now: 0.0)

    # ------------------------------------------------------------ storage
    def empty(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "study_id": self.profile.study_id,
            "lane": self.lane,
            "cap_usd": self.cap,
            "other_study_job_prefixes": list(self.profile.other_study_job_prefixes),
            "baseline_balance": None,
            "baseline_utc": None,
            "baseline_epoch": None,
            "rebaselines": [],
            "stopped": None,
            "reviews": [],
            "pods": {},
        }

    @contextmanager
    def locked(self, write: bool = True) -> Iterator[Dict[str, Any]]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                state = json.loads(self.path.read_text()) if self.path.exists() else self.empty()
                if state.get("schema") != SCHEMA or state.get("study_id") != self.profile.study_id:
                    raise ValueError(f"{self.path}: unknown ledger schema / study")
                if state.get("lane") != self.lane:
                    raise ValueError("lane differs from the ledger's (pre-registered)")
                if state.get("cap_usd") != self.cap and not (
                    self._cap_raise and float(state.get("cap_usd") or 0.0) < self.cap
                ):
                    raise ValueError(
                        "cap differs from the ledger's (pre-registered; an upward change needs "
                        "`podrun raise-cap --note ... --confirm`, addendum P1 E3)"
                    )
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
    def pod_remaining(pod: Mapping[str, Any], now: float) -> float:
        if pod.get("deleted") is not None:
            return 0.0
        return reservation(pod["usd_per_hr"], min(float(now), float(pod["until"])), pod["until"])

    @staticmethod
    def pod_accrued(pod: Mapping[str, Any], now: float) -> float:
        if pod.get("deleted") is not None:
            return float(pod.get("settled_usd") or 0.0)
        return reservation(pod["usd_per_hr"], pod["created"], min(float(now), float(pod["until"])))

    def totals(self, state: Mapping[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        now = self.clock() if now is None else now
        pods = list(state["pods"].values())
        settled = sum(float(p.get("settled_usd") or 0.0) for p in pods if p.get("deleted"))
        live = sum(self.pod_committed(p) for p in pods if p.get("deleted") is None)
        return {
            "lane": self.lane,
            "cap_usd": self.cap,
            "settled_usd": round(settled, 5),
            "live_reserved_usd": round(live, 5),
            "live_remaining_usd": round(sum(self.pod_remaining(p, now) for p in pods), 5),
            "committed_usd": round(settled + live, 5),
            "accrued_usd": round(sum(self.pod_accrued(p, now) for p in pods), 5),
            "headroom_usd": round(self.cap - settled - live, 5),
            "live_pods": sorted(p["name"] for p in pods if p.get("deleted") is None),
            "stopped": state.get("stopped"),
        }

    def others(self, state: Mapping[str, Any], now: float) -> float:
        since = state.get("baseline_epoch")
        if since is None:
            return 0.0
        return float(self.others_fn(float(since), float(now)))

    def attributed(self, state: Mapping[str, Any], balance: float, now: float) -> float:
        """Balance drop since the baseline minus other studies' attributed pods (a lower bound
        on what they spent, so this is an upper bound on this lane's spend)."""
        base = state.get("baseline_balance")
        if base is None:
            return 0.0
        return float(base) - float(balance) - self.others(state, now)

    def expected_balance(self, state: Mapping[str, Any], now: float) -> Optional[float]:
        """Baseline minus everything accounted (this lane's accrued + other studies')."""
        base = state.get("baseline_balance")
        if base is None:
            return None
        return float(base) - self.totals(state, now)["accrued_usd"] - self.others(state, now)

    def topup_problem(
        self, state: Mapping[str, Any], balance: float, now: Optional[float] = None
    ) -> Optional[str]:
        now = self.clock() if now is None else now
        expected = self.expected_balance(state, now)
        if expected is None or float(balance) <= expected + TOPUP_TOLERANCE_USD:
            return None
        return (
            f"balance {float(balance):.2f} is above baseline - accounted spend = {expected:.2f} "
            '+ $1 (a top-up?): run podrun rebaseline --confirm --note "<user top-up note>"'
        )

    def check(
        self, state: Mapping[str, Any], rate: float, until: float, balance: float, now: float
    ) -> Optional[str]:
        if state.get("stopped"):
            return (
                f"lane {self.lane} is stopped ({state['stopped'].get('reason')}); "
                '--lane-stop-reviewed "<note>" --confirm needed'
            )
        if state.get("baseline_balance") is None:
            return "no lane baseline (podrun baseline --confirm, BEFORE seeding)"
        t = self.totals(state, now)
        new = reservation(rate, now, until)
        try:
            self.others(state, now)
        except Exception as exc:  # noqa: BLE001 - attribution unreadable: refuse (fail closed)
            return f"other studies' spend unreadable ({type(exc).__name__}: {exc}); retry later"
        if t["committed_usd"] + new > self.cap + EPS:
            return (
                f"lane {self.lane} cap: committed {t['committed_usd']:.3f} + new {new:.3f} > "
                f"cap {self.cap:.2f}"
            )
        topup = self.topup_problem(state, balance, now)
        if topup:
            return topup
        attr = self.attributed(state, balance, now)
        if attr > self.stop_usd + EPS:
            return f"lane {self.lane} hard stop: attributed drop {attr:.3f} > {self.stop_usd:.2f}"
        if attr + t["live_remaining_usd"] + new > self.cap + EPS:
            return (
                f"lane {self.lane} balance check: attributed drop {attr:.3f} + remaining "
                f"live {t['live_remaining_usd']:.3f} + new {new:.3f} > cap {self.cap:.2f}"
            )
        return None

    def headroom_for_new(self, balance: Optional[float], now: Optional[float] = None) -> float:
        """What new reservations may still total now (the binding one of the two checks)."""
        now = self.clock() if now is None else now
        state = self.read()
        t = self.totals(state, now)
        room = self.cap - t["committed_usd"]
        if state.get("baseline_balance") is not None and balance is not None:
            room = min(
                room, self.cap - self.attributed(state, balance, now) - t["live_remaining_usd"]
            )
        return room

    # ------------------------------------------------------------ claims
    @staticmethod
    def row_claims(pod: Mapping[str, Any]) -> Dict[str, List[str]]:
        claims = pod.get("claims") or {}
        return {"live": list(claims.get("live") or []), "once": list(claims.get("once") or [])}

    @classmethod
    def held_claims(cls, state: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
        out: Dict[str, Dict[str, str]] = {"live": {}, "once": {}}
        for name, pod in state["pods"].items():
            live = pod.get("deleted") is None
            # P1 E3: a pod deleted at its first health for an unverified CPU model (before the
            # governance upload, so no task can have started) does not spend its attempt
            existed = live or (bool(pod.get("id")) and not pod.get("cpu_rejected"))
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

    # ------------------------------------------------------------ mutations
    def reserve(
        self,
        stage: str,
        name: str,
        rate: float,
        until: float,
        balance: float,
        confirm: bool = True,
        claims: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> Optional[str]:
        """Atomically check and reserve a pod; a refusal reason or None (no baseline = refused:
        ``podrun baseline`` sets it before seeding)."""
        now = self.clock()
        with self.locked() as state:
            if name in state["pods"]:
                return f"pod name {name} already in the study ledger"
            why = self.claim_conflict(state, claims) or self.check(state, rate, until, balance, now)
            if why or not confirm:
                return why
            state["pods"][name] = {
                "balance_at_reserve": float(balance),
                "name": name,
                "id": None,
                "lane": self.lane,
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

    def release(self, name: str, deleted: Optional[float] = None, absent: bool = False) -> None:
        with self.locked() as state:
            pod = state["pods"].get(name)
            if pod is None or pod.get("deleted") is not None:
                return
            end = self.clock() if deleted is None else float(deleted)
            pod["deleted"] = end
            pod["settled_usd"] = (
                0.0 if absent else round(reservation(pod["usd_per_hr"], pod["created"], end), 5)
            )

    def mark_cpu_rejected(
        self, name: str, cpu_model: Optional[str], reason: str = "cpu model"
    ) -> None:
        """P1 E3: record that ``name`` was refused at its first health (unverified CPU model,
        no task started); its ``once`` claims stop counting once it is deleted."""
        with self.locked() as state:
            pod = state["pods"].get(name)
            if pod is not None:
                pod["cpu_rejected"] = {
                    "cpu_model": cpu_model,
                    "reason": reason,
                    "utc": utc(self.clock()),
                }

    def raise_cap(self, note: str) -> Dict[str, Any]:
        """P1 E3: move the ledger's cap UP to the profile's (a user decision, recorded with its
        note); the baseline, pods and settled spend are kept. Never lowers or re-raises."""
        if not str(note or "").strip():
            raise ValueError("raise-cap needs the user's decision note")
        now = self.clock()
        self._cap_raise = True
        try:
            with self.locked() as state:
                old = float(state.get("cap_usd") or 0.0)
                if old == self.cap:
                    raise ValueError(f"the ledger cap is already {self.cap:.2f}")
                state["cap_usd"] = self.cap
                row = {
                    "from": old,
                    "to": self.cap,
                    "stop_usd": self.stop_usd,
                    "note": str(note),
                    "utc": utc(now),
                }
                state.setdefault("cap_changes", []).append(row)
                return row
        finally:
            self._cap_raise = False

    def set_baseline(self, balance: float, note: str = "") -> bool:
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
        """After a top-up: baseline := balance + this lane's accrued spend (others' spend since
        the old baseline is forgotten, i.e. the new baseline starts the subtraction afresh)."""
        if not str(note or "").strip():
            raise ValueError("rebaseline needs the user's top-up note")
        now = self.clock()
        with self.locked() as state:
            topup = self.topup_problem(state, balance, now)
            if not topup:
                raise ValueError(
                    "no top-up detected (balance is not above baseline - accounted spend + $1): "
                    "a rebaseline would forgive spend; refused"
                )
            accrued = self.totals(state, now)["accrued_usd"]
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
                "topup_detected": topup,
                "utc": utc(now),
            }
            state.setdefault("rebaselines", []).append(row)
            return row

    def mark_stopped(self, reason: str) -> None:
        with self.locked() as state:
            state["stopped"] = {"reason": str(reason), "utc": utc(self.clock())}

    def stopped(self) -> Optional[Dict[str, Any]]:
        return self.read().get("stopped")

    def review(self, note: str) -> bool:
        if not str(note or "").strip():
            raise ValueError("a review needs a note")
        with self.locked() as state:
            if not state.get("stopped"):
                return False
            state["reviews"].append(
                {"stopped": state["stopped"], "note": str(note), "utc": time.time()}
            )
            state["stopped"] = None
            return True

    # ------------------------------------------------------------ stops
    def balance_stops(self, balance: float) -> List[Dict[str, Any]]:
        """``[{"lane", "reason"}]`` when the attributed drop has passed the cap (not yet marked)."""
        now = self.clock()
        state = self.read()
        if state.get("baseline_balance") is None or state.get("stopped"):
            return []
        attr = self.attributed(state, balance, now)
        if attr > self.stop_usd + EPS:
            return [
                {
                    "lane": self.lane,
                    "reason": (
                        f"lane {self.lane} attributed drop {attr:.3f} > hard stop "
                        f"{self.stop_usd:.2f} (cap {self.cap:.2f})"
                    ),
                }
            ]
        return []

    def live_pods(self) -> List[Dict[str, Any]]:
        return [p for p in self.read()["pods"].values() if p.get("deleted") is None]

    def reconcile(self, rp: Any) -> Dict[str, Any]:
        """Square the ledger with GET /pods: bind ids of listed unknown creates, release rows
        absent from two listings >= 60 s apart (only then), report untracked study pods."""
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
                if name.startswith(self.profile.name_prefix) and str(p.get("id")) not in known_ids:
                    if name not in state["pods"]:
                        out["untracked"].append(f"{p.get('id')}:{name}")
        return out
