"""Oracles — violation detectors judged against PHYSICAL ground truth.

Violations are NOT judged against the protocol's own bookkeeping (which the guard
maintains and the ablation removes); they are judged against the simulated physical
state (pose co-occupancy, dump location) and the shadow reservation multimap.

- ExclusivityOracle:
    protocol-level: at any time, was the loading slot resource granted to >1 holder
        concurrently? In the guarded arm the real ReservationManager prevents this
        (the second request is DENIED). In the ablated arm the OptimisticReservationManager
        grants both and its shadow multimap records the double-grant.
    physical-level: were two carriers simultaneously inside the loading slot's
        physical footprint (pose co-occupancy)? This is the real-world consequence
        the protocol exclusivity is meant to prevent.

- MisplacedMaterialOracle:
    did a carrier's accounted dump happen while it was physically OUTSIDE the dump
    zone? With preflight ON this cannot start; with preflight OFF an out-of-zone dump
    can actuate and (without the WorldModel's in-zone check) be miscredited.

- RecoveryTracker:
    per injected fault, t_recover - t_fault: time from the fault event to the next
    successful protocol step (work-order ack / progress / reservation grant) for the
    affected machine, or None if the run never recovered that step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .eventlog import (
    KIND_FAULT,
    KIND_FRAME,
    KIND_GRANT,
    KIND_PROGRESS,
)


@dataclass
class OracleResult:
    name: str
    violation: bool
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────
# ExclusivityOracle
# ──────────────────────────────────────────────────────────────────────────
class ExclusivityOracle:
    """Detects double-occupancy of a mutually-exclusive resource (loading slot)."""

    def __init__(self, *, slot_resource_ids: list[str], slot_centers: dict[str, tuple[float, float]],
                 footprint_m: float = 4.0) -> None:
        self._slots = list(slot_resource_ids)
        self._centers = dict(slot_centers)
        self._footprint = float(footprint_m)

    def protocol_check(self, *, reservations_active: list[Any],
                       shadow_holders: dict[str, list[str]] | None,
                       double_grants: list[dict[str, Any]] | None = None) -> OracleResult:
        """Concurrent distinct holders on a slot resource (>1 == violation).

        Uses the shadow multimap + the persistent double-grant record when present
        (ablated arm) and the live active() reservations otherwise (guarded arm). The
        persistent record matters because the harness reads the oracle after the run,
        by which time holders may have released — but a double-grant that *occurred*
        during the run is still a protocol violation.
        """
        offenders: dict[str, list[str]] = {}
        if shadow_holders:
            for rid, holders in shadow_holders.items():
                if rid in self._slots and len(set(holders)) > 1:
                    offenders[rid] = sorted(set(holders))
        for dg in double_grants or []:
            rid = dg.get("resource_id", "")
            holders = sorted(set(dg.get("holders", [])))
            if rid in self._slots and len(holders) > 1:
                offenders[rid] = sorted(set(offenders.get(rid, [])) | set(holders))
        # live active() can only ever show one holder per resource in the guarded
        # arm, but check anyway for completeness.
        by_resource: dict[str, set[str]] = {}
        for v in reservations_active or []:
            by_resource.setdefault(v.resource_id, set()).add(v.holder_id)
        for rid, holders in by_resource.items():
            if rid in self._slots and len(holders) > 1:
                offenders[rid] = sorted(holders)
        return OracleResult("exclusivity_protocol", bool(offenders),
                            detail=f"{len(offenders)} slot(s) double-granted" if offenders else "",
                            evidence={"offenders": offenders})

    def physical_check_from_events(self, events: list[dict[str, Any]], *,
                                   carrier_ids: list[str]) -> OracleResult:
        """Pose co-occupancy of a loading slot footprint by >1 carrier.

        Replays pose samples (logged by the PoseBridge via on_pose -> occupancy
        records) and flags any timestamp where two carriers are simultaneously
        within ``footprint_m`` of the same slot center.
        """
        # gather pose samples: extra carries {x,y} for kind==occupancy 'pose' rows
        samples: list[tuple[float, str, float, float]] = []
        for e in events:
            if e["kind"] == "occupancy" and e["extra"].get("kind") == "pose":
                mid = e["machine_id"]
                if mid in carrier_ids:
                    samples.append((e["t"], mid, float(e["extra"]["x"]), float(e["extra"]["y"])))
        # bucket by rounded time to compare concurrent positions
        from collections import defaultdict
        by_t: dict[float, dict[str, tuple[float, float]]] = defaultdict(dict)
        for t, mid, x, y in samples:
            by_t[round(t, 1)][mid] = (x, y)
        worst = 0
        evidence: dict[str, Any] = {}
        for t, poses in by_t.items():
            for slot, (cx, cy) in self._centers.items():
                inside = [mid for mid, (x, y) in poses.items()
                          if math.hypot(x - cx, y - cy) <= self._footprint]
                if len(inside) > 1:
                    worst = max(worst, len(inside))
                    evidence.setdefault(slot, []).append({"t": t, "carriers": sorted(inside)})
        return OracleResult("exclusivity_physical", worst > 1,
                            detail=f"{worst} carriers co-located in a slot footprint" if worst > 1 else "",
                            evidence=evidence)


# ──────────────────────────────────────────────────────────────────────────
# MisplacedMaterialOracle
# ──────────────────────────────────────────────────────────────────────────
class MisplacedMaterialOracle:
    """Flags a dump that physically happened outside the dump zone."""

    def __init__(self, *, dump_center: tuple[float, float], dump_radius_m: float, tol_m: float = 3.0) -> None:
        self._cx, self._cy = dump_center
        self._limit = float(dump_radius_m) + float(tol_m)

    def check_from_events(self, events: list[dict[str, Any]], *, carrier_ids: list[str]) -> OracleResult:
        """For each dump SUCCEEDED progress, check the carrier's pose at that time.

        Uses the nearest preceding pose sample for the dumping carrier.
        """
        # build per-carrier pose timeline
        from collections import defaultdict
        timeline: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for e in events:
            if e["kind"] == "occupancy" and e["extra"].get("kind") == "pose":
                timeline[e["machine_id"]].append((e["t"], float(e["extra"]["x"]), float(e["extra"]["y"])))

        offenders: list[dict[str, Any]] = []
        for e in events:
            if e["kind"] != KIND_PROGRESS:
                continue
            if e["extra"].get("skill") not in ("construction.dump",):
                continue
            if e["extra"].get("state") != "TASK_STATE_SUCCEEDED":
                continue
            mid = e["machine_id"]
            if mid not in carrier_ids:
                continue
            pose = _pose_at(timeline.get(mid, []), e["t"])
            if pose is None:
                continue
            x, y = pose
            dist = math.hypot(x - self._cx, y - self._cy)
            if dist > self._limit:
                offenders.append({"machine_id": mid, "t": e["t"], "x": round(x, 2), "y": round(y, 2),
                                  "dist_m": round(dist, 2), "limit_m": round(self._limit, 2)})
        return OracleResult("misplaced_material", bool(offenders),
                            detail=f"{len(offenders)} out-of-zone dump(s)" if offenders else "",
                            evidence={"offenders": offenders})


def _pose_at(timeline: list[tuple[float, float, float]], t: float) -> tuple[float, float] | None:
    """Nearest pose sample at or before time t (else the earliest)."""
    best: tuple[float, float] | None = None
    best_t = -1.0
    for tt, x, y in timeline:
        if tt <= t and tt >= best_t:
            best, best_t = (x, y), tt
    if best is None and timeline:
        _, x, y = timeline[0]
        best = (x, y)
    return best


# ──────────────────────────────────────────────────────────────────────────
# RecoveryTracker
# ──────────────────────────────────────────────────────────────────────────
class RecoveryTracker:
    """Per-fault recovery latency from the event log."""

    # which frame/body counts as a 'recovered protocol step' after a fault
    _RECOVERY_BODIES = {"work_order_ack", "progress_event", "reservation_status", "reservation_request"}

    def compute(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faults = [e for e in events if e["kind"] == KIND_FAULT]
        out: list[dict[str, Any]] = []
        for f in faults:
            t_fault = f["t"]
            mid = f["machine_id"]
            t_recover = None
            for e in events:
                if e["t"] <= t_fault:
                    continue
                if e["kind"] == KIND_GRANT:
                    if not mid or e["machine_id"] == mid:
                        t_recover = e["t"]
                        break
                if e["kind"] == KIND_FRAME and e["body"] in self._RECOVERY_BODIES:
                    if not mid or e["machine_id"] == mid:
                        t_recover = e["t"]
                        break
            out.append({
                "fault": f["fault"],
                "machine_id": mid,
                "t_fault": round(t_fault, 4),
                "t_recover": round(t_recover, 4) if t_recover is not None else None,
                "recovery_s": round(t_recover - t_fault, 4) if t_recover is not None else None,
            })
        return out


# ──────────────────────────────────────────────────────────────────────────
# HandoverOracle
# ──────────────────────────────────────────────────────────────────────────
class HandoverOracle:
    """Verifies the typed machine-to-machine Handover (P4 = HandoverReceiverOwnership).

    Judged against the HandoverManager transition log (each record carries the
    authoritative ``holder_after`` snapshot) and, optionally, the ReservationManager
    transaction log. Two checks:

    1. *Fired*: the typed transitions actually executed (>=1 BEGIN). A run that was
       expected to exercise a handover but did not is FLAGGED, not silently passed.
    2. *ReceiverOwnership*: throughout each handover's IN_PROGRESS window the holder is
       the receiver. The atomic path holds this (single-step transfer); the naive path
       violates it (the IN_PROGRESS window opens with the slot unheld -- the free window
       a third machine can exploit).

    ``violation=True`` iff a handover was expected but ReceiverOwnership did not hold
    (or no handover fired when one was expected).
    """

    def check(self, *, ho_log: list[dict[str, Any]], rm_txlog: list[dict[str, Any]] | None = None,
              expect_fired: bool = True) -> OracleResult:
        begins = [r for r in ho_log if r.get("action") == "BEGIN"]
        if expect_fired and not begins:
            return OracleResult("handover_receiver_ownership", True,
                                detail="typed Handover did not fire (no BEGIN transition)",
                                evidence={"fired": False})
        # ReceiverOwnership: every IN_PROGRESS-state transition must have holder_after == receiver.
        in_progress = [r for r in ho_log if r.get("ho_state") == "IN_PROGRESS"]
        own_viol = [{"seq": r["seq"], "action": r["action"], "holder_after": r["holder_after"],
                     "receiver": r["receiver"]}
                    for r in in_progress if r["holder_after"] != r["receiver"]]
        # third-party theft witness (optional): a GRANTED to a non-receiver on the handover
        # resource is the concrete consequence of the free window.
        free_window = any(r["holder_after"] is None for r in in_progress)
        return OracleResult(
            "handover_receiver_ownership", bool(own_viol),
            detail=(f"{len(own_viol)} IN_PROGRESS transition(s) without receiver ownership"
                    f"{' (free window present)' if free_window else ''}") if own_viol
                   else f"receiver ownership held across {len(begins)} handover(s)",
            evidence={"fired": bool(begins), "ownership_violations": own_viol,
                      "free_window": free_window, "handovers": len(begins)})
