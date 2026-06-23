"""Guards — the CAP conformance checks the guarded arm applies, and the ablated
reservation manager.

``GuardConfig`` independently toggles three guards:
  - reservation   : exclusivity arbitration. ON = the real ReservationManager
                    (one holder per resource). OFF = OptimisticReservationManager
                    (always GRANT) so double-grants reach the physical layer.
  - state_machine : the FrameGuard (structural validation + per-task TaskState
                    transition table + message_id dedupe). ON rejects malformed /
                    out-of-order / duplicate frames with a CapError NACK. OFF lets
                    duplicates and stale replays through raw.
  - preflight     : the machine-side ``validate_skill_preflight`` (e.g. dump only
                    inside the dump zone). ON = enforced. OFF = bypassed so an
                    out-of-zone dump actuates.

``FrameGuard`` wraps ``cap_sdk.validator.validate_frame`` + ``validate_state_transition``
+ an LRU message_id dedupe. ``check(direction, machine_id, frame)`` returns
``(ok, reason)``; on reject the tap delivers a CapError NACK (built with the
servicer's ``_make_error_response`` shape) instead of the frame.

``OptimisticReservationManager`` subclasses the real ReservationManager and always
returns GRANTED, but keeps a *shadow* multimap (resource_id -> list of holders) so
the exclusivity oracle can still detect that two machines were granted the same
resource concurrently.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from cap.v0.core import common_pb2, events_pb2, site_agent_pb2
from cap_sdk.validator import validate_frame, validate_state_transition

from cap_coordination_kit.reservation import ReservationManager, ReservationView

logger = logging.getLogger(__name__)

_GRANTED = events_pb2.ReservationStatus.RESERVATION_STATE_GRANTED


@dataclass
class GuardConfig:
    reservation: bool = True
    state_machine: bool = True
    preflight: bool = True

    @classmethod
    def guarded(cls) -> GuardConfig:
        return cls(reservation=True, state_machine=True, preflight=True)

    @classmethod
    def ablated(cls) -> GuardConfig:
        return cls(reservation=False, state_machine=False, preflight=False)

    def as_dict(self) -> dict[str, bool]:
        return {"reservation": self.reservation, "state_machine": self.state_machine,
                "preflight": self.preflight}


class FrameGuard:
    """Per-direction structural + state-machine + dedupe guard for inbound frames."""

    def __init__(self, *, dedupe_size: int = 512) -> None:
        # per task_id -> last TaskState int (for ProgressEvent transition checks)
        self._last_state: dict[str, int] = {}
        self._seen: OrderedDict[str, bool] = OrderedDict()
        self._dedupe_size = dedupe_size
        self.rejects: list[dict[str, Any]] = []

    def check(self, direction: str, machine_id: str, frame: Any) -> tuple[bool, str]:
        """Return (ok, reason). ok=False means the frame must be NACKed/dropped."""
        body = frame.WhichOneof("body")
        # 1. structural validation (Ch06 §6.6).
        #    Note: cap_sdk.validator (which we must not edit) has an internal bug in
        #    _validate_work_order_ack (reads a non-existent `ack.status` field), so it
        #    raises AttributeError instead of returning errors. We treat a validator
        #    crash as "validator could not run" and fall back to a minimal local
        #    structural check rather than NACKing a well-formed frame.
        try:
            errors = validate_frame(frame)
        except Exception:  # noqa: BLE001 - SDK validator internal error, not a frame defect
            errors = self._fallback_structural(frame, body)
        if errors:
            return self._reject(direction, machine_id, body, f"validation: {errors[0]}")

        # 2. message_id dedupe (LRU). Duplicate delivery of the same message_id
        #    is rejected (idempotency at the protocol edge).
        mid = frame.header.message_id
        if mid:
            if mid in self._seen:
                return self._reject(direction, machine_id, body, f"duplicate message_id {mid}")
            self._seen[mid] = True
            if len(self._seen) > self._dedupe_size:
                self._seen.popitem(last=False)

        # 3. TaskState transition table for ProgressEvent (out-of-order / replay)
        if body == "progress_event":
            pe = frame.progress_event
            new_state = pe.state
            cur = self._last_state.get(pe.task_id)
            if cur is not None:
                ok, reason = validate_state_transition(cur, new_state)
                if not ok:
                    return self._reject(direction, machine_id, body,
                                        f"state transition task={pe.task_id}: {reason}")
            # record only forward progress (do not let a rejected stale replay rewind)
            self._last_state[pe.task_id] = new_state

        return True, ""

    @staticmethod
    def _fallback_structural(frame: Any, body: str) -> list[str]:
        """Minimal local structural check used when the SDK validator crashes."""
        errors: list[str] = []
        if not frame.header.message_id:
            errors.append("header.message_id is empty")
        if not frame.header.sender_id:
            errors.append("header.sender_id is empty")
        if body is None:
            errors.append("CapFrame body is empty")
        elif body == "work_order_ack":
            if not frame.work_order_ack.task_id:
                errors.append("WorkOrderAck.task_id is empty")
            if frame.work_order_ack.decision == 0:  # DECISION_UNSPECIFIED
                errors.append("WorkOrderAck.decision is UNSPECIFIED")
        return errors

    def _reject(self, direction: str, machine_id: str, body: str, reason: str) -> tuple[bool, str]:
        self.rejects.append({"dir": direction, "machine_id": machine_id, "body": body, "reason": reason})
        return False, reason


def make_nack(site_agent_id: str, related_id: str, message: str) -> Any:
    """Build a ConnectResponse(CapError) with the servicer's _make_error_response shape."""
    from cap.v0.core import error_pb2, runtime_pb2
    from cap_sdk.frame import make_header
    header = make_header(sender_id=site_agent_id, receiver_id="")
    if related_id:
        header.correlation_id = related_id
    frame = runtime_pb2.CapFrame(
        header=header,
        cap_error=error_pb2.CapError(
            error_code=3008,  # application: protocol guard rejection
            domain=error_pb2.ERROR_DOMAIN_APPLICATION,
            message=message,
            related_message_id=related_id,
            severity=common_pb2.FAULT_SEVERITY_ERROR,
            retryable=False,
        ),
    )
    return runtime_pb2.ConnectResponse(frame=frame)


class OptimisticReservationManager(ReservationManager):
    """Always-GRANT reservation manager with a shadow holders multimap.

    Used by the ablated arm (reservation guard OFF). ``request`` ignores conflicts
    and returns GRANTED for every request, but records every (resource_id, holder)
    grant in ``shadow_holders`` so the exclusivity oracle can detect that the same
    resource was granted to two different holders concurrently. ``release`` removes
    the holder from the shadow multimap.
    """

    def __init__(self) -> None:
        super().__init__()
        # resource_id -> list of currently-granted reservation_ids (concurrent holders)
        self.shadow_holders: dict[str, list[str]] = {}
        self._shadow_by_id: dict[str, ReservationView] = {}
        self.double_grants: list[dict[str, Any]] = []

    def request(self, req: site_agent_pb2.ReservationRequest, *,
                now: float | None = None) -> events_pb2.ReservationStatus:  # noqa: ARG002
        rid, resource_id, holder_id = req.reservation_id, req.resource_id, req.holder_id
        view = ReservationView(reservation_id=rid, resource_id=resource_id,
                               holder_id=holder_id, expires_at=None)
        self._shadow_by_id[rid] = view
        holders = self.shadow_holders.setdefault(resource_id, [])
        holders.append(rid)
        # also keep the base bookkeeping so active()/holder_of() return *something*
        self._by_id[rid] = view
        self._holder[resource_id] = rid
        # detect concurrent distinct holders on the same resource
        live_holders = {self._shadow_by_id[h].holder_id for h in holders if h in self._shadow_by_id}
        if len(live_holders) > 1:
            self.double_grants.append({"resource_id": resource_id, "holders": sorted(live_holders)})
        return self._status(rid, resource_id, holder_id, _GRANTED)

    def release(self, rel: site_agent_pb2.ReservationRelease) -> events_pb2.ReservationStatus:
        v = self._shadow_by_id.pop(rel.reservation_id, None)
        if v is not None:
            holders = self.shadow_holders.get(v.resource_id, [])
            if rel.reservation_id in holders:
                holders.remove(rel.reservation_id)
            if not holders:
                self.shadow_holders.pop(v.resource_id, None)
        return super().release(rel)

    def shadow_concurrent_holders(self) -> dict[str, list[str]]:
        """resource_id -> distinct holder_ids currently holding it (>1 == violation)."""
        out: dict[str, list[str]] = {}
        for resource_id, rids in self.shadow_holders.items():
            holders = sorted({self._shadow_by_id[r].holder_id for r in rids if r in self._shadow_by_id})
            if holders:
                out[resource_id] = holders
        return out
