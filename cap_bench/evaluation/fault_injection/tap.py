"""FrameTap — the fault-injection choke point around the CAP runtime.

Wraps the two functions every frame crosses in ``cap_sdk.server.CapRuntimeServicer``:

  - ``_on_frame(machine_id, frame)``  : every machine -> site frame ("m2s").
  - ``send_to_machine(machine_id, ConnectResponse)`` : every site -> machine frame ("s2m").

For each crossing frame the tap:
  1. logs it (EventLog.frame),
  2. (guarded arm, inbound m2s only) runs it through a ``FrameGuard``; on reject it
     logs guard_reject, NACKs the sender with a CapError, and *does not* deliver,
  3. consults the ``FaultPlan`` for a transport action and applies it:
       DROP         : swallow (never deliver).
       DELAY        : await asyncio.sleep(delay), then deliver.
       DUPLICATE    : deliver, then schedule a re-deliver of a copy after delay.
       STALE_REPLAY : deliver, then re-deliver a buffered *earlier* frame of the
                      same (direction, body) type (out-of-date state replay).

Re-deliveries (DUPLICATE / STALE_REPLAY) loop back through the tap's *inner*
delivery (not the public wrapper) so they are not themselves re-faulted, but in the
guarded arm they still pass through the FrameGuard — which is the whole point: the
guard catches the duplicate/stale frame the ablated arm would accept.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any

from .eventlog import EventLog
from .faults import FaultKind, FaultPlan
from .guards import FrameGuard, make_nack

logger = logging.getLogger(__name__)


def _body_ids(frame: Any) -> dict[str, str]:
    """Extract the schema id fields from a CapFrame for logging."""
    body = frame.WhichOneof("body")
    out = {"body": body or "", "message_id": frame.header.message_id}
    try:
        if body == "work_order":
            out["task_id"] = frame.work_order.task_id
        elif body == "work_order_ack":
            out["task_id"] = frame.work_order_ack.task_id
        elif body == "progress_event":
            out["task_id"] = frame.progress_event.task_id
        elif body == "reservation_request":
            out["reservation_id"] = frame.reservation_request.reservation_id
            out["resource_id"] = frame.reservation_request.resource_id
        elif body == "reservation_status":
            out["reservation_id"] = frame.reservation_status.reservation_id
            out["resource_id"] = frame.reservation_status.resource_id
        elif body == "reservation_release":
            out["reservation_id"] = frame.reservation_release.reservation_id
    except Exception:  # noqa: BLE001 - logging best-effort
        pass
    return out


class FrameTap:
    """Installs fault hooks around a CapRuntimeServicer."""

    def __init__(
        self,
        servicer: Any,
        plan: FaultPlan,
        log: EventLog,
        *,
        guard: FrameGuard | None = None,
        site_agent_id: str = "site-agent-01",
    ) -> None:
        self._servicer = servicer
        self._plan = plan
        self._log = log
        self._guard = guard               # None == no FrameGuard (ablated state_machine)
        self._site_agent_id = site_agent_id
        self._inner_on_frame = servicer._on_frame          # async (machine_id, frame) -> resp|None
        self._inner_send = servicer.send_to_machine        # async (machine_id, ConnectResponse)
        # STALE_REPLAY buffers: (direction, machine_id, body) -> list of frames
        self._history: dict[tuple[str, str, str], list[Any]] = {}
        self._pending: set[asyncio.Task] = set()
        self.counts = {"m2s": 0, "s2m": 0, "dropped": 0, "delayed": 0,
                       "duplicated": 0, "stale_replayed": 0, "guard_nack": 0}

    def install(self) -> None:
        servicer = self._servicer
        servicer._on_frame = self._on_frame_wrapper            # m2s
        servicer.send_to_machine = self._send_wrapper          # s2m

    async def aclose(self) -> None:
        for t in list(self._pending):
            t.cancel()
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)

    # ── machine -> site (inbound at the servicer) ────────────────────────
    async def _on_frame_wrapper(self, machine_id: str, frame: Any) -> Any:
        self.counts["m2s"] += 1
        ids = _body_ids(frame)
        self._log.frame("m2s", machine_id, ids.get("body", ""), message_id=ids.get("message_id", ""),
                        task_id=ids.get("task_id", ""), reservation_id=ids.get("reservation_id", ""),
                        resource_id=ids.get("resource_id", ""))
        self._buffer(("m2s", machine_id, ids.get("body", "")), frame)

        # guard (guarded arm) — reject malformed / duplicate / out-of-order inbound
        if self._guard is not None:
            ok, reason = self._guard.check("m2s", machine_id, frame)
            if not ok:
                self.counts["guard_nack"] += 1
                self._log.guard_reject("m2s", machine_id, ids.get("body", ""), reason=reason,
                                       message_id=ids.get("message_id", ""))
                return make_nack(self._site_agent_id, frame.header.message_id, f"guard reject: {reason}")

        return await self._apply_and_deliver("m2s", machine_id, frame,
                                             deliver=self._deliver_m2s)

    async def _deliver_m2s(self, machine_id: str, frame: Any) -> Any:
        return await self._inner_on_frame(machine_id, frame)

    # ── site -> machine (outbound from the servicer) ─────────────────────
    async def _send_wrapper(self, machine_id: str, response: Any) -> Any:
        self.counts["s2m"] += 1
        frame = response.frame
        ids = _body_ids(frame)
        self._log.frame("s2m", machine_id, ids.get("body", ""), message_id=ids.get("message_id", ""),
                        task_id=ids.get("task_id", ""), reservation_id=ids.get("reservation_id", ""),
                        resource_id=ids.get("resource_id", ""))
        self._buffer(("s2m", machine_id, ids.get("body", "")), response)
        return await self._apply_and_deliver("s2m", machine_id, response,
                                             deliver=self._deliver_s2m)

    async def _deliver_s2m(self, machine_id: str, response: Any) -> Any:
        return await self._inner_send(machine_id, response)

    # ── transport fault application ──────────────────────────────────────
    async def _apply_and_deliver(self, direction: str, machine_id: str, payload: Any, *, deliver) -> Any:
        frame = payload.frame if direction == "s2m" else payload
        body = frame.WhichOneof("body") or ""
        actions = self._plan.actions_for(direction, machine_id, body)
        if not actions:
            return await deliver(machine_id, payload)

        act = actions[0]
        self._log.fault(act.kind.value, direction, machine_id, body,
                        message_id=frame.header.message_id, delay_s=act.delay_s, note=act.note)

        if act.kind is FaultKind.DROP:
            self.counts["dropped"] += 1
            return None  # swallow

        if act.kind is FaultKind.DELAY:
            self.counts["delayed"] += 1
            await asyncio.sleep(act.delay_s)
            return await deliver(machine_id, payload)

        if act.kind is FaultKind.DUPLICATE:
            self.counts["duplicated"] += 1
            result = await deliver(machine_id, payload)
            self._schedule(self._redeliver(direction, machine_id, copy.deepcopy(payload),
                                           deliver=deliver, delay=act.delay_s, tag="duplicate"))
            return result

        if act.kind is FaultKind.STALE_REPLAY:
            self.counts["stale_replayed"] += 1
            result = await deliver(machine_id, payload)
            # re-deliver an earlier buffered frame of this body type; if none exists
            # yet, replay a copy of the current frame (a delayed duplicate arrival).
            stale = self._earlier(direction, machine_id, body, exclude=payload) or payload
            self._schedule(self._redeliver(direction, machine_id, copy.deepcopy(stale),
                                           deliver=deliver, delay=max(act.delay_s, 0.05),
                                           tag="stale_replay"))
            return result

        return await deliver(machine_id, payload)

    async def _redeliver(self, direction: str, machine_id: str, payload: Any, *,
                         deliver, delay: float, tag: str) -> None:
        await asyncio.sleep(delay)
        frame = payload.frame if direction == "s2m" else payload
        body = frame.WhichOneof("body") or ""
        ids = _body_ids(frame)
        self._log.frame(direction, machine_id, body, message_id=ids.get("message_id", ""),
                        task_id=ids.get("task_id", ""), reservation_id=ids.get("reservation_id", ""),
                        resource_id=ids.get("resource_id", ""), redelivery=tag)
        # guarded arm: a re-delivered inbound frame must still face the guard
        if direction == "m2s" and self._guard is not None:
            ok, reason = self._guard.check("m2s", machine_id, frame)
            if not ok:
                self.counts["guard_nack"] += 1
                self._log.guard_reject("m2s", machine_id, body, reason=f"{tag}: {reason}",
                                       message_id=frame.header.message_id)
                # NACK back to the machine through the (real) outbox
                try:
                    await self._inner_send(machine_id, make_nack(self._site_agent_id,
                                                                 frame.header.message_id,
                                                                 f"guard reject: {reason}"))
                except Exception:  # noqa: BLE001
                    pass
                return
        await deliver(machine_id, payload)

    # ── helpers ──────────────────────────────────────────────────────────
    def _buffer(self, key: tuple[str, str, str], payload: Any) -> None:
        hist = self._history.setdefault(key, [])
        hist.append(payload)
        if len(hist) > 16:
            del hist[0]

    def _earlier(self, direction: str, machine_id: str, body: str, *, exclude: Any) -> Any | None:
        hist = self._history.get((direction, machine_id, body), [])
        for payload in reversed(hist[:-1]):  # most recent earlier frame, excluding the just-sent one
            if payload is not exclude:
                return payload
        return None

    def _schedule(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
