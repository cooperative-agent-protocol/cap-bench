"""MachineCoordinationClient — 機体側の CAP 調整層クライアント。

機体 (オペレータ) が共有資源を予約し、他機と握手するための薄いクライアント。CAP の
ReservationRequest/Release と AgentDialogue(SubgoalComplete) を Site 経由で送受信し、
gRPC ストリーム上の非同期 request/response を **reservation_id で相関** させて await 可能にする。

- request(resource_id) → reservation_status を待って返す (GRANTED/DENIED)。
- release(resource_id)。
- signal(subgoal, participants) → 他機へ SubgoalComplete を送る (例: "受取準備OK"/"満載")。
- await_signal(...) → 他機からの SubgoalComplete を待つ (ランデブー握手の受け側)。

機体 agent (base.py) が所有し、on_frame から reservation_status / agent_dialogue を流し込む。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from cap.v0.core import dialogue_pb2, runtime_pb2, site_agent_pb2
from cap_sdk.frame import (
    make_header,
    make_subgoal_complete,
    wrap_agent_dialogue,
    wrap_reservation_release,
    wrap_reservation_request,
)

logger = logging.getLogger(__name__)

_GRANTED = 1  # events_pb2.ReservationStatus.ReservationState.RESERVATION_STATE_GRANTED


class MachineCoordinationClient:
    def __init__(self, machine_id: str, site_agent_id: str,
                 send_fn: Callable[[runtime_pb2.ConnectRequest], Awaitable[None]]) -> None:
        self.machine_id = machine_id
        self.site_agent_id = site_agent_id
        self._send = send_fn
        self._pending: dict[str, asyncio.Future] = {}    # reservation_id -> Future[ReservationStatus]
        self._dialogue_q: asyncio.Queue = asyncio.Queue()
        self._granted: dict[str, str] = {}               # resource_id -> reservation_id (自機の保持)

    # ── 受信側 (base.on_frame から呼ぶ) ─────────────────────────────────
    def on_reservation_status(self, status: Any) -> None:
        fut = self._pending.pop(status.reservation_id, None)
        if fut is not None and not fut.done():
            fut.set_result(status)

    def on_dialogue(self, dialogue: Any) -> None:
        try:
            self._dialogue_q.put_nowait(dialogue)
        except asyncio.QueueFull:  # pragma: no cover
            pass

    # ── 予約 ────────────────────────────────────────────────────────────
    async def request(self, resource_id: str, *, ttl_s: float | None = None,
                      reason: str = "", timeout: float = 5.0) -> Any | None:
        """共有資源を予約要求し、reservation_status を待って返す。timeout 超過/未接続なら None。"""
        rid = f"{self.machine_id}-{resource_id}-{uuid.uuid4().hex[:8]}"
        req = site_agent_pb2.ReservationRequest(
            reservation_id=rid, resource_id=resource_id, holder_id=self.machine_id, reason=reason)
        if ttl_s is not None:
            req.requested_window.latest.seconds = int(time.time() + ttl_s)
        loop = asyncio.get_event_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[rid] = fut
        header = make_header(sender_id=self.machine_id, receiver_id=self.site_agent_id)
        await self._send(wrap_reservation_request(header, req))
        try:
            st = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            logger.warning("[coord][%s] reservation '%s' timeout (no status)", self.machine_id, resource_id)
            return None
        if st.state == _GRANTED:
            self._granted[resource_id] = rid
        return st

    async def release(self, resource_id: str, *, reason: str = "") -> None:
        rid = self._granted.pop(resource_id, None)
        if rid is None:
            return
        header = make_header(sender_id=self.machine_id, receiver_id=self.site_agent_id)
        await self._send(wrap_reservation_release(
            header, site_agent_pb2.ReservationRelease(reservation_id=rid, reason=reason)))

    def holds(self, resource_id: str) -> bool:
        return resource_id in self._granted

    # ── 対話 (ランデブー握手) ───────────────────────────────────────────
    async def signal(self, subgoal: str, *, participants: list[str], task_id: str = "",
                     progress_percent: float = 100.0) -> None:
        """他機へ SubgoalComplete を送る (例: '受取準備OK' / '満載')。Site が participants へ relay。"""
        msg = dialogue_pb2.DialogueMessage(
            message_id=uuid.uuid4().hex[:8],
            intent=dialogue_pb2.DIALOGUE_INTENT_SUBGOAL_COMPLETE,
            subgoal_complete=make_subgoal_complete(
                machine_id=self.machine_id, task_id=task_id,
                subgoal_description=subgoal, progress_percent=progress_percent),
        )
        dlg = dialogue_pb2.AgentDialogue(
            dialogue_id=uuid.uuid4().hex[:8],
            participant_ids=[self.machine_id, *participants],
            task_id=task_id, messages=[msg])
        header = make_header(sender_id=self.machine_id, receiver_id=self.site_agent_id)
        await self._send(wrap_agent_dialogue(header, dlg))

    async def await_signal(self, *, contains: str | None = None, from_id: str | None = None,
                           timeout: float = 30.0) -> Any | None:
        """他機からの SubgoalComplete を待つ。contains/from_id で絞り込み、SubgoalComplete を返す。"""
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        while True:
            remain = deadline - loop.time()
            if remain <= 0:
                return None
            try:
                dlg = await asyncio.wait_for(self._dialogue_q.get(), timeout=remain)
            except asyncio.TimeoutError:
                return None
            for m in dlg.messages:
                if not m.HasField("subgoal_complete"):
                    continue
                sc = m.subgoal_complete
                if from_id is not None and sc.machine_id != from_id:
                    continue
                if contains is not None and contains not in sc.subgoal_description:
                    continue
                return sc
