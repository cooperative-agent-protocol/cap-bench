"""ScriptedMachineAgent — deterministic CAP machine agent for the harness.

A drop-in for the LLM cognitive operator that mirrors the *cooperative protocol
sequence* (cognitive.py ~lines 700-730) without any model call:

  APPROACH (carrier): reserve(loading_slot) -> straight-line move to the loading
      pose -> signal_peer("ready_to_receive", to=loader) -> release(loading_slot).
  HAUL (carrier):     straight-line move to the dump area, then finish.

Single-machine skills (construction.move / load / haul / dump) run through the
base class' deterministic skill path (real preflight + real skill coroutine on the
KinematicMockHal). The coordinator actuates the loader's ``construction.load`` and
the accounted ``construction.dump`` exactly as ``decentralized.py`` does, so this
agent only needs the carrier APPROACH/HAUL handlers plus a deterministic ``move``.

Move is deterministic: from the current HAL world pose we build a straight-line
3-waypoint route to the WorkOrder goal (goal_x/goal_y, falling back to
target/destination/source zone center) and run ``execute_move`` on it. This stands
in for the machine reading the shared canvas and calling its own pangaea plan_path.

Fault hooks (toggled by the harness via a FaultPlan):
  - DUP_RESERVATION   : send the loading-slot ReservationRequest a second time.
  - PREMATURE_RELEASE : release the loading slot before signalling ready (and before
                        the coordinator has loaded the bed).
  - preflight bypass  : when ``bypass_preflight`` is set, skip
                        ``validate_skill_preflight`` so an out-of-zone dump actuates.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from cap.v0.core import common_pb2, machine_agent_pb2, runtime_pb2
from cap_sdk.frame import make_header, wrap_work_order_ack

from cap_bench.contract.typed_invocation import work_order_params
from cap_bench.machine_agents.base import CapConstructionMachineAgent
from cap_bench.machine_profiles import profile_for
from cap_bench.skills import build_skill_registry
from cap_bench.skills._utils import SkillResult, SkillStatus
from cap_bench.types import MachineType

from .faults import FaultKind
from .sim_hal import KinematicMockHal

logger = logging.getLogger(__name__)

_COOP_SKILL = "construction.cooperative_cycle"


class ScriptedMachineAgent(CapConstructionMachineAgent):
    """Deterministic machine agent (no LLM) for the fault-injection harness."""

    def __init__(
        self,
        machine_id: str,
        server_address: str,
        *,
        hal: KinematicMockHal,
        fault_plan: Any | None = None,
        log: Any | None = None,
        bypass_preflight: bool = False,
    ) -> None:
        self.machine_id = machine_id
        profile = profile_for(machine_id)
        self.machine_type = profile.machine_type.to_proto()
        self.joint_names = list(profile.joint_names)
        self.skills = build_skill_registry(machine_id)
        self._fault_plan = fault_plan
        self._log = log
        self._bypass_preflight = bool(bypass_preflight)
        self._is_carrier = profile.is_carrier
        super().__init__(server_address=server_address, hal=hal)

    # ── WorkOrder dispatch: intercept cooperative_cycle, else base path ──
    async def _on_work_order(self, frame: runtime_pb2.CapFrame) -> Any:
        wo = frame.work_order
        sender = frame.header.sender_id
        if wo.skill == _COOP_SKILL:
            # accept immediately, run the role handler in the background
            header = make_header(sender_id=self.machine_id, receiver_id=sender)
            ack = machine_agent_pb2.WorkOrderAck(
                task_id=wo.task_id, decision=machine_agent_pb2.WorkOrderAck.DECISION_ACCEPTED)
            self._abort = asyncio.Event()
            self._running_skill = asyncio.create_task(self._run_cooperative_cycle(wo, sender))
            return wrap_work_order_ack(header, ack)
        return await super()._on_work_order(frame)

    async def _run_skill_deterministic(self, wo: Any, abort: asyncio.Event) -> SkillResult:
        """Same as base, but with deterministic move + optional preflight bypass."""
        skill = self.skills.get(wo.skill)
        if skill is None:
            return SkillResult(status=SkillStatus.FAILED, detail=f"unknown skill '{wo.skill}'")
        params = dict(work_order_params(wo))
        # construction.move needs waypoints; the Site only sends goal hints, so the
        # machine plans its own (deterministic straight line) here.
        from cap_bench.types import SkillName
        if wo.skill == SkillName.MOVE.value and "waypoints" not in params:
            wps = self._straight_line_to_goal(params)
            if wps is not None:
                params["waypoints"] = wps
        if not self._bypass_preflight:
            from cap_bench.machine_agents.preflight import validate_skill_preflight
            preflight = validate_skill_preflight(self._hal, wo.skill, params)
            if preflight is not None:
                return preflight
        return await skill.run(self._hal, params, abort=abort)

    # ── cooperative cycle (carrier APPROACH / HAUL) ──────────────────────
    async def _run_cooperative_cycle(self, wo: Any, sender: str) -> None:
        params = work_order_params(wo)
        role = str(params.get("cooperative_role", "")).lower()
        if self._abort is None:
            self._abort = asyncio.Event()
        try:
            if role in ("approach", "carrier"):
                result = await self._cooperative_approach(params)
            elif role == "haul":
                result = await self._cooperative_haul(params)
            else:
                result = SkillResult(status=SkillStatus.FAILED,
                                     detail=f"unknown cooperative_role '{role}'")
        except asyncio.CancelledError:
            result = SkillResult(status=SkillStatus.CANCELLED, detail="cooperative cycle cancelled")
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] cooperative cycle crashed", self.machine_id)
            result = SkillResult(status=SkillStatus.FAILED, detail=f"exception: {exc}")
        await self._emit_progress(wo.task_id, sender, result)

    async def _cooperative_approach(self, params: dict[str, Any]) -> SkillResult:
        slot = str(params.get("loading_slot") or "")
        loader = str(params.get("loader_id") or "")
        coord = self._coord
        # Slot ownership during turnover. By default the carrier itself reserves the slot on
        # approach and releases it once it is in position (the older release-then-reacquire
        # choreography). When the coordinator pre-holds the slot on the carrier's behalf
        # (slot_prereserved -- as decentralized.py always intends, and the cognitive operator
        # honours at cognitive.py:_COOP_APPROACH_PRERESERVED) AND routed handover is enabled,
        # the carrier must NOT reserve or release it here: the coordinator keeps the slot held
        # through to the load-completion turnover, where it hands ownership to the next waiter
        # as an atomic typed Handover (base.py:handover_or_release). Gating on CAP_HANDOVER_MODE
        # keeps the default (naive) path byte-for-byte unchanged.
        coord_holds_slot = bool(params.get("slot_prereserved")) and \
            os.environ.get("CAP_HANDOVER_MODE", "naive") == "routed"
        # 1. reserve the loading slot (real CAP ReservationRequest over gRPC)
        granted = True
        if coord is not None and slot and not coord_holds_slot:
            st = await coord.request(slot, reason="approach", timeout=8.0)
            granted = bool(st is not None and st.state == 1)  # RESERVATION_STATE_GRANTED
            # DUP_RESERVATION fault: while this carrier holds the slot, a *contending*
            # reservation request arrives for the same slot under a different holder id
            # (a rogue/duplicate requester). The guarded ReservationManager DENIES it
            # (exclusivity preserved: one holder). The ablated OptimisticReservationManager
            # GRANTS it, so two distinct holders are concurrently granted the same slot
            # -> the exclusivity oracle's shadow multimap flags a protocol violation.
            if granted and self._should_fire(FaultKind.DUP_RESERVATION):
                self._note_fault(FaultKind.DUP_RESERVATION, slot)
                await self._inject_contender(slot)
            # PREMATURE_RELEASE fault: release before being loaded (and before signalling).
            if self._should_fire(FaultKind.PREMATURE_RELEASE):
                self._note_fault(FaultKind.PREMATURE_RELEASE, slot)
                await coord.release(slot, reason="premature")
        if not granted:
            return SkillResult(status=SkillStatus.FAILED, detail=f"loading slot '{slot}' denied")

        # 2. drive to the loading pose (deterministic straight line)
        mv = self._straight_line_to_goal(params)
        if mv is not None:
            res = await self._run_move(mv, params)
            if res.status is not SkillStatus.SUCCEEDED:
                if coord is not None and slot and not coord_holds_slot:
                    await coord.release(slot, reason="approach-failed")
                return SkillResult(status=res.status, detail=f"approach move failed: {res.detail}")

        # 3. signal readiness to the loader, then release the slot (handshake). When the
        #    coordinator holds the slot (routed handover), the carrier only signals readiness;
        #    the slot stays held for the coordinator's atomic turnover handover.
        if coord is not None:
            if loader:
                await coord.signal("ready_to_receive", participants=[loader], task_id="")
            if slot and not coord_holds_slot:
                await coord.release(slot, reason="approach done")
        return SkillResult(status=SkillStatus.SUCCEEDED, detail="approached loading pose; ready_to_receive")

    async def _inject_contender(self, slot: str) -> None:
        """Send a contending ReservationRequest for ``slot`` under a rogue holder id.

        Goes through the real CAP path (client.send -> gRPC -> site on_frame ->
        ReservationManager). The status reply is routed back to this machine (we are
        the frame sender), so we correlate it through the coord's pending map to log
        whether the contender was GRANTED (ablation) or DENIED (guarded).
        """
        import asyncio
        import uuid

        from cap.v0.core import events_pb2, site_agent_pb2
        from cap_sdk.frame import make_header, wrap_reservation_request

        coord = self._coord
        if coord is None or self._client is None:
            return
        rogue_holder = f"{self.machine_id}-rogue"
        rid = f"{rogue_holder}-{slot}-{uuid.uuid4().hex[:8]}"
        req = site_agent_pb2.ReservationRequest(
            reservation_id=rid, resource_id=slot, holder_id=rogue_holder, reason="dup-contender")
        loop = asyncio.get_event_loop()
        fut: asyncio.Future = loop.create_future()
        coord._pending[rid] = fut  # on_reservation_status will resolve this
        header = make_header(sender_id=self.machine_id, receiver_id=self.site_agent_id)
        await self._client.send(wrap_reservation_request(header, req))
        try:
            st = await asyncio.wait_for(fut, timeout=8.0)
            state = events_pb2.ReservationStatus.ReservationState.Name(st.state)
        except asyncio.TimeoutError:
            coord._pending.pop(rid, None)
            state = "NO_STATUS"
        if self._log is not None:
            self._log.grant(rogue_holder, rid, slot, holder_id=rogue_holder, state=state,
                            note="dup_reservation contender")

    async def _cooperative_haul(self, params: dict[str, Any]) -> SkillResult:
        mv = self._straight_line_to_goal(params)
        if mv is not None:
            res = await self._run_move(mv, params)
            if res.status is not SkillStatus.SUCCEEDED:
                return SkillResult(status=res.status, detail=f"haul move failed: {res.detail}")
        return SkillResult(status=SkillStatus.SUCCEEDED, detail="hauled to dump area")

    # ── deterministic movement ───────────────────────────────────────────
    def _straight_line_to_goal(self, params: dict[str, Any]) -> list[list[float]] | None:
        """Build a 3-waypoint straight line from current pose to the goal."""
        gx, gy = self._goal_xy(params)
        if gx is None or gy is None:
            return None
        wp = self._hal.get_world_pose()
        x0, y0 = float(wp["x"]), float(wp["y"])
        mx, my = (x0 + gx) / 2.0, (y0 + gy) / 2.0
        return [[x0, y0], [mx, my], [gx, gy]]

    @staticmethod
    def _goal_xy(params: dict[str, Any]) -> tuple[float | None, float | None]:
        for kx, ky in (("goal_x", "goal_y"),):
            if params.get(kx) not in (None, "") and params.get(ky) not in (None, ""):
                try:
                    return float(params[kx]), float(params[ky])
                except (TypeError, ValueError):
                    return None, None
        return None, None

    async def _run_move(self, waypoints: list[list[float]], params: dict[str, Any]) -> SkillResult:
        from cap_bench.skills.move import execute_move
        mv: dict[str, Any] = {"waypoints": waypoints,
                              "cruise_speed": float(params.get("cruise_speed", 0.9)),
                              "timeout_sec": float(params.get("timeout_sec", 30.0))}
        gy = params.get("goal_yaw")
        if gy not in (None, ""):
            try:
                mv["goal_yaw"] = float(gy)
            except (TypeError, ValueError):
                pass
        return await execute_move(self._hal, mv, abort=self._abort)

    # ── fault hook helpers ───────────────────────────────────────────────
    def _should_fire(self, kind: FaultKind) -> bool:
        if self._fault_plan is None:
            return False
        # only carriers participate in the loading-slot reservation handshake
        if not self._is_carrier:
            return False
        return self._fault_plan.take_semantic(kind) is not None

    def _note_fault(self, kind: FaultKind, resource_id: str) -> None:
        if self._log is not None:
            self._log.fault(kind.value, "m2s", self.machine_id, "reservation_request",
                            resource_id=resource_id, note="machine-side semantic fault")

    # manifest must declare a non-UNSPECIFIED machine_type (validator)
    def build_manifest(self) -> machine_agent_pb2.CapabilityManifest:
        mtype = self.machine_type if self.machine_type != common_pb2.MACHINE_TYPE_UNSPECIFIED \
            else MachineType.CARRIER.to_proto()
        return machine_agent_pb2.CapabilityManifest(
            machine_id=self.machine_id,
            machine_type=mtype,
            capabilities=[machine_agent_pb2.Capability(skill=name) for name in self.skills],
            current_mode=common_pb2.MACHINE_MODE_SUPERVISED_AUTONOMY,
            hal_profile="cap-pangaea/fault-injection-sim",
            software_version="0.1.0",
        )
