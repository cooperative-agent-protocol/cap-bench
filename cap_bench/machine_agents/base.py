"""Common base for the CAP Machine Agent.

Rather than using cap-sdk's `MachineAgentClient` directly, we insert one layer
for operasim:
- builds the HAL (`Ros2OperasimHal`)
- holds a dispatch table of skill name -> async function
- receives a WorkOrder -> runs the skill -> returns ack/progress
- subclasses define Heartbeat / Manifest
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

from cap.v0.core import common_pb2, machine_agent_pb2, runtime_pb2
from cap_sdk.client import MachineAgentClient
from cap_sdk.frame import (
    make_header,
    wrap_handover_event,
    wrap_progress_event,
    wrap_safety_event,
    wrap_work_order_ack,
)
from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.contract.typed_invocation import work_order_params
from cap_bench.machine_agents.preflight import validate_skill_preflight
from cap_bench.settings import CapSettings
from cap_bench.skills import Skill
from cap_bench.skills._utils import SkillResult, SkillStatus
from cap_bench.types import HalBackend, MachineMode

logger = logging.getLogger(__name__)

# Backward compat: the legacy function-handler type (we now use Skill objects)
SkillHandler = Callable[[JointCommandInterface, dict[str, str]], Awaitable[SkillResult]]

# Default world-frame geofence: a wide boundary that does not falsely trip even when
# the work area is far from the origin. It only catches gross runaway. The per-site
# work area is narrowed via CAP_GEOFENCE (= same world frame as zones).
_GEOFENCE_DEFAULT: tuple[float, float, float, float] = (-300.0, -300.0, 300.0, 300.0)


def _geofence_from_env() -> tuple[float, float, float, float]:
    """Read CAP_GEOFENCE="xmin,ymin,xmax,ymax" (world coordinates). Falls back to the wide default if unset/invalid.

    Safety is evaluated against the absolute world pose (RTK-GNSS equivalent), so the
    geofence is also given in the same world frame as zones. Applying the old odom-based
    origin-centered +/-50 to a world work area (tens of meters from the origin) causes
    false trips, so it is supplied per deployment via env (same practice as CAP_SITE_ZONES).
    """
    raw = os.getenv("CAP_GEOFENCE", "").strip()
    if raw:
        try:
            parts = [float(v) for v in raw.split(",")]
            if len(parts) == 4:
                return (parts[0], parts[1], parts[2], parts[3])
            logger.warning("[safety] CAP_GEOFENCE requires 4 values (xmin,ymin,xmax,ymax): %r — using default", raw)
        except ValueError:
            logger.warning("[safety] CAP_GEOFENCE parse failed: %r — using default", raw)
    return _GEOFENCE_DEFAULT


# Skills the coordinator triggers deterministically (independent of the LLM serve; see
# cooperative/decentralized.py). Loader filling is one of these: even in cognitive mode,
# letting the tactical LLM run it makes the LLM insert a plan_path+move that brings the
# body toward the carrier before loading, so a loader that should stay fixed wanders the
# site and breaks the loading geometry (observed on the real machine). These always run
# deterministically (swing-only execute_load) and do not move the body.
_COORDINATOR_ACTUATED_SKILLS = frozenset({"construction.load"})


class CapConstructionMachineAgent:
    """Common implementation of the CAP Machine Agent for operasim.

    Subclasses provide:
    - machine_id, machine_type (CAP enum), joint_names (passed to the HAL)
    - skills: dict[str (CAP skill name), SkillHandler]
    - build_manifest() / build_heartbeat() (optional; default implementations provided)
    """

    machine_id: str = ""
    machine_type: int = common_pb2.MACHINE_TYPE_UNSPECIFIED
    joint_names: list[str] = []
    skills: dict[str, Skill] = {}
    site_agent_id: str = "site-agent-01"
    hal_profile: str = "cap-pangaea/operasim-ros2"
    software_version: str = "0.1.0"

    def __init__(
        self,
        server_address: str = "localhost:50051",
        *,
        hal: JointCommandInterface | None = None,
        model_client: Any | None = None,
    ):
        self._server_address = server_address
        self._settings = CapSettings.from_env()
        # CAP_MACHINE_MODE: deterministic (single-skill execution, default) | cognitive (tactical ReAct)
        self._mode = self._settings.machine_mode
        self._model_client = model_client  # for cognitive (a FakeModelClient can be injected in tests)
        self._abort: asyncio.Event | None = None
        # contract registry (safety thresholds / joint resolution). Even on failure, deterministic still runs.
        try:
            from cap_bench.contract import build_registry
            self._registry = build_registry()
        except Exception:  # noqa: BLE001
            logger.warning("[%s] contract registry unavailable; safety uses defaults", self.machine_id)
            self._registry = None
        # Build the HAL (a mock can be injected during tests).
        # Switched via env CAP_HAL_BACKEND={"http"|"ros2"} (default: http).
        # http is the default to work around macOS DDS limitations (Tahoe + RoboStack).
        if hal is None:
            if self._settings.hal_backend is HalBackend.ROS2:
                from cap_bench.hal.ros2_operasim_hal import Ros2OperasimHal
                self._hal: JointCommandInterface = Ros2OperasimHal(
                    robot_id=self.machine_id,
                    joint_names=self.joint_names,
                )
            else:
                # default: HTTP HAL (connects to the pangaea/operasim HTTP bridge)
                from cap_bench.hal.http_operasim_hal import HttpOperasimHal
                self._hal = HttpOperasimHal(
                    robot_id=self.machine_id,
                    joint_names=self.joint_names,
                    base_url=self._settings.pangaea_url,
                )
        else:
            self._hal = hal
        self._client: MachineAgentClient | None = None
        self._telemetry: Any = None  # dashboard TelemetrySink (created in run(); streams cognitive reasoning logs)
        # CAP coordination-layer client (created in run() after the client connects). Shared-resource reservation + handshake with other machines.
        self._coord: Any = None
        # pangaea path-planning oracle is out of scope for the offline benchmark
        # (scripted machines move in straight lines); the cooperative cycle tolerates None.
        self._plan_oracle = None
        # The currently running skill task (for cancellation)
        self._running_skill: asyncio.Task[Any] | None = None

    # ── manifest / heartbeat (overridable) ──────────────────────────────
    def build_manifest(self) -> machine_agent_pb2.CapabilityManifest:
        return machine_agent_pb2.CapabilityManifest(
            machine_id=self.machine_id,
            machine_type=self.machine_type,
            capabilities=[machine_agent_pb2.Capability(skill=name) for name in self.skills],
            current_mode=common_pb2.MACHINE_MODE_SUPERVISED_AUTONOMY,
            hal_profile=self.hal_profile,
            software_version=self.software_version,
        )

    def build_heartbeat(self) -> machine_agent_pb2.Heartbeat:
        return machine_agent_pb2.Heartbeat(
            machine_id=self.machine_id,
            current_mode=common_pb2.MACHINE_MODE_SUPERVISED_AUTONOMY,
            healthy=True,
            estop_active=False,
            fuel_or_battery_percent=100.0,
        )

    # ── on_frame: handling messages from the Site Agent ─────────────────
    async def on_frame(self, frame: runtime_pb2.CapFrame) -> Any:
        if frame.HasField("work_order"):
            return await self._on_work_order(frame)
        if frame.HasField("cancel_work_order"):
            self._on_cancel_work_order(frame.cancel_work_order)
            return None
        if frame.HasField("mode_command"):
            mc = frame.mode_command
            logger.info(
                "[%s] ModeCommand received: target=%s",
                self.machine_id, common_pb2.MachineMode.Name(mc.target_mode),
            )
        if frame.HasField("reservation_status") and self._coord is not None:
            self._coord.on_reservation_status(frame.reservation_status)
        if frame.HasField("agent_dialogue") and self._coord is not None:
            self._coord.on_dialogue(frame.agent_dialogue)
        return None

    async def _on_work_order(self, frame: runtime_pb2.CapFrame) -> Any:
        wo = frame.work_order
        sender = frame.header.sender_id
        logger.info(
            "[%s] WorkOrder received: task=%s skill=%s from=%s",
            self.machine_id, wo.task_id, wo.skill, sender,
        )

        # In deterministic mode, immediately reject an unknown skill. In cognitive mode,
        # the LLM can choose among multiple skills, so we accept even if the requested_skill is unregistered.
        if self._mode is not MachineMode.COGNITIVE and self.skills.get(wo.skill) is None:
            logger.warning("[%s] unknown skill: %s", self.machine_id, wo.skill)
            header = make_header(sender_id=self.machine_id, receiver_id=sender)
            ack = machine_agent_pb2.WorkOrderAck(
                task_id=wo.task_id,
                decision=machine_agent_pb2.WorkOrderAck.DECISION_REJECTED,
                reason=f"skill '{wo.skill}' is not supported",
            )
            return wrap_work_order_ack(header, ack)

        # Return the ACK (DECISION_ACCEPTED) immediately and run the execution in a separate task
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        ack = machine_agent_pb2.WorkOrderAck(
            task_id=wo.task_id,
            decision=machine_agent_pb2.WorkOrderAck.DECISION_ACCEPTED,
        )
        self._abort = asyncio.Event()
        self._running_skill = asyncio.create_task(self._run_work_order(wo, sender))
        return wrap_work_order_ack(header, ack)

    async def _run_work_order(self, wo: Any, sender: str) -> None:
        """Run deterministic / cognitive execution while the safety layer runs alongside, then send the terminal progress."""
        abort = self._abort or asyncio.Event()
        safety_task = self._start_safety(abort, wo.task_id, sender)
        try:
            # Coordinator-actuated skills (e.g. loader filling) run deterministically even in cognitive mode:
            # do not let the LLM insert pre-loading body movement (prevents a fixed loader from wandering).
            force_det = wo.skill in _COORDINATOR_ACTUATED_SKILLS
            if self._mode is MachineMode.COGNITIVE and not force_det:
                result = await self._run_cognitive(wo, sender, abort)
            else:
                if force_det:
                    logger.info("[%s] running skill '%s' deterministically (coordinator-actuated, no body movement)",
                                self.machine_id, wo.skill)
                result = await self._run_skill_deterministic(wo, abort)
        except asyncio.CancelledError:
            result = SkillResult(status=SkillStatus.CANCELLED, detail="work order cancelled")
        except Exception as exc:  # noqa: BLE001 - error path
            logger.exception("[%s] work order execution crashed", self.machine_id)
            result = SkillResult(status=SkillStatus.FAILED, detail=f"exception: {exc}")
        finally:
            if safety_task is not None:
                safety_task.cancel()
        await self._emit_progress(wo.task_id, sender, result)

    def _start_safety(self, abort: asyncio.Event, task_id: str = "", sender: str = "") -> asyncio.Task[Any] | None:
        try:
            from cap_bench.contract import SafetyLimits
            from cap_bench.machine_agents.safety import SafetyMonitor
            limits = self._registry.safety(self.machine_id) if self._registry else SafetyLimits()

            def _on_trip(trip: Any) -> None:
                # Promote a safety trip into CAP events: SafetyEvent (hazard report) + HandoverEvent (teleop request).
                asyncio.create_task(self._emit_safety_handover(task_id, sender, trip))

            mon = SafetyMonitor(self._hal, self.machine_id, abort, limits=limits,
                                geofence=_geofence_from_env(), on_trip=_on_trip)
            return asyncio.create_task(mon.watch())
        except Exception:  # noqa: BLE001
            logger.exception("[%s] safety monitor failed to start", self.machine_id)

    async def _emit_safety_handover(self, task_id: str, sender: str, trip: Any) -> None:
        """Report a safety trip to the Site as a CAP SafetyEvent + HandoverEvent.

        Because it is a safety event from which autonomous recovery is impossible
        (geofence/slope/estop), we raise the fact that motion was stopped (SafetyEvent)
        and a handover request to teleop (HandoverEvent, operator_required).
        """
        if self._client is None:
            return
        from cap.v0.core import events_pb2
        reason = getattr(trip, "reason", "safety")
        detail = getattr(trip, "detail", "")
        recv = sender or self.site_agent_id
        hreason = {
            "estop": events_pb2.HANDOVER_REASON_ESTOP_ACTIVE,
            "geofence": events_pb2.HANDOVER_REASON_SAFETY_EVENT,
            "slope": events_pb2.HANDOVER_REASON_SAFETY_EVENT,
        }.get(reason, events_pb2.HANDOVER_REASON_SAFETY_EVENT)
        try:
            se = events_pb2.SafetyEvent(
                machine_id=self.machine_id, task_id=task_id, event_type=reason,
                severity=common_pb2.FAULT_SEVERITY_CRITICAL, summary=detail, motion_inhibited=True)
            await self._client.send(wrap_safety_event(make_header(sender_id=self.machine_id, receiver_id=recv), se))
            he = events_pb2.HandoverEvent(
                machine_id=self.machine_id, task_id=task_id,
                requested_mode=common_pb2.MACHINE_MODE_TELEOP, reason=f"safety trip: {reason} — {detail}",
                operator_required=True, handover_reason=hreason,
                handover_severity=events_pb2.HANDOVER_SEVERITY_OPERATOR_REQUIRED)
            await self._client.send(wrap_handover_event(make_header(sender_id=self.machine_id, receiver_id=recv), he))
            logger.info("[%s] emitted SafetyEvent + HandoverEvent (reason=%s)", self.machine_id, reason)
        except Exception:  # noqa: BLE001
            logger.exception("[%s] safety/handover emit failed", self.machine_id)
            return None

    async def _run_skill_deterministic(self, wo: Any, abort: asyncio.Event) -> SkillResult:
        skill = self.skills.get(wo.skill)
        if skill is None:
            return SkillResult(status=SkillStatus.FAILED, detail=f"unknown skill '{wo.skill}'")
        params = work_order_params(wo)
        preflight = validate_skill_preflight(self._hal, wo.skill, params)
        if preflight is not None:
            return preflight
        return await skill.run(self._hal, params, abort=abort)

    async def _run_cognitive(self, wo: Any, sender: str, abort: asyncio.Event) -> SkillResult:
        from cap_bench.machine_agents.cognitive import run_cognitive_loop
        model = self._model_client
        if model is None:
            from cap_bench.agent import AnthropicModelClient
            model = AnthropicModelClient()
            self._model_client = model

        def report_cb(ratio: float, summary: str) -> None:
            asyncio.create_task(self._emit_running(wo.task_id, sender, ratio, summary))

        return await run_cognitive_loop(
            self._hal, self.machine_id, self.skills, wo, abort,
            model=model, model_name=self._settings.machine_model, report_cb=report_cb,
            telemetry=self._telemetry,
            # The shared canvas uses the dashboard as a relay (Site pushes, we GET here).
            canvas_url=self._settings.dashboard_url,
            # CAP coordination-layer client: used by cognitive for the reservation/handshake tools.
            coord=self._coord,
            # Path planning is the pangaea oracle only. If disabled/unavailable, plan_path fails; we do not fall back to a local planner.
            plan_oracle=self._plan_oracle,
        )

    async def _emit_running(self, task_id: str, sender: str, ratio: float, summary: str) -> None:
        # Since this is launched as a fire-and-forget task from report_cb, guard against send failures ourselves
        # (exceptions in a fire-and-forget task vanish into asyncio and never reach the app logger. Same as _emit_safety_handover).
        if self._client is None:
            return
        from cap.v0.core import events_pb2
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        ev = events_pb2.ProgressEvent(
            task_id=task_id, machine_id=self.machine_id,
            state=common_pb2.TASK_STATE_RUNNING, completion_ratio=float(ratio), summary=summary,
        )
        try:
            await self._client.send(wrap_progress_event(header, ev))
        except Exception:  # noqa: BLE001 - failing to send interim progress is not fatal (the main WorkOrder continues)
            logger.exception("[%s] running-progress emit failed (task=%s)", self.machine_id, task_id)

    async def _emit_progress(self, task_id: str, sender: str, result: SkillResult) -> None:
        if self._client is None:
            return
        # ProgressEvent (events.proto) carries state (TaskState enum) + summary.
        # TaskState is defined in common.proto: TASK_STATE_SUCCEEDED / FAILED / CANCELLED, etc.
        # In Phase 1, only the FINAL state is sent.
        from cap.v0.core import events_pb2
        header = make_header(sender_id=self.machine_id, receiver_id=sender)
        state_map = {
            SkillStatus.SUCCEEDED: common_pb2.TASK_STATE_SUCCEEDED,
            SkillStatus.FAILED: common_pb2.TASK_STATE_FAILED,
            SkillStatus.TIMEOUT: common_pb2.TASK_STATE_FAILED,
            SkillStatus.CANCELLED: common_pb2.TASK_STATE_CANCELLED,
        }
        ev = events_pb2.ProgressEvent(
            task_id=task_id,
            machine_id=self.machine_id,
            state=state_map[result.status],
            completion_ratio=1.0 if result.status == SkillStatus.SUCCEEDED else 0.0,
            summary=result.detail,
        )
        await self._client.send(wrap_progress_event(header, ev))
        logger.info(
            "[%s] task=%s skill done: %s — %s",
            self.machine_id, task_id, result.status.value, result.detail,
        )

    def _on_cancel_work_order(self, cancel: Any) -> None:
        logger.info("[%s] CancelWorkOrder: task=%s", self.machine_id, cancel.task_id)
        # First abort gracefully (observed by skill / ReAct / safety), then hard cancel
        if self._abort is not None:
            self._abort.set()
        if self._running_skill is not None and not self._running_skill.done():
            self._running_skill.cancel()

    # ── startup / shutdown ──────────────────────────────────────────────
    async def run(self) -> None:
        # boot-time contract validation (in a strict deployment, stop on ERROR)
        try:
            from cap_bench.contract import validate_or_raise
            if self._registry is not None:
                validate_or_raise(self._registry)
        except Exception:  # noqa: BLE001
            if self._settings.validation_strict:
                raise
            logger.exception("[%s] contract validation issue (non-strict: continuing)", self.machine_id)
        # dashboard telemetry (streams cognitive reasoning logs). No-op if CAP_DASHBOARD_URL is unset.
        from cap_bench.dashboard import TelemetrySink
        self._telemetry = TelemetrySink(self._settings.dashboard_url or None, self.machine_id, "machine")
        self._telemetry.start()
        self._client = MachineAgentClient(
            machine_id=self.machine_id,
            site_agent_id=self.site_agent_id,
            server_address=self._server_address,
            manifest=self.build_manifest(),
            heartbeat_fn=self.build_heartbeat,
            on_frame=self.on_frame,
        )
        # CAP coordination layer: shared-resource reservation + handshake with other machines (raise frames via client.send, receive status/dialogue in on_frame)
        from cap_bench.coordination import MachineCoordinationClient
        self._coord = MachineCoordinationClient(self.machine_id, self.site_agent_id, self._client.send)
        logger.info(
            "[%s] connecting to %s as %s",
            self.machine_id, self._server_address, self.__class__.__name__,
        )
        try:
            await self._client.run()
        finally:
            if self._telemetry is not None:
                await self._telemetry.aclose()
            if self._plan_oracle is not None:
                await self._plan_oracle.aclose()


def parse_common_args() -> tuple[str, str]:
    """Parse the common CLI arguments (--server / --robot-id).

    Returns:
        (server_address, robot_id_override or "")
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server",
        default=os.environ.get("CAP_SERVER", "localhost:50051"),
        help="Site Agent gRPC endpoint (env: CAP_SERVER)",
    )
    parser.add_argument(
        "--robot-id",
        default="",
        help="Override the operasim machine ID (defaults to the machine-type default if omitted)",
    )
    args = parser.parse_args()
    return args.server, args.robot_id
