"""Claude Site Agent — strategy layer that decomposes a natural-language goal into a
set of WorkOrders via ReAct and directs them.

Coexists with rule_based.py (fixed WorkOrders); selected via CLI/env:
    CAP_SITE_ENGINE=claude  or  python -m cap_bench.site_agents.deterministic_site

Owns CapRuntimeServicer + ConstructionSite. on_frame only records state (non-blocking);
the strategy ReAct runs in a separate task so it does not stall the servicer's outbox.
Tools live in _site_tools.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from typing import Any

from cap.v0.core import common_pb2, machine_agent_pb2, runtime_pb2
from cap_sdk.frame import make_header
from cap_sdk.server import CapRuntimeServicer, serve

from cap_coordination_kit import ReservationManager
from cap_bench.machine_profiles import ACTIVE_FLEET_IDS, carrier_ids, excavator_ids, profile_for
from cap_bench.settings import DEFAULT_SITE_MODEL, CapSettings
from cap_bench.world_model import ConstructionSite, WorldFusion, WorldModel

from ._site_tools import build_site_tools

logger = logging.getLogger(__name__)

# Emit the reservation authority's (ReservationManager) transaction log via a dedicated
# logger. Reservations from either client — the skill layer (in-process coord.reserve) or
# the wire layer (a machine's cooperative_cycle over gRPC) — are funneled into this single
# stream = the authoritative record of P2 (no double-grant). Each "RESTX {json}" line is
# extracted from docker logs and parsed (seq is monotonic, so the total order can be
# reconstructed even if lines interleave).
_restx_logger = logging.getLogger("cap.reservation.tx")


def _reservation_txlog_sink(rec: dict[str, Any]) -> None:
    """Record each ReservationManager transition as a one-line JSON authoritative log (the canonical P2 witness)."""
    try:
        _restx_logger.info("RESTX %s", json.dumps(rec, separators=(",", ":"), sort_keys=True))
    except Exception:  # noqa: BLE001 - witness logging must never break arbitration
        pass


DEFAULT_GOAL = (
    "Wait for a human earthmoving instruction that defines the excavation and dump areas by geometry, "
    "such as center/radius or boundary corner coordinates. Do not invent work areas."
)


def _extract_goal_target_volume_m3(goal: str) -> float:
    """Best-effort deterministic extraction for simple earthwork volume goals."""
    patterns = (
        r"(?P<v>\d+(?:\.\d+)?)\s*(?:m\^?3|m3|cubic\s+met(?:er|re)s?)",
        r"(?P<v>\d+(?:\.\d+)?)\s*(?:立方メートル|㎥)",
    )
    for pat in patterns:
        m = re.search(pat, goal, flags=re.IGNORECASE)
        if not m:
            continue
        try:
            return max(0.0, float(m.group("v")))
        except ValueError:
            return 0.0
    return 0.0


class DeterministicSiteAgent:
    site_agent_id: str = "site-agent-01"

    def __init__(
        self,
        targets: tuple[str, ...] = ACTIVE_FLEET_IDS,
        goal: str = DEFAULT_GOAL,
        *,
        port: int = 50051,
        model_client: Any | None = None,
        model: str = DEFAULT_SITE_MODEL,
    ) -> None:
        self._settings = CapSettings.from_env()
        self._targets = list(targets)
        observed: list[str] = []
        seen = set(self._targets)
        for mid in self._settings.observed_machines:
            if mid in seen:
                continue
            observed.append(mid)
            seen.add(mid)
        self._observed_machines = observed
        self._fusion_machine_ids = [*self._targets, *self._observed_machines]
        self._goal = goal
        self._port = port
        self._model_client = model_client
        self._model = model
        self._telemetry: Any = None  # dashboard TelemetrySink (created in run())
        self._current_goal_target_volume_m3 = 0.0
        # Whether to auto-run the initial goal (CAP_SITE_GOAL) at startup. Set to 0 for dashboard-dialogue-only.
        self._autostart = os.environ.get("CAP_SITE_AUTOSTART", "1") not in ("0", "false", "")
        self.world = ConstructionSite.from_env()
        # Metric WorldModel + fusion (FusionService feeds in poses; tools ingest paths)
        self.world_model = WorldModel(site=self.world)
        self.fusion = WorldFusion(self.world_model)
        # Carrier vessel capacity (payload upper bound of the excavate<->dump cycle). Override via CAP_TRUCK_CAPACITY_M3.
        truck_cap = float(os.environ.get("CAP_TRUCK_CAPACITY_M3", "5.0"))
        for mid in self._targets:
            profile = profile_for(mid)
            if profile.is_carrier:
                self.world_model.member(mid).payload_capacity_m3 = truck_cap
        # Load the site terrain (DEM) (CAP_SITE_TERRAIN). Used for the slope display in plan_path/fusion_viz.
        if self._settings.site_terrain:
            from cap_bench.world_model.terrain import load_site_terrain
            load_site_terrain(self.world_model, self._settings.site_terrain)
        # The pangaea path-planning oracle, used by the plan_path tool. On failure, do not fall back to a local planner; fail instead.
        #   Default: InProcessPangaeaOracle (import pangaea in-process and call pathfind directly).
        #   Set CAP_PANGAEA_ORACLE=http to switch to the legacy HTTP pathplan service (:8102).
        # The pangaea path-planning oracle belongs to the closed reference implementation
        # and is out of scope for this offline benchmark: the scripted machines move in
        # straight lines and the plan_path tool tolerates its absence (getattr default None).
        self.plan_oracle = None
        self.servicer: CapRuntimeServicer | None = None
        # CAP coordination layer: the reservation authority for shared cooperative work resources/zones.
        # A machine requests a reservation before entering a cooperative placement, and the Site
        # arbitrates grant/deny(conflict)/release (the foundation for distributed coordination rather than full Site mediation).
        self.reservations = ReservationManager(on_transition=_reservation_txlog_sink)
        # Mean-field control (major-minor MFC): the Site = major player aggregates the site's population state
        # and computes the shadow price via dual ascent. Phase A only puts it on the canvas/fusion_viz for observation.
        # Mean-field congestion pricing belongs to the closed reference implementation
        # and is out of scope for this offline benchmark.
        self.mean_field = None
        # Recorded state (updated by on_frame, read by tools)
        self._connected: dict[str, list[str]] = {}
        self._progress: dict[str, dict[str, Any]] = {}
        self._dispatch_meta: dict[str, dict[str, str]] = {}
        if self._observed_machines:
            logger.info("[claude-site] observed inactive machines: %s", ",".join(self._observed_machines))

    # ── read API referenced by tools ─────────────────────────────────
    def connected(self) -> dict[str, list[str]]:
        return dict(self._connected)

    def progress_of(self, task_id: str) -> dict[str, Any] | None:
        return self._progress.get(task_id)

    def progress_summary_for_machine(self, machine_id: str) -> dict[str, Any] | None:
        latest = [p for p in self._progress.values() if p.get("machine_id") == machine_id]
        return latest[-1] if latest else None

    def record_dispatch(self, task_id: str, machine_id: str, skill: str,
                        *, accounting: dict | None = None) -> None:
        self._dispatch_meta[task_id] = {"machine_id": machine_id, "skill": skill, "accounting": accounting}
        self._progress.setdefault(task_id, {"state": "TASK_STATE_PENDING", "summary": "",
                                            "ratio": 0.0, "machine_id": machine_id})

    def _account_earthwork(self, task_id: str) -> None:
        """On skill completion, reflect the logical soil volume into the WorldModel (the sim does not physically transfer soil).

        load success -> account for the excavated volume + load it onto the target truck (clamped by capacity).
        dump/haul success -> unload the truck's payload into the dump zone. Apply the accounting decided at dispatch time exactly once.
        """
        meta = self._dispatch_meta.get(task_id)
        if not meta or meta.get("accounted"):
            return
        acc = meta.get("accounting")
        if not acc:
            return
        try:
            if acc["kind"] == "load" and acc.get("truck"):
                self.world_model.record_excavation(acc["dig_zone"], acc.get("vol", 1.0))
                loaded = self.world_model.load_truck(acc["truck"], acc.get("vol", 1.0))
                logger.info("[claude-site] earthwork: +%.2f m3 -> %s (payload %.2f/%.2f)", loaded, acc["truck"],
                            self.world_model.member(acc["truck"]).payload_m3,
                            self.world_model.member(acc["truck"]).payload_capacity_m3)
            elif acc["kind"] == "dump" and acc.get("truck"):
                dumped = self.world_model.dump_truck(acc["truck"], acc["dump_zone"])
                logger.info("[claude-site] earthwork: dumped %.2f m3 at %s (job %s)",
                            dumped, acc["dump_zone"], self.world_model.job_progress(acc["dump_zone"]))
        except Exception:  # noqa: BLE001 - the cycle continues even if accounting fails
            logger.exception("[claude-site] earthwork accounting failed (task=%s)", task_id)
        meta["accounted"] = True

    def _ingest_machine_plan_progress(self, machine_id: str, summary: str) -> None:
        """Ingest the path sent by Machine tactical plan_path into the fusion_viz WorldModel."""
        from cap_bench.world_model.canvas import PLAN_PROGRESS_PREFIX

        if not summary.startswith(PLAN_PROGRESS_PREFIX):
            return
        try:
            import json
            body = json.loads(summary[len(PLAN_PROGRESS_PREFIX):])
            mid = str(body.get("machine_id") or machine_id)
            waypoints = [
                (float(p[0]), float(p[1]))
                for p in body.get("waypoints", [])
                if isinstance(p, list | tuple) and len(p) >= 2
            ]
            if len(waypoints) < 2:
                return
            def _xy(key: str) -> tuple[float, float] | None:
                raw = body.get(key)
                if isinstance(raw, list | tuple) and len(raw) >= 2:
                    try:
                        return (float(raw[0]), float(raw[1]))
                    except (TypeError, ValueError):
                        return None
                return None

            self.fusion.ingest_plan(
                mid, waypoints, feasible=None, slope_deg=None,
                selected_goal=_xy("goal"),
                requested_goal=_xy("requested_goal"),
                goal_zone_id=str(body.get("goal_zone_id") or ""),
            )
            logger.info("[claude-site] machine plan ingested for fusion_viz: %s plan=%s n=%d",
                        mid, body.get("plan_id"), len(waypoints))
        except Exception:  # noqa: BLE001 - route visibility failure must not stop CAP progress handling
            logger.exception("[claude-site] failed to ingest machine plan progress")

    # ── on_frame: record only (non-blocking) ────────────────────────
    async def on_frame(self, machine_id: str, frame: runtime_pb2.CapFrame) -> Any:  # noqa: ARG002
        if frame.HasField("capability_manifest"):
            m = frame.capability_manifest
            self._connected[m.machine_id] = [c.skill for c in m.capabilities]
            logger.info("[claude-site] manifest %s skills=%s", m.machine_id, self._connected[m.machine_id])
        elif frame.HasField("progress_event"):
            pe = frame.progress_event
            self._ingest_machine_plan_progress(machine_id, pe.summary)
            self._progress[pe.task_id] = {
                "state": common_pb2.TaskState.Name(pe.state),
                "summary": pe.summary,
                "ratio": pe.completion_ratio,
                "machine_id": pe.machine_id,
            }
            logger.info("[claude-site] progress task=%s state=%s %s",
                        pe.task_id, common_pb2.TaskState.Name(pe.state), pe.summary)
            if common_pb2.TaskState.Name(pe.state) == "TASK_STATE_SUCCEEDED":
                self._account_earthwork(pe.task_id)  # reflect the logical soil volume into the WorldModel
        elif frame.HasField("work_order_ack"):
            ack = frame.work_order_ack
            logger.info("[claude-site] ack task=%s decision=%s",
                        ack.task_id, machine_agent_pb2.WorkOrderAck.Decision.Name(ack.decision))
        elif frame.HasField("reservation_request"):
            await self._on_reservation_request(machine_id, frame.reservation_request)
        elif frame.HasField("reservation_release"):
            await self._on_reservation_release(machine_id, frame.reservation_release)
        elif frame.HasField("agent_dialogue"):
            await self._relay_dialogue(machine_id, frame)
        elif frame.HasField("safety_event"):
            se = frame.safety_event
            logger.warning("[claude-site] SAFETY %s machine=%s: %s (motion_inhibited=%s)",
                           se.event_type, se.machine_id, se.summary, se.motion_inhibited)
        elif frame.HasField("handover_event"):
            he = frame.handover_event
            logger.warning("[claude-site] HANDOVER requested by %s -> mode=%s reason=%s (operator_required=%s)",
                           he.machine_id, common_pb2.MachineMode.Name(he.requested_mode),
                           he.reason, he.operator_required)
        return None

    async def _send_status(self, machine_id: str, status: Any) -> None:
        """Return the ReservationStatus to the requester.

        servicer.send_to_machine expects ConnectResponse(frame=CapFrame).
        cap_sdk's wrap_reservation_status returns a ConnectRequest (for the client), so do not use it;
        construct and wrap a CapFrame directly (putting a ConnectRequest into ConnectResponse.frame raises TypeError).
        """
        if self.servicer is None:
            return
        header = make_header(sender_id=self.site_agent_id, receiver_id=machine_id)
        frame = runtime_pb2.CapFrame(header=header, reservation_status=status)
        await self.servicer.send_to_machine(machine_id, runtime_pb2.ConnectResponse(frame=frame))

    async def _on_reservation_request(self, machine_id: str, req: Any) -> None:
        import time
        st = self.reservations.request(req, now=time.time())
        from cap.v0.core import events_pb2
        logger.info("[claude-site] reservation %s '%s' holder=%s -> %s",
                    req.reservation_id, req.resource_id, req.holder_id,
                    events_pb2.ReservationStatus.ReservationState.Name(st.state))
        await self._send_status(machine_id, st)

    async def _on_reservation_release(self, machine_id: str, rel: Any) -> None:
        import time
        st = self.reservations.release(rel, now=time.time())
        logger.info("[claude-site] reservation %s released (reason=%s)", rel.reservation_id, rel.reason)
        await self._send_status(machine_id, st)

    async def _relay_dialogue(self, sender_id: str, frame: runtime_pb2.CapFrame) -> None:
        """Relay an AgentDialogue to the other machines named in the destination (participant_ids) (inter-machine rendezvous handshake).

        Since CAP's topology has the Site as the hub, machine->machine dialogue is relayed by the Site. Forward the
        same frame to every connected participant other than the sender. Also record it (for observation tools).
        """
        dlg = frame.agent_dialogue
        for pid in dlg.participant_ids:
            if pid != sender_id and pid in self._connected and self.servicer is not None:
                await self.servicer.send_to_machine(pid, runtime_pb2.ConnectResponse(frame=frame))
        # Record the latest dialogue per sender (for tools/debugging)
        self._dialogue_log = getattr(self, "_dialogue_log", {})
        self._dialogue_log[sender_id] = dlg
        logger.info("[claude-site] dialogue from %s -> %s (%d msgs)",
                    sender_id, list(dlg.participant_ids), len(dlg.messages))

    def _reservation_obstacles(self) -> list[dict[str, Any]]:
        """Join active reservations with zone geometry and return [{resource_id, holder_id, x, y, r}] for the canvas.

        resource_id = zone_id. Path planning for non-holders avoids these as no-go regions (to prevent crowding of cooperative work areas).
        """
        import time
        out: list[dict[str, Any]] = []
        for v in self.reservations.active(now=time.time()):
            z = self.world.get(v.resource_id)
            if z is None:
                continue
            out.append({"resource_id": v.resource_id, "holder_id": v.holder_id,
                        "x": round(float(z.center_xy[0]), 3), "y": round(float(z.center_xy[1]), 3),
                        "r": float(z.radius_m)})
        return out

    def _mean_field_snapshot(self, model: Any) -> dict[str, Any] | None:
        """Return the latest snapshot (zone/edge field + shadow price) from the MeanFieldEstimator.

        Called from both the canvas (~2Hz) and fusion_viz (~10Hz) publish paths. Since the estimator
        internally throttles to ~1Hz, the previous value is returned in between. Returns None if mean_field is disabled.
        """
        if self.mean_field is None:
            return None
        return self.mean_field.snapshot(model)

    async def _await_connections(self, timeout: float = 30.0) -> bool:
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            if all(t in self._connected for t in self._targets):
                return True
            await asyncio.sleep(0.5)
        return all(t in self._connected for t in self._targets)

    def _system_prompt(self) -> str:
        excavators = ", ".join(excavator_ids(tuple(self._targets))) or "none"
        carriers = ", ".join(carrier_ids(tuple(self._targets))) or "none"
        connected = sorted(self._connected) or list(self._targets)
        fleet_lines = [
            f"- Excavator/loaders: {excavators}. They can move, excavate, and load carriers when connected.",
            f"- Carrier/dump trucks: {carriers}. They can move, receive payload, haul, and dump when connected.",
            f"- Currently known target ids: {', '.join(connected)}. Query fleet status before assigning work.",
        ]
        return (
            "You are the Site Agent, acting like a construction site supervisor. You coordinate machine "
            "agents through CAP. Each machine has its own cognitive tactical operator, so your job is "
            "strategy: interpreting the human work order, declaring semantic work areas, assigning roles, "
            "sequencing, safety constraints, and measured completion checks.\n"
            "\nFleet:\n" + "\n".join(fleet_lines) + "\n"
            "\nArea interpretation:\n"
            "- Never assume pre-existing names or coordinates for excavation, dump, staging, loading, or "
            "parking areas. In particular, do not use any area id unless it appears in query_world_model or "
            "you have just created it with define_site_area from geometry in the human goal.\n"
            "- Human instructions should define areas by center/radius, for example center=(12,2), "
            "radius=3m, or by boundary/corner coordinates. If the required excavation or dump geometry is "
            "missing, do not dispatch machines and do not invent coordinates; call finish with a clear "
            "summary of the missing area geometry.\n"
            "- If the human goal gives geometry without names, choose neutral ids such as excavation-1 and "
            "dump-1, then call define_site_area for each. The Site area is a semantic work area, not a "
            "machine stop point.\n"
            "- If the human goal specifies a material volume, set target_volume_m3 on the DUMP area to that "
            "requested amount. Do not omit the target volume, because job completion and cooperative loading "
            "use it to avoid moving excess material.\n"
            "\nDecentralized multi-carrier earthmoving (preferred: machines self-direct and coordinate over CAP):\n"
            "After defining the excavation and dump areas, run the whole batch with one call to "
            "run_cooperative_skill(skill='decentralized_earthmoving', roles={'loader':<excavator id>, "
            "'carriers':'<id1,id2,...>', 'source_zone':<excavation id>, 'dump_zone':<dump id>}). The loader "
            "serves loads to whichever carrier reserves the loading slot and signals readiness; carriers "
            "reserve the slot, wait/yield on the shared mean-field when it is busy, get loaded, then haul and "
            "dump in parallel. The machines coordinate themselves (reservations + peer handshake); you only "
            "set the areas, volume, and roles. Then verify with query_job_progress.\n"
            "For a larger fleet you may run two excavators at two excavation areas in one call by passing "
            "lists: roles={'loaders':'<exc1,exc2>', 'source_zones':'<excavation1,excavation2>', "
            "'carriers':'<id1,id2,id3>', 'dump_zone':<dump id>}. Each (loader, excavation) pair is a separate "
            "loading pit with its own slot; the mean-field price-aware assignment spreads carriers across the "
            "pits to reduce congestion. Define every excavation area with define_site_area first.\n"
            "\nConcurrent multi-carrier earthmoving (central-coordinator variant):\n"
            "Alternatively run one call to "
            "run_cooperative_skill(skill='concurrent_earthmoving', roles={'loader':<excavator id>, "
            "'carriers':'<id1,id2,...>', 'source_zone':<excavation id>, 'dump_zone':<dump id>}). It moves the "
            "loader to the excavation area, then runs every carrier's load-haul-dump CONCURRENTLY: one carrier "
            "loads at a time (the loading slot is mutually exclusive) while the others haul, dump, and return in "
            "parallel. A mean-field best-response scorer (congestion shadow prices + each machine's capacity and "
            "speed) decides which carrier loads next, so you do NOT dispatch carriers one at a time. Then verify "
            "with query_job_progress. Use the step-by-step cycle below only for a single carrier or for manual "
            "intervention.\n"
            "\nCycle for a complete earthmoving batch (single carrier / manual):\n"
            "0. Query fleet, world, and machine poses. Define the excavation and dump areas if the human "
            "goal supplied their geometry and they are not already in query_world_model. These areas should "
            "appear in fusion_viz through define_site_area.\n"
            "1. Choose connected excavator/loaders and connected carriers from query_fleet_status. Prefer "
            "machines that are already close, have the required capabilities, and are not blocking another route. "
            "For ordinary small work, one loader and one carrier is enough. If the human explicitly asks to see "
            "more than two machines cooperate, or if the requested volume exceeds one carrier payload, use "
            "multiple connected carriers over successive load-haul-dump cycles. Rotate carriers such as "
            "mst110cr, ic120, and c30r when they are connected and capable, so the run visibly involves more "
            "than two machines. A second excavator/loader such as zx120 may be used when it is connected and "
            "safe, but do not crowd loaders into the same interaction.\n"
            "2. Move the selected loader to the excavation area if needed by dispatching construction.move with "
            "destination_zone set to the excavation area id, then wait_until_at_zone. The machine operator "
            "chooses the route and final pose from the shared canvas.\n"
            "3. Run cooperative loading once with run_cooperative_skill(skill='cooperative_load', "
            "roles={'loader':<excavator id>,'receiver':<carrier id>,'source_zone':<excavation id>,"
            "'dump_zone':<dump id>}). The cooperative layer chooses the receiver loading pose; the Site does "
            "not author that stop point. Do not move the receiver/carrier to the excavation/source area before "
            "cooperative_load; that crowds the loader and often blocks the only collision-free final poses.\n"
            "4. After the receiver is full, move that same carrier to the dump area with construction.move, "
            "wait until it is at the dump area, then dispatch construction.dump with destination_zone set to "
            "the dump area id. Dumping elsewhere is not counted.\n"
            "5. Use query_job_progress with the dump area id. Repeat loading/dumping if done is false. For "
            "multi-machine requests, choose a different connected carrier for the next cycle when available, "
            "rather than repeatedly using the same one. Call finish only after measured progress says done, or "
            "when you must report a real blocker.\n"
            "\nRoute and stop-pose ownership: the Site owns intent, semantic areas, reservations, and no-go "
            "constraints. Machine operators own route planning and execution. Cooperative tasks own "
            "interaction arrangements. For movement, send destination_zone or goal_x/goal_y only. Never "
            "provide plan_id, waypoints, source_waypoints, or dest_waypoints from the Site. Machine operators "
            "read the shared canvas, call their own pangaea plan_path, publish the resulting route to "
            "fusion_viz, and replan if they get stuck.\n"
            "Carrier loading approach rule: never dispatch construction.move for a carrier with an EXCAVATION "
            "or source area as destination. If a carrier must receive material from a loader, call "
            "run_cooperative_skill('cooperative_load') and let the cooperative layer choose the receiver pose.\n"
            "Available tools: query_fleet_status / query_world_model / define_site_area / query_machine_pose "
            "/ query_job_progress / run_cooperative_skill / dispatch_work_order / wait_until_at_zone / "
            "wait_for_progress / finish.\n"
            "Safety first. Avoid crowding two machines into a work area simultaneously unless the cooperative "
            "loading skill is controlling that interaction. Wait for terminal progress after each dispatch. "
            "Completion must be judged from measured state, not optimistic text."
        )

    async def _run_strategy(self, goal: str) -> None:
        from cap_bench.agent import ReActConfig, ReActLoop, ToolContext
        from cap_bench.dashboard import emit_react_event

        self._current_goal_target_volume_m3 = _extract_goal_target_volume_m3(goal)
        model = self._model_client
        if model is None:
            raise RuntimeError(
                "the offline benchmark requires a deterministic model client "
                "(FakeModelClient); no live LLM client is bundled")
        tools = build_site_tools(self, include_site_plan_path=False)
        ctx = ToolContext(world=self.world, extra={"site": self})
        cfg = ReActConfig(system_prompt=self._system_prompt(), model=self._model, max_turns=60, max_tokens=4096)
        loop = ReActLoop(model, tools, ctx, cfg)
        tel = self._telemetry
        if tel is not None:
            tel.emit("status", f"strategy started: {goal}")
        # run()'s on_event streams the reasoning log (turn/tool_use/tool_result/done) to the dashboard incrementally
        outcome = await loop.run(goal, on_event=lambda ev: emit_react_event(tel, ev))
        logger.info("[claude-site] strategy finished reason=%s: %s", outcome.reason, outcome.text)
