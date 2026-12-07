"""build_scripted_site — a headless DeterministicSiteAgent driven by a FakeModelClient.

The site is the *real* DeterministicSiteAgent (real reservation arbitration, real
dialogue relay, real earthwork accounting, real cooperative coordinator), but its
strategy "LLM" is a FakeModelClient replaying four deterministic turns:

  1. define_site_area(excavation-1)
  2. define_site_area(dump-1, target_volume_m3=<target>)
  3. run_cooperative_skill('decentralized_earthmoving',
        roles={loader=zx200, carriers=mst110cr,c30r, source_zone=excavation-1,
               dump_zone=dump-1})
  4. finish

Dispatch-level semantic fault hooks (INVALID_SKILL, STALE_ZONE) are injected by
inserting an extra dispatch_work_order turn *before* the cooperative skill: an
invalid skill name, or a move against a stale/undefined zone id. The CAP-guarded
site rejects these at the tool boundary (unknown_site_area / unsupported skill)
exactly as the real site does; the value of the hook is to exercise that boundary
and record whether it was caught.

Geometry is small and deterministic so the kinematic legs complete in seconds.
"""

from __future__ import annotations

import logging
from typing import Any

from cap_bench.agent import FakeModelClient, ScriptedTurn, ToolCall
from cap_bench.site_agents.deterministic_site import DeterministicSiteAgent
from cap_bench.world_model import ConstructionSite, WorldFusion, WorldModel

from .faults import FaultKind

logger = logging.getLogger(__name__)


# Default fleet/geometry for the two-carrier one-loader cycle.
DEFAULT_LOADER = "zx200"
DEFAULT_CARRIERS = ("mst110cr", "c30r")
DEFAULT_EXCAVATION = "excavation-1"
DEFAULT_DUMP = "dump-1"


def default_geometry() -> dict[str, Any]:
    """Small, deterministic site geometry (metres, world frame)."""
    return {
        "excavation": {"zone_id": DEFAULT_EXCAVATION, "center": [6.0, 0.0], "radius_m": 3.0},
        # dump area well clear of the excavation so a haul leg is a real move
        "dump": {"zone_id": DEFAULT_DUMP, "center": [-8.0, 6.0], "radius_m": 3.0},
        "loader_start": [6.0, 0.0],
        # Staging positions outside the loader's vacate-before-enter clear radius
        # (_SLOT_CLEAR_RADIUS_M=9 m from the loader at [6,0]) so a granted carrier's
        # vacate wait clears against carriers that are merely waiting (denied) rather
        # than crowding the load point. mst110cr/c30r are the 2-carrier campaign default;
        # ic120 is staged farther out for the 3-carrier fleet; carrier-4/carrier-5 are
        # two additional generic-profile carriers (resolved by the prefix fallback in
        # machine_profiles.profile_for) staged farthest out, used only by the 5-carrier
        # fleet-size-sweep cell. All starts are >9 m from the loader at [6,0] (outside
        # _SLOT_CLEAR_RADIUS_M) and mutually distinct.
        "carrier_starts": {"mst110cr": [-2.0, -4.0], "c30r": [-3.0, -6.0],
                           "ic120": [-7.0, -5.0],
                           "carrier-4": [-9.0, -7.0], "carrier-5": [-9.0, -9.0]},
        # one carrier cycle (3.0 m3) completes the job; the second carrier still
        # contends for the loading slot, exercising the full reservation handshake +
        # the excavate->load->haul->dump cycle, while keeping a run fast and robust.
        "target_volume_m3": 3.0,
        "truck_capacity_m3": 3.0,
    }


def _scripted_turns(geom: dict[str, Any], *, fault_plan: Any | None,
                    loader: str, carriers: tuple[str, ...],
                    log: Any | None) -> list[ScriptedTurn]:
    exc = geom["excavation"]
    dump = geom["dump"]
    turns: list[ScriptedTurn] = [
        ScriptedTurn(tool_calls=[ToolCall("t-exc", "define_site_area", {
            "zone_id": exc["zone_id"], "zone_type": "EXCAVATION",
            "center": exc["center"], "radius_m": exc["radius_m"],
            "target_volume_m3": geom["target_volume_m3"]})]),
        ScriptedTurn(tool_calls=[ToolCall("t-dump", "define_site_area", {
            "zone_id": dump["zone_id"], "zone_type": "DUMP",
            "center": dump["center"], "radius_m": dump["radius_m"],
            "target_volume_m3": geom["target_volume_m3"]})]),
    ]

    # ── dispatch-level semantic fault hooks (consume the plan trigger) ──
    if fault_plan is not None:
        if fault_plan.take_semantic(FaultKind.INVALID_SKILL) is not None:
            if log is not None:
                log.fault(FaultKind.INVALID_SKILL.value, "s2m", carriers[0], "work_order",
                          note="site dispatches an unsupported skill name")
            turns.append(ScriptedTurn(tool_calls=[ToolCall("t-bad-skill", "dispatch_work_order", {
                "machine_id": carriers[0], "skill": "construction.teleport",
                "destination_zone": dump["zone_id"]})]))
        if fault_plan.take_semantic(FaultKind.STALE_ZONE) is not None:
            if log is not None:
                log.fault(FaultKind.STALE_ZONE.value, "s2m", loader, "work_order",
                          note="site dispatches against a stale/undefined zone id")
            turns.append(ScriptedTurn(tool_calls=[ToolCall("t-stale-zone", "dispatch_work_order", {
                "machine_id": loader, "skill": "construction.move",
                "destination_zone": "excavation-STALE"})]))

    # ── the cooperative batch (single-pit decentralized earthmoving) ──
    turns.append(ScriptedTurn(tool_calls=[ToolCall("t-coop", "run_cooperative_skill", {
        "skill": "decentralized_earthmoving",
        "roles": {
            "loader": loader,
            "carriers": ",".join(carriers),
            "source_zone": exc["zone_id"],
            "dump_zone": dump["zone_id"],
        }})]))
    turns.append(ScriptedTurn(tool_calls=[ToolCall("t-fin", "finish",
                                                   {"summary": "fault-injection cycle done"})]))
    return turns


def build_scripted_site(
    cfg: Any,
    log: Any | None,
    *,
    port: int,
    fault_plan: Any | None = None,
) -> tuple[DeterministicSiteAgent, FakeModelClient, dict[str, Any]]:
    """Construct a headless DeterministicSiteAgent + the FakeModelClient driving it.

    ``cfg`` is the harness RunConfig (only ``loader``, ``carriers``,
    ``target_volume_m3``, ``truck_capacity_m3`` are read; geometry defaults are used
    when cfg does not override them). Returns (agent, fake_model, geometry).
    """
    loader = getattr(cfg, "loader", DEFAULT_LOADER)
    carriers = tuple(getattr(cfg, "carriers", DEFAULT_CARRIERS))
    geom = default_geometry()
    if getattr(cfg, "target_volume_m3", None):
        geom["target_volume_m3"] = float(cfg.target_volume_m3)
    if getattr(cfg, "truck_capacity_m3", None):
        geom["truck_capacity_m3"] = float(cfg.truck_capacity_m3)

    turns = _scripted_turns(geom, fault_plan=fault_plan, loader=loader,
                            carriers=carriers, log=log)
    fake = FakeModelClient(turns)

    targets = (loader, *carriers)
    agent = DeterministicSiteAgent(targets=targets, goal="fault-injection earthmoving",
                            port=port, model_client=fake)
    # fresh empty world + world model (no physics simulator, no fusion_viz, no dashboard)
    agent.world = ConstructionSite()
    agent.world_model = WorldModel(site=agent.world)
    agent.fusion = WorldFusion(agent.world_model)
    cap = float(geom["truck_capacity_m3"])
    for c in carriers:
        agent.world_model.member(c).payload_capacity_m3 = cap
    return agent, fake, geom
