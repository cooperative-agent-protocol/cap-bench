"""ReAct tools for the Claude Site Agent.

tool -> CAP action mapping:
- query_fleet_status / query_world_model : read-only observation (concurrency-safe)
- plan_path                              : path-planning oracle, for Site/fusion_viz inspection
- dispatch_work_order                    : assemble a WorkOrder and servicer.send_to_machine
- wait_for_progress                      : wait until a recorded ProgressEvent reaches a terminal state
- finish                                 : end the loop

The agent references it via ctx.extra["site"] (which holds the servicer / recorded state / world).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from typing import Any

from cap.v0.core import common_pb2, runtime_pb2, site_agent_pb2
from cap_sdk.frame import make_header

from cap_bench.agent import FunctionTool, Tool, ToolContext, ToolResult
from cap_bench.contract.typed_invocation import populate_work_order_invocation
from cap_bench.machine_profiles import profile_for
from cap_bench.planning import Route
from cap_bench.types import SUCCESS_TASK_STATE_NAME, TERMINAL_TASK_STATE_NAMES, SkillName
from cap_bench.world_model import Zone, ZoneType
from cap_bench.world_model.canvas import (
    MACHINE_OBS_RADIUS as _MACHINE_OBS_RADIUS,
)
from cap_bench.world_model.canvas import (
    MACHINE_OBS_RADIUS_DEFAULT as _MACHINE_OBS_RADIUS_DEFAULT,
)
from cap_bench.world_model.terrain import slope_no_go_obstacles

logger = logging.getLogger(__name__)

_TERMINAL = TERMINAL_TASK_STATE_NAMES

# Movement skills: those for which goal_x/goal_y is guaranteed at dispatch time (since the operator plans its own path).
_MOVE_SKILLS = {SkillName.MOVE.value, SkillName.HAUL.value}

# dump is not a driving skill, but include a goal hint so that when it is rejected by the out-of-zone preflight,
# the Machine cognitive layer can return to the dump zone from the same WorkOrder params.
_GOAL_HINT_SKILLS = _MOVE_SKILLS | {SkillName.DUMP.value}


def _zone_ref(world: Any, zone_id: str | None):
    if not zone_id:
        return None
    return common_pb2.GeoZoneRef(zone_id=zone_id)


def _declare_work_order_zones(site: Any, args: dict, params: dict[str, str]) -> None:
    wm = getattr(site, "world_model", None)
    if wm is None:
        return
    zone_ids = [
        args.get("source_zone"),
        args.get("target_zone"),
        args.get("destination_zone"),
        params.get("goal_zone_id"),
    ]
    try:
        wm.declare_site_zones([str(zid) for zid in zone_ids if zid])
    except Exception:  # noqa: BLE001 - visualization state must not block dispatch
        logger.debug("[claude-site] failed to declare WorkOrder zones for fusion_viz", exc_info=True)


def _parse_zone_type(raw: Any) -> ZoneType:
    try:
        return ZoneType(str(raw or "UNSPECIFIED").strip().upper())
    except ValueError:
        return ZoneType.UNSPECIFIED


def _parse_boundary(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, list):
        return []
    out: list[tuple[float, float]] = []
    for pt in raw:
        if not isinstance(pt, list | tuple) or len(pt) < 2:
            continue
        try:
            out.append((float(pt[0]), float(pt[1])))
        except (TypeError, ValueError):
            return []
    return out if len(out) >= 3 else []


def _area_geometry(args: dict) -> tuple[tuple[float, float], float, list[tuple[float, float]]]:
    boundary = _parse_boundary(args.get("boundary", args.get("corners", args.get("polygon"))))
    center_raw = args.get("center")
    if center_raw is not None and isinstance(center_raw, list | tuple) and len(center_raw) >= 2:
        center = (float(center_raw[0]), float(center_raw[1]))
    elif args.get("center_x") is not None and args.get("center_y") is not None:
        center = (float(args["center_x"]), float(args["center_y"]))
    elif boundary:
        center = (
            sum(p[0] for p in boundary) / len(boundary),
            sum(p[1] for p in boundary) / len(boundary),
        )
    else:
        raise ValueError("define center/radius or boundary/corners")

    if args.get("radius_m") is not None:
        radius = float(args["radius_m"])
    elif boundary:
        radius = max(math.hypot(px - center[0], py - center[1]) for px, py in boundary)
    else:
        raise ValueError("radius_m is required when no boundary/corners are provided")
    if radius <= 0.0:
        raise ValueError("radius_m must be positive")
    return center, radius, boundary


def _zone_payload(z: Zone) -> dict[str, Any]:
    out: dict[str, Any] = {
        "zone_id": z.zone_id,
        "type": z.zone_type.value,
        "center": [round(float(z.center_xy[0]), 3), round(float(z.center_xy[1]), 3)],
        "radius_m": round(float(z.radius_m), 3),
        "target_volume_m3": round(float(z.target_volume_m3), 3),
    }
    if z.boundary_xy:
        out["boundary"] = [[round(float(x), 3), round(float(y), 3)] for x, y in z.boundary_xy]
    return out


async def _define_site_area(args: dict, ctx: ToolContext) -> ToolResult:
    """Register a human-described work area and expose it in fusion_viz."""
    site = ctx.extra["site"]
    try:
        zone_id = str(args["zone_id"]).strip()
        if not zone_id:
            raise ValueError("zone_id is required")
        center, radius, boundary = _area_geometry(args)
        zone_type = _parse_zone_type(args.get("zone_type", args.get("type")))
        target_volume_m3 = float(args.get("target_volume_m3", 0.0))
        if zone_type is ZoneType.DUMP and target_volume_m3 <= 0.0:
            target_volume_m3 = float(getattr(site, "_current_goal_target_volume_m3", 0.0) or 0.0)
        z = Zone(
            zone_id=zone_id,
            zone_type=zone_type,
            center_xy=center,
            radius_m=radius,
            boundary_xy=boundary,
            target_volume_m3=target_volume_m3,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return ToolResult(content=json.dumps({
            "error": "invalid_site_area",
            "detail": str(exc),
            "accepted_forms": [
                {"center": [12.0, 2.0], "radius_m": 3.0},
                {"boundary": [[9.0, -1.0], [15.0, -1.0], [15.0, 5.0], [9.0, 5.0]]},
            ],
        }, ensure_ascii=False), is_error=True)
    site.world.register(z)
    wm = getattr(site, "world_model", None)
    if wm is not None:
        wm.declare_site_zone(z.zone_id)
    return ToolResult(content=json.dumps({"defined": _zone_payload(z)}, ensure_ascii=False))


async def _query_fleet(args: dict, ctx: ToolContext) -> ToolResult:  # noqa: ARG001
    site = ctx.extra["site"]
    fleet = {
        mid: {"skills": caps, "latest": site.progress_summary_for_machine(mid)}
        for mid, caps in site.connected().items()
    }
    return ToolResult(content=json.dumps(fleet, ensure_ascii=False))


async def _query_world(args: dict, ctx: ToolContext) -> ToolResult:  # noqa: ARG001
    site = ctx.extra["site"]
    zones = [_zone_payload(z) for z in site.world.zones.values()]
    return ToolResult(content=json.dumps({"zones": zones}, ensure_ascii=False))


async def _plan_path(args: dict, ctx: ToolContext) -> ToolResult:
    """Plan a path with the field runtime oracle and attach fused-terrain slope information for visualization.

    In live verification that treats the Unity physics simulator as the real world, MuJoCo is not used to judge physical feasibility.
    The procedure is: (1) finalize a geometric path with oracle A* -> (2) compute the worst slope of the *entire* finalized
    path from the fused terrain (worst_slope_along) -> (3) surface the path and slope to the WorldModel/fusion_viz.
    """
    site = ctx.extra["site"]
    goal = (float(args["goal_x"]), float(args["goal_y"]))
    obstacles = [(float(o[0]), float(o[1]), float(o[2])) for o in args.get("obstacles", [])]
    footprint = float(args.get("footprint_radius", 1.0))
    mid = args.get("machine_id", "")
    wm = getattr(site, "world_model", None)
    terrain = getattr(wm, "terrain", None) if wm is not None else None
    oracle = getattr(site, "plan_oracle", None)

    # The start prefers the machine's **real tracked pose** (the current position that FusionService ingested from
    # the physics simulator). Planning is only meaningful against the real machine's current position. start_x/y
    # is an override/alternative start point. Whether the pose is tracked is judged by the has_pose flag, not by "is the
    # coordinate near the origin". In the world frame, near-origin is also a valid position, so the near-zero heuristic
    # misjudges (in a cold-start race, using (0,0) as the start while the pose is not yet obtained would verify/execute a
    # bogus origin-based path that the machine would never traverse). If neither a pose nor an explicit start is available,
    # do not plan and return is_error.
    member = wm.member(mid) if (mid and wm is not None) else None
    has_start_args = (args.get("start_x") is not None and args.get("start_y") is not None)
    if member is not None and getattr(member, "has_pose", False):
        start, start_src = (float(member.x), float(member.y)), "tracked_pose"
    elif has_start_args:
        start, start_src = (float(args["start_x"]), float(args["start_y"])), "args"
    else:
        return ToolResult(content=json.dumps({
            "error": "pose_unavailable",
            "detail": (f"Cannot plan because machine '{mid or '?'}' has no tracked world pose yet. "
                       "Retry after pose ingestion or provide explicit start_x/start_y."),
        }, ensure_ascii=False), is_error=True)

    # Auto-add other machines as obstacles (so path planning avoids them — preventing a collision by driving through
    # an excavator/carrier sitting on the opposite side during loading. Always in effect even if the LLM does not pass
    # obstacles). The radius is a circular approximation of the machine's actual size + margin.
    targets = getattr(site, "_targets", None) or []
    for omid in targets:
        if omid == mid or wm is None:
            continue
        om = wm.member(omid)
        if not getattr(om, "has_pose", False):
            continue
        r = _MACHINE_OBS_RADIUS.get(omid, _MACHINE_OBS_RADIUS_DEFAULT)
        obstacles.append((float(om.x), float(om.y), r))
    terrain_no_go = []
    if terrain is not None:
        settings = getattr(site, "_settings", None)
        terrain_no_go = slope_no_go_obstacles(
            terrain,
            max_slope_deg=float(getattr(settings, "terrain_no_go_slope_deg", 30.0)),
            tile_size_m=float(getattr(settings, "terrain_no_go_tile_m", 2.0)),
            max_obstacles=int(getattr(settings, "terrain_no_go_max_obstacles", 512)),
            eval_scale_m=float(getattr(settings, "terrain_no_go_eval_scale_m", 3.0)),
        )
        obstacles.extend((float(o["x"]), float(o["y"]), float(o["r"])) for o in terrain_no_go)

    # (1) Finalize the geometric path. If the planning oracle is absent/cannot solve, do not execute and return a failure.
    if oracle is None:
        return ToolResult(content=json.dumps({
            "error": "plan_oracle_unavailable",
            "detail": "The path-planning oracle is unavailable. Check CAP_PLANNER_ORACLE.",
        }, ensure_ascii=False), is_error=True)
    try:
        full = await oracle.plan(start, goal, obstacles or None, machine_id=mid,
                                 footprint_radius=footprint, validate=False)
    except Exception as exc:  # noqa: BLE001
        logger.exception("[claude-site] path-planning oracle failed")
        return ToolResult(content=json.dumps({
            "error": "plan_oracle_exception",
            "detail": str(exc),
            "start": [round(start[0], 2), round(start[1], 2)],
            "goal": list(goal),
        }, ensure_ascii=False), is_error=True)
    if not full:
        return ToolResult(content=json.dumps({
            "error": "plan_oracle_failed",
            "detail": "Path-planning oracle returned no route. No local planner fallback is used.",
            "start": [round(start[0], 2), round(start[1], 2)],
            "goal": list(goal),
        }, ensure_ascii=False), is_error=True)
    if not full.get("feasible") or not full.get("collision_free", True):
        return ToolResult(content=json.dumps({
            "error": "plan_oracle_infeasible",
            "detail": "Path-planning oracle reported the route as unreachable or not collision-free.",
            "plan": full,
        }, ensure_ascii=False), is_error=True)
    wps = [(float(p[0]), float(p[1])) for p in full.get("waypoints", [])]
    if len(wps) < 2:
        return ToolResult(content=json.dumps({
            "error": "plan_oracle_invalid",
            "detail": "The path-planning oracle response did not contain valid waypoints.",
            "plan": full,
        }, ensure_ascii=False), is_error=True)
    route = Route(waypoints=wps, plan_id=full.get("plan_id", "oracle-plan"))

    # (2) Worst slope of the *entire* finalized path (along the actual waypoints, not the start->goal straight line).
    worst_slope = terrain.worst_slope_along(route.waypoints) if terrain is not None else 0.0

    # (3) Physical feasibility is judged by the real Unity run. Route.feasible is for the dynamics verdict, so leave it unset.
    route.slope_deg = round(worst_slope, 2)
    route.feasible = None
    ctx.scratch[route.plan_id] = route
    if mid and getattr(site, "fusion", None) is not None:
        site.fusion.ingest_plan(mid, route.waypoints, feasible=route.feasible, slope_deg=route.slope_deg)

    out = {"plan_id": route.plan_id, "planner": "oracle", "method": full.get("method"),
           "n_waypoints": len(route.waypoints),
           "start": [round(start[0], 2), round(start[1], 2)], "start_src": start_src,
           "goal": list(goal), "worst_slope_deg": round(worst_slope, 2),
           "terrain_no_go_obstacles": len(terrain_no_go),
           "collision_free": bool(full.get("collision_free", True)),
           "dynamics_validated": False,
           "feasible": route.feasible}
    return ToolResult(content=json.dumps(out, ensure_ascii=False), payload=route)


async def _dispatch(args: dict, ctx: ToolContext) -> ToolResult:
    site = ctx.extra["site"]
    mid = args["machine_id"]
    if mid not in site.connected():
        return ToolResult(content=f"machine '{mid}' is not connected ({list(site.connected())})", is_error=True)
    skill = args["skill"]
    for field in ("target_zone", "source_zone", "destination_zone"):
        zid = args.get(field)
        if zid and site.world.get(str(zid)) is None:
            return ToolResult(content=json.dumps({
                "error": "unknown_site_area",
                "field": field,
                "zone_id": str(zid),
                "detail": "Site areas must be defined from the human goal geometry before dispatch.",
            }, ensure_ascii=False), is_error=True)
    if skill == SkillName.MOVE.value:
        for field in ("destination_zone", "target_zone"):
            zid = args.get(field)
            zone = site.world.get(str(zid)) if zid else None
            if zone is not None and zone.zone_type is ZoneType.EXCAVATION and profile_for(mid).is_carrier:
                return ToolResult(content=json.dumps({
                    "error": "carrier_excavation_stop_forbidden",
                    "machine_id": mid,
                    "zone_id": zone.zone_id,
                    "detail": (
                        "Do not move a carrier directly to an excavation/source area. "
                        "Use run_cooperative_skill(skill='cooperative_load', roles={loader, receiver, "
                        "source_zone, dump_zone}); the cooperative layer and machine operators choose "
                        "the receiver loading pose from the shared canvas."
                    ),
                }, ensure_ascii=False), is_error=True)
    raw_params = args.get("parameters") or {}
    params = {k: str(v) for k, v in raw_params.items()}
    route_param_keys = {"waypoints", "source_waypoints", "dest_waypoints"}
    supplied_route_params = sorted(k for k in route_param_keys if k in raw_params)
    if args.get("plan_id") or (skill in _MOVE_SKILLS and supplied_route_params):
        return ToolResult(content=json.dumps({
            "error": "site_route_injection_forbidden",
            "skill": skill,
            "plan_id": args.get("plan_id") or "",
            "route_parameters": supplied_route_params,
            "detail": ("Movement routes are owned by the Machine operator. For move/haul, the Site must "
                       "send only destination_zone or goal_x/goal_y. The machine reads the shared canvas, "
                       "calls its own plan_path, and executes the resulting machine-side plan_id."),
        }, ensure_ascii=False), is_error=True)
    # For movement skills and dump, guarantee goal_x/goal_y. Since the path is planned by the **operator (Machine cognitive)**
    # itself by referencing the shared canvas, the supervisor passes only "where to".
    # However, because the zone center may intrude into another machine/terrain no-go, also include the zone radius as a hint.
    # The Machine-side plan_path chooses a safe final pose within this radius. This is a goal tolerance region, not Site route injection.
    # For dump, use it as a recovery hint after the out-of-zone preflight (the dump motion itself does not use these coordinates).
    if skill in _GOAL_HINT_SKILLS:
        for zid in (args.get("destination_zone"), args.get("target_zone")):
            z = site.world.zones.get(zid) if zid else None
            if z is not None:
                params.setdefault("goal_x", str(z.center_xy[0]))
                params.setdefault("goal_y", str(z.center_xy[1]))
                params.setdefault("goal_radius_m", str(z.radius_m))
                params.setdefault("goal_zone_id", str(z.zone_id))
                break

    # Auto-accounting info for abstract earthwork (the Site updates the WorldModel when the skill SUCCEEDED).
    # Since the sim does not physically transfer soil, the Site centrally manages the loaded/dumped soil volume as state.
    acc: dict | None = None
    if skill == SkillName.LOAD.value:
        # B: fill the carrier with a single load WorkOrder. The accounted amount is target_volume_m3 (the volume to load until full).
        # Since load_truck clamps by capacity, passing target=remaining capacity fills it in one go.
        dig_zone = args.get("source_zone") or args.get("target_zone")
        if not dig_zone:
            return ToolResult(content=json.dumps({
                "error": "source_area_required",
                "skill": skill,
                "detail": "construction.load requires source_zone or target_zone for earthwork accounting.",
            }, ensure_ascii=False), is_error=True)
        target_truck = str(raw_params.get("target_truck") or "")
        if not target_truck:
            return ToolResult(content=json.dumps({
                "error": "target_truck_required",
                "skill": skill,
                "detail": "construction.load requires parameters.target_truck for earthwork accounting.",
            }, ensure_ascii=False), is_error=True)
        acc = {"kind": "load", "truck": target_truck,
               "vol": float(raw_params.get("target_volume_m3") or raw_params.get("bucket_volume_m3", 1.0)),
               "dig_zone": str(dig_zone)}
    elif skill in (SkillName.DUMP.value, SkillName.HAUL.value):
        dump_zone = args.get("destination_zone")
        if not dump_zone:
            return ToolResult(content=json.dumps({
                "error": "destination_area_required",
                "skill": skill,
                "detail": "construction.dump/haul requires destination_zone for earthwork accounting.",
            }, ensure_ascii=False), is_error=True)
        acc = {"kind": "dump", "truck": mid, "dump_zone": str(dump_zone)}

    task_id = f"task-{uuid.uuid4().hex[:8]}"
    wo = site_agent_pb2.WorkOrder(
        task_id=task_id,
        work_package_id=args.get("work_package_id", "claude-site"),
        target_machine_id=mid,
        skill=skill,
        target_zone=_zone_ref(site.world, args.get("target_zone")),
        source_zone=_zone_ref(site.world, args.get("source_zone")),
        destination_zone=_zone_ref(site.world, args.get("destination_zone")),
        parameters=params,
        priority=int(args.get("priority", 10)),
        human_context=args.get("human_context", ""),
    )
    populate_work_order_invocation(wo)
    header = make_header(sender_id=site.site_agent_id, receiver_id=mid)
    frame = runtime_pb2.CapFrame(header=header, work_order=wo)
    await site.servicer.send_to_machine(mid, runtime_pb2.ConnectResponse(frame=frame))
    _declare_work_order_zones(site, args, params)
    site.record_dispatch(task_id, mid, skill, accounting=acc)
    logger.info("[claude-site] dispatched task=%s skill=%s -> %s", task_id, skill, mid)
    return ToolResult(content=f"dispatched task_id={task_id} skill={skill} to {mid}", payload=task_id)


async def _wait_for_progress(args: dict, ctx: ToolContext) -> ToolResult:
    site = ctx.extra["site"]
    task_id = args["task_id"]
    timeout = float(args.get("timeout_sec", 90.0))
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        st = site.progress_of(task_id)
        if st and st["state"] in _TERMINAL:
            return ToolResult(content=json.dumps(st, ensure_ascii=False),
                              is_error=st["state"] != SUCCESS_TASK_STATE_NAME)
        await asyncio.sleep(0.5)
    return ToolResult(content=f"timeout waiting for task {task_id}", is_error=True)


async def _query_machine_pose(args: dict, ctx: ToolContext) -> ToolResult:
    """Return the machine's current position, payload, and current zone (observation for coordination decisions)."""
    site = ctx.extra["site"]
    mid = args["machine_id"]
    wm = site.world_model
    m = wm.member(mid)
    zone = site.world.zone_at(m.x, m.y)
    return ToolResult(content=json.dumps({
        "machine_id": mid, "x": round(m.x, 3), "y": round(m.y, 3),
        "payload_m3": round(m.payload_m3, 3), "payload_capacity_m3": round(m.payload_capacity_m3, 3),
        "full": wm.truck_full(mid), "in_zone": zone.zone_id if zone else None,
    }, ensure_ascii=False))


async def _wait_until_at_zone(args: dict, ctx: ToolContext) -> ToolResult:
    """Wait until the machine enters the zone radius (= arrives). Waiting for an intermediate state of the loading rendezvous."""
    site = ctx.extra["site"]
    mid = args["machine_id"]
    zid = args["zone_id"]
    z = site.world.get(zid)
    if z is None:
        return ToolResult(content=f"unknown zone '{zid}'", is_error=True)
    timeout = float(args.get("timeout_sec", 60.0))
    wm = site.world_model
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        m = wm.member(mid)
        if z.contains(m.x, m.y):
            return ToolResult(content=json.dumps(
                {"machine_id": mid, "zone_id": zid, "arrived": True,
                 "x": round(m.x, 3), "y": round(m.y, 3)}, ensure_ascii=False))
        latest = site.progress_summary_for_machine(mid)
        if latest and latest.get("state") in _TERMINAL and latest.get("state") != SUCCESS_TASK_STATE_NAME:
            return ToolResult(content=json.dumps({
                "machine_id": mid,
                "zone_id": zid,
                "arrived": False,
                "x": round(m.x, 3),
                "y": round(m.y, 3),
                "detail": "machine reported terminal failure before reaching the zone",
                "latest_progress": latest,
            }, ensure_ascii=False), is_error=True)
        await asyncio.sleep(0.5)
    m = wm.member(mid)
    return ToolResult(content=json.dumps(
        {"machine_id": mid, "zone_id": zid, "arrived": False, "x": round(m.x, 3), "y": round(m.y, 3),
         "detail": "timeout: the machine has not reached the zone"}, ensure_ascii=False), is_error=True)


async def _query_job_progress(args: dict, ctx: ToolContext) -> ToolResult:
    """Return the dump zone's achieved amount/target/ratio/completion flag (for deciding whether the cycle is done)."""
    site = ctx.extra["site"]
    zid = args.get("dump_zone_id")
    if not zid:
        dump_zones = site.world.zones_of(ZoneType.DUMP)
        if len(dump_zones) == 1:
            zid = dump_zones[0].zone_id
        else:
            return ToolResult(content=json.dumps({
                "error": "dump_area_required",
                "detail": "Pass dump_zone_id, or define exactly one DUMP area.",
                "known_dump_areas": [z.zone_id for z in dump_zones],
            }, ensure_ascii=False), is_error=True)
    return ToolResult(content=json.dumps(site.world_model.job_progress(zid), ensure_ascii=False))


async def _run_cooperative_skill(args: dict, ctx: ToolContext) -> ToolResult:
    """Execute an N-machine cooperative skill as a single high-level primitive (judging start/end across participating machines).

    Example: cooperative_load (an excavator fills a carrier). roles binds role -> machine_id.
    The coordination machinery (placement -> cooperative execution -> joint completion judgment) is hidden inside the cooperative package and reusable.
    """
    from cap_bench.cooperative import COOPERATIVE_SKILLS, Coordinator
    name = args.get("skill", "")
    spec = COOPERATIVE_SKILLS.get(name)
    if spec is None:
        return ToolResult(content=f"unknown cooperative skill '{name}' "
                                  f"(available: {list(COOPERATIVE_SKILLS)})", is_error=True)
    roles = args.get("roles") or {}
    res = await spec.runner(Coordinator(ctx), roles)
    logger.info("[claude-site] cooperative %s roles=%s -> success=%s: %s",
                name, roles, res.success, res.detail)
    return ToolResult(
        content=json.dumps({"skill": name, "success": res.success, "detail": res.detail, **res.payload},
                           ensure_ascii=False),
        is_error=not res.success)


async def _finish(args: dict, ctx: ToolContext) -> ToolResult:  # noqa: ARG001
    return ToolResult(content=f"site goal finished: {args.get('summary', '')}",
                      is_final=True, payload={"summary": args.get("summary", "")})


def build_site_tools(site: Any, *, include_site_plan_path: bool = False) -> list[Tool]:  # noqa: ARG001
    tools: list[Tool] = [
        FunctionTool("query_fleet_status", "Return connected machines, their capabilities, and latest task state.",
                     {"type": "object", "properties": {}}, _query_fleet, is_concurrency_safe=True),
        FunctionTool("query_world_model", "Return semantic site areas such as excavation, dump, and staging zones.",
                     {"type": "object", "properties": {}}, _query_world, is_concurrency_safe=True),
        FunctionTool("define_site_area",
                     "Define a semantic work area from human-provided geometry and publish it to fusion_viz. "
                     "Use this before dispatch when the goal describes an excavation/dump/staging area by "
                     "center/radius or boundary/corner coordinates.",
                     {"type": "object", "required": ["zone_id"],
                      "properties": {"zone_id": {"type": "string"},
                                     "zone_type": {"type": "string",
                                                   "description": "EXCAVATION, DUMP, STAGING, or UNSPECIFIED."},
                                     "center": {"type": "array", "description": "[x,y] center."},
                                     "center_x": {"type": "number"},
                                     "center_y": {"type": "number"},
                                     "radius_m": {"type": "number"},
                                     "boundary": {"type": "array",
                                                  "description": "[[x,y],...] polygon/corner coordinates."},
                                     "corners": {"type": "array",
                                                 "description": "Alias for boundary."},
                                     "target_volume_m3": {"type": "number"}}},
                     _define_site_area),
        FunctionTool("dispatch_work_order",
                     "Issue a WorkOrder to a machine. For move/haul, the route is planned by the machine "
                     "operator from the shared canvas; the Site sends only destination_zone or goal_x/goal_y. "
                     "plan_id and waypoints are rejected.",
                     {"type": "object", "required": ["machine_id", "skill"],
                      "properties": {"machine_id": {"type": "string"}, "skill": {"type": "string"},
                                     "parameters": {"type": "object"},
                                     "target_zone": {"type": "string"}, "source_zone": {"type": "string"},
                                     "destination_zone": {"type": "string"},
                                     "human_context": {"type": "string"}}},
                     _dispatch),
        FunctionTool("wait_for_progress", "Wait until the specified task_id reaches a terminal state.",
                     {"type": "object", "required": ["task_id"],
                      "properties": {"task_id": {"type": "string"}, "timeout_sec": {"type": "number"}}},
                     _wait_for_progress),
        FunctionTool("query_machine_pose",
                     "Return machine pose, payload state, capacity/full flag, and current zone.",
                     {"type": "object", "required": ["machine_id"],
                      "properties": {"machine_id": {"type": "string"}}},
                     _query_machine_pose, is_concurrency_safe=True),
        FunctionTool("run_cooperative_skill",
                     "Run one multi-machine cooperative skill with start/completion judged across participants. "
                     "skill='cooperative_load' roles={'loader','receiver','source_zone','dump_zone'} loads one "
                     "carrier to full. skill='decentralized_earthmoving' (machines self-direct over CAP) or "
                     "'concurrent_earthmoving' (central) roles={'loader','carriers','source_zone','dump_zone'} "
                     "run a full multi-carrier batch to the dump target. For a five-machine fleet pass lists: "
                     "roles={'loaders':'zx200,zx120','source_zones':'dig-A,dig-B','carriers':'mst110cr,ic120,c30r',"
                     "'dump_zone':'dump-1'} — each (loader,source_zone) pair is its own loading pit. Verify with "
                     "query_job_progress.",
                     {"type": "object", "required": ["skill"],
                      "properties": {"skill": {"type": "string"},
                                     "roles": {"type": "object",
                                               "description": "Role->id(s) map. Single: {loader, receiver|carriers, "
                                               "source_zone, dump_zone}. Multi-pit fleet: {loaders, source_zones, "
                                               "carriers, dump_zone} (comma-separated lists, loaders paired with "
                                               "source_zones positionally)."}}},
                     _run_cooperative_skill),
        FunctionTool("wait_until_at_zone",
                     "Wait until a machine reaches the radius of a named zone.",
                     {"type": "object", "required": ["machine_id", "zone_id"],
                      "properties": {"machine_id": {"type": "string"}, "zone_id": {"type": "string"},
                                     "timeout_sec": {"type": "number"}}},
                     _wait_until_at_zone),
        FunctionTool("query_job_progress",
                     "Return moved volume, target volume, completion ratio, and done flag for the dump zone.",
                     {"type": "object",
                      "properties": {"dump_zone_id": {"type": "string"}}},
                     _query_job_progress, is_concurrency_safe=True),
        FunctionTool("finish", "Finish the site goal after all work is complete or explicitly abandoned.",
                     {"type": "object", "properties": {"summary": {"type": "string"}}}, _finish),
    ]
    if include_site_plan_path:
        tools.insert(2, FunctionTool(
            "plan_path",
            "Diagnostic-only Site path planning from the machine's tracked world pose to a goal. "
            "Normal Site strategy must not use this to command movement; machines plan their own routes. "
            "Uses only the path-planning oracle and returns an error if the oracle cannot produce a route.",
            {"type": "object", "required": ["goal_x", "goal_y"],
             "properties": {"start_x": {"type": "number",
                                        "description": "Only used when no tracked pose is available."},
                            "start_y": {"type": "number",
                                        "description": "Only used when no tracked pose is available."},
                            "goal_x": {"type": "number"}, "goal_y": {"type": "number"},
                            "obstacles": {"type": "array",
                                          "description": "[[x,y,radius],...] circular obstacles."},
                            "footprint_radius": {"type": "number"},
                            "machine_id": {"type": "string"}}},
            _plan_path, is_concurrency_safe=True))
    return tools
