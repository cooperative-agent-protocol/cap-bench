"""Machine-side preflight guards before actuation skills start."""

from __future__ import annotations

import logging
import math
from typing import Any

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.skills._utils import SkillResult, SkillStatus
from cap_bench.types import SkillName
from cap_bench.world_model.construction_site import ConstructionSite, Zone, ZoneType

logger = logging.getLogger(__name__)

_DEFAULT_DUMP_ZONE_TOL_M = 3.0


def _first_text(params: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = params.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _float_param(params: dict[str, Any], *keys: str, default: float) -> float:
    raw = _first_text(params, *keys)
    if not raw:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _pose_xy(hal: JointCommandInterface) -> tuple[float, float] | None:
    get_world = getattr(hal, "get_world_pose", None)
    if callable(get_world):
        try:
            pose = get_world()
            if pose is not None:
                return (float(pose["x"]), float(pose["y"]))
        except (KeyError, TypeError, ValueError):
            logger.debug("[preflight] invalid world pose from HAL", exc_info=True)
    get_odom = getattr(hal, "get_odometry", None)
    if callable(get_odom):
        try:
            x, y, *_ = get_odom()
            return (float(x), float(y))
        except (TypeError, ValueError):
            logger.debug("[preflight] invalid odometry from HAL", exc_info=True)
    return None


def _dynamic_dump_zone_from_params(params: dict[str, Any], zone_id: str) -> Zone | None:
    """Build a WorkOrder-scoped dump zone from Site-provided goal hints.

    Dynamic Site areas created from a human NL goal are not present in the
    machine process' static CAP_SITE_ZONES. The Site still passes the semantic
    dump zone geometry as goal_x/goal_y/goal_radius_m, so dump preflight can use
    that WorkOrder-local geometry for safety validation.
    """
    gx = _first_text(params, "goal_x")
    gy = _first_text(params, "goal_y")
    if not gx or not gy:
        return None
    goal_zone_id = _first_text(params, "goal_zone_id")
    if goal_zone_id and zone_id and goal_zone_id != zone_id:
        return None
    try:
        center = (float(gx), float(gy))
        radius = _float_param(params, "goal_radius_m", default=0.0)
    except (TypeError, ValueError):
        return None
    if radius <= 0.0:
        radius = _DEFAULT_DUMP_ZONE_TOL_M
    return Zone(zone_id=zone_id or goal_zone_id or "workorder-dump-zone",
                zone_type=ZoneType.DUMP, center_xy=center, radius_m=radius)


def validate_dump_zone_preflight(
    hal: JointCommandInterface,
    params: dict[str, Any],
    *,
    site: ConstructionSite | None = None,
) -> SkillResult | None:
    """Fail fast when a dump command is issued outside its destination zone.

    Returns ``None`` when the guard does not apply or passes. Returns a failed
    ``SkillResult`` when actuation must be skipped.
    """
    zone_id = _first_text(params, "dump_zone_id", "destination_zone_id", "destination_zone")
    if not zone_id:
        return None

    site = site or ConstructionSite.from_env()
    zone = site.get(zone_id)
    if zone is None:
        zone = _dynamic_dump_zone_from_params(params, zone_id)
        if zone is None:
            return SkillResult(
                status=SkillStatus.FAILED,
                detail=(
                    f"dump preflight failed: zone '{zone_id}' is not defined and no WorkOrder "
                    "goal_x/goal_y/goal_radius_m geometry was provided"
                ),
            )
    if zone.zone_type not in (ZoneType.DUMP, ZoneType.DUMP_POINT):
        return SkillResult(
            status=SkillStatus.FAILED,
            detail=(
                f"dump preflight failed: zone '{zone_id}' is {zone.zone_type.value}, "
                "not a dump zone"
            ),
        )

    pose = _pose_xy(hal)
    if pose is None:
        return SkillResult(
            status=SkillStatus.FAILED,
            detail=f"dump preflight failed: current pose unavailable for zone '{zone_id}'",
        )

    tol_m = _float_param(
        params,
        "dump_zone_tolerance_m",
        "dump_zone_tol_m",
        "zone_tol_m",
        default=_DEFAULT_DUMP_ZONE_TOL_M,
    )
    limit_m = max(0.0, zone.radius_m + tol_m)
    dist_m = math.hypot(pose[0] - zone.center_xy[0], pose[1] - zone.center_xy[1])
    if dist_m <= limit_m:
        return None

    return SkillResult(
        status=SkillStatus.FAILED,
        detail=(
            f"dump preflight failed: outside zone '{zone_id}' "
            f"(pose=({pose[0]:.2f},{pose[1]:.2f}), "
            f"zone=({zone.center_xy[0]:.2f},{zone.center_xy[1]:.2f}), "
            f"dist={dist_m:.2f}m > radius+tol={limit_m:.2f}m). "
            "Move to the destination zone, observe, then retry dump."
        ),
    )


def validate_skill_preflight(
    hal: JointCommandInterface,
    skill_name: str,
    params: dict[str, Any],
) -> SkillResult | None:
    """Return a failed result when a skill must not start yet."""
    skill_value = getattr(skill_name, "value", skill_name)
    if str(skill_value) == SkillName.DUMP.value:
        return validate_dump_zone_preflight(hal, params)
    return None
