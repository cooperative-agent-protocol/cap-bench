"""construction.move skill — waypoint-following motion.

Before driving, take a **travel posture (arm raised)**: if an excavator drives with its arm
lowered, the bucket catches/drags on the ground, so before driving we raise the boom and stow
the bucket (only on machines with arm joints; a no-op for carriers).

params:
- waypoints (JSON str or list[[x,y]]): the route to follow returned by pangaea plan_path.
- goal_x, goal_y (float): goal hint for plan_path. move does not run without waypoints.
- cruise_speed (float, default 0.5), timeout_sec (float, default 30).
HAL: get_odometry() -> PurePursuit.step() -> send_tracks_cmd_vel().

Arrival judgment: even if the strict pure-pursuit tolerance (goal_tol 0.5m) is not reached,
**we treat it as arrived if it stays near the goal (<=1.5m) for a while** (an excavator/carrier
can work as long as it is inside the goal zone; this avoids micro-jitter when the tracks catch
and the last few tens of cm cannot be closed). Within the arrival zone, stuck detection is also
suppressed. However, when goal_yaw is specified (a motion that precisely aligns the bed heading
during cooperative loading) we do not short-circuit and defer to pure-pursuit.
"""

from __future__ import annotations

import asyncio
import json
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.planning.pure_pursuit import PurePursuit
from cap_bench.types import JointName, SkillName

from ._utils import SkillResult, SkillStatus, wait_until_joint_reached
from .base import ScriptedSkill

logger = logging.getLogger(__name__)

MOVE_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
                      "description": "Route to follow as [[x,y],...]. Usually injected from a plan_path plan_id."},
        "goal_x": {"type": "number", "description": "Goal hint for plan_path. Not a replacement for waypoints."},
        "goal_y": {"type": "number", "description": "Goal hint for plan_path. Not a replacement for waypoints."},
        "goal_yaw": {"type": "number",
                     "description": "Final heading after arrival [rad, world], for example pointing a dump bed "
                                    "toward an excavator during cooperative loading. Omit for no heading control."},
        "arrival_radius_m": {"type": "number",
                             "description": "Optional relaxed arrival radius around the final waypoint. "
                                            "Zone moves may shrink this to keep the machine center inside the zone."},
        "cruise_speed": {"type": "number", "default": 0.5},
        "timeout_sec": {"type": "number", "default": 30.0},
    },
}


def _drive_yaw_offset(machine_id: str) -> float:
    """Per-machine drive yaw correction [rad]. env CAP_<ID>_DRIVE_YAW_OFFSET_RAD takes precedence; otherwise the profile.

    Default 0.0 = no correction. Nonzero only for machines whose Unity-prefab base_link heading is offset from the true forward axis (e.g. ic120).
    """
    if not machine_id:
        return 0.0
    import os
    env = os.environ.get(f"CAP_{machine_id.upper()}_DRIVE_YAW_OFFSET_RAD")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    try:
        from cap_bench.machine_profiles import profile_for
        return float(getattr(profile_for(machine_id), "drive_yaw_offset_rad", 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


def _read_pose(hal: JointCommandInterface) -> tuple[float, float, float, float]:
    """Return (x, y, yaw, speed), preferring the absolute world pose (RTK-GNSS equivalent).

    Since waypoints / zones are given in the world frame, the following control also uses the world pose.
    cmd_vel is in the body frame (forward speed / yaw rate) and thus frame-independent, so only the pose needs to be in world.
    Only when the world pose has not been received do we fall back to odom (spawn-relative).
    If a per-machine drive_yaw_offset_rad exists, apply it **only to the control yaw** (the fused world pose is left uncorrected).
    """
    import math
    offset = _drive_yaw_offset(str(getattr(hal, "_robot_id", "") or getattr(hal, "robot_id", "")))
    get_world = getattr(hal, "get_world_pose", None)
    if get_world is not None:
        wp = get_world()
        if wp is not None:
            q = wp["quat"]
            siny = 2.0 * (q[3] * q[2] + q[0] * q[1])
            cosy = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])
            yaw = math.atan2(siny, cosy)
            if offset:
                yaw = math.atan2(math.sin(yaw + offset), math.cos(yaw + offset))
            return float(wp["x"]), float(wp["y"]), yaw, float(wp["speed"])
    return hal.get_odometry()


def _parse_waypoints(params: dict) -> list[tuple[float, float]]:
    wp = params.get("waypoints")
    if isinstance(wp, str) and wp.strip():
        try:
            d = json.loads(wp)
            wp = d["waypoints"] if isinstance(d, dict) and "waypoints" in d else d
        except json.JSONDecodeError:
            wp = None
    if isinstance(wp, list) and wp:
        return [(float(p[0]), float(p[1])) for p in wp]
    return []


# Travel posture: raise the boom and curl the bucket in to stow it (at a height that does not catch on the ground). For excavators.
# Values are within the zx200 range of motion (boom -1.22..0.96 / arm 0.79..2.53 / bucket -0.61..2.37).
_TRAVEL_POSTURE: dict[str, float] = {
    JointName.BOOM.value: -0.8,    # raise the boom
    JointName.ARM.value: 2.0,      # pull the arm in
    JointName.BUCKET.value: 2.0,   # curl the bucket in to stow it
}


async def _raise_to_travel_posture(
    hal: JointCommandInterface, abort: asyncio.Event | None
) -> None:
    """Raise the arm to travel posture before driving (only excavators with arm joints; a no-op for carriers).

    Because if an excavator drives in its digging posture, the bucket drags/catches on the ground.
    Commands are sent via set_position (-> /<robot>/<joint>/cmd, the path Unity subscribes to) and we
    best-effort wait for settling (we proceed to drive even if it does not settle. Unity's joint tracking
    is slow, and waiting too long delays the start of driving).
    """
    try:
        available = set(hal.get_joint_names())
    except Exception:  # noqa: BLE001
        return
    targets = {j: v for j, v in _TRAVEL_POSTURE.items() if j in available}
    if not targets:
        return  # no arm (carrier) -> no travel posture needed
    logger.info("[move] to travel posture (arm raised): %s", targets)
    for joint, val in targets.items():
        hal.set_position(joint, val)
    for joint, val in targets.items():
        if abort is not None and abort.is_set():
            return
        await wait_until_joint_reached(hal, joint, val, tolerance_rad=0.3,
                                       timeout_sec=3.0, abort=abort)


# Stuck detection/recovery: detect when forward motion is commanded but no progress is made
# (e.g. wedged in PhysX) and back up + turn to break free. If less than _STUCK_MIN_M is traveled within the window, judge it as stuck.
_STUCK_WINDOW_S = 4.0      # time window over which to check progress [s]
_STUCK_MIN_M = 0.5         # distance traveled within the window while commanding forward below this -> stuck
_MAX_RECOVERIES = 4        # upper bound on recovery attempts (report failure if exceeded)
_RECOVERY_S = 2.5          # duration of one back-up + turn [s]

# Relaxed arrival: an excavator/carrier can work as long as it is inside the goal zone (radius ~3m),
# so rather than micro-jittering because the strict pure-pursuit tolerance (0.5m) cannot be closed
# over the last few tens of cm (cannot advance due to track catch), we treat it as arrived once it
# stays near the goal for a while. In the near-goal region, "no progress = not a catch but slow
# final-approach/settling", so stuck detection is also suppressed.
# **When goal_yaw is specified (a motion that precisely aligns the bed heading during cooperative loading), do not short-circuit.**
_ARRIVE_RADIUS_M = 1.5     # within this distance is the "effective arrival zone": suppress stuck detection and confirm arrival after settling
_ARRIVE_SETTLE_S = 3.0     # confirm arrival after staying in the arrival zone for this many seconds (mitigates a catch pure-pursuit cannot close)


async def _recover_from_stuck(
    hal: JointCommandInterface, abort: asyncio.Event | None, direction: float, rate_hz: float = 10.0
) -> None:
    """Back up while turning to break free from a wedge. direction (+/-1) alternates the turn direction."""
    loop = asyncio.get_event_loop()
    t_end = loop.time() + _RECOVERY_S
    while loop.time() < t_end:
        if abort is not None and abort.is_set():
            break
        hal.send_tracks_cmd_vel(-0.4, 0.6 * direction)   # back up + turn
        await asyncio.sleep(1.0 / rate_hz)
    hal.send_tracks_cmd_vel(0.0, 0.0)


async def execute_move(
    hal: JointCommandInterface, params: dict, *, abort: asyncio.Event | None = None
) -> SkillResult:
    x, y, yaw, _ = _read_pose(hal)
    path = _parse_waypoints(params)
    if not path:
        return SkillResult(
            status=SkillStatus.FAILED,
            detail="no waypoints provided; run plan_path and pass plan_id/waypoints before move",
        )

    # Raise the arm to travel posture before driving (excavators only; prevents the bucket dragging on the ground).
    await _raise_to_travel_posture(hal, abort)
    if abort is not None and abort.is_set():
        hal.send_tracks_cmd_vel(0.0, 0.0)
        return SkillResult(status=SkillStatus.CANCELLED, detail="move aborted")

    cruise = float(params.get("cruise_speed", 0.5))
    pp = PurePursuit(cruise_speed=cruise)
    # Ensure a minimum timeout proportional to path length. A fixed 30s is insufficient for long
    # paths, and at the effective speed (including turning losses) it would time out before arrival
    # -> causing crawl/retries (RCA). Conservatively estimate effective ~0.4x cruise and extend in proportion to distance.
    import math as _math
    path_len = sum(_math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                   for i in range(len(path) - 1)) if len(path) >= 2 else 0.0
    dist_timeout = path_len / max(0.1, cruise * 0.4) + 15.0
    timeout = max(float(params.get("timeout_sec", 30.0)), dist_timeout)
    goal_yaw = params.get("goal_yaw")
    goal_yaw = float(goal_yaw) if goal_yaw is not None else None
    arrive_radius = max(0.1, min(_ARRIVE_RADIUS_M, float(params.get("arrival_radius_m", _ARRIVE_RADIUS_M))))
    if goal_yaw is not None:
        pp.goal_tol_m = max(pp.goal_tol_m, arrive_radius)
    rate_hz = 10.0
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    logger.info("[move] start: %d waypoints, goal=%s, goal_yaw=%s, arrival_radius=%.2fm, timeout=%.0fs (path %.1fm)",
                len(path), path[-1], goal_yaw, arrive_radius, timeout, path_len)

    last_t, last_x, last_y = loop.time(), x, y    # snapshot for stuck detection
    stuck_count = 0
    near_goal_since: float | None = None          # the time the arrival zone was entered (for the settle judgment)
    while loop.time() < deadline:
        if abort is not None and abort.is_set():
            hal.send_tracks_cmd_vel(0.0, 0.0)
            return SkillResult(status=SkillStatus.CANCELLED, detail="move aborted")
        x, y, yaw, _ = _read_pose(hal)
        v, w, done = pp.step((x, y, yaw), path, goal_yaw=goal_yaw)
        hal.send_tracks_cmd_vel(v, w)
        if done:
            hal.send_tracks_cmd_vel(0.0, 0.0)
            logger.info("[move] reached goal (%.2f, %.2f)", x, y)
            return SkillResult(status=SkillStatus.SUCCEEDED, detail=f"arrived at ({x:.2f},{y:.2f})")
        now = loop.time()
        # Arrival-zone judgment: near the goal, (a) if goal_yaw is not needed, confirm arrival after settling; (b) suppress stuck detection
        # (prevents misjudging slow final-approach/settling as a wedge and pushing the machine off the goal with needless back-up turns).
        dist_goal = _math.hypot(x - path[-1][0], y - path[-1][1])
        near_goal = dist_goal <= arrive_radius
        if near_goal and goal_yaw is None:
            if near_goal_since is None:
                near_goal_since = now
            elif now - near_goal_since >= _ARRIVE_SETTLE_S:
                hal.send_tracks_cmd_vel(0.0, 0.0)
                logger.info("[move] arrived near goal (%.2f,%.2f), %.2fm to goal (confirmed after %.0fs settle)",
                            x, y, dist_goal, _ARRIVE_SETTLE_S)
                return SkillResult(status=SkillStatus.SUCCEEDED, detail=f"arrived near ({x:.2f},{y:.2f})")
        elif not near_goal:
            near_goal_since = None
        # Stuck detection: check progress once per window. If forward (v>0.1) is being commanded yet
        # less than _STUCK_MIN_M was traveled within the window, treat it as a wedge and recover by backing up + turning. Suppressed within the arrival zone.
        if now - last_t >= _STUCK_WINDOW_S:
            moved = _math.hypot(x - last_x, y - last_y)
            if not near_goal and v > 0.1 and moved < _STUCK_MIN_M:
                stuck_count += 1
                logger.warning("[move] stuck at (%.1f,%.1f): in %.1fs only %.2fm forward (commanded v=%.2f) — recovery %d/%d",
                               x, y, now - last_t, moved, v, stuck_count, _MAX_RECOVERIES)
                if stuck_count > _MAX_RECOVERIES:
                    hal.send_tracks_cmd_vel(0.0, 0.0)
                    return SkillResult(status=SkillStatus.TIMEOUT,
                                       detail=f"move stuck at ({x:.1f},{y:.1f}); recovery failed {_MAX_RECOVERIES} times (replanning required)")
                await _recover_from_stuck(hal, abort, 1.0 if stuck_count % 2 else -1.0, rate_hz)
                x, y, _, _ = _read_pose(hal)
            last_t, last_x, last_y = loop.time(), x, y     # update snapshot
        await asyncio.sleep(1.0 / rate_hz)

    hal.send_tracks_cmd_vel(0.0, 0.0)
    return SkillResult(status=SkillStatus.TIMEOUT, detail=f"move timeout after {timeout}s")


def make_move_skill() -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.MOVE,
        description="Move the machine body along a pangaea-planned waypoint route.",
        input_schema=MOVE_INPUT_SCHEMA,
        fn=execute_move,
    )
