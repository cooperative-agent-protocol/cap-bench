"""Common skill utilities (completion checks, result types)."""

from __future__ import annotations

import asyncio
import enum
import logging
import math
from dataclasses import dataclass

from cap_sdk.hardware_interface import JointCommandInterface, MobilityInterface

logger = logging.getLogger(__name__)


class SkillStatus(enum.Enum):
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class SkillResult:
    status: SkillStatus
    detail: str = ""


async def wait_until_joint_reached(
    hal: JointCommandInterface,
    joint_name: str | list[str],
    target_rad: float,
    *,
    tolerance_rad: float = 0.05,
    timeout_sec: float = 10.0,
    poll_hz: float = 20.0,
    abort: asyncio.Event | None = None,
) -> bool:
    """Asynchronously wait until the joint reaches the neighborhood of target_rad.

    Passing a list as joint_name makes it act as a "cross-sim joint-name alias", treating
    success as any one of them reaching the target.
    (e.g. used for the mst110cr vessel, whose joint name differs: "vessel_pin_joint" in
     the URDF / MuJoCo simulator vs. "dump_joint" in the Unity PhysX simulator)

    Returns False immediately if abort (asyncio.Event) is set (interruption from the safety layer).

    Returns:
        True if reached, False on timeout/abort.
    """
    candidates = [joint_name] if isinstance(joint_name, str) else list(joint_name)
    deadline = asyncio.get_event_loop().time() + timeout_sec
    interval = 1.0 / poll_hz
    while asyncio.get_event_loop().time() < deadline:
        if abort is not None and abort.is_set():
            logger.info("[skill] wait_until_joint_reached aborted")
            return False
        for name in candidates:
            current = hal.get_position(name)
            if abs(current - target_rad) <= tolerance_rad:
                logger.debug("[skill] %s reached %.3f (target=%.3f)", name, current, target_rad)
                return True
        await asyncio.sleep(interval)
    last_vals = {name: hal.get_position(name) for name in candidates}
    logger.warning(
        "[skill] timeout: joints=%s target=%.3f last=%s tol=%.3f",
        candidates, target_rad, last_vals, tolerance_rad,
    )
    return False


async def wait_until_pose_near(
    hal: MobilityInterface,
    target_x: float,
    target_y: float,
    *,
    tolerance_m: float = 0.3,
    timeout_sec: float = 60.0,
    poll_hz: float = 10.0,
    abort: asyncio.Event | None = None,
) -> bool:
    """Asynchronously wait until the body reaches the neighborhood of (target_x, target_y).

    Returns False immediately if abort (asyncio.Event) is set.
    """
    deadline = asyncio.get_event_loop().time() + timeout_sec
    interval = 1.0 / poll_hz
    while asyncio.get_event_loop().time() < deadline:
        if abort is not None and abort.is_set():
            return False
        x, y, _, _ = hal.get_odometry()
        if math.hypot(x - target_x, y - target_y) <= tolerance_m:
            return True
        await asyncio.sleep(interval)
    return False
