"""Reference implementation of the CAP construction.dump skill.

For mst110cr: tilt `vessel_pin_joint` to `tilt_target_rad`, dwell, then return.
For zx200: tilt `bucket_joint` in the curl-out direction and return.

WorkOrder's `parameters` is `map<string, string>` per the CAP spec.
Keys this implementation reads:
- `tilt_target_rad` (float, optional): target tilt angle (rad).
  If unspecified, use a default depending on the HAL type (joint name).
- `dwell_sec` (float, optional): time to hold still while tilted. Default 1.0 s.
- `volume_m3` (float, optional): dumped volume (currently unused; planned to be tied into
  world_model in Phase 2).
"""

from __future__ import annotations

import asyncio
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.skills._utils import SkillResult, SkillStatus, wait_until_joint_reached
from cap_bench.types import JointName

logger = logging.getLogger(__name__)

# Vessel joint name on the Unity PhysX simulator side (the URDF / MuJoCo side uses vessel_pin_joint).
# The SSoT for canonical↔alias is contract/machines/*.json, but the dump skill keeps a minimal
# alias here so it can be used standalone.
_UNITY_DUMP_JOINT = "dump_joint"

# Default tilt target per machine type
_DEFAULT_TILT_RAD = {
    JointName.VESSEL_PIN.value: -1.0,   # mst110cr bed vessel
    JointName.BUCKET.value: -1.2,        # zx200 bucket (curl out)
}

# Joint-name aliases across sims. Absorbs cases where the same machine and same concept have
# different names across implementations.
# (When polling joint_states, reaching the target on any one of them counts as OK.)
_JOINT_NAME_ALIASES: dict[str, list[str]] = {
    JointName.VESSEL_PIN.value: [JointName.VESSEL_PIN.value, _UNITY_DUMP_JOINT],
}


def _truthy(raw: object, *, default: bool = True) -> bool:
    if raw is None:
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off", "")


async def execute_dump(
    hal: JointCommandInterface,
    *,
    joint_name: str,
    parameters: dict[str, str] | None = None,
) -> SkillResult:
    """Execute the dump skill.

    Args:
        hal: machine HAL (JointCommandInterface implementation)
        joint_name: joint to control ("vessel_pin_joint" or "bucket_joint")
        parameters: WorkOrder.parameters (string->string)

    Returns:
        SkillResult(SUCCEEDED) means the dump completed. FAILED is a HAL/joint error,
        TIMEOUT means the joint did not track to the target angle.
    """
    parameters = parameters or {}
    tilt_target_rad = float(parameters.get("tilt_target_rad", _DEFAULT_TILT_RAD.get(joint_name, -1.0)))
    dwell_sec = float(parameters.get("dwell_sec", 1.0))
    feedback_required = _truthy(parameters.get("feedback_required"), default=True)

    # Resolve joint-name aliases (e.g. vessel_pin_joint is dump_joint in Unity)
    observe_joints = _JOINT_NAME_ALIASES.get(joint_name, [joint_name])
    available = set(hal.get_joint_names())
    if feedback_required and not any(j in available for j in observe_joints):
        return SkillResult(
            status=SkillStatus.FAILED,
            detail=(
                f"none of {observe_joints} registered on HAL "
                f"(joints={hal.get_joint_names()})"
            ),
        )

    logger.info(
        "[dump] start: joint=%s target=%.2f rad dwell=%.1fs",
        joint_name, tilt_target_rad, dwell_sec,
    )

    # vessel_pin_joint is delegated to the HAL's send_dump_cmd. Because /<robot>/dump/cmd and
    # /<robot>/vessel/cmd are mixed across Unity prefabs, the ROS2 HAL publishes to the needed
    # alias topics simultaneously to absorb the difference.
    def _send_tilt(value: float) -> None:
        if joint_name == "vessel_pin_joint" and hasattr(hal, "send_dump_cmd"):
            hal.send_dump_cmd(value)  # OPERA-compatible alias
        else:
            hal.set_position(joint_name, value)

    # 1. Tilt
    _send_tilt(tilt_target_rad)
    if feedback_required:
        if not await wait_until_joint_reached(
            hal, observe_joints, tilt_target_rad, timeout_sec=8.0,
        ):
            return SkillResult(
                status=SkillStatus.TIMEOUT,
                detail=(
                    f"failed to reach tilt target {tilt_target_rad} rad on "
                    f"{observe_joints}"
                ),
            )
    else:
        logger.info("[dump] joint feedback disabled; treating command publish as open-loop actuation")

    # 2. dwell (dumping time)
    logger.info("[dump] dwell %.1fs", dwell_sec)
    await asyncio.sleep(dwell_sec)

    # 3. Return to the original pose (0.0 rad = horizontal)
    _send_tilt(0.0)
    if feedback_required:
        if not await wait_until_joint_reached(
            hal, observe_joints, 0.0, timeout_sec=8.0,
        ):
            return SkillResult(
                status=SkillStatus.TIMEOUT,
                detail=f"failed to return {observe_joints} to 0 rad",
            )
    else:
        await asyncio.sleep(0.2)

    logger.info("[dump] success")
    suffix = "" if feedback_required else " (open-loop; no joint feedback)"
    return SkillResult(status=SkillStatus.SUCCEEDED, detail=f"vessel/bucket tilted and restored{suffix}")
