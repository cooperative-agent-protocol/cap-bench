"""construction.excavate skill (hydraulic excavators such as the zx200).

phase: APPROACH -> PENETRATE -> CURL -> LIFT. In each phase, send boom/arm/bucket via
`hal.set_position` (-> `/<robot>/<joint>/cmd`, the topic the PhysX simulator's JointPosController
subscribes to), and confirm tracking with wait_until_joint_reached. Targets are clamped to the machine limits.

**Adaptive excavation (IK-driven)**: instead of fixed joint angles, **specify the dig point in Cartesian
(dig_reach forward distance / dig_depth dig-down) and solve boom+arm via inverse kinematics
(_kinematics.solve_boom_arm)**. The bucket pose is the per-phase control input (open to penetrate -> close to scoop).
The arm follows the dig position/depth (equivalent to irvs's excavate_simple).
Phases where IK cannot be solved fall back to fixed angles. The limits can be passed by the caller (machine agent)
from the contract (joint_limits argument). When omitted, the zx200 default range of motion is used.
"""

from __future__ import annotations

import asyncio
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.types import JointName, SkillName

from ._kinematics import ARM_LIMITS, solve_boom_arm
from ._utils import SkillResult, SkillStatus, wait_until_joint_reached
from .base import ScriptedSkill

logger = logging.getLogger(__name__)

_BOOM, _ARM, _BUCKET = JointName.BOOM.value, JointName.ARM.value, JointName.BUCKET.value

# zx200 default range of motion [rad] (matches contract/machines/zx200.json)
_DEFAULT_LIMITS = {
    _BOOM: (-1.22, 0.96),
    _ARM: (0.79, 2.53),
    _BUCKET: (-0.61, 2.37),
}

# Phase targets of the excavation cycle [rad] — fallback when IK cannot be solved (the legacy fixed angles).
_PHASES = [
    ("APPROACH", {_BOOM: -0.3, _ARM: 1.2, _BUCKET: 0.0}),
    ("PENETRATE", {_BOOM: 0.3, _ARM: 1.0, _BUCKET: 0.5}),
    ("CURL", {_ARM: 1.6, _BUCKET: 2.0}),
    ("LIFT", {_BOOM: -0.8, _BUCKET: 1.8}),
]

# Approximate z at which the tip is at ground level in the body frame (from the fixed APPROACH pose's FK z ≈ -1.1).
# dig_depth is the amount dug downward from here. dig_reach is the forward horizontal distance.
_Z_GROUND = -1.1
# Feasible range of horizontal reach the adaptive excavation arc can reach [m] (outside this, IK is unsolvable/unstable, so clamp).
_MIN_REACH, _MAX_REACH = 3.2, 8.5
# Adaptive excavation arc: (name, Δreach, Δz_from_ground, bucket angle). Δreach is the fore/aft offset from dig_reach,
# Δz is the up/down from _Z_GROUND. Penetration opens the bucket (0.4); scoop~lift curls it in (2.0).
_IK_ARC = [
    ("APPROACH", 0.0, 0.8, 0.0),     # hover above the dig point (bucket open)
    ("PENETRATE", 0.0, None, 0.4),   # penetrate into the dig point (Δz=None -> _Z_GROUND - dig_depth)
    ("CURL", -1.5, None, 2.0),       # pull toward and curl the bucket in (scoop)
    ("LIFT", -2.5, 3.0, 2.0),        # lift and stow toward the body (hold the curl). Since this is also the carry pose
                                     # during slewing, raise it to a height where the bowl bottom reliably clears the carrier's vessel edge (~2.2m)
]

EXCAVATE_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "dwell_sec": {"type": "number", "default": 0.3, "description": "Settle time after each phase."},
        "dig_reach": {"type": "number", "default": 6.0,
                      "description": "Forward horizontal reach to the dig point [m] in the body frame. IK solves the arm pose."},
        "dig_depth": {"type": "number", "default": 3.5,
                      "description": "Dig depth below the nominal ground level [m]. Larger values penetrate deeper."},
        "volume_m3": {"type": "number", "description": "Target excavation volume for reporting/accounting."},
    },
}


def _clamp(joint: str, val: float, limits: dict[str, tuple[float, float]]) -> float:
    lo, hi = limits.get(joint, (-1e9, 1e9))
    return max(lo, min(hi, val))


def _ik_phases(dig_reach: float, dig_depth: float,
               limits: dict[str, tuple[float, float]]) -> list[tuple[str, dict]] | None:
    """Generate the adaptive excavation arc's phase targets via IK from the dig point (dig_reach, dig_depth).

    Each phase solves boom+arm IK for the tip's Cartesian target with the bucket fixed, and returns {boom,arm,bucket}.
    If IK cannot be solved for even a single phase, return None (the caller falls back to the fixed angles _PHASES).
    """
    lim3 = (limits.get(_BOOM, ARM_LIMITS[0]), limits.get(_ARM, ARM_LIMITS[1]),
            limits.get(_BUCKET, ARM_LIMITS[2]))
    phases: list[tuple[str, dict]] = []
    seed = (-0.3, 1.2)
    for name, d_reach, d_z, bucket in _IK_ARC:
        x = max(_MIN_REACH, min(_MAX_REACH, dig_reach + d_reach))   # clamp to the feasible reach
        z = (_Z_GROUND - dig_depth) if d_z is None else (_Z_GROUND + d_z)
        sol = solve_boom_arm(x, z, _clamp(_BUCKET, bucket, limits), limits=lim3, seed=seed)
        if sol is None:
            return None
        boom, arm = sol
        seed = (boom, arm)  # seed the next phase with the previous phase's solution (continuity)
        phases.append((name, {_BOOM: boom, _ARM: arm, _BUCKET: _clamp(_BUCKET, bucket, limits)}))
    return phases


async def execute_excavate(
    hal: JointCommandInterface,
    params: dict,
    *,
    joint_limits: dict[str, tuple[float, float]] | None = None,
    abort: asyncio.Event | None = None,
) -> SkillResult:
    limits = joint_limits or _DEFAULT_LIMITS
    dwell = float(params.get("dwell_sec", 0.3))
    observe = set(hal.get_joint_names())
    if not ({_BOOM, _ARM, _BUCKET} & observe):
        return SkillResult(status=SkillStatus.FAILED,
                           detail=f"excavate joints not on HAL (joints={sorted(observe)})")

    # Adaptive excavation: generate phases via IK from the dig point (dig_reach, dig_depth). If IK is unsolvable, use fixed angles.
    dig_reach = float(params.get("dig_reach", 6.0))
    dig_depth = float(params.get("dig_depth", 3.5))
    phases = _ik_phases(dig_reach, dig_depth, limits)
    if phases is not None:
        logger.info("[excavate] IK-driven: dig_reach=%.1fm dig_depth=%.1fm", dig_reach, dig_depth)
    else:
        logger.info("[excavate] IK unsolvable (reach=%.1f,depth=%.1f) — falling back to fixed angles", dig_reach, dig_depth)
        phases = _PHASES

    for phase, targets in phases:
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail=f"excavate aborted at {phase}")
        logger.info("[excavate] phase=%s targets=%s", phase, targets)
        for joint, raw in targets.items():
            val = _clamp(joint, raw, limits)
            hal.set_position(joint, val)
        # Joint settling is **best-effort** (same as load): the physics simulator does not remove soil, so for dig targets below the
        # surface the bucket hits the ground and cannot reach them. The excavation motion (the arc that pushes down to the
        # ground) still occurs even if unsettled, so continue. Only respect abort.
        for joint, raw in targets.items():
            ok = await wait_until_joint_reached(
                hal, joint, _clamp(joint, raw, limits),
                tolerance_rad=0.2, timeout_sec=4.0, abort=abort,
            )
            if abort is not None and abort.is_set():
                return SkillResult(status=SkillStatus.CANCELLED, detail=f"aborted in {phase}")
            if not ok:
                logger.info("[excavate] %s: %s not settled (best-effort continue)", phase, joint)
        await asyncio.sleep(dwell)

    logger.info("[excavate] success")
    return SkillResult(status=SkillStatus.SUCCEEDED, detail="excavation cycle complete")


def make_excavate_skill(joint_limits: dict[str, tuple[float, float]] | None = None) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.EXCAVATE,
        description="Run one excavator digging cycle with boom/arm/bucket: approach, penetrate, curl, lift.",
        input_schema=EXCAVATE_INPUT_SCHEMA,
        fn=execute_excavate,
        bound={"joint_limits": joint_limits} if joint_limits else {},
    )
