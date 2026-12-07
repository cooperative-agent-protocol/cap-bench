"""construction.load skill — the hydraulic excavator loads the carrier truck (irvs-style rich primitive).

Motion: dig (scoop) → hold (lift) → swing (to the carrier's bearing) → release (open bucket) →
swing back. Joint commands are sent via **`hal.set_position` (→ `/<robot>/<joint>/cmd`)**. The
PhysX simulator JointPosController subscribes to `/<robot>/<short>/cmd` (e.g. zx200/boom/cmd) on the
prefab, so sending via `send_joint_setpoint` (→ `/setpoint`) lands on a topic with zero subscribers
and the arm freezes (this was the cause of loads being "treated as success without moving"; we use
the /cmd path, same as dump.py). swing/boom/arm/bucket all confirm tracking via
wait_until_joint_reached (best-effort). Note: the zx200 prefab's swing joint initially had its twist
axis Locked and would not move at all (every command was ineffective, always the spawn angle). This
was fixed on the physics simulator side to Limited+±180° like boom. Swinging takes a few seconds, so the
timeout is long.

Since the sim does not have physical soil transfer, the soil volume carried per cycle
`bucket_volume_m3` is recorded in the result as a **logical value**, and the actual payload addition
is done by the Site observing the skill's completion via `WorldModel.load_truck` (the dig⇄load⇄dump
soil volume is managed by WorldModel as the single source of truth).

params:
- swing_to_rad (default 1.2): swing target angle toward the carrier [rad].
- swing_back_rad (default 0.0): angle to return to the digging direction [rad].
- bucket_volume_m3 (default 1.0): soil volume per bucket (used by the Site for the load amount).
- dwell_sec (default 0.4): settling per phase.
"""

from __future__ import annotations

import asyncio
import logging
import math

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.types import JointName, SkillName

from ._utils import SkillResult, SkillStatus, wait_until_joint_reached
from .base import ScriptedSkill

logger = logging.getLogger(__name__)

_SWING = JointName.SWING.value
_BOOM, _ARM, _BUCKET = JointName.BOOM.value, JointName.ARM.value, JointName.BUCKET.value

# zx200 default range of motion [rad] (matches contract/machines/zx200.json)
_DEFAULT_LIMITS = {
    _BOOM: (-1.22, 0.96),
    _ARM: (0.79, 2.53),
    _BUCKET: (-0.61, 2.37),
}

# Phases from digging to holding the soil in the bucket (curl closed to hold)
_DIG_HOLD = [
    ("APPROACH", {_BOOM: -0.3, _ARM: 1.2, _BUCKET: 0.0}),
    ("PENETRATE", {_BOOM: 0.3, _ARM: 1.0, _BUCKET: 0.5}),
    ("SCOOP", {_ARM: 1.6, _BUCKET: 2.0}),    # scoop and close
    ("LIFT", {_BOOM: -0.8, _BUCKET: 2.0}),   # lift and hold
]
_BUCKET_OPEN = -0.5  # bucket-open angle at release (drops soil onto the bed)
_MAX_BUCKETS = 12    # max buckets per WorkOrder (safety cap; won't run away even if target/bucket is excessive)
# Tip target for carrying the bucket's **bowl** directly over the bed before release. Note: arm_fk's
# "tip" = bucket_end (the teeth), and under curl-hold (bucket=2.0) the **bowl's pivot (bucket joint)
# is ~1.3m farther and higher than the teeth**. Placing the teeth at the bed center puts the bowl
# beyond the far rim, and even with teeth height = rim+1m the bowl bottom barely clears the rim
# (found by measurement). → Placing the tip target at "_BED_TIP_SETBACK_M short of the bed center,
# at height _BED_RELEASE_AGL_M" puts the bowl mid-span of the bed and the bowl bottom at rim+~1.2m
# (chain calc: tip(4.2,3.8) → joint(5.5, 4.7), bowl bottom≈3.5m).
_BED_RELEASE_AGL_M = 3.8      # teeth height above ground [m]
_BED_TIP_SETBACK_M = 0.8      # how far to pull the teeth short of the bed center [m] (puts the bowl on the bed center)
_MIN_TIP_REACH_M = 3.4        # lower bound on teeth reach [m] (below this the IK is cramped / too close to the body)
_DEFAULT_BED_DIST_M = 5.0     # when bed_dist is unspecified (= default load distance 7.4 - bed offset 2.4)
# Fixed carry pose [rad] for the pre-swing LIFT. Swinging in the low, extended hold pose right after
# digging makes the bucket hit the carrier/bed (real-machine observation). Before swinging, raise the
# boom (= higher) and pull the arm in (= fold toward the body) to swing in a small, high arc, then
# extend and lower over-bed after swinging. IK targets tend to be cramped and infeasible, so command
# fixed joint angles directly (always feasible). Higher boom / more arm-in than over-bed
# (boom~-1.03, arm~1.76).
_LIFT_BOOM_RAD = -1.05   # boom near its upper limit (= lifts the bucket high)
_LIFT_ARM_RAD = 1.25     # arm pulled in (= folds the bucket toward the body; smaller than over-bed's 1.76)

LOAD_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "swing_to_rad": {"type": "number", "default": 1.2,
                         "description": "Swing angle toward the receiver truck [rad], open-loop."},
        "swing_back_rad": {"type": "number", "default": 0.0,
                           "description": "Swing angle back toward the digging direction [rad]."},
        "bed_dist_m": {"type": "number", "default": _DEFAULT_BED_DIST_M,
                       "description": "Horizontal reach from the loader to the receiver bed [m]. After swinging, "
                                      "the arm extends (IK) to this reach so the bucket is over the bed before release."},
        "bucket_volume_m3": {"type": "number", "default": 1.0,
                             "description": "Logical soil volume per bucket."},
        "target_volume_m3": {"type": "number", "default": 0.0,
                             "description": "Target loading volume [m3]. If >0, load multiple buckets up to that target "
                                            "in one task. If 0, load one bucket."},
        "dwell_sec": {"type": "number", "default": 0.4},
        "dig_reach": {"type": "number", "default": 6.0,
                      "description": "Forward horizontal reach to the dig point [m]. IK solves the arm pose."},
        "dig_depth": {"type": "number", "default": 3.5,
                      "description": "Dig depth below the nominal ground level [m]."},
    },
}


def _clamp(joint: str, val: float, limits: dict[str, tuple[float, float]]) -> float:
    lo, hi = limits.get(joint, (-1e9, 1e9))
    return max(lo, min(hi, val))


async def _one_scoop(
    hal: JointCommandInterface,
    params: dict,
    limits: dict[str, tuple[float, float]],
    dwell: float,
    observe: set[str],
    abort: asyncio.Event | None,
) -> SkillResult | None:
    """Motion for one bucket (dig → hold → swing to the carrier's bearing → release → swing back).

    Returns None on success, or a CANCELLED SkillResult on abort. Joint settling is best-effort (the
    Unity joints do not settle precisely; the soil transport is a logical payload so settling is
    unnecessary); only abort is honored.
    """
    # 1. Dig and hold — adaptive digging (IK-driven): generate the dig arc by IK from
    #    dig_reach/dig_depth, falling back to the fixed angles _DIG_HOLD if it doesn't solve (the arm
    #    follows the dig position/depth; shared with excavate).
    from .excavate import _ik_phases
    dig_phases = _ik_phases(float(params.get("dig_reach", 6.0)),
                            float(params.get("dig_depth", 3.5)), limits) or _DIG_HOLD
    for phase, targets in dig_phases:
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail=f"load aborted at {phase}")
        for joint, raw in targets.items():
            hal.set_position(joint, _clamp(joint, raw, limits))
        for joint, raw in targets.items():
            ok = await wait_until_joint_reached(
                hal, joint, _clamp(joint, raw, limits),
                tolerance_rad=0.3, timeout_sec=4.0, abort=abort,
            )
            if abort is not None and abort.is_set():
                return SkillResult(status=SkillStatus.CANCELLED, detail=f"aborted in {phase}")
            if not ok:
                logger.info("[load] %s: %s not settled (continuing best-effort)", phase, joint)
        await asyncio.sleep(dwell)

    # 1b. Pre-swing LIFT: swinging in the low, extended hold pose right after digging makes the
    #     bucket hit the carrier/bed (found by observing the real zx200: in the swing arc the bucket
    #     is low and outboard = it sweeps the bed position). Raise the boom and pull the arm in
    #     (= fold the bucket high and toward the body) to swing in a small, high arc, then lower
    #     over-bed after swinging. IK targets tend to be cramped and infeasible, so command fixed
    #     joint angles directly (always feasible, never falls back).
    _lift_targets = ((_BOOM, _LIFT_BOOM_RAD), (_ARM, _LIFT_ARM_RAD), (_BUCKET, 2.0))
    for _j, _raw in _lift_targets:
        hal.set_position(_j, _clamp(_j, _raw, limits))
    for _j, _raw in _lift_targets:
        await wait_until_joint_reached(hal, _j, _clamp(_j, _raw, limits),
                                       tolerance_rad=0.3, timeout_sec=4.0, abort=abort)
    logger.info("[load] pre-swing lift: boom=%.2f arm=%.2f bucket=2.0 (high carry, clear bed during swing)",
                _clamp(_BOOM, _LIFT_BOOM_RAD, limits), _clamp(_ARM, _LIFT_ARM_RAD, limits))
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted before swing")
    await asyncio.sleep(dwell)

    # 2. Swing to the carrier's bearing. swing is also JointPosController-driven (the zx200 prefab's
    #    swing joint is now unlocked), so wait for it to reach like boom etc. (best-effort: a 90°
    #    swing takes a few seconds, so the timeout is long).
    if _SWING in observe:
        swing_to = float(params.get("swing_to_rad", 1.2))
        hal.set_position(_SWING, swing_to)
        ok = await wait_until_joint_reached(hal, _SWING, swing_to,
                                            tolerance_rad=0.15, timeout_sec=12.0, abort=abort)
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted during swing")
        if not ok:
            logger.info("[load] swing not settled (continuing best-effort)")
    await asyncio.sleep(max(dwell, 1.0))

    # 2b. Carry the bucket directly over the bed: the swing bearing is correct, so extend the arm to
    #     bed_dist via IK (keeping the bucket curl-held) and place the tip at the clearance height
    #     above the bed top. Without this, the fixed LIFT pose has insufficient reach and drops short
    #     of the bed (immature motion). If IK does not solve, fall back to the previous LIFT hold.
    from .excavate import _Z_GROUND, solve_boom_arm
    bed_dist = float(params.get("bed_dist_m", _DEFAULT_BED_DIST_M))
    lim3 = (limits.get(_BOOM, (-1.22, 0.96)), limits.get(_ARM, (0.79, 2.53)), limits.get(_BUCKET, (-0.61, 2.37)))
    over_bed = solve_boom_arm(max(_MIN_TIP_REACH_M, bed_dist - _BED_TIP_SETBACK_M),
                              _Z_GROUND + _BED_RELEASE_AGL_M, _clamp(_BUCKET, 2.0, limits),
                              limits=lim3, seed=(-1.0, 1.3))
    if over_bed is not None:
        boom_b, arm_b = over_bed
        hal.set_position(_BOOM, _clamp(_BOOM, boom_b, limits))
        hal.set_position(_ARM, _clamp(_ARM, arm_b, limits))
        for joint, raw in ((_BOOM, boom_b), (_ARM, arm_b)):
            await wait_until_joint_reached(hal, joint, _clamp(joint, raw, limits),
                                           tolerance_rad=0.3, timeout_sec=4.0, abort=abort)
        logger.info("[load] reached over bed: bed_dist=%.1fm boom=%.2f arm=%.2f", bed_dist, boom_b, arm_b)
    else:
        logger.info("[load] over-bed IK not solved (bed_dist=%.1f) — releasing in LIFT hold", bed_dist)
    await asyncio.sleep(dwell)

    # 2c. over-bed check (deterministic verify-before-release): compute the world XY of the **bowl
    #     (bucket joint)** from the machine's own world pose + measured swing/boom/arm + FK, and
    #     verify the bearing offset against the bed center (bed_center_x/y) the site derived from the
    #     actual stop pose. If it exceeds the threshold, trim-correct swing once and recheck. Just
    #     before the (irreversible) release, cross-check using world-model-derived geometry — the same
    #     shape as a route feasibility gate. The verifier itself is best-effort: no exception stops the
    #     release proper (isolated by try/except).
    try:
        bx_raw, by_raw = params.get("bed_center_x"), params.get("bed_center_y")
        pose_fn = getattr(hal, "get_world_pose", None)
        wp = pose_fn() if (bx_raw is not None and by_raw is not None
                           and over_bed is not None and pose_fn is not None) else None
        if wp is not None:
            from ._kinematics import arm_chain_points
            bx, by = float(bx_raw), float(by_raw)

            def _bowl_err() -> tuple[float, float]:
                """Returns (bearing offset rad, lateral offset m). Lateral = tangential distance from the bowl to the bed center."""
                mx, my, myaw = float(wp["x"]), float(wp["y"]), float(wp["yaw"])
                sw = hal.get_position(_SWING)
                bowl_x, _ = arm_chain_points(hal.get_position(_BOOM), hal.get_position(_ARM), 2.0)[2]
                head = myaw + sw
                wx = mx + bowl_x * math.cos(head)
                wy = my + bowl_x * math.sin(head)
                d = math.atan2(by - my, bx - mx) - math.atan2(wy - my, wx - mx)
                d = math.atan2(math.sin(d), math.cos(d))
                return d, abs(d) * max(bowl_x, 1e-6)

            d_psi, lat = _bowl_err()
            # Instrumentation: keep all intermediate values to isolate protocol bugs (machine pose/yaw, measured swing, bowl world coords, bed center)
            _sw = hal.get_position(_SWING)
            _bowl_x, _ = arm_chain_points(hal.get_position(_BOOM), hal.get_position(_ARM), 2.0)[2]
            logger.info("[load] over-bed dbg: m=(%.2f,%.2f yaw=%.3f) swing_fb=%.3f bowl_reach=%.2f "
                        "bowl_world=(%.2f,%.2f) bed=(%.2f,%.2f) d_psi=%+.3f",
                        float(wp["x"]), float(wp["y"]), float(wp["yaw"]), _sw, _bowl_x,
                        float(wp["x"]) + _bowl_x * math.cos(float(wp["yaw"]) + _sw),
                        float(wp["y"]) + _bowl_x * math.sin(float(wp["yaw"]) + _sw),
                        bx, by, d_psi)
            if abs(d_psi) > 0.04 and _SWING in observe:  # if lateral offset exceeds ~0.2m, trim once
                trim_to = hal.get_position(_SWING) + d_psi
                logger.info("[load] over-bed check: lateral=%.2fm — swing trim %+.3frad", lat, d_psi)
                hal.set_position(_SWING, trim_to)
                await wait_until_joint_reached(hal, _SWING, trim_to,
                                               tolerance_rad=0.08, timeout_sec=8.0, abort=abort)
                d_psi, lat = _bowl_err()
            logger.info("[load] over-bed check: lateral=%.2fm (%s)", lat,
                        "PASS" if lat <= 0.6 else "RESIDUAL — best-effort release")
    except Exception:  # noqa: BLE001 - verification is auxiliary; on failure the release continues
        logger.warning("[load] over-bed check failed (best-effort skip)", exc_info=True)

    # 3. Release (open the bucket and drop the soil onto the bed)
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="load aborted before release")
    hal.set_position(_BUCKET, _clamp(_BUCKET, _BUCKET_OPEN, limits))
    await wait_until_joint_reached(
        hal, _BUCKET, _clamp(_BUCKET, _BUCKET_OPEN, limits),
        tolerance_rad=0.3, timeout_sec=6.0, abort=abort,
    )
    await asyncio.sleep(dwell)

    # 4. Swing back to the digging direction (best-effort, short wait, since the next scoop's dig covers the reach)
    if _SWING in observe:
        swing_back = float(params.get("swing_back_rad", 0.0))
        hal.set_position(_SWING, swing_back)
        await wait_until_joint_reached(hal, _SWING, swing_back,
                                       tolerance_rad=0.15, timeout_sec=12.0, abort=abort)
    await asyncio.sleep(dwell)
    return None


async def execute_load(
    hal: JointCommandInterface,
    params: dict,
    *,
    joint_limits: dict[str, tuple[float, float]] | None = None,
    abort: asyncio.Event | None = None,
) -> SkillResult:
    """Fill the carrier truck (mirrors a real operator loading bucket after bucket, watching the bed, until full).

    If target_volume_m3 > 0, load bucket_volume_m3 per scoop, ceil(target/bucket) times (up to
    _MAX_BUCKETS), filling it in one load WorkOrder. If 0, load just one bucket.
    Division of roles: "fill it up" = Site (strategy), "how many buckets and how to load" = machine
    (tactics), matching how humans work on site.
    """
    limits = joint_limits or _DEFAULT_LIMITS
    dwell = float(params.get("dwell_sec", 0.4))
    bucket = float(params.get("bucket_volume_m3", 1.0))
    target = float(params.get("target_volume_m3", 0.0))
    observe = set(hal.get_joint_names())
    if not ({_BOOM, _ARM, _BUCKET} & observe):
        return SkillResult(status=SkillStatus.FAILED,
                           detail=f"load joints not on HAL (joints={sorted(observe)})")

    n_scoops = max(1, min(_MAX_BUCKETS, math.ceil(target / max(bucket, 1e-3)))) if target > 0 else 1
    loaded = 0.0
    for i in range(n_scoops):
        st = await _one_scoop(hal, params, limits, dwell, observe, abort)
        if st is not None:
            return st  # CANCELLED (best-effort abort)
        loaded += bucket
        logger.info("[load] bucket %d/%d done (cumulative %.2f m3)", i + 1, n_scoops, loaded)

    logger.info("[load] loaded ~%.2f m3 (%d buckets, target=%.2f)", loaded, n_scoops, target)
    return SkillResult(status=SkillStatus.SUCCEEDED,
                       detail=f"loaded {loaded:.2f} m3 ({n_scoops} buckets)")


def make_load_skill(joint_limits: dict[str, tuple[float, float]] | None = None) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.LOAD,
        description="Load the receiver truck with the excavator. If target_volume_m3 is provided, load multiple "
                    "buckets to reach the target in one call; repeated calls are unnecessary.",
        input_schema=LOAD_INPUT_SCHEMA,
        fn=execute_load,
        bound={"joint_limits": joint_limits} if joint_limits else {},
    )
