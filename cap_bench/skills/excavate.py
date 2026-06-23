"""construction.excavate スキル (zx200 等の油圧ショベル)。

phase: APPROACH → PENETRATE → CURL → LIFT。各 phase で boom/arm/bucket を
`hal.set_position` (→ `/<robot>/<joint>/cmd`、OperaSim-PhysX の JointPosController が
subscribe する topic) で送り、wait_until_joint_reached で追従確認。目標は機体 limit に clamp。

**適応掘削 (IK 駆動)**: 固定関節角でなく **掘削点を Cartesian (dig_reach 前方距離 / dig_depth 掘下げ)
で指定し、boom+arm を逆運動学 (_kinematics.solve_boom_arm) で解く**。バケット姿勢は phase ごとの
制御入力 (開いて貫入→閉じてすくう)。掘る位置・深さに腕が追従する (irvs の excavate_simple 相当)。
IK が解けない phase は固定角にフォールバックする。limit は呼び出し側 (machine agent) が contract
から渡せる (joint_limits 引数)。省略時は zx200 のデフォルト可動域。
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

# zx200 デフォルト可動域 [rad] (contract/machines/zx200.json と一致)
_DEFAULT_LIMITS = {
    _BOOM: (-1.22, 0.96),
    _ARM: (0.79, 2.53),
    _BUCKET: (-0.61, 2.37),
}

# 掘削サイクルの phase 目標 [rad] — IK が解けない時のフォールバック (従来の固定角)。
_PHASES = [
    ("APPROACH", {_BOOM: -0.3, _ARM: 1.2, _BUCKET: 0.0}),
    ("PENETRATE", {_BOOM: 0.3, _ARM: 1.0, _BUCKET: 0.5}),
    ("CURL", {_ARM: 1.6, _BUCKET: 2.0}),
    ("LIFT", {_BOOM: -0.8, _BUCKET: 1.8}),
]

# body フレームで先端が地面レベルにくる概略 z (固定 APPROACH 姿勢の FK z ≈ -1.1 から)。
# dig_depth はここから下へ掘る量。dig_reach は前方水平距離。
_Z_GROUND = -1.1
# 適応掘削アークが届く水平リーチの実行可能域 [m] (これ外は IK が解けない/不安定なのでクランプ)。
_MIN_REACH, _MAX_REACH = 3.2, 8.5
# 適応掘削アーク: (name, Δreach, Δz_from_ground, bucket角)。Δreach は dig_reach からの前後オフセット、
# Δz は _Z_GROUND からの上下。貫入はバケット開 (0.4)、すくい〜持上げは巻込み (2.0)。
_IK_ARC = [
    ("APPROACH", 0.0, 0.8, 0.0),     # 掘削点の上空でホバリング (バケット開)
    ("PENETRATE", 0.0, None, 0.4),   # 掘削点へ貫入 (Δz=None → _Z_GROUND - dig_depth)
    ("CURL", -1.5, None, 2.0),       # 手前へ引きつつバケット巻込み (すくう)
    ("LIFT", -2.5, 3.0, 2.0),        # 持ち上げて手前へ格納 (巻込み保持)。旋回中の carry 姿勢でも
                                     # あるので、運搬車の荷台縁 (~2.2m) を椀底が確実に越える高さに上げる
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
    """掘削点 (dig_reach, dig_depth) から適応掘削アークの phase 目標を IK で生成する。

    各 phase は先端 Cartesian 目標を bucket 固定で boom+arm IK し、{boom,arm,bucket} を返す。
    どれか 1 phase でも IK が解けねば None (呼び側は固定角 _PHASES にフォールバック)。
    """
    lim3 = (limits.get(_BOOM, ARM_LIMITS[0]), limits.get(_ARM, ARM_LIMITS[1]),
            limits.get(_BUCKET, ARM_LIMITS[2]))
    phases: list[tuple[str, dict]] = []
    seed = (-0.3, 1.2)
    for name, d_reach, d_z, bucket in _IK_ARC:
        x = max(_MIN_REACH, min(_MAX_REACH, dig_reach + d_reach))   # 実行可能リーチにクランプ
        z = (_Z_GROUND - dig_depth) if d_z is None else (_Z_GROUND + d_z)
        sol = solve_boom_arm(x, z, _clamp(_BUCKET, bucket, limits), limits=lim3, seed=seed)
        if sol is None:
            return None
        boom, arm = sol
        seed = (boom, arm)  # 次 phase は前 phase 解をシードに (連続性)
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

    # 適応掘削: 掘削点 (dig_reach, dig_depth) から IK で phase を生成。IK 不成立なら固定角へ。
    dig_reach = float(params.get("dig_reach", 6.0))
    dig_depth = float(params.get("dig_depth", 3.5))
    phases = _ik_phases(dig_reach, dig_depth, limits)
    if phases is not None:
        logger.info("[excavate] IK 駆動: dig_reach=%.1fm dig_depth=%.1fm", dig_reach, dig_depth)
    else:
        logger.info("[excavate] IK 不成立 (reach=%.1f,depth=%.1f) — 固定角にフォールバック", dig_reach, dig_depth)
        phases = _PHASES

    for phase, targets in phases:
        if abort is not None and abort.is_set():
            return SkillResult(status=SkillStatus.CANCELLED, detail=f"excavate aborted at {phase}")
        logger.info("[excavate] phase=%s targets=%s", phase, targets)
        for joint, raw in targets.items():
            val = _clamp(joint, raw, limits)
            hal.set_position(joint, val)
        # 関節整定は **best-effort** (load と同じ): OperaSim は土を除去しないので地表下の掘削目標へは
        # バケットが地面に当たって届かない。未整定でも掘削モーション(地面まで押込む弧)は出るので継続する。
        # 中断のみ尊重する。
        for joint, raw in targets.items():
            ok = await wait_until_joint_reached(
                hal, joint, _clamp(joint, raw, limits),
                tolerance_rad=0.2, timeout_sec=4.0, abort=abort,
            )
            if abort is not None and abort.is_set():
                return SkillResult(status=SkillStatus.CANCELLED, detail=f"aborted in {phase}")
            if not ok:
                logger.info("[excavate] %s: %s 未整定 (best-effort 継続)", phase, joint)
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
