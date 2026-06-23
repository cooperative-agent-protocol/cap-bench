"""CAP construction.dump スキルの operasim 実装。

mst110cr の場合: `vessel_pin_joint` を `tilt_target_rad` まで傾けて待機 → 戻す。
zx200 の場合: `bucket_joint` を curl-out 方向に傾けて戻す。

WorkOrder の `parameters` は CAP 仕様で `map<string, string>`。
本実装が見るキー:
- `tilt_target_rad` (float, optional): 傾ける目標角度 (rad)。
  未指定なら HAL 種別 (joint 名) に応じてデフォルト値を使う。
- `dwell_sec` (float, optional): 傾けたまま静止する時間。デフォルト 1.0 秒。
- `volume_m3` (float, optional): 排出量 (現状未使用、Phase 2 で world_model 連動予定)。
"""

from __future__ import annotations

import asyncio
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.skills._utils import SkillResult, SkillStatus, wait_until_joint_reached
from cap_bench.types import JointName

logger = logging.getLogger(__name__)

# Unity OperaSim-PhysX 側のベッセル関節名 (pangaea/operasim は vessel_pin_joint)。
# canonical↔alias の SSoT は contract/machines/*.json だが、dump skill は単体でも使える
# よう最小限の alias をここに持つ。
_UNITY_DUMP_JOINT = "dump_joint"

# 機種ごとのデフォルト傾斜目標
_DEFAULT_TILT_RAD = {
    JointName.VESSEL_PIN.value: -1.0,   # mst110cr 荷台ベッセル
    JointName.BUCKET.value: -1.2,        # zx200 バケット (curl out)
}

# シム間の関節名 alias。同じ機体・同じ概念だが実装で名前が異なるケースを吸収する。
# (joint_states を polling する際にどれか一つが目標値に到達すれば OK とする)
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
    """dump スキルを実行する。

    Args:
        hal: 機体 HAL (JointCommandInterface 実装)
        joint_name: 制御する関節名 ("vessel_pin_joint" or "bucket_joint")
        parameters: WorkOrder.parameters (string→string)

    Returns:
        SkillResult(SUCCEEDED) なら排土完了。FAILED なら HAL/関節エラー、
        TIMEOUT なら関節が目標角に追従しなかった。
    """
    parameters = parameters or {}
    tilt_target_rad = float(parameters.get("tilt_target_rad", _DEFAULT_TILT_RAD.get(joint_name, -1.0)))
    dwell_sec = float(parameters.get("dwell_sec", 1.0))
    feedback_required = _truthy(parameters.get("feedback_required"), default=True)

    # joint 名 alias を解決 (例: vessel_pin_joint は Unity だと dump_joint)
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

    # vessel_pin_joint は HAL の send_dump_cmd に委譲する。Unity prefab ごとに
    # /<robot>/dump/cmd と /<robot>/vessel/cmd が混在するため、ROS2 HAL が必要な
    # alias topic へ同時 publish して吸収する。
    def _send_tilt(value: float) -> None:
        if joint_name == "vessel_pin_joint" and hasattr(hal, "send_dump_cmd"):
            hal.send_dump_cmd(value)  # OPERA 互換 alias
        else:
            hal.set_position(joint_name, value)

    # 1. 傾ける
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

    # 2. dwell (排土時間)
    logger.info("[dump] dwell %.1fs", dwell_sec)
    await asyncio.sleep(dwell_sec)

    # 3. 元の姿勢 (0.0 rad = 水平) に戻す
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
