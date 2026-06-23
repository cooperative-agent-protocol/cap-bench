"""construction.haul スキル (mst110cr 等の運搬車) — 単機の運搬サイクル合成スキル。

合成スキル: move(source=積込地点) → 積込待機 → move(dest=排土地点) → **dest で排土(dump)**。
各サブステップは execute_move / execute_dump を再利用する。

**重要**: 排土は必ず `dest` で行う。`source` は積込地点で省略可 (既に積込済みのトラックを排土する
だけなら source を渡さず dest=排土ゾーンのみ指定する。あるいは move→dump を別々に dispatch する)。
source と dest を取り違えると**別地点で排土**してしまうので注意 (協調積込後の排土は move→dump 推奨)。

params:
- source_waypoints: pangaea plan_path が返した積込地点までの経路 (**任意**。省略時は移動せず積込待機のみ)
- dest_waypoints: pangaea plan_path が返した排土地点までの経路 (**ここで排土する**)
- load_dwell_sec (default 2.0): 積込待機 (他機の excavate を想定)
- tilt_target_rad / dwell_sec: dump へ委譲
"""

from __future__ import annotations

import asyncio
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.types import JointName, SkillName

from ._utils import SkillResult, SkillStatus
from .base import ScriptedSkill
from .dump import execute_dump
from .move import execute_move

logger = logging.getLogger(__name__)

HAUL_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "source_x": {"type": "number", "description": "Source hint for plan_path. Not a replacement for source_waypoints."},
        "source_y": {"type": "number", "description": "Source hint for plan_path. Not a replacement for source_waypoints."},
        "dest_x": {"type": "number", "description": "Destination hint for plan_path. Not a replacement for dest_waypoints."},
        "dest_y": {"type": "number", "description": "Destination hint for plan_path. Not a replacement for dest_waypoints."},
        "source_waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "dest_waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "load_dwell_sec": {"type": "number", "default": 2.0},
        "tilt_target_rad": {"type": "number"},
    },
}


async def execute_haul(
    hal: JointCommandInterface,
    params: dict,
    *,
    dump_joint: str = JointName.VESSEL_PIN.value,
    abort: asyncio.Event | None = None,
) -> SkillResult:
    # 1. 積込地点へ移動
    if "source_waypoints" in params or "source_x" in params:
        if "source_waypoints" not in params:
            return SkillResult(
                status=SkillStatus.FAILED,
                detail="haul: source_waypoints required; run plan_path before moving to source",
            )
        mv = {"waypoints": params["source_waypoints"]}
        res = await execute_move(hal, mv, abort=abort)
        if res.status is not SkillStatus.SUCCEEDED:
            return SkillResult(status=res.status, detail=f"haul: move-to-source failed: {res.detail}")

    # 2. 積込待機 (他機が excavate して荷を積む想定)
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="haul aborted before loading")
    await asyncio.sleep(float(params.get("load_dwell_sec", 2.0)))

    # 3. 排土地点へ移動
    if "dest_waypoints" in params or "dest_x" in params:
        if "dest_waypoints" not in params:
            return SkillResult(
                status=SkillStatus.FAILED,
                detail="haul: dest_waypoints required; run plan_path before moving to dest",
            )
        mv = {"waypoints": params["dest_waypoints"]}
        res = await execute_move(hal, mv, abort=abort)
        if res.status is not SkillStatus.SUCCEEDED:
            return SkillResult(status=res.status, detail=f"haul: move-to-dest failed: {res.detail}")

    # 4. 排土
    res = await execute_dump(hal, joint_name=dump_joint, parameters=params)
    if res.status is not SkillStatus.SUCCEEDED:
        return SkillResult(status=res.status, detail=f"haul: dump failed: {res.detail}")

    return SkillResult(status=SkillStatus.SUCCEEDED, detail="haul cycle complete (move→load→move→dump)")


def make_haul_skill(dump_joint: str = JointName.VESSEL_PIN.value) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.HAUL,
        description="Run a single-machine haul cycle: move to source, wait for loading, move to dump, then dump.",
        input_schema=HAUL_INPUT_SCHEMA,
        fn=execute_haul,
        bound={"dump_joint": dump_joint},
    )
