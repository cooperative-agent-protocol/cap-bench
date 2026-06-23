"""construction.haul skill (carriers such as mst110cr) — single-machine haul-cycle composite skill.

Composite skill: move(source=loading point) -> wait for loading -> move(dest=dump point) -> **dump at dest**.
Each substep reuses execute_move / execute_dump.

**Important**: dumping always happens at `dest`. `source` is the loading point and may be omitted (to
just dump an already-loaded truck, omit source and specify only dest=dump zone. Alternatively, dispatch
move -> dump separately). Beware that swapping source and dest will **dump at the wrong location**
(for dumping after cooperative loading, move -> dump is recommended).

params:
- source_waypoints: route to the loading point returned by pangaea plan_path (**optional**. If omitted, no travel — loading wait only)
- dest_waypoints: route to the dump point returned by pangaea plan_path (**dumping happens here**)
- load_dwell_sec (default 2.0): loading wait (assumes another machine's excavate)
- tilt_target_rad / dwell_sec: delegated to dump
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
    # 1. Move to the loading point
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

    # 2. Loading wait (assumes another machine excavates and loads)
    if abort is not None and abort.is_set():
        return SkillResult(status=SkillStatus.CANCELLED, detail="haul aborted before loading")
    await asyncio.sleep(float(params.get("load_dwell_sec", 2.0)))

    # 3. Move to the dump point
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

    # 4. Dump
    res = await execute_dump(hal, joint_name=dump_joint, parameters=params)
    if res.status is not SkillStatus.SUCCEEDED:
        return SkillResult(status=res.status, detail=f"haul: dump failed: {res.detail}")

    return SkillResult(status=SkillStatus.SUCCEEDED, detail="haul cycle complete (move->load->move->dump)")


def make_haul_skill(dump_joint: str = JointName.VESSEL_PIN.value) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.HAUL,
        description="Run a single-machine haul cycle: move to source, wait for loading, move to dump, then dump.",
        input_schema=HAUL_INPUT_SCHEMA,
        fn=execute_haul,
        bound={"dump_joint": dump_joint},
    )
