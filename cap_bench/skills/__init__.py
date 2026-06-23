"""Python implementations of the CAP skills.

Each skill satisfies the `Skill` interface (async run(hal, params, *, abort) -> SkillResult).
Scripted (current coroutines) and learned (future MJX policy) are swappable behind the same
interface. `build_skill_registry(machine_id)` assembles the per-machine skill dict.
"""

from __future__ import annotations

import asyncio

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.machine_profiles import profile_for
from cap_bench.skills._utils import (
    SkillResult,
    SkillStatus,
    wait_until_joint_reached,
    wait_until_pose_near,
)
from cap_bench.skills.base import ScriptedSkill, Skill
from cap_bench.skills.dump import execute_dump
from cap_bench.skills.excavate import make_excavate_skill
from cap_bench.skills.haul import make_haul_skill
from cap_bench.skills.load import make_load_skill
from cap_bench.skills.move import make_move_skill
from cap_bench.types import SkillName

DUMP_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "tilt_target_rad": {
            "type": "number",
            "description": (
                "Target dump tilt angle [rad]. Sign and range are machine-specific "
                "(mst110cr vessel typically uses a negative angle around -1.0, range [-1.2, 0]). "
                "If uncertain, omit this and use the machine default."
            ),
        },
        "dwell_sec": {"type": "number", "default": 1.0},
        "volume_m3": {"type": "number"},
        "feedback_required": {
            "type": "boolean",
            "default": True,
            "description": "Require joint-state feedback before reporting success. Some Unity carriers expose command topics only.",
        },
    },
}


async def _dump_adapter(
    hal: JointCommandInterface,
    params: dict,
    *,
    joint_name: str,
    feedback_required: bool = True,
    abort: asyncio.Event | None = None,
) -> SkillResult:
    """Bridge execute_dump (keyword-only signature) into the Skill function form."""
    merged = {k: str(v) for k, v in params.items()}
    merged.setdefault("feedback_required", "true" if feedback_required else "false")
    return await execute_dump(hal, joint_name=joint_name, parameters=merged)


def make_dump_skill(joint_name: str, *, feedback_required: bool = True) -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.DUMP,
        description="Tilt the vessel/bucket to dump material, then return to the rest pose.",
        input_schema=DUMP_INPUT_SCHEMA,
        fn=_dump_adapter,
        bound={"joint_name": str(joint_name), "feedback_required": bool(feedback_required)},
    )


def build_skill_registry(machine_id: str) -> dict[str, Skill]:
    """Build the machine-specific skill name -> Skill dispatch table."""
    profile = profile_for(machine_id)
    skills: dict[str, Skill] = {
        SkillName.DUMP: make_dump_skill(
            profile.dump_joint,
            feedback_required=profile.dump_feedback_required,
        ),
        SkillName.MOVE: make_move_skill(),
        SkillName.HAUL: make_haul_skill(profile.dump_joint),
    }
    if profile.is_excavator:
        ex = make_excavate_skill()
        skills[SkillName.EXCAVATE] = ex
        skills[SkillName.EXCAVATE_BATCH] = ex  # alias for the CAP canonical name
        skills[SkillName.LOAD] = make_load_skill()  # loading onto the carrier (dig→swing→release)
    return skills


__all__ = [
    "DUMP_INPUT_SCHEMA",
    "ScriptedSkill",
    "Skill",
    "SkillResult",
    "SkillStatus",
    "build_skill_registry",
    "execute_dump",
    "make_dump_skill",
    "make_excavate_skill",
    "make_haul_skill",
    "make_load_skill",
    "make_move_skill",
    "wait_until_joint_reached",
    "wait_until_pose_near",
]
