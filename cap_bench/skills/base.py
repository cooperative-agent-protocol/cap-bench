"""Skill abstraction — a policy-swappable unit of behavior.

`Skill` has the same interface whether scripted (current coroutines) or learned (future MJX policy):
    async run(hal, params, *, abort) -> SkillResult

The Machine Agent's dispatch table is `dict[str, Skill]`. In the cognitive ReAct loop, each Skill is
wrapped in a `SkillTool` and exposed as an LLM tool (cognitive.py). For swapping in a learned policy
see §F (obs_action.py + LearnedSkill) — the Skill interface is the seam that does not change.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from cap_sdk.hardware_interface import JointCommandInterface

from ._utils import SkillResult, SkillStatus

# scripted skill function signature: (hal, params, *, abort) -> Awaitable[SkillResult]
ScriptedFn = Callable[..., Awaitable[SkillResult]]


@runtime_checkable
class Skill(Protocol):
    name: str
    description: str
    input_schema: dict[str, Any]

    async def run(
        self, hal: JointCommandInterface, params: dict[str, Any], *, abort: asyncio.Event | None = None
    ) -> SkillResult: ...


@dataclass
class ScriptedSkill:
    """Implementation that turns a coroutine into a Skill. Wraps existing functions like `execute_dump`."""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: ScriptedFn
    bound: dict[str, Any] = field(default_factory=dict)  # machine-specific bound args (joint_name etc.)

    async def run(
        self, hal: JointCommandInterface, params: dict[str, Any], *, abort: asyncio.Event | None = None
    ) -> SkillResult:
        kwargs = dict(self.bound)
        sig = inspect.signature(self.fn)
        if "abort" in sig.parameters:
            kwargs["abort"] = abort
        try:
            return await self.fn(hal, params, **kwargs)
        except asyncio.CancelledError:
            return SkillResult(status=SkillStatus.CANCELLED, detail=f"{self.name} cancelled")
