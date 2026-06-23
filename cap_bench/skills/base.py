"""Skill 抽象 — ポリシー差替可能な行動単位。

`Skill` は scripted (現コルーチン) でも learned (将来 MJX policy) でも同じ interface:
    async run(hal, params, *, abort) -> SkillResult

Machine Agent の dispatch table は `dict[str, Skill]`。cognitive ReAct ループでは
各 Skill を `SkillTool` でラップして LLM の tool として公開する (cognitive.py)。
learned policy への差替は §F (obs_action.py + LearnedSkill) を参照 — Skill interface は
変えない seam。
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from cap_sdk.hardware_interface import JointCommandInterface

from ._utils import SkillResult, SkillStatus

# scripted skill の関数シグネチャ: (hal, params, *, abort) -> Awaitable[SkillResult]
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
    """コルーチンを Skill にする実装。既存 `execute_dump` 等をラップする。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: ScriptedFn
    bound: dict[str, Any] = field(default_factory=dict)  # 機種固有の束縛引数 (joint_name 等)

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
