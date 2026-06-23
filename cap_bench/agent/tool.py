"""Tool abstraction for the ReAct loop (shared by Site/Machine).

A Tool is a single action exposed to the LLM. It holds `name` / `description` /
`input_schema` (JSON Schema) and invokes the implementation via `execute(args, ctx)`.
`is_concurrency_safe` enables parallel execution of read-type tools, and
`max_result_chars` bounds the result size (a Python port of the ReAct blueprint in src).
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# Name constraint of the Anthropic tools API. '.' is not allowed, so skill names
# (e.g. construction.dump) cannot be used directly as tool names -> replace with '_'
# via sanitize_tool_name().
TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def sanitize_tool_name(name: str) -> str:
    """Conform to the Anthropic tools API name constraint (^[a-zA-Z0-9_-]{1,128}$)."""
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:128]
    return s or "tool"


@dataclass
class ToolContext:
    """Shared context passed when a Tool is executed.

    Fill only the references needed by the Site / Machine (unused fields may be None).
    `abort` is the single cancellation channel shared by the ReActLoop, skills, and safety layer.
    """

    hal: Any | None = None
    world: Any | None = None              # WorldModel / ConstructionSite, etc.
    machine_id: str = ""
    abort: asyncio.Event | None = None
    scratch: dict[str, Any] = field(default_factory=dict)  # handoff between tools (plan_path -> dispatch, etc.)
    extra: dict[str, Any] = field(default_factory=dict)

    def aborted(self) -> bool:
        return self.abort is not None and self.abort.is_set()


@dataclass
class ToolResult:
    """Tool execution result. `content` is the body returned to the LLM."""

    content: str
    is_error: bool = False
    is_final: bool = False  # finish-type: if True, terminate the ReAct loop
    payload: Any = None     # structured data picked up by the caller (agent); not passed to the LLM


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    input_schema: dict[str, Any]
    is_concurrency_safe: bool
    max_result_chars: int

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


@dataclass
class FunctionTool:
    """Convenience implementation that builds a Tool from a function. Accepts either a sync or async fn."""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult] | ToolResult]
    is_concurrency_safe: bool = False
    max_result_chars: int = 8000

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        res = self.fn(args, ctx)
        if inspect.isawaitable(res):
            res = await res
        return res


def to_tool_spec(tool: Tool) -> dict[str, Any]:
    """Convert to a tools[] entry of the Anthropic messages API.

    Raises immediately if the name violates the API constraint (a fail-fast guard that is
    also detectable in FakeModelClient tests. Names containing '.', such as skill names,
    must be preprocessed with sanitize_tool_name).
    """
    if not TOOL_NAME_RE.match(tool.name):
        raise ValueError(
            f"tool name {tool.name!r} violates the Anthropic tools API constraint {TOOL_NAME_RE.pattern}."
            f" Use sanitize_tool_name()."
        )
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }
