"""Hand-rolled async ReAct loop + thin Tool/Model abstractions (raw Anthropic SDK, no LangGraph)."""

from __future__ import annotations

from .model import AssistantTurn, FakeModelClient, ScriptedTurn, ToolCall
from .react import (
    AbortedEvent,
    AssistantEvent,
    DoneEvent,
    ReActConfig,
    ReActLoop,
    ReActOutcome,
    ToolResultEvent,
)
from .tool import FunctionTool, Tool, ToolContext, ToolResult, sanitize_tool_name, to_tool_spec

__all__ = [
    "AbortedEvent",
    "AssistantEvent",
    "AssistantTurn",
    "DoneEvent",
    "FakeModelClient",
    "FunctionTool",
    "ReActConfig",
    "ReActLoop",
    "ReActOutcome",
    "ScriptedTurn",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolResult",
    "ToolResultEvent",
    "sanitize_tool_name",
    "to_tool_spec",
]
