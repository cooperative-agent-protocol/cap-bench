"""ModelClient abstraction — the LLM-call boundary of the ReAct loop.

- `AnthropicModelClient`: calls the raw Anthropic SDK (`anthropic.AsyncAnthropic`).
  Enables prompt caching (cache_control at the tail of system + tools).
- `FakeModelClient`: returns scripted turns in order. No network, deterministic, for tests.

Stays a thin layer that handles the messages API directly, without LangGraph or the like.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class AssistantTurn:
    """Normalized result of one model response."""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    raw_content: list[dict[str, Any]]  # assistant content appended to messages (provider format)
    usage: dict[str, int] = field(default_factory=dict)


def _content_to_raw(text: str, tool_calls: Sequence[ToolCall]) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    if text:
        raw.append({"type": "text", "text": text})
    for tc in tool_calls:
        raw.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input})
    return raw


# AnthropicModelClient (the live Anthropic LLM client) is intentionally omitted from
# this public offline benchmark: the harness drives a deterministic FakeModelClient,
# so no LLM is ever invoked and `anthropic` is not a dependency.


@dataclass
class ScriptedTurn:
    """Script for one turn passed to FakeModelClient."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "tool_use"


class FakeModelClient:
    """Test client that returns scripted turns in order (no network).

    After the last turn, it returns an empty end_turn response (to confirm the loop stops safely).
    """

    def __init__(self, turns: Sequence[ScriptedTurn]) -> None:
        self._turns = list(turns)
        self._i = 0
        self.calls: list[dict[str, Any]] = []  # record the (system, messages, tools) passed in

    async def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        model: str,
    ) -> AssistantTurn:
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": tools})
        if self._i < len(self._turns):
            t = self._turns[self._i]
            self._i += 1
            stop = t.stop_reason if t.tool_calls else "end_turn"
            return AssistantTurn(
                text=t.text,
                tool_calls=list(t.tool_calls),
                stop_reason=stop,
                raw_content=_content_to_raw(t.text, t.tool_calls),
            )
        return AssistantTurn(text="(done)", tool_calls=[], stop_reason="end_turn",
                             raw_content=[{"type": "text", "text": "(done)"}])
