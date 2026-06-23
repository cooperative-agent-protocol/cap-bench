"""ModelClient 抽象 — ReAct ループの LLM 呼び出し境界。

- `AnthropicModelClient`: 生 Anthropic SDK (`anthropic.AsyncAnthropic`) を叩く。
  prompt caching (system + tools 尾部に cache_control) を有効化。
- `FakeModelClient`: スクリプト化した turn を順に返す。ネット不要・決定論的でテスト用。

LangGraph 等は使わず、messages API を直接扱う薄い層に留める。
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
    """モデル 1 応答の正規化結果。"""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    raw_content: list[dict[str, Any]]  # messages に append する assistant content (provider 形式)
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
    """FakeModelClient に渡す 1 turn の台本。"""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "tool_use"


class FakeModelClient:
    """台本 turn を順に返すテスト用クライアント (ネット不要)。

    最後の turn 以降は end_turn の空応答を返す (ループの安全停止確認用)。
    """

    def __init__(self, turns: Sequence[ScriptedTurn]) -> None:
        self._turns = list(turns)
        self._i = 0
        self.calls: list[dict[str, Any]] = []  # 渡された (system, messages, tools) を記録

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
