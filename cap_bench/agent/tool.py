"""ReAct ループ用の Tool 抽象 (Site/Machine 共用)。

Tool = LLM に見せる 1 つの行動。`name` / `description` / `input_schema` (JSON Schema)
を持ち、`execute(args, ctx)` で実体を呼ぶ。`is_concurrency_safe` で read 系の並列実行を、
`max_result_chars` で結果サイズを制御する (src の ReAct blueprint を Python 移植)。
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# Anthropic tools API の name 制約。'.' は不可なので skill 名 (construction.dump 等) は
# そのまま tool 名にできない → sanitize_tool_name() で '_' に置換する。
TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def sanitize_tool_name(name: str) -> str:
    """Anthropic tools API の name 制約 (^[a-zA-Z0-9_-]{1,128}$) に合わせる。"""
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:128]
    return s or "tool"


@dataclass
class ToolContext:
    """Tool 実行時に渡す共有コンテキスト。

    Site / Machine で必要な参照だけ埋める (未使用フィールドは None で良い)。
    `abort` は ReActLoop・skill・safety 層が共有する単一キャンセル channel。
    """

    hal: Any | None = None
    world: Any | None = None              # WorldModel / ConstructionSite 等
    machine_id: str = ""
    abort: asyncio.Event | None = None
    scratch: dict[str, Any] = field(default_factory=dict)  # tool 間の受け渡し (plan_path → dispatch 等)
    extra: dict[str, Any] = field(default_factory=dict)

    def aborted(self) -> bool:
        return self.abort is not None and self.abort.is_set()


@dataclass
class ToolResult:
    """Tool 実行結果。`content` が LLM に返る本文。"""

    content: str
    is_error: bool = False
    is_final: bool = False  # finish 系: True なら ReAct ループを終了させる
    payload: Any = None     # 呼び出し側 (agent) が拾う構造化データ (LLM には渡さない)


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
    """関数から Tool を作る簡便実装。同期/非同期どちらの fn も受ける。"""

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
    """Anthropic messages API の tools[] エントリへ変換。

    name が API 制約に違反する場合は即 raise する (FakeModelClient テストでも検出できる
    fail-fast ガード。skill 名のような '.' 入り名は sanitize_tool_name で前処理すること)。
    """
    if not TOOL_NAME_RE.match(tool.name):
        raise ValueError(
            f"tool name {tool.name!r} は Anthropic tools API 制約 {TOOL_NAME_RE.pattern} に違反。"
            f" sanitize_tool_name() を使ってください。"
        )
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }
