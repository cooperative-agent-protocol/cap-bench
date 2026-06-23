"""ReActLoop — a hand-rolled async ReAct loop (shared by the Site strategy layer / Machine tactical layer).

One turn: model.create -> append assistant -> if no tool_use, stop / if present, split execution by
concurrency-safety (read-type in parallel / actuation sequentially) -> bundle tool_results into one
user message and append -> repeat. Stop conditions: end_turn / abort / terminal finish / max_turns.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .model import AssistantTurn, ToolCall
from .tool import Tool, ToolContext, ToolResult, to_tool_spec

logger = logging.getLogger(__name__)


@dataclass
class ReActConfig:
    system_prompt: str
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 2048
    max_turns: int = 20
    concurrency_limit: int = 8


# ── Events ──────────────────────────────────────────────────────────
@dataclass
class AssistantEvent:
    turn: AssistantTurn


@dataclass
class ToolResultEvent:
    call: ToolCall
    result: ToolResult


@dataclass
class DoneEvent:
    reason: str           # "end_turn" | "finish" | "max_turns"
    text: str = ""
    final_payload: Any = None


@dataclass
class AbortedEvent:
    reason: str = "abort"


ReActEvent = AssistantEvent | ToolResultEvent | DoneEvent | AbortedEvent


@dataclass
class ReActOutcome:
    reason: str
    text: str = ""
    final_payload: Any = None
    turns: int = 0
    tool_results: list[tuple[ToolCall, ToolResult]] = field(default_factory=list)


class ReActLoop:
    def __init__(self, model: Any, tools: list[Tool], ctx: ToolContext, config: ReActConfig) -> None:
        self._model = model
        self._tools = {t.name: t for t in tools}
        self._tool_specs = [to_tool_spec(t) for t in tools]
        self._ctx = ctx
        self._cfg = config

    async def arun(self, user_prompt: str | list[dict[str, Any]]) -> AsyncIterator[ReActEvent]:
        content = user_prompt if isinstance(user_prompt, list) else [{"type": "text", "text": user_prompt}]
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]

        for _turn_idx in range(self._cfg.max_turns):
            if self._ctx.aborted():
                yield AbortedEvent()
                return

            turn = await self._model.create(
                system=self._cfg.system_prompt,
                messages=messages,
                tools=self._tool_specs,
                max_tokens=self._cfg.max_tokens,
                model=self._cfg.model,
            )
            yield AssistantEvent(turn)
            messages.append({"role": "assistant", "content": turn.raw_content})

            if not turn.tool_calls:
                yield DoneEvent(reason="end_turn", text=turn.text)
                return

            results = await self._run_tools(turn.tool_calls)
            result_blocks: list[dict[str, Any]] = []
            final_payload: Any = None
            final_hit = False
            for call, res in results:
                yield ToolResultEvent(call, res)
                body = res.content
                tool = self._tools.get(call.name)
                limit = tool.max_result_chars if tool is not None else 8000
                if len(body) > limit:
                    body = body[:limit] + "\n…[truncated]"
                result_blocks.append(
                    {"type": "tool_result", "tool_use_id": call.id, "content": body, "is_error": res.is_error}
                )
                if res.is_final:
                    final_hit = True
                    final_payload = res.payload
            messages.append({"role": "user", "content": result_blocks})

            if final_hit:
                yield DoneEvent(reason="finish", text=turn.text, final_payload=final_payload)
                return
            if self._ctx.aborted():
                yield AbortedEvent()
                return

        yield DoneEvent(reason="max_turns", text="")

    async def run(self, user_prompt: str | list[dict[str, Any]],
                  on_event: Any = None) -> ReActOutcome:
        """Convenience method that consumes arun and returns the final outcome.

        Passing on_event(ev) invokes a callback for each ReActEvent in sequence (for reasoning-log telemetry).
        The callback must be synchronous and non-blocking (failures do not stop this loop).
        """
        outcome = ReActOutcome(reason="max_turns")
        async for ev in self.arun(user_prompt):
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:  # noqa: BLE001 - do not stop inference on telemetry failure
                    pass
            if isinstance(ev, AssistantEvent):
                outcome.turns += 1
            elif isinstance(ev, ToolResultEvent):
                outcome.tool_results.append((ev.call, ev.result))
            elif isinstance(ev, DoneEvent):
                outcome.reason = ev.reason
                outcome.text = ev.text
                outcome.final_payload = ev.final_payload
            elif isinstance(ev, AbortedEvent):
                outcome.reason = "aborted"
        return outcome

    # ── Tool execution (split by concurrency-safety) ───────────────
    async def _run_tools(self, calls: list[ToolCall]) -> list[tuple[ToolCall, ToolResult]]:
        """Run consecutive concurrency-safe calls together in parallel; unsafe ones run alone and sequentially. Order is preserved."""
        results: list[tuple[ToolCall, ToolResult]] = []
        sem = asyncio.Semaphore(self._cfg.concurrency_limit)
        batch: list[ToolCall] = []

        async def flush_parallel(b: list[ToolCall]) -> None:
            async def one(c: ToolCall) -> tuple[ToolCall, ToolResult]:
                async with sem:
                    return c, await self._exec_one(c)
            for pair in await asyncio.gather(*(one(c) for c in b)):
                results.append(pair)

        for call in calls:
            tool = self._tools.get(call.name)
            safe = bool(tool and tool.is_concurrency_safe)
            if safe:
                batch.append(call)
            else:
                if batch:
                    await flush_parallel(batch)
                    batch = []
                results.append((call, await self._exec_one(call)))
        if batch:
            await flush_parallel(batch)
        return results

    async def _exec_one(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(content=f"unknown tool '{call.name}'", is_error=True)
        try:
            return await tool.execute(call.input, self._ctx)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[react] tool '%s' raised", call.name)
            return ToolResult(content=f"tool '{call.name}' error: {exc}", is_error=True)
