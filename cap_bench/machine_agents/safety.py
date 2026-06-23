"""No-op safety monitor for the offline benchmark.

The independent SafetySupervisor (motion-inhibit, geofence, joint-limit tripping)
belongs to the closed reference implementation. It is orthogonal to the
coordination protocol this benchmark measures (exclusivity, double-grants,
denials, NACKs), and the machine agent already treats it as optional --- it
starts the monitor inside a try/except and proceeds without it on failure. This
stub provides a monitor that simply idles until aborted, so the deterministic
benchmark runs without spurious "safety monitor failed to start" log noise while
leaving every coordination measurement unchanged.
"""
from __future__ import annotations

import asyncio
from typing import Any


class SafetyMonitor:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._abort: asyncio.Event | None = None
        for a in args:
            if isinstance(a, asyncio.Event):
                self._abort = a
                break
        self._abort = kwargs.get("abort", self._abort)

    async def watch(self) -> None:
        if self._abort is not None:
            await self._abort.wait()
        else:  # pragma: no cover - defensive
            while True:
                await asyncio.sleep(3600)
