"""No-op telemetry sink for the offline benchmark.

The closed reference implementation streams agent telemetry to a live dashboard;
the benchmark runs headless. In the reference implementation the sink is already
a no-op when no dashboard URL is configured, so this stub reproduces the exact
headless runtime behaviour and does not affect any coordination measurement.
"""
from __future__ import annotations

from typing import Any


class TelemetrySink:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def emit(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def aclose(self, *args: Any, **kwargs: Any) -> None:
        pass


def emit_react_event(*args: Any, **kwargs: Any) -> None:
    """No-op: ReAct reasoning events stream to the live dashboard in the reference
    implementation; the offline benchmark discards them (no effect on coordination)."""
    return None
