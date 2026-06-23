"""Minimal contract surface for the offline benchmark.

The full deployment-contract registry/validator and the machine/deployment spec
files belong to the closed reference implementation and are out of scope here:
the benchmark exercises the coordination protocol, not deployment validation.

The machine agent already treats a missing registry as "use defaults" --- every
call site guards for it (``build_registry`` is wrapped in try/except, the safety
monitor is optional, ``validate_or_raise`` is skipped under non-strict validation).
These benign no-ops reproduce the same runtime state the reference implementation
has when run headless without a deployment contract, and leave every coordination
measurement (exclusivity, double-grants, denials, NACKs) unchanged. Joint
resolution and kinematics come from ``machine_profiles``/``skills``, not the registry.
"""
from __future__ import annotations

from typing import Any


class SafetyLimits:
    """Placeholder safety limits; the SafetySupervisor is out of scope for the
    coordination benchmark (the safety path is orthogonal to the protocol metrics)."""


def build_registry(*args: Any, **kwargs: Any) -> None:
    return None


def validate_or_raise(*args: Any, **kwargs: Any) -> None:
    return None
