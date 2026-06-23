"""RFC-0001 typed SkillInvocation helpers.

CAP v0 keeps ``WorkOrder.parameters`` for compatibility, while the typed path
uses ``WorkOrder.invocation.typed_params`` (``google.protobuf.Any``). These
helpers dual-write supported Construction Domain Pack params and dual-read them
back into the dict shape expected by the existing cap-pangaea skills.
"""

from __future__ import annotations

from typing import Any

from cap.v0.core import site_agent_pb2
from cap.v0.domains.construction import skills_pb2 as construction

from cap_bench.types import SkillName

_EXCAVATE_BATCH = "construction.excavate_batch"
_HAUL_ROUTE = "construction.haul_route"
_DUMP = "construction.dump"

_CANONICAL_SKILL_ID = {
    SkillName.EXCAVATE.value: _EXCAVATE_BATCH,
    SkillName.EXCAVATE_BATCH.value: _EXCAVATE_BATCH,
    SkillName.HAUL.value: _HAUL_ROUTE,
    _HAUL_ROUTE: _HAUL_ROUTE,
    SkillName.DUMP.value: _DUMP,
}


def canonical_skill_id(skill: str) -> str:
    """Return the CAP Domain Pack skill id for a cap-pangaea skill name."""
    return _CANONICAL_SKILL_ID.get(str(skill), str(skill))


def _zone_id(wo: site_agent_pb2.WorkOrder, field_name: str) -> str:
    try:
        if wo.HasField(field_name):
            return str(getattr(wo, field_name).zone_id)
    except ValueError:
        pass
    return ""


def _first(params: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = params.get(key)
        if value not in (None, ""):
            return value
    return None


def _float(params: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    value = _first(params, *keys)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _uint(params: dict[str, Any], *keys: str, default: int = 0) -> int:
    value = _first(params, *keys)
    if value is None:
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def populate_work_order_invocation(wo: site_agent_pb2.WorkOrder) -> bool:
    """Populate ``wo.invocation`` for supported Construction skills.

    The legacy ``wo.skill`` and ``wo.parameters`` fields are intentionally left
    untouched for v0 dual-write compatibility. Returns ``True`` when a typed
    payload was packed, ``False`` for skills that do not yet have a Domain Pack
    typed params message (for example cap-pangaea's local ``move`` / ``load``).
    """
    params: dict[str, Any] = dict(wo.parameters)
    skill_id = canonical_skill_id(wo.skill)
    if skill_id == _EXCAVATE_BATCH:
        payload = construction.ExcavateBatchParams(
            target_zone_id=str(
                _first(params, "target_zone_id", "source_zone_id")
                or _zone_id(wo, "target_zone")
                or _zone_id(wo, "source_zone")
            ),
            target_volume_m3=_float(params, "target_volume_m3", "volume_m3"),
            max_cycles=_uint(params, "max_cycles"),
        )
    elif skill_id == _HAUL_ROUTE:
        payload = construction.HaulRouteParams(
            source_zone_id=str(
                _first(params, "source_zone_id")
                or _zone_id(wo, "source_zone")
                or _zone_id(wo, "target_zone")
            ),
            dump_zone_id=str(
                _first(params, "dump_zone_id", "destination_zone_id")
                or _zone_id(wo, "destination_zone")
            ),
            total_volume_m3=_float(params, "total_volume_m3", "volume_m3"),
        )
    elif skill_id == _DUMP:
        payload = construction.DumpParams(
            dump_zone_id=str(
                _first(params, "dump_zone_id", "destination_zone_id")
                or _zone_id(wo, "destination_zone")
                or _zone_id(wo, "target_zone")
            ),
            volume_m3=_float(params, "volume_m3"),
        )
    else:
        return False

    wo.ClearField("invocation")
    wo.invocation.skill_id = skill_id
    wo.invocation.skill_name = str(wo.skill)
    if skill_id != wo.skill:
        wo.invocation.metadata["legacy_skill"] = str(wo.skill)
    wo.invocation.typed_params.Pack(payload)
    return True


def unpack_invocation_params(wo: site_agent_pb2.WorkOrder) -> dict[str, Any]:
    """Unpack supported ``WorkOrder.invocation.typed_params`` into skill params."""
    try:
        if not wo.HasField("invocation"):
            return {}
    except ValueError:
        return {}

    any_params = wo.invocation.typed_params
    out: dict[str, Any] = {}
    if any_params.Is(construction.ExcavateBatchParams.DESCRIPTOR):
        payload = construction.ExcavateBatchParams()
        any_params.Unpack(payload)
        out["target_zone_id"] = payload.target_zone_id
        out["target_volume_m3"] = payload.target_volume_m3
        out["volume_m3"] = payload.target_volume_m3
        out["max_cycles"] = payload.max_cycles
    elif any_params.Is(construction.HaulRouteParams.DESCRIPTOR):
        payload = construction.HaulRouteParams()
        any_params.Unpack(payload)
        out["source_zone_id"] = payload.source_zone_id
        out["dump_zone_id"] = payload.dump_zone_id
        out["total_volume_m3"] = payload.total_volume_m3
    elif any_params.Is(construction.DumpParams.DESCRIPTOR):
        payload = construction.DumpParams()
        any_params.Unpack(payload)
        out["dump_zone_id"] = payload.dump_zone_id
        out["volume_m3"] = payload.volume_m3
    return {k: v for k, v in out.items() if v not in ("", None)}


def work_order_params(wo: site_agent_pb2.WorkOrder) -> dict[str, Any]:
    """Return skill params with typed invocation values preferred over strings."""
    params: dict[str, Any] = dict(wo.parameters)
    params.update(unpack_invocation_params(wo))
    return params
