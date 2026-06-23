"""Simple data model that manages the site zones (dig area, haul route, dump area) and remaining volume.

In Phase 1 this is mostly a placeholder. In Phase 2 it is used for in-zone volume tracking and
reach detection. CAP's WorkOrder.target_zone / source_zone / destination_zone are GeoZoneRefs
(references holding a `zone_id`), so this resolves `zone_id -> Zone (the entity)`.
"""

from __future__ import annotations

import enum
import logging
import math
from dataclasses import dataclass, field


class ZoneType(enum.Enum):
    EXCAVATION = "EXCAVATION"   # dig target
    DUMP = "DUMP"               # dump location
    DUMP_POINT = "DUMP_POINT"   # per-dump point
    STAGING = "STAGING"         # staging point
    UNSPECIFIED = "UNSPECIFIED"


@dataclass
class Zone:
    zone_id: str
    zone_type: ZoneType
    center_xy: tuple[float, float]
    radius_m: float = 2.0
    boundary_xy: list[tuple[float, float]] = field(default_factory=list)
    target_volume_m3: float = 0.0  # target volume for dig/dump
    moved_volume_m3: float = 0.0   # achieved volume (increases/decreases as the skill progresses)

    def remaining_m3(self) -> float:
        """Remaining volume to the target (0 if target is unset)."""
        if self.target_volume_m3 <= 0.0:
            return 0.0
        return max(0.0, self.target_volume_m3 - self.moved_volume_m3)

    def contains(self, x: float, y: float) -> bool:
        """Whether (x,y) is inside this zone. Used for reach detection / occupancy detection."""
        if len(self.boundary_xy) >= 3:
            return _point_in_polygon(float(x), float(y), self.boundary_xy)
        dx, dy = x - self.center_xy[0], y - self.center_xy[1]
        return (dx * dx + dy * dy) <= self.radius_m * self.radius_m


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon with an inclusive edge check."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 \
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x <= xin:
                inside = not inside
    return inside


def _parse_zone_type(raw: object) -> ZoneType:
    text = str(raw or "UNSPECIFIED").strip().upper()
    return ZoneType(text)


def _boundary_from(raw: object) -> list[tuple[float, float]]:
    if not isinstance(raw, list):
        return []
    out: list[tuple[float, float]] = []
    for pt in raw:
        if not isinstance(pt, list | tuple) or len(pt) < 2:
            continue
        out.append((float(pt[0]), float(pt[1])))
    return out if len(out) >= 3 else []


def _centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


@dataclass
class ConstructionSite:
    """Site zone definitions + volume tracking. The SSoT for the spatial setup of the dig/dump cycle."""

    zones: dict[str, Zone] = field(default_factory=dict)

    def register(self, zone: Zone) -> None:
        self.zones[zone.zone_id] = zone

    def get(self, zone_id: str) -> Zone | None:
        return self.zones.get(zone_id)

    def zones_of(self, zone_type: ZoneType) -> list[Zone]:
        return [z for z in self.zones.values() if z.zone_type is zone_type]

    def zone_at(self, x: float, y: float, zone_type: ZoneType | None = None) -> Zone | None:
        """Return the zone containing (x,y) (type can be specified). On multiple matches, the first one."""
        for z in self.zones.values():
            if zone_type is not None and z.zone_type is not zone_type:
                continue
            if z.contains(x, y):
                return z
        return None

    @classmethod
    def default_phase1(cls) -> ConstructionSite:
        """Legacy test/sample fixture: a single dump zone only."""
        site = cls()
        site.register(Zone("dump-A", ZoneType.DUMP, (5.0, 0.0), 2.0))
        return site

    @classmethod
    def default_earthmoving(cls) -> ConstructionSite:
        """Legacy test/sample fixture for a deterministic earthmoving cycle."""
        site = cls()
        site.register(Zone("dig-A", ZoneType.EXCAVATION, (10.0, 0.0), 3.0, target_volume_m3=30.0))
        site.register(Zone("loading", ZoneType.STAGING, (7.0, 0.0), 2.5))
        site.register(Zone("dump-A", ZoneType.DUMP, (-8.0, 8.0), 3.0, target_volume_m3=30.0))
        return site

    @classmethod
    def from_zone_dicts(cls, items: list[dict]) -> ConstructionSite:
        """Build from [{zone_id,type,center/radius_m or boundary/corners, target_volume_m3?}, ...]."""
        site = cls()
        for it in items:
            boundary = _boundary_from(it.get("boundary", it.get("corners", it.get("polygon"))))
            raw_center = it.get("center")
            if raw_center is not None:
                center = (float(raw_center[0]), float(raw_center[1]))
            elif boundary:
                center = _centroid(boundary)
            else:
                raise KeyError("center")
            if "radius_m" in it:
                radius = float(it["radius_m"])
            elif boundary:
                radius = max(math.hypot(px - center[0], py - center[1]) for px, py in boundary)
            else:
                radius = 2.0
            site.register(Zone(
                zone_id=str(it["zone_id"]),
                zone_type=_parse_zone_type(it.get("type", it.get("zone_type", "UNSPECIFIED"))),
                center_xy=center,
                radius_m=radius,
                boundary_xy=boundary,
                target_volume_m3=float(it.get("target_volume_m3", 0.0)),
            ))
        return site

    @classmethod
    def from_env(cls, env: dict | None = None) -> ConstructionSite:
        """Use CAP_SITE_ZONES (an inline JSON list or a *.json path) if present, otherwise an empty site."""
        import json
        import os
        env = env if env is not None else dict(os.environ)
        raw = env.get("CAP_SITE_ZONES", "").strip()
        if raw:
            try:
                if raw.endswith(".json") and os.path.isfile(raw):
                    with open(raw) as f:
                        data = json.load(f)
                else:
                    data = json.loads(raw)
                if isinstance(data, list):
                    return cls.from_zone_dicts(data)
                logging.getLogger(__name__).warning("[site] CAP_SITE_ZONES ignored: expected a JSON list.")
            except Exception:  # noqa: BLE001 - do not create implicit zones even on invalid config
                logging.getLogger(__name__).warning("[site] CAP_SITE_ZONES ignored: invalid zone definition.",
                                                    exc_info=True)
        return cls()
