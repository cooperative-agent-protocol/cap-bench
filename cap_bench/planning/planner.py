"""Route contract.

Route generation is handled by the path-planning oracle. This module holds only the lightweight data types
for passing the waypoints returned by the planner into move/haul.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

Point = tuple[float, float]
Obstacle = tuple[float, float, float]  # (cx, cy, radius_m)


@dataclass
class Route:
    waypoints: list[Point]
    plan_id: str = field(default_factory=lambda: f"plan-{uuid.uuid4().hex[:8]}")
    feasible: bool | None = None     # MuJoCo dynamic feasibility (None=unverified)
    slope_deg: float | None = None   # worst slope along the route

    def to_dict(self) -> dict:
        return {"plan_id": self.plan_id, "waypoints": [[round(x, 3), round(y, 3)] for x, y in self.waypoints]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> Route:
        d = json.loads(s)
        return cls(waypoints=[(float(p[0]), float(p[1])) for p in d["waypoints"]],
                   plan_id=d.get("plan_id", f"plan-{uuid.uuid4().hex[:8]}"))
