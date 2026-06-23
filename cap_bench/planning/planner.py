"""経路 contract。

経路生成は pangaea oracle が担当する。ここには pangaea が返した waypoints を move/haul に渡すための
軽量データ型だけを置く。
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
    feasible: bool | None = None     # pangaea MuJoCo 動的成立性 (None=未検証)
    slope_deg: float | None = None   # 経路上の最悪勾配

    def to_dict(self) -> dict:
        return {"plan_id": self.plan_id, "waypoints": [[round(x, 3), round(y, 3)] for x, y in self.waypoints]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> Route:
        d = json.loads(s)
        return cls(waypoints=[(float(p[0]), float(p[1])) for p in d["waypoints"]],
                   plan_id=d.get("plan_id", f"plan-{uuid.uuid4().hex[:8]}"))
