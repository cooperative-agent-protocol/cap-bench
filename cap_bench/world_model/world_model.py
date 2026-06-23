"""権威 WorldModel + センサーフュージョン。

Site Agent が 1 つ所有する。各機体の pose (operasim から HAL 経由で取得) と計画経路、
合成点群を統合し、`to_viz_dict()` で fusion_viz(:8101) へ送る JSON 契約を生成する。
terrain/obstacle 統合 (ingest_observation) は CAP WorldDelta に対応する seam。

`construction_site.ConstructionSite` (論理ゾーン層) を `site` として合成する。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .construction_site import ConstructionSite
from .grid import ConfidenceGrid

logger = logging.getLogger(__name__)

VIZ_SCHEMA_VERSION = 1


@dataclass
class FleetMemberState:
    machine_id: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # (x,y,z,w)
    speed: float = 0.0
    phase: str = ""
    machine_type: str = ""
    joints: dict[str, float] = field(default_factory=dict)
    path: list[tuple[float, float]] = field(default_factory=list)   # 計画経路 (x,y)
    selected_goal_xy: tuple[float, float] | None = None  # Machine が選んだ最終停車/作業姿勢の中心点
    requested_goal_xy: tuple[float, float] | None = None  # Site/WorkOrder が示した意味的目標中心
    goal_zone_id: str = ""              # 対応する作業エリア id (あれば)
    path_feasible: bool | None = None   # pangaea MuJoCo 動的成立性 (None=未検証)
    path_slope_deg: float | None = None  # 経路上の最悪勾配
    cloud: list[tuple[float, float, float]] = field(default_factory=list)  # 合成点群 (x,y,z)
    payload_m3: float = 0.0             # 現在積載量 (掘削⇄排土サイクルの論理土量)
    payload_capacity_m3: float = 0.0   # 荷台容量 (0=無制限/非運搬車)
    label: str = ""
    has_pose: bool = False              # 一度でも実 pose を ingest したか (world フレームでは原点近傍も正当な位置なので、座標値でなくこのフラグで追跡有無を判定する)


@dataclass
class WorldModel:
    site: ConstructionSite
    fleet: dict[str, FleetMemberState] = field(default_factory=dict)
    terrain: ConfidenceGrid = field(default_factory=ConfidenceGrid)
    visible_zone_ids: set[str] = field(default_factory=set)
    version_seq: int = 0
    terrain_version: int = 0  # 地形 DEM 更新で bump (viz が再送判断に使える)
    _dirty: bool = False

    # ── fleet 更新 ──────────────────────────────────────────────────
    def member(self, machine_id: str) -> FleetMemberState:
        if machine_id not in self.fleet:
            self.fleet[machine_id] = FleetMemberState(machine_id=machine_id, label=machine_id)
        return self.fleet[machine_id]

    # ── 論理土工 (abstract earthwork): sim は土搬送を物理転送しないので状態で管理 ──
    # 掘削/積込/排土の「土量」を WorldModel が単一の真実として追跡する。Site が
    # スキル完了 (ProgressEvent) を観測してこれらを呼び、2 層 LLM が payload/進捗で判断する。
    def record_excavation(self, zone_id: str, vol_m3: float) -> None:
        """掘削ゾーンから vol_m3 掘った、を記録 (掘削量の累積)。"""
        z = self.site.get(zone_id)
        if z is not None:
            z.moved_volume_m3 += max(0.0, float(vol_m3))
        self._bump()

    def load_truck(self, truck_id: str, vol_m3: float) -> float:
        """運搬車へ vol_m3 積む (容量で clamp)。実際に積めた量を返す。"""
        m = self.member(truck_id)
        cap = m.payload_capacity_m3 if m.payload_capacity_m3 > 0 else float("inf")
        loaded = max(0.0, min(float(vol_m3), cap - m.payload_m3))
        m.payload_m3 += loaded
        self._bump()
        return loaded

    def dump_truck(self, truck_id: str, zone_id: str, *,
                   require_in_zone: bool = True, zone_tol_m: float = 3.0) -> float:
        """運搬車の積載を排土ゾーンへ降ろす。降ろした量を返し payload を 0 に。

        require_in_zone=True のとき、トラックの**実 pose が排土ゾーン付近に在ること**を検証してから
        計上する。ゾーン外で呼ばれた場合 (= 別地点で誤って vessel を傾けた等) は**計上せず 0 を返し
        payload も維持**する (open-loop 会計が実位置と無関係に「指定排土ゾーンへ排土」と誤計上するのを防ぐ。
        トラックは「積載済み」のまま残り、正しくゾーンへ移動して再 dump すればリカバリできる)。
        pose 未追跡 (has_pose=False) のときは検証不能なので従来どおり計上する。
        """
        m = self.member(truck_id)
        z = self.site.get(zone_id)
        if require_in_zone and z is not None and m.has_pose:
            dist = math.hypot(m.x - z.center_xy[0], m.y - z.center_xy[1])
            if dist > z.radius_m + zone_tol_m:
                logger.warning(
                    "[world] dump_truck: %s は排土ゾーン %s の外で排土を試みた "
                    "(dist=%.1fm > r=%.1f+tol=%.1f) — 計上せず payload 維持 (%.2f m3)。"
                    "正しいゾーンへ移動してから dump すること。",
                    truck_id, zone_id, dist, z.radius_m, zone_tol_m, m.payload_m3)
                return 0.0
        dumped = m.payload_m3
        if z is not None:
            z.moved_volume_m3 += dumped
        m.payload_m3 = 0.0
        self._bump()
        return dumped

    def truck_full(self, truck_id: str, frac: float = 0.95) -> bool:
        """容量の frac 以上積んでいれば満載とみなす (容量未設定なら False)。"""
        m = self.member(truck_id)
        return m.payload_capacity_m3 > 0 and m.payload_m3 >= m.payload_capacity_m3 * frac

    def job_progress(self, dump_zone_id: str = "") -> dict:
        """排土ゾーンの達成量/目標/比率/完了フラグ。"""
        z = self.site.get(dump_zone_id)
        if z is None:
            return {"moved_m3": 0.0, "target_m3": 0.0, "ratio": 0.0, "done": False}
        ratio = (z.moved_volume_m3 / z.target_volume_m3) if z.target_volume_m3 > 0 else 0.0
        return {"moved_m3": round(z.moved_volume_m3, 3), "target_m3": round(z.target_volume_m3, 3),
                "ratio": round(ratio, 3), "done": z.target_volume_m3 > 0 and z.moved_volume_m3 >= z.target_volume_m3}

    def _bump(self) -> None:
        self.version_seq += 1
        self._dirty = True

    def declare_site_zone(self, zone_id: str | None) -> bool:
        """Expose a Site-interpreted semantic area in fusion_viz.

        ConstructionSite.zones is an internal catalog used for reasoning and
        WorkOrder resolution. fusion_viz should show only areas the Site has
        actually integrated into the current task context.
        """
        if not zone_id or zone_id not in self.site.zones or zone_id in self.visible_zone_ids:
            return False
        self.visible_zone_ids.add(zone_id)
        self._bump()
        return True

    def declare_site_zones(self, zone_ids: list[str | None]) -> int:
        n = 0
        for zone_id in zone_ids:
            n += int(self.declare_site_zone(zone_id))
        return n

    def terrain_viz(self, max_per_side: int = 180) -> dict | None:
        """地形 DEM を fusion_viz 用に**規則格子 (heightfield)** で返す or None。

        fusion_viz アドオンがこの格子を三角形分割し、頂点法線付きの滑らかなメッシュとして
        描画する (各セルを平らな cube で描く旧方式の階段状を解消)。既知セルの bbox に絞り、
        1 辺が `max_per_side` 頂点以下になるよう間引く。未知セルは `unknown` sentinel。
        返り値: {origin:[x,y], cell_x, cell_y, rows, cols, unknown, heights:[row-major rows*cols]}。
        """
        g = self.terrain
        known = ~np.isnan(g.height)
        if not known.any():
            return None
        ys, xs = np.where(known)
        r0, r1 = int(ys.min()), int(ys.max()) + 1
        c0, c1 = int(xs.min()), int(xs.max()) + 1
        sub = g.height[r0:r1, c0:c1]
        sr = max(1, int(math.ceil((r1 - r0) / max_per_side)))
        sc = max(1, int(math.ceil((c1 - c0) / max_per_side)))
        grid = sub[::sr, ::sc]
        rows, cols = grid.shape
        sentinel = -1.0e9
        filled = np.where(np.isnan(grid), sentinel, grid)
        return {
            "origin": [round(float(g.origin_xy[0] + c0 * g.cell_size_m), 3),
                       round(float(g.origin_xy[1] + r0 * g.cell_size_m), 3)],
            "cell_x": round(float(g.cell_size_m * sc), 4),
            "cell_y": round(float(g.cell_size_m * sr), 4),
            "rows": int(rows), "cols": int(cols),
            "unknown": sentinel,
            "heights": [round(float(v), 3) for v in filled.flatten()],
        }

    def _machine_obstacles_viz(self) -> list[dict[str, Any]]:
        """Planning clearance circles for tracked machines, for fusion_viz."""
        from .canvas import obstacle_radius

        out: list[dict[str, Any]] = []
        for m in self.fleet.values():
            if not m.has_pose:
                continue
            out.append({
                "obstacle_id": f"machine:{m.machine_id}",
                "kind": "machine",
                "machine_id": m.machine_id,
                "label": m.label or m.machine_id,
                "x": round(float(m.x), 3),
                "y": round(float(m.y), 3),
                "z": round(float(m.z), 3),
                "r": round(float(obstacle_radius(m.machine_id)), 3),
            })
        return out

    @staticmethod
    def _circle_obstacles_viz(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, o in enumerate(items or []):
            try:
                item: dict[str, Any] = {
                    "obstacle_id": str(o.get("obstacle_id") or o.get("machine_id") or f"obstacle:{i}"),
                    "kind": str(o.get("kind") or "obstacle"),
                    "machine_id": str(o.get("machine_id") or ""),
                    "label": str(o.get("label") or o.get("machine_id") or o.get("kind") or f"obstacle:{i}"),
                    "x": round(float(o["x"]), 3),
                    "y": round(float(o["y"]), 3),
                    "z": round(float(o.get("z", 0.0)), 3),
                    "r": round(float(o.get("r", 1.0)), 3),
                }
            except (KeyError, TypeError, ValueError):
                continue
            if "slope_deg" in o:
                try:
                    item["slope_deg"] = round(float(o["slope_deg"]), 2)
                except (TypeError, ValueError):
                    pass
            out.append(item)
        return out

    @staticmethod
    def _reservations_viz(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, r in enumerate(items or []):
            try:
                out.append({
                    "reservation_id": str(r.get("resource_id") or f"reservation:{i}"),
                    "holder_id": str(r.get("holder_id") or ""),
                    "label": str(r.get("resource_id") or f"reservation:{i}"),
                    "x": round(float(r["x"]), 3),
                    "y": round(float(r["y"]), 3),
                    "z": round(float(r.get("z", 0.0)), 3),
                    "r": round(float(r.get("r", 1.0)), 3),
                })
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def to_viz_dict(
        self,
        include_terrain: bool = True,
        *,
        no_go_obstacles: list[dict[str, Any]] | None = None,
        reservations: list[dict[str, Any]] | None = None,
        include_requested_goal_markers: bool = False,
        mean_field: dict[str, Any] | None = None,
        camera_pose: dict[str, Any] | None = None,
    ) -> dict:
        """fusion_viz(:8101) へ POST する JSON 契約 (前方互換)。"""
        machines = []
        for m in self.fleet.values():
            machines.append({
                "machine_id": m.machine_id,
                "machine_type": m.machine_type,
                "pose": {"x": round(m.x, 4), "y": round(m.y, 4), "z": round(m.z, 4),
                         "quat": {"x": m.quat[0], "y": m.quat[1], "z": m.quat[2], "w": m.quat[3]}},
                "joint_angles": {k: round(v, 4) for k, v in m.joints.items()},
                "phase": m.phase,
                "pointcloud": [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in m.cloud],
                "path_waypoints": [[round(x, 3), round(y, 3), 0.0] for x, y in m.path],
                "selected_goal": (
                    [round(m.selected_goal_xy[0], 3), round(m.selected_goal_xy[1], 3), 0.0]
                    if m.selected_goal_xy is not None else None
                ),
                "requested_goal": (
                    [round(m.requested_goal_xy[0], 3), round(m.requested_goal_xy[1], 3), 0.0]
                    if include_requested_goal_markers and m.requested_goal_xy is not None else None
                ),
                "goal_zone_id": m.goal_zone_id,
                "path_feasible": m.path_feasible,
                "path_slope_deg": m.path_slope_deg,
                "payload_m3": round(m.payload_m3, 3),
                "payload_capacity_m3": round(m.payload_capacity_m3, 3),
                "label": m.label or m.machine_id,
            })
        zones = []
        for z in self.site.zones.values():
            if z.zone_id not in self.visible_zone_ids:
                continue
            item: dict[str, Any] = {
                "zone_id": z.zone_id,
                "type": z.zone_type.value,
                "center": list(z.center_xy),
                "radius_m": z.radius_m,
            }
            if z.boundary_xy:
                item["boundary"] = [[x, y] for x, y in z.boundary_xy]
            zones.append(item)
        terrain_no_go = self._circle_obstacles_viz(no_go_obstacles)
        glob: dict = {
            "zones": zones,
            "obstacles": self._machine_obstacles_viz(),
            "terrain_no_go": terrain_no_go,
            "reservations": self._reservations_viz(reservations),
        }
        if include_terrain:
            terr = self.terrain_viz()
            if terr is not None:
                glob["terrain"] = terr
        if mean_field:
            glob["mean_field"] = mean_field
        out: dict[str, Any] = {
            "schema_version": VIZ_SCHEMA_VERSION,
            "world_version": {"seq": self.version_seq, "parent_seq": max(0, self.version_seq - 1)},
            "frame_id": "world",
            "machines": machines,
            "global": glob,
        }
        # 仮想カメラリグ (オプション)。指定時のみ top-level に載せる (fusion_viz が parse して追従)。
        if camera_pose:
            out["camera_pose"] = camera_pose
        return out


class WorldFusion:
    """観測 (pose / plan / cloud / Observation) を WorldModel に統合する。"""

    def __init__(self, model: WorldModel) -> None:
        self.model = model

    def _bump(self) -> None:
        self.model.version_seq += 1

    def ingest_pose(
        self, machine_id: str, x: float, y: float, z: float,
        quat: tuple[float, float, float, float], *, speed: float = 0.0,
        phase: str = "", machine_type: str = "", joints: dict[str, float] | None = None,
    ) -> None:
        m = self.model.member(machine_id)
        m.x, m.y, m.z, m.quat = x, y, z, quat
        m.speed, m.phase = speed, phase
        m.has_pose = True
        if machine_type:
            m.machine_type = machine_type
        if joints is not None:
            m.joints = joints
        self._bump()

    def ingest_plan(self, machine_id: str, waypoints: list[tuple[float, float]], *,
                    feasible: bool | None = None, slope_deg: float | None = None,
                    selected_goal: tuple[float, float] | None = None,
                    requested_goal: tuple[float, float] | None = None,
                    goal_zone_id: str = "") -> None:
        m = self.model.member(machine_id)
        m.path = list(waypoints)
        m.selected_goal_xy = selected_goal or (m.path[-1] if m.path else None)
        m.requested_goal_xy = requested_goal
        m.goal_zone_id = str(goal_zone_id or "")
        m.path_feasible = feasible
        m.path_slope_deg = slope_deg
        if m.goal_zone_id and m.goal_zone_id in self.model.site.zones:
            self.model.visible_zone_ids.add(m.goal_zone_id)
        self._bump()

    def ingest_cloud(self, machine_id: str, cloud) -> None:  # noqa: ANN001
        pts = cloud.tolist() if isinstance(cloud, np.ndarray) else list(cloud)
        self.model.member(machine_id).cloud = [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
        self._bump()

    def ingest_observation(self, obs) -> None:  # noqa: ANN001 - world_model_pb2.Observation
        """CAP Observation の ObservedHeight を terrain grid へ fuse (seam, 次段で viz)。"""
        for h in getattr(obs, "heights", []):
            self.model.terrain.upsert(h.x, h.y, h.height_m, getattr(h, "frame_confidence", 1.0))
        self._bump()


def slope_deg_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    return math.degrees(max(abs(roll), abs(pitch)))
