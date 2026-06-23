"""CooperativeSkill — 複数機が協調する1スキルの抽象 (「スキル=1機専有」の固定観念を外す)。

単機スキル (skills/) は 1 機の HAL を駆動するが、現場には**本質的に複数機が必要で、開始/終了を
参加機横断で判定すべき**作業がある (例: 掘削機が運搬車を満載にする積込 = loader+receiver の協調)。
これを 1 級市民として持つ:

- `CooperativeSkillSpec` : 協調スキルの宣言 (name / roles=役割→機種 / runner=協調手順)。
- `Coordinator`         : runner が使う Site の能力 (協調配置選択/dispatch/待機/観測)。Site の WorldModel を
                          共有状態 (irvs の global blackboard 相当) とし、調停役として振る舞う。
- `CoopResult`          : 協調実行の結果 (成功可否は**参加機横断の共同条件**で判定)。

runner は Coordinator 経由で各ロールへ単機スキルを dispatch しつつ、共同 precondition (全機 ready) /
協調実行 / 共同 postcondition (例: 満載) を判定する。Site (戦略 LLM) は run_cooperative_skill ツールで
これを1つの高レベルプリミティブとして発動する (協調の機構は本抽象に隠蔽 = 再利用可能)。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from cap_bench.machine_profiles import profile_for

logger = logging.getLogger(__name__)


@dataclass
class CoopResult:
    """協調スキルの結果。success は参加機横断の共同条件 (例: 受け手満載) で判定する。"""

    success: bool
    detail: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CooperativeSkillSpec:
    """N 機協調スキルの宣言。

    roles: 役割名 → 要求機種/能力ヒント (例 {"loader": "excavator", "receiver": "dump_truck"})。
    runner: async (Coordinator, bindings) -> CoopResult。bindings は役割名→machine_id の実束縛。
    """

    name: str
    roles: dict[str, str]
    description: str
    runner: Callable[[Coordinator, dict[str, str]], Awaitable[CoopResult]]


class Coordinator:
    """CooperativeSkill の runner が使う Site 能力の調停インタフェース。

    Site の WorldModel を共有状態 (irvs global blackboard 相当) とし、_site_tools の検証済み
    プリミティブ (dispatch / wait_for_progress) を再利用し、協調配置はこの層で選ぶ。
    _site_tools は本モジュールを遅延 import するため、ここでの import も __init__ 内に置き循環を避ける。
    """

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._site = ctx.extra["site"]
        from cap_bench.site_agents import _site_tools as st
        self._st = st
        # (resource_id, holder) -> reservation_id。**holder 込みのキー**にすることで、並行する
        # carrier_worker タスクが同一 Coordinator を共有しても互いの rid を上書き/取り違え解放しない
        # (resource_id だけのキーだと、後発 carrier の reserve が先発の rid を踏み、finally の release が
        #  別 carrier の予約を解放してしまうバグがあった)。
        self._held: dict[tuple[str, str], str] = {}

    # zx200 URDF FK + mst110cr bed geometry. The cooperative loading task uses
    # these only to choose an interaction arrangement; each receiver still plans
    # and drives its own route from the shared canvas.
    _LOAD_DIST_M = 7.4
    _LOAD_DIST_CANDIDATES_M = (7.4, 8.2, 6.8)
    _LOAD_BEARING_OFFSETS_RAD = (
        math.radians(90.0), math.radians(75.0), math.radians(105.0),
        math.radians(60.0), math.radians(120.0),
    )
    _BED_OFFSET_M = 2.4
    # haul 不能ポーズ (積込点には着けるが排土へ抜けられない地形の袋小路) を強く後回しにする罰則。
    # 他の全スコア項を支配する大きさにし、到達可能ポーズが必ず上位に来るようにする。
    _HAUL_UNREACHABLE_PENALTY = 2000.0

    def choose_loading_arrangement(
        self,
        loader: str,
        receiver: str,
        *,
        source_zone: str,
        dump_zone: str,
    ) -> dict[str, Any]:
        arrangements = self.choose_loading_arrangements(
            loader, receiver, source_zone=source_zone, dump_zone=dump_zone, max_candidates=1)
        assert arrangements
        return arrangements[0]

    def choose_loading_arrangements(
        self,
        loader: str,
        receiver: str,
        *,
        source_zone: str,
        dump_zone: str,
        max_candidates: int = 5,
    ) -> list[dict[str, Any]]:
        """Choose the receiver pose for cooperative loading from areas and poses.

        Site strategy passes semantic areas (excavation/dump). This cooperative
        layer chooses the receiver's stop pose from the loader pose, bucket reach,
        receiver bed geometry, and dump-zone direction. It is deliberately not a
        Site LLM tool and not a site-authored route.
        """
        if not source_zone or not dump_zone:
            raise ValueError("source_zone and dump_zone are required for cooperative loading")
        source = self._site.world.get(source_zone)
        dz = self._site.world.get(dump_zone)
        if source is None:
            raise ValueError(f"unknown source_zone '{source_zone}'")
        if dz is None:
            raise ValueError(f"unknown dump_zone '{dump_zone}'")

        wm = self._site.world_model
        exc = wm.member(loader)
        if getattr(exc, "has_pose", False):
            ex, ey = float(exc.x), float(exc.y)
            qx, qy, qz, qw = exc.quat
            yaw_e = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            pose_source = "tracked_loader_pose"
        else:
            ex, ey = source.center_xy
            pose_source = "source_zone_center"
            yaw_e = math.atan2(dz.center_xy[1] - ey, dz.center_xy[0] - ex)

        receiver_radius, obstacles = self._loading_obstacles(
            loader=loader, receiver=receiver, loader_xy=(ex, ey))
        bed_facing_yaw = float(getattr(profile_for(receiver), "loading_bed_facing_yaw_rad", math.pi))
        # Pass 1: enumerate ring candidates and their geometric scores (no reachability yet).
        candidates: list[dict[str, Any]] = []
        for side in (1.0, -1.0):
            for dist_m in self._LOAD_DIST_CANDIDATES_M:
                for offset in self._LOAD_BEARING_OFFSETS_RAD:
                    swing_to = side * offset
                    bearing = yaw_e + swing_to
                    rx = ex + dist_m * math.cos(bearing)
                    ry = ey + dist_m * math.sin(bearing)
                    angle_receiver_to_loader = math.atan2(ey - ry, ex - rx)
                    receiver_yaw = self._norm_angle(angle_receiver_to_loader - bed_facing_yaw)
                    clearance, blocker = self._candidate_clearance(rx, ry, receiver_radius, obstacles)
                    d_to_dump = math.hypot(rx - dz.center_xy[0], ry - dz.center_xy[1])
                    source_clearance = math.hypot(rx - source.center_xy[0], ry - source.center_xy[1]) - source.radius_m
                    # Clear primary 90-degree candidates should beat tiny dump-distance gains from angled poses.
                    angle_penalty = 20.0 * abs(abs(swing_to) - (math.pi / 2.0))
                    dist_penalty = 20.0 * abs(dist_m - self._LOAD_DIST_M)
                    blocked_penalty = 1000.0 if clearance < 0.0 else 0.0
                    source_penalty = max(0.0, -source_clearance) * 5.0
                    clearance_bonus = 10.0 * min(clearance, 1.0)
                    base_score = -blocked_penalty + clearance_bonus - d_to_dump - angle_penalty - dist_penalty - source_penalty
                    candidates.append({
                        "side": side,
                        "bearing": bearing,
                        "rx": rx,
                        "ry": ry,
                        "receiver_yaw": receiver_yaw,
                        "bed_facing_yaw": bed_facing_yaw,
                        "swing_to": swing_to,
                        "dist_m": dist_m,
                        "clearance_m": clearance,
                        "nearest_blocker": blocker,
                        "_base_score": base_score,
                    })
        # Pass 2: penalise poses from which the dump is not reachable over static terrain
        # (a loading spot you cannot haul out of). One flood-fill from the dump covers all.
        static_obstacles = [o for o in obstacles if not o.get("transient")]
        reachable = self._dump_reachable(
            [(c["rx"], c["ry"]) for c in candidates],
            static_obstacles, dz.center_xy, receiver_radius)
        scored: list[tuple[float, dict[str, Any]]] = []
        for cand, reach in zip(candidates, reachable):
            cand["haul_reachable"] = bool(reach)
            score = cand.pop("_base_score") - (0.0 if reach else self._HAUL_UNREACHABLE_PENALTY)
            scored.append((score, cand))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            self._format_loading_arrangement(
                selected,
                loader=loader,
                receiver=receiver,
                source_zone=source_zone,
                dump_zone=dump_zone,
                pose_source=pose_source,
            )
            for _score, selected in scored[:max(1, int(max_candidates))]
        ]

    def _format_loading_arrangement(
        self,
        selected: dict[str, Any],
        *,
        loader: str,
        receiver: str,
        source_zone: str,
        dump_zone: str,
        pose_source: str,
    ) -> dict[str, Any]:
        side = float(selected["side"])
        rx = float(selected["rx"])
        ry = float(selected["ry"])
        receiver_yaw = float(selected["receiver_yaw"])
        swing_to = float(selected["swing_to"])
        dist_m = float(selected["dist_m"])
        bed_dist = dist_m - self._BED_OFFSET_M
        return {
            "loader": loader,
            "receiver": receiver,
            "source_zone": source_zone,
            "dump_zone": dump_zone,
            "pose_source": pose_source,
            "receiver_x": round(float(rx), 3),
            "receiver_y": round(float(ry), 3),
            "receiver_yaw": round(float(receiver_yaw), 4),
            "loader_swing_to_rad": round(float(swing_to), 4),
            "bed_dist_from_loader_m": round(float(bed_dist), 2),
            "bed_facing_yaw_rad": round(float(selected["bed_facing_yaw"]), 4),
            "selected_side": "left" if side > 0 else "right",
            "receiver_clearance_m": round(float(selected["clearance_m"]), 2),
            "nearest_blocker": selected["nearest_blocker"],
        }

    def _loading_obstacles(
        self, *, loader: str, receiver: str, loader_xy: tuple[float, float],
    ) -> tuple[float, list[dict[str, Any]]]:
        from cap_bench.world_model.canvas import obstacle_radius
        from cap_bench.world_model.terrain import slope_no_go_obstacles

        receiver_radius = obstacle_radius(receiver)
        wm = self._site.world_model
        obstacles: list[dict[str, Any]] = []
        targets = getattr(self._site, "_fusion_machine_ids", None) or getattr(self._site, "_targets", [])
        for mid in targets:
            if mid == receiver:
                continue
            m = wm.member(mid)
            if not getattr(m, "has_pose", False):
                continue
            obstacles.append({
                "id": mid,
                "x": float(m.x),
                "y": float(m.y),
                "r": obstacle_radius(mid),
                # 他機 (loader 以外) は走行中に動くので haul 到達性判定からは除外する。
                "transient": mid != loader,
            })
        terrain = getattr(wm, "terrain", None)
        settings = getattr(self._site, "_settings", None)
        if terrain is not None and settings is not None:
            for o in slope_no_go_obstacles(
                terrain,
                max_slope_deg=float(getattr(settings, "terrain_no_go_slope_deg", 30.0)),
                tile_size_m=float(getattr(settings, "terrain_no_go_tile_m", 2.0)),
                max_obstacles=int(getattr(settings, "terrain_no_go_max_obstacles", 512)),
                eval_scale_m=float(getattr(settings, "terrain_no_go_eval_scale_m", 3.0)),
            ):
                try:
                    obstacles.append({
                        "id": str(o.get("machine_id") or o.get("kind") or "terrain"),
                        "x": float(o["x"]),
                        "y": float(o["y"]),
                        "r": float(o.get("r", 1.0)),
                        "transient": False,  # 地形 no-go は静的
                    })
                except (KeyError, TypeError, ValueError):
                    continue
        if not any(o["id"] == loader for o in obstacles):
            obstacles.append({"id": loader, "x": float(loader_xy[0]), "y": float(loader_xy[1]),
                              "r": obstacle_radius(loader), "transient": False})
        return receiver_radius, obstacles

    @staticmethod
    def _candidate_clearance(
        x: float, y: float, receiver_radius: float, obstacles: list[dict[str, Any]],
    ) -> tuple[float, str | None]:
        best_clearance = float("inf")
        blocker: str | None = None
        for obs in obstacles:
            clearance = math.hypot(x - float(obs["x"]), y - float(obs["y"])) - float(obs["r"]) - receiver_radius
            if clearance < best_clearance:
                best_clearance = clearance
                blocker = str(obs["id"])
        if best_clearance == float("inf"):
            return 999.0, None
        return best_clearance, blocker

    @staticmethod
    def _dump_reachable(
        points: list[tuple[float, float]],
        static_obstacles: list[dict[str, Any]],
        dump_xy: tuple[float, float],
        receiver_radius: float,
        *,
        cell_m: float = 1.5,
        margin_m: float = 6.0,
    ) -> list[bool]:
        """Coarse occupancy-grid flood-fill from the dump over STATIC obstacles only.

        Returns one bool per point: whether a collision-free corridor to the dump
        plausibly exists from that point. Used to avoid assigning a loading pose that
        a carrier can reach but cannot haul OUT of (a terrain pocket toward the dump).
        Static obstacles only (terrain no-go + loader); transient carriers move and are
        excluded. Conservative and defensive: on any failure it returns all-True so it
        never blocks selection, and a coarse cell tends to under- rather than over-report
        reachability.
        """
        n = len(points)
        if n == 0:
            return []
        try:
            dxk, dyk = float(dump_xy[0]), float(dump_xy[1])
            obs = [(float(o["x"]), float(o["y"]), float(o["r"]) + receiver_radius)
                   for o in static_obstacles]
            xs = [p[0] for p in points] + [dxk] + [ox for ox, _, _ in obs]
            ys = [p[1] for p in points] + [dyk] + [oy for _, oy, _ in obs]
            minx, maxx = min(xs) - margin_m, max(xs) + margin_m
            miny, maxy = min(ys) - margin_m, max(ys) + margin_m
            nx = max(1, int(math.ceil((maxx - minx) / cell_m)))
            ny = max(1, int(math.ceil((maxy - miny) / cell_m)))
            if nx * ny > 40000:  # safety cap; degrade gracefully on absurd extents
                return [True] * n

            def cell(x: float, y: float) -> tuple[int, int]:
                return (min(nx - 1, max(0, int((x - minx) / cell_m))),
                        min(ny - 1, max(0, int((y - miny) / cell_m))))

            def blocked(i: int, j: int) -> bool:
                cx, cy = minx + (i + 0.5) * cell_m, miny + (j + 0.5) * cell_m
                for ox, oy, orad in obs:
                    if (cx - ox) * (cx - ox) + (cy - oy) * (cy - oy) < orad * orad:
                        return True
                return False

            free: dict[tuple[int, int], bool] = {}

            def is_free(i: int, j: int) -> bool:
                k = (i, j)
                v = free.get(k)
                if v is None:
                    v = not blocked(i, j)
                    free[k] = v
                return v

            # Flood-fill the free space reachable from the dump cell (or nearest free cell).
            start = cell(dxk, dyk)
            if not is_free(*start):
                best = None
                for i in range(nx):
                    for j in range(ny):
                        if is_free(i, j):
                            d = (i - start[0]) ** 2 + (j - start[1]) ** 2
                            if best is None or d < best[0]:
                                best = (d, (i, j))
                if best is None:
                    return [True] * n  # everything blocked -> do not filter
                start = best[1]
            seen = {start}
            stack = [start]
            while stack:
                ci, cj = stack.pop()
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < nx and 0 <= nj < ny and (ni, nj) not in seen and is_free(ni, nj):
                            seen.add((ni, nj))
                            stack.append((ni, nj))

            out: list[bool] = []
            for px, py in points:
                pi, pj = cell(px, py)
                if (pi, pj) in seen:
                    out.append(True)
                    continue
                # The pose cell itself may be inflated-blocked even when the carrier can stand
                # there; accept if any 8-neighbour free cell is in the reachable set.
                ok = any((pi + di, pj + dj) in seen
                         for di in (-1, 0, 1) for dj in (-1, 0, 1))
                out.append(ok)
            return out
        except Exception:  # noqa: BLE001 - reachability is a heuristic; never break selection
            return [True] * n

    @staticmethod
    def _norm_angle(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    def measured_bed_geometry(self, loader: str, receiver: str) -> dict[str, float] | None:
        """積込直前の両機の**実 pose** から、実際の荷台中心への swing 目標とリーチを計算する。

        choose_loading_arrangements は受け手の停車**目標**基準だが、実停車には goal 半径
        (~0.75m) + yaw 誤差が乗り、計画値のままだと放土が荷台から横にずれる (run12 で実測)。
        受け手中心から bed_facing 方向に _BED_OFFSET_M 進んだ点 = 実荷台中心を出し、
        loader の swing 角・先端リーチ・荷台中心の世界座標を返す。pose 未追跡なら None。
        """
        wm = self._site.world_model
        exc = wm.member(loader)
        rec = wm.member(receiver)
        if not (getattr(exc, "has_pose", False) and getattr(rec, "has_pose", False)):
            return None

        def _yaw(m: Any) -> float:
            qx, qy, qz, qw = m.quat
            return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        yaw_e, yaw_r = _yaw(exc), _yaw(rec)
        bed_facing = float(getattr(profile_for(receiver), "loading_bed_facing_yaw_rad", math.pi))
        bdir = yaw_r + bed_facing  # 受け手中心→荷台側 (配置選択時に loader へ向く規約) の世界方位
        bx = float(rec.x) + self._BED_OFFSET_M * math.cos(bdir)
        by = float(rec.y) + self._BED_OFFSET_M * math.sin(bdir)
        bearing = math.atan2(by - float(exc.y), bx - float(exc.x))
        out = {
            "swing_to_rad": self._norm_angle(bearing - yaw_e),
            "bed_dist_m": math.hypot(bx - float(exc.x), by - float(exc.y)),
            "bed_center_x": bx,
            "bed_center_y": by,
        }
        logger.info(
            "[coop] measured_bed_geometry: exc=(%.2f,%.2f yaw=%.3f) rec=(%.2f,%.2f yaw=%.3f) "
            "bed=(%.2f,%.2f) bearing=%.3f swing_to=%.3f dist=%.2f",
            float(exc.x), float(exc.y), yaw_e, float(rec.x), float(rec.y), yaw_r,
            bx, by, bearing, out["swing_to_rad"], out["bed_dist_m"])
        return out

    async def dispatch_and_wait(self, machine: str, skill: str, *,
                                parameters: dict | None = None, timeout: float = 240.0,
                                target_zone: str | None = None, source_zone: str | None = None,
                                destination_zone: str | None = None) -> bool:
        """machine に skill を dispatch し終端まで待つ。SUCCEEDED なら True。"""
        args: dict[str, Any] = {"machine_id": machine, "skill": skill, "parameters": parameters or {}}
        if target_zone:
            args["target_zone"] = target_zone
        if source_zone:
            args["source_zone"] = source_zone
        if destination_zone:
            args["destination_zone"] = destination_zone
        d = await self._st._dispatch(
            args, self._ctx)
        if d.is_error:
            return False
        task_id = d.payload
        w = await self._st._wait_for_progress({"task_id": task_id, "timeout_sec": timeout}, self._ctx)
        return not w.is_error

    # ── 平均場 (mean-field) の read-only 参照 ───────────────────────
    def mean_field_snapshot(self) -> dict[str, Any] | None:
        """Site (major player) が計算した最新 MeanFieldSnapshot を返す (price は進めない)。

        concurrent コーディネータの best-response scorer が、現在の混雑 shadow price を
        読んで carrier 割当を決めるのに使う。mean_field 無効/未計算なら None。
        """
        mf = getattr(self._site, "mean_field", None)
        if mf is None:
            return None
        try:
            return mf.latest()
        except Exception:  # noqa: BLE001
            return None

    def best_response_w_ext(self) -> float:
        """best-response scorer の externality 重み (price-aware assignment の A/B switch)。

        既定 1.0 (price-ON)。CAP_MEAN_FIELD_W_EXT=0 で price-OFF (混雑無視=最近傍/幾何最小に戻る)。
        """
        settings = getattr(self._site, "_settings", None)
        return float(getattr(settings, "mean_field_best_response_w_ext", 1.0)) if settings else 1.0

    def distance_to_zone(self, mid: str, zone_id: str) -> float:
        """機体の現在 pose からゾーン中心までの直線距離 [m] (scorer の route_len 近似)。

        pose 未追跡なら inf。
        """
        z = self._site.world.get(zone_id)
        m = self.member(mid)
        if z is None or not getattr(m, "has_pose", False):
            return float("inf")
        return math.hypot(float(m.x) - z.center_xy[0], float(m.y) - z.center_xy[1])

    # ── 共有状態 (WorldModel) の観測 ────────────────────────────────
    def member(self, mid: str) -> Any:
        return self._site.world_model.member(mid)

    def truck_full(self, mid: str) -> bool:
        return self._site.world_model.truck_full(mid)

    def remaining_capacity(self, mid: str) -> float:
        m = self.member(mid)
        cap = m.payload_capacity_m3
        return max(0.0, cap - m.payload_m3) if cap > 0 else 0.0

    def loader_ready_at_source(self, loader: str, source_zone: str, *, margin_m: float = 0.5) -> tuple[bool, float, float]:
        """Return whether a loader is physically at the semantic source area.

        Cooperative loading may choose a receiver pose, but it must not turn a
        loader's arbitrary current pose into a new, implicit excavation point.
        """
        z = self._site.world.get(source_zone)
        if z is None:
            raise ValueError(f"unknown source_zone '{source_zone}'")
        m = self.member(loader)
        if not getattr(m, "has_pose", False):
            return False, float("inf"), float(z.radius_m)
        dist = math.hypot(float(m.x) - z.center_xy[0], float(m.y) - z.center_xy[1])
        return dist <= float(z.radius_m) + margin_m, dist, float(z.radius_m)

    def remaining_dump_volume(self, dump_zone: str) -> float | None:
        z = self._site.world.get(dump_zone)
        if z is None or z.target_volume_m3 <= 0.0:
            return None
        return max(0.0, z.target_volume_m3 - z.moved_volume_m3)

    # ── CAP 調整層: 共有資源の予約 (Site の ReservationManager を直接裁定) ──────
    def reserve(self, resource_id: str, holder: str) -> bool:
        """共有の協調作業資源を holder のために予約する。GRANTED なら True。

        N 台運用で複数運搬車が同じ掘削エリアの協調配置へ殺到するのを防ぐ (1 台のみ GRANTED、他は DENIED)。
        予約状態は共有キャンバスに載り、非保持者の経路計画が no-go として避ける。
        """
        rm = getattr(self._site, "reservations", None)
        if rm is None:
            return True  # 予約権威が無ければ素通り (後方互換)
        import time
        import uuid

        from cap.v0.core import events_pb2, site_agent_pb2
        rid = f"{holder}-{resource_id}-{uuid.uuid4().hex[:6]}"
        # now を渡して RM の expiry 判定と権威ログ (t_wall) を wire 経路 (claude_site が now=time.time())
        # と同一規約に揃える。skill 予約は requested_window 無し = expires_at None なので失効はしない。
        st = rm.request(site_agent_pb2.ReservationRequest(
            reservation_id=rid, resource_id=resource_id, holder_id=holder, reason="cooperative_load"),
            now=time.time())
        if st.state == events_pb2.ReservationStatus.RESERVATION_STATE_GRANTED:
            self._held[(resource_id, holder)] = rid
            return True
        return False

    def release(self, resource_id: str, holder: str | None = None) -> None:
        rm = getattr(self._site, "reservations", None)
        if holder is not None:
            rid = self._held.pop((resource_id, holder), None)
        else:  # 後方互換: holder 未指定ならこの資源で保持中の予約を一つ解放する
            key = next((k for k in self._held if k[0] == resource_id), None)
            rid = self._held.pop(key, None) if key is not None else None
        if rm is None or rid is None:
            return
        import time

        from cap.v0.core import site_agent_pb2
        rm.release(site_agent_pb2.ReservationRelease(reservation_id=rid, reason="cooperative_load done"),
                   now=time.time())

    def handover_or_release(self, resource_id: str, sender: str, *,
                            now: float | None = None) -> bool:
        """積込スロットの引継ぎ。``CAP_HANDOVER_MODE=routed`` なら、待機中の peer がいれば
        検証済み typed Handover で sender→receiver に **atomic** 移譲する (本番 decentralised
        サイクルで P4 primitive を発火させる; free window なし)。それ以外 (naive/既定、または待機者
        なし) は通常 ``release`` (= release-then-reacquire; 受け手が自分の reserve ループで取り直す)。
        移譲したら True、通常 release なら False。失敗時は安全に release へフォールバック。"""
        import os
        import time
        import uuid
        rm = getattr(self._site, "reservations", None)
        _now = now if now is not None else time.time()
        if rm is not None and os.environ.get("CAP_HANDOVER_MODE", "naive") == "routed":
            waiting = rm.pending_for(resource_id, exclude=sender)
            if waiting:
                receiver = waiting[0][0]
                hm = getattr(self, "_handover_mgr", None)
                if hm is None:
                    from cap_coordination_kit import HandoverManager
                    hm = self._handover_mgr = HandoverManager(rm, atomic=True)
                rid = f"{receiver}-{resource_id}-{uuid.uuid4().hex[:6]}"
                if (hm.initiate(sender, resource_id, receiver, now=_now)
                        and hm.ack(resource_id, now=_now)
                        and hm.begin(resource_id, receiver_reservation_id=rid, now=_now)
                        and hm.complete(resource_id, now=_now)):
                    hm.cleanup(resource_id, now=_now)
                    self._held.pop((resource_id, sender), None)
                    self._held[(resource_id, receiver)] = rid   # 受け手が保持者 (idempotent reserve で確認)
                    return True
                # initiate/ack/begin/complete が前提を満たさなければ通常 release に落とす
        self.release(resource_id, sender)
        return False

    def handover_log(self) -> list[dict[str, Any]]:
        """配線した typed Handover の遷移ログ (witness/oracle 用; 未発火なら空)。"""
        hm = getattr(self, "_handover_mgr", None)
        return hm.log() if hm is not None else []
