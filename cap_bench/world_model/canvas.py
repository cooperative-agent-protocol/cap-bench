"""共有「計算キャンバス」 — 経路計画の土台となる現場の一元スナップショット。

設計 (オペレータ自律経路計画):
- **監督 (Site)** は現場の権威 WorldModel (実世界 pose を FusionService が流し込む) から
  キャンバス = {Site が宣言した作業エリア + 全機の現在位置を障害物円にしたもの} を組み立て、
  ~2Hz で dashboard へ publish する。
  「経路計画の計算基盤を全体で一つ持つ」= このキャンバスが唯一の共有substrate。
- **各オペレータ (Machine cognitive)** はこのキャンバスを `fetch_canvas` で参照しに行き、
  自分の現在地→目標への回避経路を pangaea oracle で計画・走行する。
  「発動・実行はそれぞれ」= 計画の発動と走行は各機が行い、詰まれば pangaea で再計画する。

dashboard を素のリレー (POST /canvas で上書き保存、GET /canvas で最新返却) として使うので、
新サーバ/新依存は不要 (Docker の agent は httpx クライアントのみ、という既存制約に整合)。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PLAN_PROGRESS_PREFIX = "CAP_PLAN_ROUTE "

# 経路計画で他機を回避するための障害物半径 [m] (シャーシ実寸 + マージンの円近似)。
# zx200/zx120 は履帯+旋回体で大きめ (実外接 ~4.9m)、運搬車はやや小さめ。pangaea へ渡す
# no-go 半径として使う。loader は積込接近時も**通常の障害物として回避**する
# (cognitive.plan_path; loader-exclusion は貫通衝突のため撤去済)。loader 半径は実外接寄りに
# 広げ、純追従制御が near-loader waypoint で内側へ切り込んでも loader 本体へ接触しない余裕を
# 確保する。積込ポーズは 6.8-8.2m = バケット到達圏 ≒ loader フットプリント外なので、この
# 半径でも最終ポーズは成立する (到達不能候補は decentralized の pose_idx フォールバックで回避)。
MACHINE_OBS_RADIUS: dict[str, float] = {
    "zx200": 4.5, "mst110cr": 3.0, "ic120": 3.0, "zx120": 4.5, "c30r": 3.0,
}
MACHINE_OBS_RADIUS_DEFAULT = 3.0


def obstacle_radius(machine_id: str) -> float:
    return MACHINE_OBS_RADIUS.get(machine_id, MACHINE_OBS_RADIUS_DEFAULT)


def build_canvas(model: Any, machine_ids: list[str], *, seq: int = 0,
                 reservations: list[dict[str, Any]] | None = None,
                 extra_obstacles: list[dict[str, Any]] | None = None,
                 mean_field: dict[str, Any] | None = None) -> dict[str, Any]:
    """WorldModel の各機 pose から共有キャンバス dict を組み立てる。

    pose 未取得 (has_pose=False) の機体は障害物に含めない (cold-start で原点デタラメ障害物を
    撒かないため)。obstacles は [{machine_id, x, y, r}]。reservations は予約済み資源
    [{resource_id, holder_id, x, y, r}] — 非保持者は経路計画でこれを no-go として避ける。
    extra_obstacles は DEM 急傾斜など、機体以外の no-go 円を同じ形式で追加する。
    mean_field は MeanFieldSnapshot (zone/edge field + shadow price)。Phase A は観測のみだが、
    Phase B で機体の plan_path が edge/zone price を best-response コストに使う。
    """
    zones: list[dict[str, Any]] = []
    site = getattr(model, "site", None)
    visible = getattr(model, "visible_zone_ids", set())
    for z in getattr(site, "zones", {}).values() if site is not None else []:
        if z.zone_id not in visible:
            continue
        item: dict[str, Any] = {
            "zone_id": str(z.zone_id),
            "type": str(z.zone_type.value),
            "center": [round(float(z.center_xy[0]), 3), round(float(z.center_xy[1]), 3)],
            "radius_m": round(float(z.radius_m), 3),
        }
        if getattr(z, "boundary_xy", None):
            item["boundary"] = [[round(float(x), 3), round(float(y), 3)] for x, y in z.boundary_xy]
        zones.append(item)

    obstacles: list[dict[str, Any]] = []
    for mid in machine_ids:
        try:
            m = model.member(mid)
        except Exception:  # noqa: BLE001
            continue
        if not getattr(m, "has_pose", False):
            continue
        obstacles.append({
            "machine_id": mid,
            "x": round(float(m.x), 3),
            "y": round(float(m.y), 3),
            "r": obstacle_radius(mid),
        })
    for o in extra_obstacles or []:
        try:
            item: dict[str, Any] = {
                "machine_id": str(o.get("machine_id") or o.get("kind") or "obstacle"),
                "x": round(float(o["x"]), 3),
                "y": round(float(o["y"]), 3),
                "r": round(float(o.get("r", 1.0)), 3),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if "kind" in o:
            item["kind"] = str(o["kind"])
        if "slope_deg" in o:
            try:
                item["slope_deg"] = round(float(o["slope_deg"]), 2)
            except (TypeError, ValueError):
                pass
        obstacles.append(item)
    out = {"schema_version": SCHEMA_VERSION, "seq": seq, "zones": zones, "obstacles": obstacles,
           "reservations": list(reservations or [])}
    if mean_field:
        out["mean_field"] = mean_field
    return out


_DUMP_ZONE_TYPES = {"DUMP", "DUMP_POINT"}


def build_job_progress(model: Any, machine_ids: list[str], *, seq: int = 0) -> dict[str, Any]:
    """job 進捗を dump zone ごとの moved/target/ratio/done + carrier payload にまとめる。

    soak / 監視が `GET /job_progress` で完走判定 (done) に使う。`done` は **delivered volume 基準**
    (target>0 の全 DUMP zone が moved>=target)。可視 zone のみ対象。pose 未追跡 carrier も payload は返す。
    """
    site = getattr(model, "site", None)
    visible = getattr(model, "visible_zone_ids", set())
    zones: list[dict[str, Any]] = []
    targets_done: list[bool] = []
    for z in getattr(site, "zones", {}).values() if site is not None else []:
        if str(z.zone_type.value) not in _DUMP_ZONE_TYPES or z.zone_id not in visible:
            continue
        jp = model.job_progress(z.zone_id) if hasattr(model, "job_progress") else {}
        item = {"zone_id": str(z.zone_id), "moved_m3": jp.get("moved_m3", 0.0),
                "target_m3": jp.get("target_m3", 0.0), "ratio": jp.get("ratio", 0.0),
                "done": bool(jp.get("done", False))}
        zones.append(item)
        if float(item["target_m3"]) > 0.0:
            targets_done.append(item["done"])
    carriers: list[dict[str, Any]] = []
    for mid in machine_ids:
        try:
            m = model.member(mid)
        except Exception:  # noqa: BLE001
            continue
        cap = float(getattr(m, "payload_capacity_m3", 0.0) or 0.0)
        if cap > 0.0:
            carriers.append({"machine_id": mid, "payload_m3": round(float(getattr(m, "payload_m3", 0.0)), 3),
                             "capacity_m3": round(cap, 3)})
    done = bool(targets_done) and all(targets_done)
    return {"schema_version": SCHEMA_VERSION, "seq": seq, "done": done,
            "dump_zones": zones, "carriers": carriers}


class CanvasPublisher:
    """Site 側: WorldModel から共有キャンバスを組み立て dashboard (/canvas) へ publish する。

    FusionService の tick から呼ばれ、内部で hz にスロットルする (pose は毎 tick 更新されるが
    キャンバスは ~2Hz で十分。経路計画は秒オーダの判断なので)。
    """

    def __init__(self, dashboard_url: str, machine_ids: list[str], *, hz: float = 2.0,
                 reservation_provider: Any = None, extra_obstacle_provider: Any = None,
                 mean_field_provider: Any = None) -> None:
        self._url = dashboard_url.rstrip("/") + "/canvas"
        self._jp_url = dashboard_url.rstrip("/") + "/job_progress"
        self._machine_ids = list(machine_ids)
        self._min_interval = 1.0 / max(0.1, hz)
        self._seq = 0
        self._last_t: float | None = None
        self._client: Any = None  # 遅延生成 (httpx import を publish 時まで遅らせる)
        # 予約済み資源を幾何付きで返す callable () -> [{resource_id, holder_id, x, y, r}]。無ければ None。
        self._reservation_provider = reservation_provider
        # DEM 急傾斜などの非機体 no-go を返す callable () -> [{machine_id, kind, x, y, r}]。
        self._extra_obstacle_provider = extra_obstacle_provider
        # MeanFieldSnapshot を返す callable (model) -> dict。無ければ None (mean_field 非搭載)。
        self._mean_field_provider = mean_field_provider

    async def publish(self, model: Any) -> None:
        loop = asyncio.get_event_loop()
        now = loop.time()
        if self._last_t is not None and now - self._last_t < self._min_interval:
            return
        self._last_t = now
        self._seq += 1
        reservations = None
        if self._reservation_provider is not None:
            try:
                reservations = self._reservation_provider()
            except Exception:  # noqa: BLE001
                reservations = None
        extra_obstacles = None
        if self._extra_obstacle_provider is not None:
            try:
                extra_obstacles = self._extra_obstacle_provider()
            except Exception:  # noqa: BLE001
                extra_obstacles = None
        mean_field = None
        if self._mean_field_provider is not None:
            try:
                mean_field = self._mean_field_provider(model)
            except Exception:  # noqa: BLE001
                mean_field = None
        canvas = build_canvas(
            model, self._machine_ids, seq=self._seq,
            reservations=reservations, extra_obstacles=extra_obstacles,
            mean_field=mean_field,
        )
        try:
            if self._client is None:
                import httpx
                self._client = httpx.AsyncClient(timeout=2.0)
            await self._client.post(self._url, json=canvas)
        except Exception:  # noqa: BLE001 - キャンバス publish 失敗は致命ではない (機体は前回値/avoid で計画)
            logger.debug("[canvas] publish failed (continuing)", exc_info=True)
        # job 進捗も同じ throttle/client で push (soak/監視が完走判定に GET する)。失敗は致命でない。
        try:
            jp = build_job_progress(model, self._machine_ids, seq=self._seq)
            await self._client.post(self._jp_url, json=jp)
        except Exception:  # noqa: BLE001
            logger.debug("[canvas] job_progress publish failed (continuing)", exc_info=True)

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                pass


async def fetch_canvas(dashboard_url: str) -> dict[str, Any]:
    """Machine 側: dashboard (/canvas) から最新の共有キャンバスを取得する。

    取得失敗 (dashboard 未起動/ネットワーク) は致命でない — 空 dict を返し、呼び側は
    avoid ヒントのみ / 障害物無しで計画する (best-effort)。
    """
    if not dashboard_url:
        return {}
    try:
        import httpx
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(dashboard_url.rstrip("/") + "/canvas")
            if r.status_code == 200:
                return r.json() or {}
    except Exception:  # noqa: BLE001
        logger.debug("[canvas] fetch failed (continuing with no shared obstacles)", exc_info=True)
    return {}
