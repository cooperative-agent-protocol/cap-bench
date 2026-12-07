"""Shared "compute canvas" — a single unified site snapshot that path planning builds on.

Design (operator-autonomous path planning):
- The **Site (supervisor)** assembles the canvas from the authoritative site WorldModel
  (real-world poses streamed in by FusionService): canvas = {work areas declared by the Site
  + every machine's current position turned into an obstacle circle}, and publishes it to the
  dashboard at ~2Hz.
  "Hold one shared compute substrate for path planning across the whole fleet" = this canvas
  is the single shared substrate.
- **Each operator (Machine cognitive)** fetches this canvas via `fetch_canvas` and plans/drives
  an avoidance path from its current position to its goal using the path-planning oracle.
  "Triggering and execution are per-machine" = each machine triggers planning and drives, and
  replans with the oracle if it gets stuck.

The dashboard is used as a plain relay (POST /canvas overwrites the stored value, GET /canvas
returns the latest), so no new server/dependency is needed (consistent with the existing
constraint that the Docker agent only has an httpx client).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PLAN_PROGRESS_PREFIX = "CAP_PLAN_ROUTE "

# Obstacle radius [m] used to avoid other machines during path planning (circular approximation
# of the real chassis footprint + margin). zx200/zx120 are larger because of tracks + slewing
# body (real circumscribed ~4.9m); carriers are a bit smaller. Used as the no-go radius passed
# to the path planner. The loader is also **avoided as a normal obstacle** even when approaching for
# loading (cognitive.plan_path; the loader-exclusion was removed because it caused pass-through
# collisions). The loader radius is widened toward its real circumscribed size so that even when
# pure-pursuit control cuts inward at a near-loader waypoint, there is enough margin not to touch
# the loader body. The loading pose sits at 6.8-8.2m = the bucket reach envelope ≒ outside the
# loader footprint, so the final pose is still feasible at this radius (unreachable candidates are
# handled by the decentralized pose_idx fallback).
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
    """Assemble the shared canvas dict from each machine's pose in the WorldModel.

    Machines without a pose yet (has_pose=False) are not included as obstacles (so that we don't
    scatter bogus origin obstacles at cold-start). obstacles is [{machine_id, x, y, r}].
    reservations is the reserved resources [{resource_id, holder_id, x, y, r}] — non-holders avoid
    these as no-go during path planning. extra_obstacles adds non-machine no-go circles in the same
    format, e.g. steep DEM slopes. mean_field is a MeanFieldSnapshot (zone/edge field + shadow
    price). Phase A is observation only, but in Phase B each machine's plan_path uses the edge/zone
    price as a best-response cost.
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
    """Summarize job progress per dump zone as moved/target/ratio/done + carrier payload.

    Used by soak / monitoring via `GET /job_progress` to decide completion (done). `done` is
    **based on delivered volume** (every DUMP zone with target>0 has moved>=target). Only visible
    zones are considered. Carriers without a tracked pose still have their payload returned.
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
    """Site side: assembles the shared canvas from the WorldModel and publishes it to the
    dashboard (/canvas).

    Called from FusionService's tick and internally throttled to hz (poses update every tick, but
    ~2Hz is enough for the canvas, since path planning is a seconds-scale decision).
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
        self._client: Any = None  # lazily created (defer the httpx import until publish time)
        # callable returning reserved resources with geometry () -> [{resource_id, holder_id, x, y, r}]. None if absent.
        self._reservation_provider = reservation_provider
        # callable returning non-machine no-go circles such as steep DEM slopes () -> [{machine_id, kind, x, y, r}].
        self._extra_obstacle_provider = extra_obstacle_provider
        # callable returning a MeanFieldSnapshot (model) -> dict. None if absent (mean_field not enabled).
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
        except Exception:  # noqa: BLE001 - a canvas publish failure is not fatal (machines plan from the last value / avoid hints)
            logger.debug("[canvas] publish failed (continuing)", exc_info=True)
        # Push job progress over the same throttle/client (soak/monitoring GETs it to decide completion). A failure is not fatal.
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
    """Machine side: fetch the latest shared canvas from the dashboard (/canvas).

    A fetch failure (dashboard not running / network) is not fatal — returns an empty dict, and the
    caller plans with avoid hints only / no obstacles (best-effort).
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
