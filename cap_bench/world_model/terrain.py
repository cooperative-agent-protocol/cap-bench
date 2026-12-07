"""Loader that streams site terrain (DEM) into WorldModel.terrain (ConfidenceGrid).

The baseline simulator uses flat ground with no exteroceptive sensors, so slope does not come from sensing.
Following the legacy idea of a "pre-surveyed per-site terrain grid", we supply the terrain here:
- synthetic planar slope (for demos/tests): "slope:<deg>[:<heading_deg>]"
- heightmap file: .npy / .csv (2D height array)
- "flat" / "" : do nothing (flat ground)

Once terrain is loaded, slope_between() returns a gradient and the MuJoCo dynamic
feasibility check fires. In the future, LiDAR fused terrain (ingest_observation) will overwrite/
complement this.
"""

from __future__ import annotations

import json
import logging
import math
import os

import numpy as np

from .grid import ConfidenceGrid
from .world_model import WorldModel

logger = logging.getLogger(__name__)


def ingest_terrain_dem(world_model: WorldModel, dem_json: str) -> int:
    """Ingest the DEM JSON published by the physics simulator's TerrainDEMPublisher (ROS topic /terrain/dem)
    into WorldModel.terrain (ConfidenceGrid). Returns the number of ingested cells.

    This is the intended path for "automatically receiving the real-world (Unity) terrain at Play
    time". The Unity side (Assets/Scripts/TerrainDEMPublisher.cs in the sensor-publishers PR)
    grid-samples the Terrain heightmap to simulate a drone SfM survey DEM, and cap fuses this to use
    for route-feasibility checking.

    JSON format: {"cells":[{"x":..,"y":..,"height_m":..}, ...], "cell_size_m": <m>, "cell_count": n}
    (x,y are the horizontal coordinates in the ROS frame converted by the publisher, height_m is the
    height). Reconstruct the grid from the cell bbox and fill it.
    """
    try:
        d = json.loads(dem_json) if isinstance(dem_json, str) else dem_json
    except (ValueError, TypeError):
        logger.warning("[terrain] ingest_terrain_dem: invalid JSON", exc_info=True)
        return 0
    cells = d.get("cells") or []
    if not cells:
        return 0
    cell = float(d.get("cell_size_m", world_model.terrain.cell_size_m) or 0.5)
    xs = [float(c["x"]) for c in cells]
    ys = [float(c["y"]) for c in cells]
    min_x, min_y = min(xs), min(ys)
    cols = int(round((max(xs) - min_x) / cell)) + 1
    rows = int(round((max(ys) - min_y) / cell)) + 1
    arr = np.full((rows, cols), np.nan, dtype=np.float32)
    for c in cells:
        j = int(round((float(c["x"]) - min_x) / cell))
        i = int(round((float(c["y"]) - min_y) / cell))
        if 0 <= i < rows and 0 <= j < cols:
            arr[i, j] = float(c["height_m"])
    fill_from_array(world_model.terrain, arr, origin_xy=(min_x, min_y), cell_size_m=cell)
    world_model.terrain_version += 1
    logger.info("[terrain] DEM ingested from publisher: %d cells, %dx%d grid, cell=%.2fm, origin=(%.1f,%.1f)",
                len(cells), rows, cols, cell, min_x, min_y)
    return len(cells)


def _read_dem_meta(path: str) -> dict[str, float]:
    """Read the DEM file's sidecar `<base>.meta` (key=value).

    Picks up cell_size / origin_x / origin_z etc. written by Unity's ExportTerrainDEM.cs and places
    the real-elevation DEM into the grid at the geometrically correct resolution/origin. Empty dict
    if absent. Coordinates map Unity (x,z) horizontal plane -> cap (x,y) horizontal plane, and
    Unity y (up) -> cap height.
    """
    base = os.path.splitext(path)[0]
    meta_path = base + ".meta"
    out: dict[str, float] = {}
    if not os.path.exists(meta_path):
        return out
    try:
        with open(meta_path, encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    try:
                        out[k.strip()] = float(v.strip())
                    except ValueError:
                        pass
    except OSError:
        logger.warning("[terrain] failed to read meta sidecar %s", meta_path, exc_info=True)
    return out


def fill_plane_slope(grid: ConfidenceGrid, slope_deg: float, heading_deg: float = 0.0,
                     conf: float = 1.0) -> None:
    """Fill the entire grid with the height of a plane tilted by slope_deg in the heading direction."""
    ys, xs = np.mgrid[0:grid.rows, 0:grid.cols]
    wx = grid.origin_xy[0] + xs * grid.cell_size_m
    wy = grid.origin_xy[1] + ys * grid.cell_size_m
    hx, hy = np.cos(np.radians(heading_deg)), np.sin(np.radians(heading_deg))
    grid.height = (np.tan(np.radians(slope_deg)) * (wx * hx + wy * hy)).astype(np.float32)
    grid.confidence = np.full((grid.rows, grid.cols), conf, dtype=np.float32)


def fill_from_array(grid: ConfidenceGrid, heights: np.ndarray, *,
                    origin_xy: tuple[float, float] | None = None, cell_size_m: float | None = None) -> None:
    """Stream a 2D height array (rows, cols) into the grid."""
    arr = np.asarray(heights, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"heightmap must be 2D, got shape {arr.shape}")
    grid.height = arr
    grid.rows, grid.cols = arr.shape
    grid.confidence = np.ones_like(arr, dtype=np.float32)
    if origin_xy is not None:
        grid.origin_xy = origin_xy
    if cell_size_m is not None:
        grid.cell_size_m = cell_size_m


def _smooth_to_scale(a: np.ndarray, cell: float, eval_scale_m: float) -> np.ndarray:
    """Box-average the height field over a ~eval_scale_m window so that slope is measured as a
    **sustained gradient at the vehicle scale**.

    The raw gradient at DEM-cell granularity (0.5m) misdetects micro-terrain under the vehicle (a
    0.3m step gives central-diff ~30deg) as a steep slope. If we smooth over a window the length of
    the vehicle (~3-4m) before taking the gradient, the small bumps the vehicle can drive over are
    flattened out, leaving only the structurally undrivable sustained gradients. Separable moving
    average using numpy only (edges use edge padding).
    """
    k = max(1, int(round(float(eval_scale_m) / max(1e-6, float(cell)))))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return a
    pad = k // 2
    ker = np.ones(k, dtype=np.float64) / float(k)
    out = a.astype(np.float64)
    ap = np.pad(out, ((pad, pad), (0, 0)), mode="edge")
    out = np.apply_along_axis(lambda m: np.convolve(m, ker, mode="valid"), 0, ap)
    ap = np.pad(out, ((0, 0), (pad, pad)), mode="edge")
    out = np.apply_along_axis(lambda m: np.convolve(m, ker, mode="valid"), 1, ap)
    return out.astype(np.float32)


def slope_no_go_obstacles(
    grid: ConfidenceGrid,
    *,
    max_slope_deg: float = 30.0,
    tile_size_m: float = 2.0,
    radius_m: float = 1.25,
    max_obstacles: int = 512,
    eval_scale_m: float = 3.0,
) -> list[dict[str, float | str]]:
    """Coarsen the steep DEM cells into no-go circle obstacles for the path-planning oracle.

    The in-process A* planner does not read the height field itself, so the steep slopes of the Unity
    real-world DEM are passed as obstacles on the shared canvas. Passing them per cell would be too
    dense, so they are aggregated per tile_size_m. Slope is measured on the height field smoothed to
    eval_scale_m (vehicle scale) (= so micro-terrain is not misdetected as no-go).
    """
    h = np.asarray(grid.height, dtype=np.float32)
    if h.ndim != 2 or h.size == 0:
        return []
    finite = ~np.isnan(h)
    if grid.confidence is not None:
        finite &= np.asarray(grid.confidence) > 0.0
    if int(finite.sum()) < 4:
        return []

    med = float(np.nanmedian(h[finite]))
    filled = np.where(finite, h, med).astype(np.float32)
    cell = max(1e-6, float(grid.cell_size_m))
    filled = _smooth_to_scale(filled, cell, eval_scale_m)
    gy, gx = np.gradient(filled, cell, cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    mask = finite & np.isfinite(slope) & (slope >= float(max_slope_deg))
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return []

    tile_cells = max(1, int(round(max(cell, float(tile_size_m)) / cell)))
    buckets: dict[tuple[int, int], dict[str, float]] = {}
    for r, c in zip(rows.tolist(), cols.tolist(), strict=False):
        key = (r // tile_cells, c // tile_cells)
        b = buckets.setdefault(key, {"count": 0.0, "sum_r": 0.0, "sum_c": 0.0, "slope": 0.0})
        b["count"] += 1.0
        b["sum_r"] += float(r)
        b["sum_c"] += float(c)
        b["slope"] = max(b["slope"], float(slope[r, c]))

    origin_x, origin_y = grid.origin_xy
    obs_radius = max(float(radius_m), 0.5 * math.sqrt(2.0) * tile_cells * cell)
    out: list[dict[str, float | str]] = []
    ordered = sorted(buckets.values(), key=lambda b: (b["slope"], b["count"]), reverse=True)
    for i, b in enumerate(ordered[:max(0, int(max_obstacles))]):
        mean_r = b["sum_r"] / max(1.0, b["count"])
        mean_c = b["sum_c"] / max(1.0, b["count"])
        out.append({
            "machine_id": f"terrain-slope-{i:03d}",
            "kind": "terrain_no_go",
            "x": round(float(origin_x + mean_c * cell), 3),
            "y": round(float(origin_y + mean_r * cell), 3),
            "r": round(obs_radius, 3),
            "slope_deg": round(b["slope"], 2),
        })
    return out


def load_site_terrain(world_model: WorldModel, spec: str) -> bool:
    """Populate world_model.terrain according to spec. Returns True if something was loaded.

    spec examples: "" / "flat" (do nothing) | "slope:20" | "slope:20:90" | "/path/dem.npy" | ".../dem.csv"
    """
    if not spec or spec.strip().lower() == "flat":
        return False
    spec = spec.strip()
    grid = world_model.terrain
    try:
        if spec.startswith("slope:"):
            parts = spec.split(":")
            slope = float(parts[1])
            heading = float(parts[2]) if len(parts) > 2 else 0.0
            fill_plane_slope(grid, slope, heading)
            logger.info("[terrain] synthetic slope %.1fdeg heading %.0fdeg loaded", slope, heading)
            world_model.terrain_version += 1
            return True
        if spec.endswith((".npy", ".csv")):
            arr = np.load(spec) if spec.endswith(".npy") else np.loadtxt(spec, delimiter=",")
            meta = _read_dem_meta(spec)  # Unity export's cell_size / origin (apply real scale if present)
            cell = meta.get("cell_size")
            origin = ((meta["origin_x"], meta["origin_z"])
                      if "origin_x" in meta and "origin_z" in meta else None)
            fill_from_array(grid, arr, origin_xy=origin, cell_size_m=cell)
            if meta:
                logger.info("[terrain] DEM meta applied: cell=%s origin=%s", cell, origin)
        else:
            logger.warning("[terrain] unknown terrain spec '%s' (ignored)", spec)
            return False
        logger.info("[terrain] heightmap '%s' loaded (%dx%d, cell=%.2fm)",
                    spec, grid.rows, grid.cols, grid.cell_size_m)
        world_model.terrain_version += 1
        return True
    except Exception:  # noqa: BLE001
        logger.exception("[terrain] failed to load '%s' (continuing flat)", spec)
        return False
