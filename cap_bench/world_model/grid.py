"""ConfidenceGrid — a confidence-weighted 2D height grid (the seam of terrain fusion).

The Python-side representation of CAP WorldDelta.terrain (a set of ConfidenceCells). Unused in
this slice, but provided as a receptacle for fusing perception's ObservedHeight (feeding viz terrain rendering in a later stage).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConfidenceGrid:
    origin_xy: tuple[float, float] = (-32.0, -32.0)
    cell_size_m: float = 0.5
    rows: int = 128
    cols: int = 128
    height: np.ndarray = field(default=None)      # (rows, cols) float32, NaN=unknown
    confidence: np.ndarray = field(default=None)   # (rows, cols) float32 [0,1]

    def __post_init__(self) -> None:
        if self.height is None:
            self.height = np.full((self.rows, self.cols), np.nan, dtype=np.float32)
        if self.confidence is None:
            self.confidence = np.zeros((self.rows, self.cols), dtype=np.float32)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        gx = int((x - self.origin_xy[0]) / self.cell_size_m)
        gy = int((y - self.origin_xy[1]) / self.cell_size_m)
        if 0 <= gy < self.rows and 0 <= gx < self.cols:
            return gy, gx
        return None

    def upsert(self, x: float, y: float, h: float, conf: float = 1.0) -> bool:
        """Update height with a confidence-weighted average. False if outside the grid."""
        cell = self.world_to_cell(x, y)
        if cell is None:
            return False
        r, c = cell
        prev_c = float(self.confidence[r, c])
        if prev_c <= 0 or np.isnan(self.height[r, c]):
            self.height[r, c] = h
            self.confidence[r, c] = conf
        else:
            w = prev_c + conf
            self.height[r, c] = (self.height[r, c] * prev_c + h * conf) / w
            self.confidence[r, c] = min(1.0, w)
        return True

    def height_at(self, x: float, y: float) -> float | None:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return None
        h = self.height[cell]
        return None if np.isnan(h) else float(h)

    def slope_between(self, a: tuple[float, float], b: tuple[float, float], samples: int | None = None) -> float:
        """Sample along the segment a -> b and return the maximum slope between adjacent samples [deg].

        Returns 0 if fewer than 2 known cells (terrain unknown -> treated as flat). Used to estimate
        the "worst slope along the route" passed to the MuJoCo dynamic feasibility check. The sampling
        interval matches the cell size (since height is quantized per cell, too fine a spacing
        overestimates the slope).
        """
        import math
        total = math.hypot(b[0] - a[0], b[1] - a[1])
        if samples is None:
            samples = max(1, int(round(total / self.cell_size_m)))
        pts = [(a[0] + (b[0] - a[0]) * i / samples, a[1] + (b[1] - a[1]) * i / samples)
               for i in range(samples + 1)]
        seg_len = total / samples if samples else 0.0
        heights = [(i, self.height_at(x, y)) for i, (x, y) in enumerate(pts)]
        known = [(i, h) for i, h in heights if h is not None]
        if len(known) < 2 or seg_len <= 0:
            return 0.0
        worst = 0.0
        for (i0, h0), (i1, h1) in zip(known, known[1:], strict=False):
            run = (i1 - i0) * seg_len
            if run <= 0:
                continue
            worst = max(worst, math.degrees(math.atan2(abs(h1 - h0), run)))
        return worst

    def worst_slope_along(self, waypoints: list[tuple[float, float]]) -> float:
        """Worst slope over the whole route (waypoints) [deg] = the max of slope_between for each segment.

        Captures not only the straight line start -> goal but also steep slopes the planned detour route
        passes through (so the MuJoCo feasibility check uses the "worst point over the whole route").
        On a uniform-slope DEM it matches slope_between(start,goal), but differs on a non-uniform DEM.
        """
        if len(waypoints) < 2:
            return 0.0
        worst = 0.0
        for a, b in zip(waypoints, waypoints[1:], strict=False):
            worst = max(worst, self.slope_between((a[0], a[1]), (b[0], b[1])))
        return worst

    def occupied_cells(self) -> list[tuple[float, float, float]]:
        """Return a list of (x, y, height) (known cells only). For viz terrain rendering."""
        out: list[tuple[float, float, float]] = []
        ys, xs = np.where(~np.isnan(self.height))
        for r, c in zip(ys.tolist(), xs.tolist(), strict=False):
            wx = self.origin_xy[0] + c * self.cell_size_m
            wy = self.origin_xy[1] + r * self.cell_size_m
            out.append((wx, wy, float(self.height[r, c])))
        return out
