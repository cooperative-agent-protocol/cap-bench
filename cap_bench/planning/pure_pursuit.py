"""Pure-pursuit tracking controller.

Returns (linear_x, angular_z, done) from the path (waypoints) and current pose.
`MoveSkill` drives it via `hal.get_odometry()` -> `step()` -> `hal.send_tracks_cmd_vel()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Pose = tuple[float, float, float]      # (x, y, yaw)
Point = tuple[float, float]


def _norm_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _lookahead_target(x: float, y: float, path: list[Point], lookahead_m: float) -> Point:
    """Find the closest point to (x,y) on the path polyline by projection, then return the point lookahead_m of arc length ahead of it.

    Using the nearest "vertex" would, on a path with sparse vertices (e.g. a straight line with only 2 points), make the
    machine keep grabbing the start point and turn backward even after passing it. Segment projection keeps the target
    advancing along the direction of travel.
    """
    if len(path) == 1:
        return path[0]
    # 1) Project onto each segment and find the nearest point (seg_idx, projected point)
    best_d2 = math.inf
    best_seg = 0
    best_px, best_py = path[0]
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        dx, dy = bx - ax, by - ay
        seg_l2 = dx * dx + dy * dy
        t = 0.0 if seg_l2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / seg_l2))
        px, py = ax + t * dx, ay + t * dy
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best_d2:
            best_d2, best_seg, best_px, best_py = d2, i, px, py
    # 2) Target the point reached by walking lookahead_m forward along the path from the projected point
    remain = lookahead_m
    cx, cy = best_px, best_py
    for seg in range(best_seg, len(path) - 1):
        bx, by = path[seg + 1]
        d = math.hypot(bx - cx, by - cy)
        if d >= remain:
            r = remain / max(d, 1e-9)
            return cx + (bx - cx) * r, cy + (by - cy) * r
        remain -= d
        cx, cy = bx, by
    return path[-1]


@dataclass
class PurePursuit:
    lookahead_m: float = 1.5
    goal_tol_m: float = 0.5
    cruise_speed: float = 0.5
    max_yaw_rate: float = 1.2        # heading error -> yaw rate (set high against the weak turning authority of PhysX heavy tracks)
    heading_kp: float = 3.0          # proportional gain for heading error -> yaw rate
    min_speed_frac: float = 0.3      # lower-bound ratio for v after facing the path. At large steering angles, the threshold below prioritizes turning in place.
    rotate_in_place_threshold_rad: float = 0.65  # on initial motion / large steering angle, do not move forward; first align yaw to the direction of travel.
    yaw_tol_rad: float = 0.15        # tolerance for final heading (goal_yaw) alignment

    def step(self, pose: Pose, path: list[Point],
             goal_yaw: float | None = None) -> tuple[float, float, bool]:
        if not path:
            return 0.0, 0.0, True
        x, y, yaw = pose
        gx, gy = path[-1]
        if math.hypot(gx - x, gy - y) <= self.goal_tol_m:
            # After reaching the position, if goal_yaw is specified, align in place to the final heading before done.
            # (so that in cooperative loading the dump truck stops at the prescribed heading with its vessel facing the excavator)
            if goal_yaw is not None:
                eyaw = _norm_angle(goal_yaw - yaw)
                if abs(eyaw) > self.yaw_tol_rad:
                    w = max(-self.max_yaw_rate, min(self.max_yaw_rate, self.heading_kp * eyaw))
                    return 0.0, w, False
            return 0.0, 0.0, True

        tx, ty = _lookahead_target(x, y, path, self.lookahead_m)
        alpha = _norm_angle(math.atan2(ty - y, tx - x) - yaw)
        # Determine the yaw rate directly from the heading error (do not make it depend on translational v).
        # In operation that treats the Unity physics simulator as the real-world side, pure rotation via tracks/cmd_vel holds. While the
        # heading is far off, do not leak a forward component near cliff edges or in tight spaces; turn in place to align with
        # the path direction before moving.
        w = max(-self.max_yaw_rate, min(self.max_yaw_rate, self.heading_kp * alpha))
        if abs(alpha) >= self.rotate_in_place_threshold_rad:
            return 0.0, w, False
        v = self.cruise_speed * max(self.min_speed_frac, math.cos(alpha))
        return v, w, False
