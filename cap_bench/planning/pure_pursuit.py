"""Pure-pursuit 追従コントローラ。

経路 (waypoints) と現在 pose から (linear_x, angular_z, done) を返す。
`MoveSkill` が `hal.get_odometry()` → `step()` → `hal.send_tracks_cmd_vel()` で回す。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Pose = tuple[float, float, float]      # (x, y, yaw)
Point = tuple[float, float]


def _norm_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _lookahead_target(x: float, y: float, path: list[Point], lookahead_m: float) -> Point:
    """経路ポリライン上で (x,y) に最も近い点を射影で求め、そこから弧長 lookahead_m 先の点を返す。

    最近傍 "頂点" を使うと、頂点が疎な経路 (例: 2 点だけの直線) では機体が始点を通過後も
    始点を掴んで後方を向こうとする。セグメント射影なら進行に沿って目標が前進し続ける。
    """
    if len(path) == 1:
        return path[0]
    # 1) 各セグメントへ射影し最近点 (seg_idx, 射影点) を求める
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
    # 2) 射影点から前方へ lookahead_m だけ経路に沿って歩いた点を目標にする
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
    max_yaw_rate: float = 1.2        # heading error → yaw rate (PhysX 重履帯の弱旋回 authority に対し強めに)
    heading_kp: float = 3.0          # heading error → yaw rate の比例ゲイン
    min_speed_frac: float = 0.3      # 経路へ向いた後の v 下限比。大舵角時は下の閾値でその場旋回を優先する。
    rotate_in_place_threshold_rad: float = 0.65  # 初動/大舵角では前進せず、まず進行方向へ yaw を合わせる。
    yaw_tol_rad: float = 0.15        # 最終 heading (goal_yaw) 整列の許容誤差

    def step(self, pose: Pose, path: list[Point],
             goal_yaw: float | None = None) -> tuple[float, float, bool]:
        if not path:
            return 0.0, 0.0, True
        x, y, yaw = pose
        gx, gy = path[-1]
        if math.hypot(gx - x, gy - y) <= self.goal_tol_m:
            # 位置到達後、goal_yaw 指定があれば最終向きへその場整列してから done。
            # (協調積込でダンプを荷台が掘削機を向く所定 heading に停めるため)
            if goal_yaw is not None:
                eyaw = _norm_angle(goal_yaw - yaw)
                if abs(eyaw) > self.yaw_tol_rad:
                    w = max(-self.max_yaw_rate, min(self.max_yaw_rate, self.heading_kp * eyaw))
                    return 0.0, w, False
            return 0.0, 0.0, True

        tx, ty = _lookahead_target(x, y, path, self.lookahead_m)
        alpha = _norm_angle(math.atan2(ty - y, tx - x) - yaw)
        # ヨーレートは heading error から直接決める (並進 v に依存させない)。
        # Unity OperaSim を実世界側と見なす運用では tracks/cmd_vel の純旋回が成立する。大きく向きが
        # 外れている間は、崖際や狭所へ前進成分を漏らさず、その場旋回で経路方向へ合わせてから進む。
        w = max(-self.max_yaw_rate, min(self.max_yaw_rate, self.heading_kp * alpha))
        if abs(alpha) >= self.rotate_in_place_threshold_rad:
            return 0.0, w, False
        v = self.cruise_speed * max(self.min_speed_frac, math.cos(alpha))
        return v, w, False
