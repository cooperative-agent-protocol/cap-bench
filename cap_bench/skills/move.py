"""construction.move スキル — 経路追従移動。

走行前に **走行姿勢 (アーム上げ)** を取る: 掘削機がアームを下げたまま走るとバケットが地面に
突っかかる/引きずるため、走行前にブームを上げてバケットを格納する (アーム関節を持つ機体のみ。
運搬車は no-op)。

params:
- waypoints (JSON str or list[[x,y]]): pangaea plan_path が返した追従経路。
- goal_x, goal_y (float): plan_path 用の目標 hint。waypoints 無しでは move は実行しない。
- cruise_speed (float, default 0.5), timeout_sec (float, default 30)。
HAL: get_odometry() → PurePursuit.step() → send_tracks_cmd_vel()。

到達判定: pure-pursuit の厳密許容 (goal_tol 0.5m) に届かなくても、**目標近傍 (≤1.5m) に一定時間
留まれば到達とみなす** (掘削機/運搬車は目標ゾーン内に居れば作業可能。履帯 catch で最後の数十cm を
詰め切れず微振動するのを防ぐ)。到達圏内では stuck 検知も抑制する。ただし goal_yaw 指定時 (協調積込で
荷台向きを精密に合わせる移動) は短絡せず pure-pursuit に委ねる。
"""

from __future__ import annotations

import asyncio
import json
import logging

from cap_sdk.hardware_interface import JointCommandInterface

from cap_bench.planning.pure_pursuit import PurePursuit
from cap_bench.types import JointName, SkillName

from ._utils import SkillResult, SkillStatus, wait_until_joint_reached
from .base import ScriptedSkill

logger = logging.getLogger(__name__)

MOVE_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
                      "description": "Route to follow as [[x,y],...]. Usually injected from a plan_path plan_id."},
        "goal_x": {"type": "number", "description": "Goal hint for plan_path. Not a replacement for waypoints."},
        "goal_y": {"type": "number", "description": "Goal hint for plan_path. Not a replacement for waypoints."},
        "goal_yaw": {"type": "number",
                     "description": "Final heading after arrival [rad, world], for example pointing a dump bed "
                                    "toward an excavator during cooperative loading. Omit for no heading control."},
        "arrival_radius_m": {"type": "number",
                             "description": "Optional relaxed arrival radius around the final waypoint. "
                                            "Zone moves may shrink this to keep the machine center inside the zone."},
        "cruise_speed": {"type": "number", "default": 0.5},
        "timeout_sec": {"type": "number", "default": 30.0},
    },
}


def _drive_yaw_offset(machine_id: str) -> float:
    """機体ごとの走行 yaw 補正 [rad]。env CAP_<ID>_DRIVE_YAW_OFFSET_RAD 優先、無ければ profile。

    既定 0.0 = 無補正。Unity プレハブの base_link 向きが真の前方軸とずれた機体 (ic120 等) のみ非ゼロ。
    """
    if not machine_id:
        return 0.0
    import os
    env = os.environ.get(f"CAP_{machine_id.upper()}_DRIVE_YAW_OFFSET_RAD")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    try:
        from cap_bench.machine_profiles import profile_for
        return float(getattr(profile_for(machine_id), "drive_yaw_offset_rad", 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


def _read_pose(hal: JointCommandInterface) -> tuple[float, float, float, float]:
    """world 絶対 pose (RTK GNSS 相当) を優先で (x, y, yaw, speed) を返す。

    waypoints / zones は world 系で与えられるため、追従制御も world pose を使う。
    cmd_vel は車体系 (前進速度/ヨーレート) なのでフレーム非依存で、pose だけ world にすればよい。
    world pose 未受信時のみ odom (spawn 相対) にフォールバックする。
    機体ごとの drive_yaw_offset_rad があれば**制御 yaw にのみ**適用する (融合 world pose は無補正)。
    """
    import math
    offset = _drive_yaw_offset(str(getattr(hal, "_robot_id", "") or getattr(hal, "robot_id", "")))
    get_world = getattr(hal, "get_world_pose", None)
    if get_world is not None:
        wp = get_world()
        if wp is not None:
            q = wp["quat"]
            siny = 2.0 * (q[3] * q[2] + q[0] * q[1])
            cosy = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])
            yaw = math.atan2(siny, cosy)
            if offset:
                yaw = math.atan2(math.sin(yaw + offset), math.cos(yaw + offset))
            return float(wp["x"]), float(wp["y"]), yaw, float(wp["speed"])
    return hal.get_odometry()


def _parse_waypoints(params: dict) -> list[tuple[float, float]]:
    wp = params.get("waypoints")
    if isinstance(wp, str) and wp.strip():
        try:
            d = json.loads(wp)
            wp = d["waypoints"] if isinstance(d, dict) and "waypoints" in d else d
        except json.JSONDecodeError:
            wp = None
    if isinstance(wp, list) and wp:
        return [(float(p[0]), float(p[1])) for p in wp]
    return []


# 走行姿勢: ブームを上げてバケットを巻き込み格納 (地面に突っかからない高さ)。掘削機向け。
# 値は zx200 の可動域内 (boom -1.22..0.96 / arm 0.79..2.53 / bucket -0.61..2.37)。
_TRAVEL_POSTURE: dict[str, float] = {
    JointName.BOOM.value: -0.8,    # ブームを上げる
    JointName.ARM.value: 2.0,      # アームを引き込む
    JointName.BUCKET.value: 2.0,   # バケットを巻き込んで格納
}


async def _raise_to_travel_posture(
    hal: JointCommandInterface, abort: asyncio.Event | None
) -> None:
    """走行前にアームを走行姿勢へ上げる (アーム関節を持つ掘削機のみ。運搬車は no-op)。

    掘削機が掘削姿勢のまま走るとバケットが地面を引きずる/突っかかるため。指令は set_position
    (→ /<robot>/<joint>/cmd、Unity が subscribe する経路) で送り、best-effort で整定を待つ
    (整定しなくても走行へ進む。Unity の関節追従は遅く、待ちすぎると走行開始が遅延するため)。
    """
    try:
        available = set(hal.get_joint_names())
    except Exception:  # noqa: BLE001
        return
    targets = {j: v for j, v in _TRAVEL_POSTURE.items() if j in available}
    if not targets:
        return  # アーム無し (運搬車) → 走行姿勢は不要
    logger.info("[move] 走行姿勢へ (アーム上げ): %s", targets)
    for joint, val in targets.items():
        hal.set_position(joint, val)
    for joint, val in targets.items():
        if abort is not None and abort.is_set():
            return
        await wait_until_joint_reached(hal, joint, val, tolerance_rad=0.3,
                                       timeout_sec=3.0, abort=abort)


# スタック検知/復帰: 前進を指令しているのに進まない (PhysX で wedge した等) を検出し、
# 後退+旋回で抜け出す。窓内で _STUCK_MIN_M 未満しか進まなければ stuck と判定。
_STUCK_WINDOW_S = 4.0      # 進捗を見る時間窓 [s]
_STUCK_MIN_M = 0.5         # 窓内で前進指令中に進んだ距離がこれ未満 → stuck
_MAX_RECOVERIES = 4        # 復帰試行の上限 (超えたら失敗報告)
_RECOVERY_S = 2.5          # 1 回の後退+旋回の時間 [s]

# 目標到達の緩和: 掘削機/運搬車は目標ゾーン (半径 ~3m) 内に居れば作業できるので、厳密な pure-pursuit
# 許容 (0.5m) を最後の数十cm まで詰め切れず微振動する (履帯の catch で進めない) より、目標近傍に
# 一定時間留まったら到達とみなす。near-goal 圏では「進まない=catch でなく最終接近の微速/整定」なので
# stuck 検知も抑制する。**goal_yaw 指定時 (協調積込で荷台向きを精密に合わせる移動) は短絡しない。**
_ARRIVE_RADIUS_M = 1.5     # この距離内なら「実質到達圏」: stuck 検知を抑制し、settle 後に到達確定
_ARRIVE_SETTLE_S = 3.0     # 到達圏に留まってからこの秒数で到達確定 (pure-pursuit が詰め切れない catch 対策)


async def _recover_from_stuck(
    hal: JointCommandInterface, abort: asyncio.Event | None, direction: float, rate_hz: float = 10.0
) -> None:
    """後退しつつ旋回して wedge から抜け出す。direction(±1)で旋回向きを交互に変える。"""
    loop = asyncio.get_event_loop()
    t_end = loop.time() + _RECOVERY_S
    while loop.time() < t_end:
        if abort is not None and abort.is_set():
            break
        hal.send_tracks_cmd_vel(-0.4, 0.6 * direction)   # 後退 + 旋回
        await asyncio.sleep(1.0 / rate_hz)
    hal.send_tracks_cmd_vel(0.0, 0.0)


async def execute_move(
    hal: JointCommandInterface, params: dict, *, abort: asyncio.Event | None = None
) -> SkillResult:
    x, y, yaw, _ = _read_pose(hal)
    path = _parse_waypoints(params)
    if not path:
        return SkillResult(
            status=SkillStatus.FAILED,
            detail="no waypoints provided; run plan_path and pass plan_id/waypoints before move",
        )

    # 走行前にアームを走行姿勢へ (掘削機のみ。バケットの地面引きずり防止)。
    await _raise_to_travel_posture(hal, abort)
    if abort is not None and abort.is_set():
        hal.send_tracks_cmd_vel(0.0, 0.0)
        return SkillResult(status=SkillStatus.CANCELLED, detail="move aborted")

    cruise = float(params.get("cruise_speed", 0.5))
    pp = PurePursuit(cruise_speed=cruise)
    # 経路長に応じた最低 timeout を確保する。固定 30s は長経路で不足し、旋回ロス込みの実効速度では
    # 到達前に timeout → crawl/再試行を招く (RCA)。実効 ~0.4×cruise を保守的に見積もり距離比例で延ばす。
    import math as _math
    path_len = sum(_math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                   for i in range(len(path) - 1)) if len(path) >= 2 else 0.0
    dist_timeout = path_len / max(0.1, cruise * 0.4) + 15.0
    timeout = max(float(params.get("timeout_sec", 30.0)), dist_timeout)
    goal_yaw = params.get("goal_yaw")
    goal_yaw = float(goal_yaw) if goal_yaw is not None else None
    arrive_radius = max(0.1, min(_ARRIVE_RADIUS_M, float(params.get("arrival_radius_m", _ARRIVE_RADIUS_M))))
    if goal_yaw is not None:
        pp.goal_tol_m = max(pp.goal_tol_m, arrive_radius)
    rate_hz = 10.0
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    logger.info("[move] start: %d waypoints, goal=%s, goal_yaw=%s, arrival_radius=%.2fm, timeout=%.0fs (path %.1fm)",
                len(path), path[-1], goal_yaw, arrive_radius, timeout, path_len)

    last_t, last_x, last_y = loop.time(), x, y    # スタック検知用スナップショット
    stuck_count = 0
    near_goal_since: float | None = None          # 到達圏に入った時刻 (settle 判定用)
    while loop.time() < deadline:
        if abort is not None and abort.is_set():
            hal.send_tracks_cmd_vel(0.0, 0.0)
            return SkillResult(status=SkillStatus.CANCELLED, detail="move aborted")
        x, y, yaw, _ = _read_pose(hal)
        v, w, done = pp.step((x, y, yaw), path, goal_yaw=goal_yaw)
        hal.send_tracks_cmd_vel(v, w)
        if done:
            hal.send_tracks_cmd_vel(0.0, 0.0)
            logger.info("[move] reached goal (%.2f, %.2f)", x, y)
            return SkillResult(status=SkillStatus.SUCCEEDED, detail=f"arrived at ({x:.2f},{y:.2f})")
        now = loop.time()
        # 到達圏判定: 目標近傍では (a) goal_yaw 不要なら settle 後に到達確定、(b) stuck 検知を抑制
        # (最終接近の微速/整定を wedge と誤判定して無駄な後退旋回で目標から押し出すのを防ぐ)。
        dist_goal = _math.hypot(x - path[-1][0], y - path[-1][1])
        near_goal = dist_goal <= arrive_radius
        if near_goal and goal_yaw is None:
            if near_goal_since is None:
                near_goal_since = now
            elif now - near_goal_since >= _ARRIVE_SETTLE_S:
                hal.send_tracks_cmd_vel(0.0, 0.0)
                logger.info("[move] arrived near goal (%.2f,%.2f), 目標まで %.2fm (settle %.0fs で確定)",
                            x, y, dist_goal, _ARRIVE_SETTLE_S)
                return SkillResult(status=SkillStatus.SUCCEEDED, detail=f"arrived near ({x:.2f},{y:.2f})")
        elif not near_goal:
            near_goal_since = None
        # スタック検知: 1 窓ぶん経過ごとに進捗を見る。前進(v>0.1)を指令中なのに窓内で _STUCK_MIN_M
        # 未満しか進んでいなければ wedge とみなし、後退+旋回で復帰する。到達圏内は抑制。
        if now - last_t >= _STUCK_WINDOW_S:
            moved = _math.hypot(x - last_x, y - last_y)
            if not near_goal and v > 0.1 and moved < _STUCK_MIN_M:
                stuck_count += 1
                logger.warning("[move] stuck at (%.1f,%.1f): %.1fs で %.2fm のみ前進 (指令 v=%.2f) — 復帰 %d/%d",
                               x, y, now - last_t, moved, v, stuck_count, _MAX_RECOVERIES)
                if stuck_count > _MAX_RECOVERIES:
                    hal.send_tracks_cmd_vel(0.0, 0.0)
                    return SkillResult(status=SkillStatus.TIMEOUT,
                                       detail=f"move stuck at ({x:.1f},{y:.1f}); 復帰 {_MAX_RECOVERIES} 回失敗 (要再計画)")
                await _recover_from_stuck(hal, abort, 1.0 if stuck_count % 2 else -1.0, rate_hz)
                x, y, _, _ = _read_pose(hal)
            last_t, last_x, last_y = loop.time(), x, y     # スナップショット更新
        await asyncio.sleep(1.0 / rate_hz)

    hal.send_tracks_cmd_vel(0.0, 0.0)
    return SkillResult(status=SkillStatus.TIMEOUT, detail=f"move timeout after {timeout}s")


def make_move_skill() -> ScriptedSkill:
    return ScriptedSkill(
        name=SkillName.MOVE,
        description="Move the machine body along a pangaea-planned waypoint route.",
        input_schema=MOVE_INPUT_SCHEMA,
        fn=execute_move,
    )
