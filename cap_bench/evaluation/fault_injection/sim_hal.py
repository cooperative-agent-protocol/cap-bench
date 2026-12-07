"""Kinematic mock HAL + pose bridge for the headless fault-injection harness.

`MockJointHal` (cap_bench.hal.mock_hal) records ``send_tracks_cmd_vel`` but its
``get_odometry()`` / ``get_world_pose()`` return a *static* body pose, so a machine
never actually moves and a ``move`` leg never completes. The kinematic HAL here
integrates the last commanded (linear_x, angular_z) over wall-clock time with a
``speedup`` factor, so a straight-line leg of a few metres completes in ~1-2 s and
the whole excavate->load->haul->dump cycle runs headless in seconds.

The joints keep MockJointHal's instant-follow semantics (so the arm skills'
``wait_until_joint_reached`` returns immediately), which is exactly what we want:
the campaign exercises the *protocol* (reservations, dialogue, work-order
lifecycle), not the manipulator dynamics.

``PoseBridge`` is an asyncio ~10 Hz task that reads every machine's integrated
pose and feeds it into the Site's ``fusion.ingest_pose(mid, x, y, z, quat)`` so the
Site's WorldModel tracks the fleet (this is what makes ``loader_ready_at_source``,
``choose_loading_arrangements``, ``distance_to_zone``, ``wait_until_at_zone`` and the
physical dump-zone preflight resolve, replacing the real FusionService that reads
the physics simulator).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

from cap_bench.hal.mock_hal import MockJointHal

logger = logging.getLogger(__name__)


class KinematicMockHal(MockJointHal):
    """MockJointHal that integrates track velocity into a moving body pose.

    The body follows a unicycle model: ``x += v*cos(yaw)*dt``,
    ``y += v*sin(yaw)*dt``, ``yaw += w*dt`` where ``dt`` is real elapsed time
    multiplied by ``speedup``. ``get_odometry`` / ``get_world_pose`` integrate
    lazily on read (no background task), so the pose is always current for any
    caller (move pure-pursuit, preflight, PoseBridge).
    """

    def __init__(
        self,
        joint_names: list[str],
        *,
        speedup: float = 6.0,
        x0: float = 0.0,
        y0: float = 0.0,
        yaw0: float = 0.0,
        robot_id: str = "",
        clock: Any | None = None,
        max_step_s: float = 0.5,
    ) -> None:
        super().__init__(joint_names)
        self._robot_id = robot_id
        self._speedup = float(speedup)
        # cap a single integration's sim-time so a coarse/delayed control step cannot
        # rotate/translate the body wildly (keeps the discrete control loop stable).
        self._max_step_s = float(max_step_s)
        self._x = float(x0)
        self._y = float(y0)
        self._yaw = float(yaw0)
        self._clock = clock or time.monotonic
        self._last_t = self._clock()

    # ── velocity command captures the time of the command, integration is lazy ──
    def send_tracks_cmd_vel(self, linear_x: float, angular_z: float) -> None:
        # Integrate up to *now* under the previous command, then latch the new one.
        self._integrate()
        super().send_tracks_cmd_vel(linear_x, angular_z)

    def navigate_to(self, x: float, y: float, yaw: float | None = None) -> None:
        self._x, self._y = float(x), float(y)
        if yaw is not None:
            self._yaw = float(yaw)
        self._last_t = self._clock()
        self._linear_x = 0.0
        self._angular_z = 0.0

    def _integrate(self) -> None:
        now = self._clock()
        dt = (now - self._last_t) * self._speedup
        self._last_t = now
        if dt <= 0.0:
            return
        dt = min(dt, self._max_step_s)  # bound a single step (control-loop stability)
        v = self._linear_x
        w = self._angular_z
        if abs(w) < 1e-9:
            self._x += v * math.cos(self._yaw) * dt
            self._y += v * math.sin(self._yaw) * dt
        else:
            # exact unicycle arc integration
            new_yaw = self._yaw + w * dt
            self._x += (v / w) * (math.sin(new_yaw) - math.sin(self._yaw))
            self._y += (v / w) * (math.cos(self._yaw) - math.cos(new_yaw))
            self._yaw = new_yaw
        self._yaw = math.atan2(math.sin(self._yaw), math.cos(self._yaw))

    def _pose_now(self) -> tuple[float, float, float]:
        self._integrate()
        return self._x, self._y, self._yaw

    def get_odometry(self) -> tuple[float, float, float, float]:
        x, y, yaw = self._pose_now()
        return (x, y, yaw, abs(self._linear_x))

    def get_world_pose(self) -> dict[str, Any]:
        x, y, yaw = self._pose_now()
        return {
            "x": x, "y": y, "z": 0.0, "yaw": yaw,
            "quat": (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)),
            "speed": abs(self._linear_x),
        }

    def quat(self) -> tuple[float, float, float, float]:
        _, _, yaw = self._pose_now()
        return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class PoseBridge:
    """~10 Hz task feeding each machine's kinematic pose into Site fusion.

    Replaces the real FusionService (which reads the physics simulator) for the headless
    harness: it polls the HALs and calls ``fusion.ingest_pose`` so the Site's
    WorldModel tracks the fleet pose used by the coordinator and oracles.
    """

    def __init__(
        self,
        fusion: Any,
        hals: dict[str, KinematicMockHal],
        *,
        rate_hz: float = 10.0,
        on_pose: Any | None = None,
    ) -> None:
        self._fusion = fusion
        self._hals = dict(hals)
        self._period = 1.0 / float(rate_hz)
        self._on_pose = on_pose  # optional callback(mid, x, y, z, quat) for logging
        self._task: asyncio.Task | None = None

    def tick(self) -> None:
        """Push one pose sample for every machine (also callable synchronously)."""
        for mid, hal in self._hals.items():
            wp = hal.get_world_pose()
            quat = tuple(wp["quat"])
            self._fusion.ingest_pose(
                mid, float(wp["x"]), float(wp["y"]), float(wp["z"]), quat,
                speed=float(wp.get("speed", 0.0)),
            )
            if self._on_pose is not None:
                try:
                    self._on_pose(mid, float(wp["x"]), float(wp["y"]), float(wp["z"]), quat)
                except Exception:  # noqa: BLE001 - logging must not break the bridge
                    logger.debug("[pose-bridge] on_pose callback failed", exc_info=True)

    async def _run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._period)
            except asyncio.TimeoutError:
                continue

    def start(self, stop: asyncio.Event) -> asyncio.Task:
        self.tick()  # seed an initial pose so has_pose is True before the cycle starts
        self._task = asyncio.create_task(self._run(stop))
        return self._task
