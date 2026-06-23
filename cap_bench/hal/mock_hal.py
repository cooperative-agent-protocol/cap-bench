"""Mock HAL with no ROS2/HTTP dependencies. For verifying skill logic under pytest or on macOS.

Provides the **same method set** (OPERASIM_HAL_API) as HttpOperasimHal / Ros2OperasimHal.
send_* push onto the publish history (publish_history), and get_* return from cache.

Calling `set_position(joint, value)` immediately rewrites the internal `_joint_positions`
to value (= instant tracking, not MuJoCo's PD dynamic tracking).
Sufficient for verifying the skill's `wait_until_joint_reached` logic.
"""

from __future__ import annotations

from typing import Any

from cap_sdk.hardware_interface import JointCommandInterface, MobilityInterface

from cap_bench.hal import _msgs as msgs


class MockJointHal(JointCommandInterface, MobilityInterface):
    """Instant-tracking mock for verifying async-skill completion detection (full API coverage)."""

    def __init__(self, joint_names: list[str]):
        self._joint_names = list(joint_names)
        self._joint_positions: dict[str, float] = dict.fromkeys(self._joint_names, 0.0)
        # locomotion
        self._linear_x = 0.0
        self._angular_z = 0.0
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        # publish history (verifies command ordering in tests)
        self.publish_history: list[tuple[str, Any]] = []
        # cache for get_*
        self._cached_groundtruth: msgs.Odometry | None = None
        self._cached_clock: msgs.Clock = {"clock": {"sec": 0, "nanosec": 0}}

    # ─── CAP standard HAL ──────────────────────────────────────────────
    def set_position(self, joint_name: str, position_rad: float) -> None:
        self.send_joint_cmd(joint_name, float(position_rad))

    def get_position(self, joint_name: str) -> float:
        return self._joint_positions.get(joint_name, 0.0)

    def get_joint_names(self) -> list[str]:
        return list(self._joint_names)

    def set_velocity(self, linear_x: float, angular_z: float) -> None:
        self.send_tracks_cmd_vel(linear_x, angular_z)

    def navigate_to(self, x: float, y: float, yaw: float | None = None) -> None:  # noqa: ARG002
        self._x, self._y = float(x), float(y)
        if yaw is not None:
            self._yaw = float(yaw)

    def stop(self) -> None:
        self.send_tracks_cmd_vel(0.0, 0.0)

    def get_odometry(self) -> tuple[float, float, float, float]:
        return (self._x, self._y, self._yaw, abs(self._linear_x))

    def has_arrived(self) -> bool:
        return True

    # ─── OperaSim extensions (subscribe-equivalent: send to sim) ───────
    def send_tracks_cmd_vel(self, linear_x: float, angular_z: float) -> None:
        self._linear_x = float(linear_x)
        self._angular_z = float(angular_z)
        self.publish_history.append(("tracks/cmd_vel", {"linear_x": linear_x, "angular_z": angular_z}))

    def send_track_cmd_jointstate(self, left_vel: float, right_vel: float) -> None:
        self.publish_history.append(("track_cmd", {"left": left_vel, "right": right_vel}))

    def send_joint_cmd(self, joint_name: str, value: float) -> None:
        if joint_name not in self._joint_positions:
            raise KeyError(joint_name)
        self._joint_positions[joint_name] = float(value)
        self.publish_history.append((joint_name, float(value)))

    def send_joint_setpoint(self, joint_name: str, value: float) -> None:
        # same behavior as cmd (OperaSim compatible)
        self.send_joint_cmd(joint_name, value)

    def send_front_cmd(
        self,
        names: list[str],
        positions: list[float] | None = None,
        velocities: list[float] | None = None,
    ) -> None:
        positions = positions or []
        for n, p in zip(names, positions, strict=False):
            if n in self._joint_positions:
                self._joint_positions[n] = float(p)
        self.publish_history.append(("front_cmd", {"name": list(names), "position": list(positions),
                                                   "velocity": list(velocities or [])}))

    def send_dump_cmd(self, value: float) -> None:
        if "vessel_pin_joint" in self._joint_positions:
            self._joint_positions["vessel_pin_joint"] = float(value)
        self.publish_history.append(("dump/cmd", float(value)))

    def send_emg_stop(self, stop: bool) -> None:
        if stop:
            for k in self._joint_positions:
                self._joint_positions[k] = 0.0
        self.publish_history.append(("emg_stop", bool(stop)))

    def send_drive_gains(self, data: list[float]) -> None:
        self.publish_history.append(("drive_gains", list(data)))

    def send_fake_joint_trajectory(self, names: list[str], positions: list[float]) -> None:
        for n, p in zip(names, positions, strict=False):
            if n in self._joint_positions:
                self._joint_positions[n] = float(p)
        self.publish_history.append(("fake_trajectory", {"name": list(names), "position": list(positions)}))

    def send_reset(self) -> None:
        for k in self._joint_positions:
            self._joint_positions[k] = 0.0
        self.publish_history.append(("reset", None))

    # ─── OperaSim extensions (publish-equivalent: read from sim) ───────
    def get_joint_states(self) -> msgs.JointState:
        names = list(self._joint_names)
        return {
            "header": msgs.make_header(),
            "name": names,
            "position": [self._joint_positions[n] for n in names],
            "velocity": [0.0] * len(names),
            "effort": [0.0] * len(names),
        }

    def get_odom(self) -> msgs.Odometry:
        return {
            "header": msgs.make_header(frame_id="odom"),
            "child_frame_id": "base_link",
            "pose": {
                "pose": {
                    "position": msgs.make_vec3(self._x, self._y, 0.0),
                    "orientation": msgs.make_quat(),
                },
                "covariance": msgs.ZERO_COV36,
            },
            "twist": {
                "twist": {
                    "linear":  msgs.make_vec3(x=self._linear_x),
                    "angular": msgs.make_vec3(z=self._angular_z),
                },
                "covariance": msgs.ZERO_COV36,
            },
        }

    def get_diff_drive_odom(self) -> msgs.Odometry:
        return self.get_odom()

    def get_groundtruth(self) -> msgs.Odometry:
        return self._cached_groundtruth or self.get_odom()

    def get_world_pose(self) -> dict[str, Any] | None:
        """Absolute world pose (RTK GNSS equivalent).

        If _cached_groundtruth is set, return its position/orientation as the world pose
        (a real machine's world pose carries a full 3D attitude; slope tests, etc. inject
        the attitude here). Otherwise build it from the locomotion state (_x, _y, _yaw).
        """
        import math
        gt = self._cached_groundtruth
        if gt:
            try:
                pos = gt["pose"]["pose"]["position"]
                ori = gt["pose"]["pose"]["orientation"]
                qx, qy = float(ori["x"]), float(ori["y"])
                qz, qw = float(ori["z"]), float(ori["w"])
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                return {"x": float(pos["x"]), "y": float(pos["y"]), "z": float(pos.get("z", 0.0)),
                        "yaw": yaw, "quat": (qx, qy, qz, qw), "speed": abs(self._linear_x)}
            except (KeyError, TypeError, ValueError):
                pass
        return {"x": self._x, "y": self._y, "z": 0.0, "yaw": self._yaw,
                "quat": (0.0, 0.0, math.sin(self._yaw / 2), math.cos(self._yaw / 2)),
                "speed": abs(self._linear_x)}

    def get_pose_stamped(self) -> msgs.PoseStamped:
        return {
            "header": msgs.make_header(frame_id="world"),
            "pose": {
                "position": msgs.make_vec3(self._x, self._y, 0.0),
                "orientation": msgs.make_quat(),
            },
        }

    def get_quat_stamped(self) -> msgs.QuaternionStamped:
        return {
            "header": msgs.make_header(frame_id="world"),
            "quaternion": msgs.make_quat(),
        }

    def get_tf(self) -> msgs.TFMessage:
        return {"transforms": []}

    def get_clock(self) -> msgs.Clock:
        return dict(self._cached_clock)  # type: ignore[return-value]

    # ─── OperaSim extensions (service) ────────────────────────────────
    def spawn_urdf_model(self, model_name: str, **kwargs: Any) -> msgs.SpawnModelResponse:  # noqa: ARG002
        return {"success": True, "status_message": f"mock spawn: {model_name}"}

    def spawn_sdf_model(self, model_name: str, **kwargs: Any) -> msgs.SpawnModelResponse:  # noqa: ARG002
        return {"success": True, "status_message": f"mock spawn (sdf): {model_name}"}

    def set_model_configuration(
        self,
        model_name: str,  # noqa: ARG002
        joint_names: list[str],
        joint_positions: list[float],
        **kwargs: Any,  # noqa: ARG002
    ) -> msgs.SetModelConfigurationResponse:
        for n, p in zip(joint_names, joint_positions, strict=False):
            if n in self._joint_positions:
                self._joint_positions[n] = float(p)
        return {"success": True, "status_message": "applied"}
