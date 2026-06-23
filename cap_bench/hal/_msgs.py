"""Python TypedDict definitions of a JSON schema compatible with ROS 2 messages.

Provides types matching the JSON format returned by pangaea/addon/operasim/http_bridge.hpp
(= ROS msgs nested as-is). Also compatible with rosbridge / Foxglove WebSocket Protocol.

Using these types in both the HTTP HAL and the ROS2 HAL consolidates the msg schema in one place.
"""

from __future__ import annotations

from typing import TypedDict


class Time(TypedDict):
    """builtin_interfaces/Time."""

    sec: int
    nanosec: int


class Header(TypedDict):
    """std_msgs/Header."""

    stamp: Time
    frame_id: str


class Vec3(TypedDict):
    """The {x,y,z} common to geometry_msgs/Vector3 and geometry_msgs/Point."""

    x: float
    y: float
    z: float


class Quat(TypedDict):
    """geometry_msgs/Quaternion."""

    x: float
    y: float
    z: float
    w: float


class Twist(TypedDict):
    """geometry_msgs/Twist."""

    linear: Vec3
    angular: Vec3


class Pose(TypedDict):
    """geometry_msgs/Pose."""

    position: Vec3
    orientation: Quat


class PoseStamped(TypedDict):
    """geometry_msgs/PoseStamped."""

    header: Header
    pose: Pose


class QuaternionStamped(TypedDict):
    """geometry_msgs/QuaternionStamped."""

    header: Header
    quaternion: Quat


class PoseWithCovariance(TypedDict):
    pose: Pose
    covariance: list[float]  # 36 elements


class TwistWithCovariance(TypedDict):
    twist: Twist
    covariance: list[float]  # 36 elements


class Odometry(TypedDict):
    """nav_msgs/Odometry."""

    header: Header
    child_frame_id: str
    pose: PoseWithCovariance
    twist: TwistWithCovariance


class JointState(TypedDict):
    """sensor_msgs/JointState."""

    header: Header
    name: list[str]
    position: list[float]
    velocity: list[float]
    effort: list[float]


class Float64(TypedDict):
    """std_msgs/Float64."""

    data: float


class Bool(TypedDict):
    """std_msgs/Bool."""

    data: bool


class Float64MultiArray(TypedDict, total=False):
    """std_msgs/Float64MultiArray (simplified: only data is required)."""

    data: list[float]


class TransformVec(TypedDict):
    """geometry_msgs/Transform. translation + rotation."""

    translation: Vec3
    rotation: Quat


class TransformStamped(TypedDict):
    """geometry_msgs/TransformStamped."""

    header: Header
    child_frame_id: str
    transform: TransformVec


class TFMessage(TypedDict):
    """tf2_msgs/TFMessage."""

    transforms: list[TransformStamped]


class Clock(TypedDict):
    """rosgraph_msgs/Clock."""

    clock: Time


# ─────────────────────────────────────────────────────────────────────────────
# Service I/O (gazebo_msgs)
# ─────────────────────────────────────────────────────────────────────────────


class SpawnModelRequest(TypedDict, total=False):
    """gazebo_msgs/SpawnModel.Request (simplified)."""

    model_name: str
    model_xml: str
    robot_namespace: str
    initial_pose: Pose
    reference_frame: str


class SpawnModelResponse(TypedDict):
    success: bool
    status_message: str


class SetModelConfigurationRequest(TypedDict, total=False):
    model_name: str
    urdf_param_name: str
    joint_names: list[str]
    joint_positions: list[float]


class SetModelConfigurationResponse(TypedDict):
    success: bool
    status_message: str


# ─────────────────────────────────────────────────────────────────────────────
# Helpers: empty-message construction
# ─────────────────────────────────────────────────────────────────────────────

ZERO_COV36: list[float] = [0.0] * 36


def make_time(sec: int = 0, nanosec: int = 0) -> Time:
    return Time(sec=sec, nanosec=nanosec)


def make_header(frame_id: str = "", stamp: Time | None = None) -> Header:
    return Header(stamp=stamp or make_time(), frame_id=frame_id)


def make_vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Vec3:
    return Vec3(x=x, y=y, z=z)


def make_quat(x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 1.0) -> Quat:
    return Quat(x=x, y=y, z=z, w=w)
