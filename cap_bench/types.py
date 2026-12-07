"""Enums for proper names (skill / joint / machine / mode / backend).

Hardcoding simulator-specific strings throughout the code turns typos into silent bugs
(a failure of the old cap). We consolidate them here into a single `str, Enum` SSoT.
Because `str, Enum` is a subclass of str, it can be used directly in CAP proto string
fields or dict keys (equal and hash-matching) and is compatible with existing string comparisons.
"""

from __future__ import annotations

from enum import Enum

from cap.v0.core import common_pb2


class SkillName(str, Enum):
    """Canonical skill name carried in CAP WorkOrder.skill."""

    DUMP = "construction.dump"
    MOVE = "construction.move"
    EXCAVATE = "construction.excavate"
    EXCAVATE_BATCH = "construction.excavate_batch"  # CAP canonical alias
    HAUL = "construction.haul"
    LOAD = "construction.load"                # excavator loads onto carrier (dig -> hold -> swing -> release)
    CHANGE_POSE = "construction.change_pose"  # transition to a specified joint pose (irvs-style primitive)


class JointName(str, Enum):
    """Canonical joint name (URDF standard name). Aliases are managed in contract/machines/*.json."""

    SWING = "swing_joint"
    BOOM = "boom_joint"
    ARM = "arm_joint"
    BUCKET = "bucket_joint"
    VESSEL_PIN = "vessel_pin_joint"


class MachineId(str, Enum):
    MST110CR = "mst110cr"
    ZX200 = "zx200"
    ZX120 = "zx120"
    IC120 = "ic120"
    C30R = "c30r"


class MachineMode(str, Enum):
    """Machine Agent execution mode (CAP_MACHINE_MODE)."""

    DETERMINISTIC = "deterministic"  # single skill execution (default, no LLM needed)
    COGNITIVE = "cognitive"          # tactical ReAct selects and triggers skills


class HalBackend(str, Enum):
    """HAL backend (CAP_HAL_BACKEND)."""

    HTTP = "http"
    ROS2 = "ros2"
    MOCK = "mock"


class SiteEngine(str, Enum):
    RULE = "rule"
    CLAUDE = "claude"


class MachineType(str, Enum):
    """CAP common_pb2 MACHINE_TYPE_* enum name. `.to_proto()` converts to the proto int."""

    EXCAVATOR = "MACHINE_TYPE_EXCAVATOR"
    CARRIER = "MACHINE_TYPE_CARRIER"
    UNSPECIFIED = "MACHINE_TYPE_UNSPECIFIED"

    def to_proto(self) -> int:
        return common_pb2.MachineType.Value(self.value)


#: Terminal TaskState names of ProgressEvent (used by the Site Agent's wait_for_progress to decide)
TERMINAL_TASK_STATE_NAMES: frozenset[str] = frozenset({
    "TASK_STATE_SUCCEEDED",
    "TASK_STATE_FAILED",
    "TASK_STATE_CANCELLED",
    "TASK_STATE_REJECTED",
    "TASK_STATE_EXPIRED",
})

SUCCESS_TASK_STATE_NAME = "TASK_STATE_SUCCEEDED"
