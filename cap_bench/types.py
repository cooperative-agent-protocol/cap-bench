"""固有名称 (skill / joint / machine / mode / backend) の enum 化。

operasim のシチュエーションに特化した文字列をコード各所にハードコードするとタイプミスが
サイレントなバグになる (旧 cap の失敗)。ここで `str, Enum` の単一 SSoT に集約する。
`str, Enum` は str のサブクラスなので、CAP proto の string フィールドや dict キーに
そのまま使え (等価・ハッシュ一致)、既存の文字列比較とも互換。
"""

from __future__ import annotations

from enum import Enum

from cap.v0.core import common_pb2


class SkillName(str, Enum):
    """CAP WorkOrder.skill に載る canonical skill 名。"""

    DUMP = "construction.dump"
    MOVE = "construction.move"
    EXCAVATE = "construction.excavate"
    EXCAVATE_BATCH = "construction.excavate_batch"  # CAP canonical 別名
    HAUL = "construction.haul"
    LOAD = "construction.load"                # ショベルが運搬車へ積込 (掘削→保持→旋回→放土)
    CHANGE_POSE = "construction.change_pose"  # 指定関節姿勢へ遷移 (irvs 風 primitive)


class JointName(str, Enum):
    """canonical joint 名 (URDF 標準名)。alias は contract/machines/*.json 側で管理。"""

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
    """Machine Agent の実行モード (CAP_MACHINE_MODE)。"""

    DETERMINISTIC = "deterministic"  # 単一 skill 実行 (既定, LLM 不要)
    COGNITIVE = "cognitive"          # 戦術 ReAct で skill を選択発動


class HalBackend(str, Enum):
    """HAL バックエンド (CAP_HAL_BACKEND)。"""

    HTTP = "http"
    ROS2 = "ros2"
    MOCK = "mock"


class SiteEngine(str, Enum):
    RULE = "rule"
    CLAUDE = "claude"


class MachineType(str, Enum):
    """CAP common_pb2 の MACHINE_TYPE_* enum 名。`.to_proto()` で proto int に。"""

    EXCAVATOR = "MACHINE_TYPE_EXCAVATOR"
    CARRIER = "MACHINE_TYPE_CARRIER"
    UNSPECIFIED = "MACHINE_TYPE_UNSPECIFIED"

    def to_proto(self) -> int:
        return common_pb2.MachineType.Value(self.value)


#: ProgressEvent の終端 TaskState 名 (Site Agent の wait_for_progress が判定に使う)
TERMINAL_TASK_STATE_NAMES: frozenset[str] = frozenset({
    "TASK_STATE_SUCCEEDED",
    "TASK_STATE_FAILED",
    "TASK_STATE_CANCELLED",
    "TASK_STATE_REJECTED",
    "TASK_STATE_EXPIRED",
})

SUCCESS_TASK_STATE_NAME = "TASK_STATE_SUCCEEDED"
