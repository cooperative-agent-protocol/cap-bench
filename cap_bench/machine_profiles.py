"""Fleet machine profiles used by agents, skills, contracts, and prompts."""

from __future__ import annotations

import math
from dataclasses import dataclass

from cap_bench.types import JointName, MachineId, MachineType


@dataclass(frozen=True)
class MachineProfile:
    machine_id: str
    role: str
    machine_type: MachineType
    joint_names: tuple[str, ...]
    dump_joint: str
    dump_feedback_required: bool = True
    default_payload_capacity_m3: float = 0.0
    # Local yaw, relative to the machine body's +x heading, that points from the
    # payload bed toward a loader during cooperative loading. Unity Simple Scene
    # carrier beds face the loader when the machine's rear side points at it.
    loading_bed_facing_yaw_rad: float = math.pi

    # ── 機械能力 (mean-field best-response scorer の機種ヘテロ性パラメータ) ──
    # 全体効率を「数式的に」評価するために、各機の静的な能力差をここに持つ。
    #   excavator: bucket_volume_m3 (1 すくい) と dig_rate_m3_per_min (積込スループット) で
    #     ローダーの「掘削効率」を表す → scorer の task_cost (積込時間) と value (throughput)。
    #   全機: nominal_speed_mps (公称走行速度) → scorer の local_cost (走行時間化)。
    # 運搬車の積載量は実行時に world model (payload_capacity_m3, CAP_TRUCK_CAPACITY_M3) を優先。
    bucket_volume_m3: float = 0.0
    dig_rate_m3_per_min: float = 0.0
    nominal_speed_mps: float = 1.0

    # 走行制御の yaw 補正 [rad]。Unity プレハブが /<id>/base_link/pose を機体の真の前方軸とずれた
    # 向きで publish する機体 (例 ic120: 約 +0.4rad のフレームずれで pure-pursuit が斜行) のための
    # cap 側補正。既定 0.0 = 無補正 (健全な機体は不変)。実値は直進診断で実測し、env
    # CAP_<ID>_DRIVE_YAW_OFFSET_RAD でも上書きできる。制御 pose 読取 (move._read_pose) にのみ適用し、
    # 融合 world pose (可視化) には適用しない (Unity 真値をそのまま表示するため)。
    drive_yaw_offset_rad: float = 0.0

    @property
    def is_excavator(self) -> bool:
        return self.role == "excavator"

    @property
    def is_carrier(self) -> bool:
        return self.role == "carrier"


EXCAVATOR_JOINTS = (
    JointName.SWING.value,
    JointName.BOOM.value,
    JointName.ARM.value,
    JointName.BUCKET.value,
)
CARRIER_JOINTS = (
    JointName.VESSEL_PIN.value,
)

_PROFILES: dict[str, MachineProfile] = {
    MachineId.ZX200.value: MachineProfile(
        machine_id=MachineId.ZX200.value,
        role="excavator",
        machine_type=MachineType.EXCAVATOR,
        joint_names=EXCAVATOR_JOINTS,
        dump_joint=JointName.BUCKET.value,
        # ~20t クラス。大バケット・高掘削レートだが車体が重く走行は遅い (履帯 wedge も出やすい)。
        bucket_volume_m3=0.8,
        dig_rate_m3_per_min=4.0,
        nominal_speed_mps=1.0,
    ),
    MachineId.ZX120.value: MachineProfile(
        machine_id=MachineId.ZX120.value,
        role="excavator",
        machine_type=MachineType.EXCAVATOR,
        joint_names=EXCAVATOR_JOINTS,
        dump_joint=JointName.BUCKET.value,
        # ~12t クラス。バケット小・掘削レートやや低いが軽快。
        bucket_volume_m3=0.5,
        dig_rate_m3_per_min=2.8,
        nominal_speed_mps=1.15,
    ),
    MachineId.MST110CR.value: MachineProfile(
        machine_id=MachineId.MST110CR.value,
        role="carrier",
        machine_type=MachineType.CARRIER,
        joint_names=CARRIER_JOINTS,
        dump_joint=JointName.VESSEL_PIN.value,
        default_payload_capacity_m3=3.0,
        nominal_speed_mps=1.3,
    ),
    MachineId.IC120.value: MachineProfile(
        machine_id=MachineId.IC120.value,
        role="carrier",
        machine_type=MachineType.CARRIER,
        joint_names=CARRIER_JOINTS,
        dump_joint=JointName.VESSEL_PIN.value,
        # Unity Simple Scene exposes /ic120/dump/cmd, but joint-state feedback
        # is not reliable enough to gate task success. The Site still accounts
        # dump volume only after the carrier is tracked inside the dump area.
        dump_feedback_required=False,
        default_payload_capacity_m3=3.0,
        # 大型クローラキャリア。積載量大・走行はやや速い。
        nominal_speed_mps=1.45,
    ),
    MachineId.C30R.value: MachineProfile(
        machine_id=MachineId.C30R.value,
        role="carrier",
        machine_type=MachineType.CARRIER,
        joint_names=CARRIER_JOINTS,
        dump_joint=JointName.VESSEL_PIN.value,
        # The current Unity Simple Scene exposes /c30r/dump/cmd but no active
        # /c30r/joint_states publisher, so dump is command-verified open-loop.
        dump_feedback_required=False,
        default_payload_capacity_m3=3.0,
        # 小型クローラキャリア。小回りは利くが積載量・速度は控えめ。
        nominal_speed_mps=1.1,
    ),
}

ACTIVE_FLEET_IDS: tuple[str, ...] = (
    MachineId.MST110CR.value,
    MachineId.ZX200.value,
    MachineId.ZX120.value,
    MachineId.IC120.value,
    MachineId.C30R.value,
)


def profile_for(machine_id: str) -> MachineProfile:
    """Return a profile for known machines, with conservative prefix fallback."""
    mid = str(machine_id)
    if mid in _PROFILES:
        return _PROFILES[mid]
    if mid.lower().startswith("zx"):
        return MachineProfile(
            machine_id=mid,
            role="excavator",
            machine_type=MachineType.EXCAVATOR,
            joint_names=EXCAVATOR_JOINTS,
            dump_joint=JointName.BUCKET.value,
        )
    return MachineProfile(
        machine_id=mid,
        role="carrier",
        machine_type=MachineType.CARRIER,
        joint_names=CARRIER_JOINTS,
        dump_joint=JointName.VESSEL_PIN.value,
        default_payload_capacity_m3=3.0,
    )


def profiles_for(machine_ids: list[str] | tuple[str, ...]) -> list[MachineProfile]:
    return [profile_for(mid) for mid in machine_ids]


def excavator_ids(machine_ids: list[str] | tuple[str, ...] = ACTIVE_FLEET_IDS) -> tuple[str, ...]:
    return tuple(p.machine_id for p in profiles_for(machine_ids) if p.is_excavator)


def carrier_ids(machine_ids: list[str] | tuple[str, ...] = ACTIVE_FLEET_IDS) -> tuple[str, ...]:
    return tuple(p.machine_id for p in profiles_for(machine_ids) if p.is_carrier)
