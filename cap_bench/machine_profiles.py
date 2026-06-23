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

    # ── Machine capabilities (machine-type heterogeneity parameters for the mean-field best-response scorer) ──
    # To evaluate overall efficiency "mathematically", each machine's static capability differences live here.
    #   excavator: bucket_volume_m3 (one scoop) and dig_rate_m3_per_min (loading throughput)
    #     represent the loader's "excavation efficiency" -> scorer's task_cost (loading time) and value (throughput).
    #   all machines: nominal_speed_mps (nominal travel speed) -> scorer's local_cost (converted to travel time).
    # The carrier's payload capacity prefers the world model at runtime (payload_capacity_m3, CAP_TRUCK_CAPACITY_M3).
    bucket_volume_m3: float = 0.0
    dig_rate_m3_per_min: float = 0.0
    nominal_speed_mps: float = 1.0

    # yaw correction for drive control [rad]. A cap-side correction for machines whose Unity prefab
    # publishes /<id>/base_link/pose in an orientation offset from the body's true forward axis
    # (e.g. ic120: about a +0.4rad frame offset makes pure-pursuit veer). Default 0.0 = no correction
    # (healthy machines are unchanged). The actual value is measured via a straight-line diagnostic and
    # can also be overridden by env CAP_<ID>_DRIVE_YAW_OFFSET_RAD. Applied only to control pose reads
    # (move._read_pose), not to the fused world pose (visualization), so Unity ground truth is shown as-is.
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
        # ~20t class. Large bucket and high dig rate, but the body is heavy so it travels slowly (track wedging is also more likely).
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
        # ~12t class. Small bucket and slightly lower dig rate, but nimble.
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
        # Large crawler carrier. Large payload capacity and travels somewhat fast.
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
        # Small crawler carrier. Maneuverable, but modest in payload capacity and speed.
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
