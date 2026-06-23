"""cap_bench coordination clients.

The reservation arbiter (ReservationManager) and the atomic Handover primitive
(HandoverManager) are imported from the public cap-coordination-kit; the
machine-side coordination client is carved here.
"""
from cap_coordination_kit import HandoverManager, ReservationManager
from cap_coordination_kit.reservation import ReservationView

from cap_bench.coordination.machine_client import MachineCoordinationClient

__all__ = ["ReservationManager", "HandoverManager", "ReservationView", "MachineCoordinationClient"]
