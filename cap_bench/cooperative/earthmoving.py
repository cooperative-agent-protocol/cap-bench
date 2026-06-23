"""concurrent_earthmoving — a dig<->dump cycle running multiple carriers **concurrently** (Phase C).

Whereas cooperative_load bundles the loading of a single carrier, this runs the load-haul-dump of
all carriers in parallel via asyncio. Physically only one can be loaded at a time (one loader), so
only the "loading slot" is made exclusive (asyncio.Lock) while hauling/dumping/returning overlap
-> throughput goes up.

The major-player policy of major-minor MFC is implemented here:
- Which waiting carrier to load next is decided by the BestResponseScorer (congestion shadow price
  + machine capability).
- Mutual exclusion of the loader slot = hard floor (no free-for-all).
- Each carrier's route is, as before, planned autonomously by the Machine operator from the shared
  canvas.

The LLM Site just calls this once, supplying "dig area, dump area, volume, carrier group" (it is
only responsible for intent).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .base import CooperativeSkillSpec, CoopResult, Coordinator

logger = logging.getLogger(__name__)


def _carrier_ids(roles: dict[str, str]) -> list[str]:
    raw = roles.get("carriers") or roles.get("receivers") or roles.get("receiver", "")
    return [c.strip() for c in str(raw).split(",") if c.strip()]


def _rank_carriers(coord: Coordinator, carriers: list[str], source_zone: str,
                   target_m3: float | None) -> tuple[list[str], dict[str, Any]]:
    """Decide the carriers' loading-start order with the BestResponseScorer (overall efficiency from congestion and machine capability)."""
    try:
        from cap_bench.machine_profiles import profile_for
        from cap_bench.mean_field import BestResponseScorer, Candidate, MachineCaps
    except Exception:  # noqa: BLE001
        return carriers, {}
    snapshot = coord.mean_field_snapshot()
    scorer = BestResponseScorer(snapshot)
    caps: dict[str, MachineCaps] = {}
    cands: list[Candidate] = []
    for cid in carriers:
        live_cap = float(getattr(coord.member(cid), "payload_capacity_m3", 0.0)) or None
        caps[cid] = MachineCaps.from_profile(profile_for(cid), payload_capacity_m3=live_cap)
        cands.append(Candidate(
            candidate_id=cid, machine_id=cid,
            description=f"{cid} take next load at {source_zone}",
            route_len_m=coord.distance_to_zone(cid, source_zone),
            zones_entered=(source_zone,),
            load_volume_m3=caps[cid].payload_capacity_m3,
            round_trip=True,
        ))
    res = scorer.rank(cands, caps, remaining_job_m3=target_m3)
    order = [c.machine_id for c in res.ranked] or carriers
    return order, res.as_dict()


async def _run_concurrent_earthmoving(coord: Coordinator, roles: dict[str, str]) -> CoopResult:
    loader = roles.get("loader", "zx200")
    carriers = _carrier_ids(roles)
    source_zone = roles.get("source_zone", roles.get("excavation_zone", ""))
    dump_zone = roles.get("dump_zone", roles.get("destination_zone", ""))
    if not source_zone or not dump_zone:
        return CoopResult(False, "concurrent_earthmoving requires source_zone and dump_zone roles.")
    if not carriers:
        return CoopResult(False, "concurrent_earthmoving requires a 'carriers' role (comma-separated ids).")

    # Move the loader to the dig area first (once, sequentially). Only once this is in place can concurrent loading begin.
    ready_check = getattr(coord, "loader_ready_at_source", None)
    if callable(ready_check):
        try:
            ready, _dist, _radius = ready_check(loader, source_zone)
        except ValueError as exc:
            return CoopResult(False, str(exc))
        if not ready:
            moved = await coord.dispatch_and_wait(
                loader, "construction.move", destination_zone=source_zone, timeout=180.0)
            if not moved:
                return CoopResult(False, f"Loader {loader} could not reach source zone {source_zone}.")

    target = coord.remaining_dump_volume(dump_zone)
    # If the target volume is unspecified, cap it at one round of carrier capacity (prevents an infinite loop).
    if target is None or target <= 0.0:
        target = sum(max(0.0, float(getattr(coord.member(c), "payload_capacity_m3", 0.0))) for c in carriers)
    remaining = [float(target)]              # remaining load allocation (decremented under the lock)
    delivered = {c: 0.0 for c in carriers}   # delivered volume (per carrier)
    cycles = {c: 0 for c in carriers}
    loader_lock = asyncio.Lock()             # the loader's physical exclusion (loading slot = capacity-1 hard floor)

    order, audit = _rank_carriers(coord, carriers, source_zone, target)
    logger.info("[concurrent_earthmoving] loader=%s carriers=%s target=%.1f order=%s",
                loader, carriers, target, order)
    if audit:
        logger.info("[concurrent_earthmoving] best-response %s", audit)

    async def carrier_cycle(cid: str, rank: int) -> None:
        # Stagger the start slightly by rank order -> the best carrier is more likely to grab the loading slot first.
        await asyncio.sleep(0.1 * rank)
        while True:
            # -- Loading slot (exclusive): check remaining -> position -> load -> decrement remaining --
            async with loader_lock:
                if remaining[0] <= 0.05:
                    return
                cap = coord.remaining_capacity(cid)
                target_load = max(0.0, min(cap, remaining[0]))
                if target_load <= 0.05:
                    return
                try:
                    arrangements = coord.choose_loading_arrangements(
                        loader, cid, source_zone=source_zone, dump_zone=dump_zone, max_candidates=4)
                except ValueError as exc:
                    logger.warning("[concurrent_earthmoving] %s arrangement failed: %s", cid, exc)
                    return
                placed = False
                pose = arrangements[0]
                for pose in arrangements:
                    placed = await coord.dispatch_and_wait(
                        cid, "construction.move",
                        parameters={"goal_x": pose["receiver_x"], "goal_y": pose["receiver_y"],
                                    "goal_yaw": pose["receiver_yaw"], "goal_radius_m": 1.0},
                        timeout=120.0)
                    if placed:
                        break
                if not placed:
                    logger.warning("[concurrent_earthmoving] %s could not reach a loading pose", cid)
                    return
                await coord.dispatch_and_wait(
                    loader, "construction.load",
                    parameters={"target_truck": cid, "target_volume_m3": target_load,
                                "bucket_volume_m3": 1.0, "swing_to_rad": pose["loader_swing_to_rad"]},
                    source_zone=source_zone)
                loaded = float(getattr(coord.member(cid), "payload_m3", 0.0))
                remaining[0] -= max(0.0, loaded)
            # -- Haul + dump (outside the exclusion = concurrent with other carriers' loading) --
            hauled = await coord.dispatch_and_wait(
                cid, "construction.move", destination_zone=dump_zone, timeout=240.0)
            if hauled:
                await coord.dispatch_and_wait(
                    cid, "construction.dump", destination_zone=dump_zone, timeout=120.0)
                delivered[cid] += loaded
                cycles[cid] += 1

    await asyncio.gather(*(carrier_cycle(c, i) for i, c in enumerate(order)), return_exceptions=True)

    total = sum(delivered.values())
    moved = coord.remaining_dump_volume(dump_zone)
    done = (moved is not None and moved <= 0.05) or total >= float(target) * 0.95
    detail = (f"Concurrent earthmoving: delivered ~{total:.1f}m3 of {target:.1f}m3 target "
              f"with {len([c for c in cycles if cycles[c] > 0])} carriers "
              f"({', '.join(f'{c}:{cycles[c]}cyc' for c in carriers)}).")
    return CoopResult(done, detail, payload={
        "delivered_m3": round(total, 2), "target_m3": round(float(target), 2),
        "cycles": cycles, "loader": loader, "carriers": carriers,
        "best_response": audit})


CONCURRENT_EARTHMOVING = CooperativeSkillSpec(
    name="concurrent_earthmoving",
    roles={"loader": "excavator", "carriers": "dump_truck"},
    description=(
        "Run a full excavate->load->haul->dump cycle with MULTIPLE carriers operating CONCURRENTLY. "
        "Pass roles={'loader':<excavator id>, 'carriers':'<id1,id2,...>', 'source_zone':<excavation id>, "
        "'dump_zone':<dump id>}. One loader fills one carrier at a time (the loading slot is mutually "
        "exclusive), while the other carriers haul, dump, and return in parallel. The mean-field "
        "best-response scorer (congestion shadow prices + machine capacity/speed) decides which carrier "
        "loads next. Use this for multi-carrier earthmoving instead of issuing per-machine moves one at a time."),
    runner=_run_concurrent_earthmoving,
)
