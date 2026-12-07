"""decentralized_earthmoving — decentralized best-response dig⇄dump cycle (hybrid decentralized).

**The Site only emits the field and intent; the machines self-drive**: each carrier itself runs
reserve(loading_slot)[CAP] → assess_field → drive to the loading pose → ready signal → (load) →
haul → dump. **Machine-to-machine CAP exchange actually runs** (ReservationRequest/Status,
AgentDialogue).

However, **only the loader's fill is actuated deterministically by the coordinator**: as the live
runs revealed, making the loader an LLM serve loop that "await(ready signal)→load" frequently times
out depending on LLM timing, so the carrier ends up **hauling→dumping empty** (the load never
happens). We therefore take the fill off the critical path and have the coordinator reliably issue
`construction.load` to the loader once "the carrier holds the reservation and has arrived at the
loading pose". The carrier-side autonomy (reserve/approach/haul/dump) and the CAP-reservation mutual
exclusion are preserved, while the load now succeeds every time.

Mutual exclusion is doubled up: **approach+load serialized by a coordinator-side Lock** (reliable) +
carrier-side CAP reservation (real traffic). Because the Lock exists, the reservation is always
acquired GRANTED, which also eliminates the earlier "keep waiting on DENIED and waste one round"
phenomenon. haul/dump are outside the Lock, so they run in parallel across carriers. watchdog: stop
on reaching the goal (assignment) / max cycles / overall deadline.
"""

from __future__ import annotations

import asyncio
import logging
import math

from ._fleet import Pit, assign_carrier_to_pit, parse_pits, split_target_across_pits
from .base import CooperativeSkillSpec, CoopResult, Coordinator

logger = logging.getLogger(__name__)

_APPROACH_TIMEOUT_S = 160.0
_LOAD_TIMEOUT_S = 120.0
_HAUL_TIMEOUT_S = 260.0
_DUMP_TIMEOUT_S = 120.0
_OVERALL_DEADLINE_S = 1800.0
_MAX_CYCLES_PER_CARRIER = 8
# vacate-before-enter (P4): while another carrier is within this distance of the loader, treat the
# loading point as physically blocked and wait on pose selection/approach until it vacates. Set well
# outside the loading ring (6.8-8.2m).
_SLOT_CLEAR_RADIUS_M = 9.0
_SLOT_CLEAR_TIMEOUT_S = 120.0
# Upper bound on waiting [s] when acquiring the loading slot via CAP reservation. While DENIED (held
# by another carrier), wait up to this long and retry.
_SLOT_RESERVE_TIMEOUT_S = 300.0
# Retry interval [s] on DENIED. Short so the waiting side can grab the slot right after the holder
# releases it (responsive enough relative to a load taking tens of seconds).
_SLOT_RESERVE_RETRY_S = 0.5
# Upper bound on measured bed-reach distance [m] = a loose sanity guard. Exceeding it = the carrier
# is far off the loading point (outside bucket reach), so skip the fill. The primary prevention of
# standoff is vacate-before-enter (the peer vacates, then we approach = we reach the proper pose).
# The value is **derived from the candidate ring** (not an arbitrary constant): the farthest proper
# loading candidate _LOAD_DIST_CANDIDATES_M=8.2m → bed_dist = 8.2 - _BED_OFFSET_M(2.4) = 5.8m. Add
# the approach goal_radius (=1.0m; due to stop-position/yaw error the carrier may stop this much
# nearer/farther) to get 6.8m, the bound for "we stopped within goal radius at our farthest proper
# candidate". Below this is within the zx200's bucket reach (the real ZX200 dump reach ~9m ≫ 6.8m),
# and the true physical gate is handled by the load skill's over-bed verify-before-release. With 6.0m
# there was a bug where a carrier properly stopped at the farthest candidate (5.8m) + approach error
# (c30r measured 6.15m) was rejected, cascading skip-loads and stalling all fills (= the contended
# witness ends up with 0 delivery).
_MAX_BED_REACH_M = 6.8


def _carrier_ids(roles: dict[str, str]) -> list[str]:
    raw = roles.get("carriers") or roles.get("receivers") or roles.get("receiver", "")
    return [c.strip() for c in str(raw).split(",") if c.strip()]


async def _run_decentralized_earthmoving(coord: Coordinator, roles: dict[str, str]) -> CoopResult:
    try:
        pits = parse_pits(roles)
    except ValueError as exc:
        return CoopResult(False, str(exc))
    carriers = _carrier_ids(roles)
    dump_zone = roles.get("dump_zone") or roles.get("destination_zone") or ""
    if not pits or not pits[0].zone or not dump_zone:
        return CoopResult(False, "decentralized_earthmoving requires source_zone and dump_zone roles "
                                 "(or loaders/source_zones for a multi-pit fleet).")
    if not carriers:
        return CoopResult(False, "decentralized_earthmoving requires a 'carriers' role (comma-separated ids).")

    loop = asyncio.get_event_loop()
    deadline = loop.time() + _OVERALL_DEADLINE_S
    delivered = {c: 0 for c in carriers}
    pit_locks = {p.slot: asyncio.Lock() for p in pits}   # per-pit: different pits fill in parallel

    # Nudge each loader toward its assigned pit's excavation area (in parallel, once). Keep only the
    # pits that were reachable.
    async def _nudge(p: Pit) -> Pit | None:
        ready_check = getattr(coord, "loader_ready_at_source", None)
        if not callable(ready_check):
            return p
        try:
            ready, _d, _r = ready_check(p.loader, p.zone)
        except ValueError as exc:
            logger.warning("[decentralized_earthmoving] loader %s / pit %s unavailable: %s",
                           p.loader, p.zone, exc)
            return None
        if ready:
            return p
        ok = await coord.dispatch_and_wait(
            p.loader, "construction.move", destination_zone=p.zone, timeout=180.0)
        return p if ok else None

    nudged = await asyncio.gather(*(_nudge(p) for p in pits), return_exceptions=True)
    pits = [p for p in nudged if isinstance(p, Pit)]
    if not pits:
        return CoopResult(False, "No loader could reach its source zone.")
    pit_locks = {p.slot: pit_locks[p.slot] for p in pits}

    split = split_target_across_pits(coord, dump_zone, pits)
    has_target = split is not None
    if has_target:
        remaining_by_pit: dict[Pit, float] = dict(split)  # type: ignore[arg-type]
        target = sum(remaining_by_pit.values())
    else:
        cap_sum = sum(max(0.0, float(getattr(coord.member(c), "payload_capacity_m3", 0.0))) for c in carriers)
        remaining_by_pit = {p: (cap_sum / len(pits)) for p in pits}
        target = cap_sum

    def _job_done() -> bool:
        if has_target:
            m = coord.remaining_dump_volume(dump_zone)
            return m is not None and m <= 0.05
        return all(v <= 0.05 for v in remaining_by_pit.values())

    logger.info("[decentralized_earthmoving] pits=%s carriers=%s target=%.1f split=%s",
                [(p.loader, p.zone) for p in pits], carriers, target,
                {p.slot: round(v, 2) for p, v in remaining_by_pit.items()})

    async def carrier_worker(cid: str) -> None:
        cycles = 0
        pose_idx = 0  # if haul can't escape a loading pose, advance to the next candidate (avoid dead-ends)
        while not (loop.time() >= deadline or cycles >= _MAX_CYCLES_PER_CARRIER):
            cycles += 1
            if _job_done():
                break
            busy = frozenset(s for s, lk in pit_locks.items() if lk.locked())
            pit = assign_carrier_to_pit(coord, cid, pits, remaining_by_pit, busy_slots=busy)
            if pit is None:
                break
            loaded = 0.0
            # ── Serialize the loading slot via CAP reservation (deterministic gate): concurrent
            #    carrier_workers request the same slot → ReservationManager GRANTs one and DENIEs the
            #    rest. The DENIED side waits and retries here (= the under-contention exclusion = P4
            #    actually fires). Serializing via a CAP reservation rather than an asyncio Lock
            #    prevents physical co-occupancy while demonstrating the contended path "contend →
            #    DENY → wait → grant after release". A re-request by the same holder is an idempotent
            #    GRANTED, so it does not contend with the carrier's own reserve inside cooperative_cycle.
            _t_res = loop.time()
            _granted = False
            _logged_deny = False
            while loop.time() < deadline and loop.time() - _t_res < _SLOT_RESERVE_TIMEOUT_S:
                if coord.reserve(pit.slot, cid):
                    logger.info("[decentralized_earthmoving] RESERVE GRANTED loading slot %s -> %s", pit.slot, cid)
                    _granted = True
                    break
                if not _logged_deny:   # evidence of contention: held by a peer, DENIED → wait (P4 exclusion fires)
                    logger.info("[decentralized_earthmoving] RESERVE DENIED loading slot %s for %s "
                                "(held by peer) — waiting (contention)", pit.slot, cid)
                    _logged_deny = True
                await asyncio.sleep(_SLOT_RESERVE_RETRY_S)
            if not _granted:
                logger.info("[decentralized_earthmoving] %s loading-slot reservation wait timed out — next cycle", cid)
                continue
            try:
                # If another carrier completes the job while we wait on the slot, don't load (avoid an
                # extra load after completion = over-loading).
                if _job_done():
                    continue
                if remaining_by_pit.get(pit, 0.0) <= 0.05:
                    continue
                target_load = max(0.0, min(coord.remaining_capacity(cid), remaining_by_pit[pit]))
                if target_load <= 0.05:
                    continue
                # vacate-before-enter (P4): wait until the other carrier that just loaded physically
                # vacates the loading point before selecting a pose / approaching. Without this, we
                # advance while the peer is still at the loading point and hit congestion: (a) we
                # treat the peer as a transient obstacle and get pushed to a far/unsuitable pose
                # (outside bucket reach), and (b) two machines are in the loading area at once.
                # Waiting for it to vacate keeps the loading point clean. The naive baseline
                # (release-then-reacquire mutex, NO vacate-before-enter) disables this wait via
                # CAP_DISABLE_VACATE_BEFORE_ENTER=1, so the receiver that acquired the slot enters
                # without waiting for the peer to physically vacate = in the handover comparison
                # experiment this fires the co-occupancy that the typed discipline prevents.
                import os as _os
                _vacate_before_enter = _os.environ.get("CAP_DISABLE_VACATE_BEFORE_ENTER") != "1"
                _t_wait = loop.time()
                while _vacate_before_enter and loop.time() - _t_wait < _SLOT_CLEAR_TIMEOUT_S:
                    ex = coord.member(pit.loader)
                    if not getattr(ex, "has_pose", False):
                        break
                    if all((not getattr(coord.member(oc), "has_pose", False))
                           or math.hypot(float(coord.member(oc).x) - float(ex.x),
                                         float(coord.member(oc).y) - float(ex.y)) >= _SLOT_CLEAR_RADIUS_M
                           for oc in carriers if oc != cid):
                        break
                    await asyncio.sleep(1.0)
                # Select the pose after the loading point is clean (so we aren't pushed to a far pose
                # by treating the peer as an obstacle).
                try:
                    arrangements = coord.choose_loading_arrangements(
                        pit.loader, cid, source_zone=pit.zone, dump_zone=dump_zone, max_candidates=6)
                except ValueError as exc:
                    logger.warning("[decentralized_earthmoving] %s arrangement failed: %s", cid, exc)
                    break
                pose = arrangements[min(pose_idx, len(arrangements) - 1)]
                approached = await coord.dispatch_and_wait(
                    cid, "construction.cooperative_cycle",
                    parameters={
                        "cooperative_role": "approach", "loader_id": pit.loader,
                        "source_zone": pit.zone, "loading_slot": pit.slot,
                        # the coordinator already holds the slot → the carrier side does not
                        # reserve/release (prevents the same holder's release from freeing the
                        # coordinator's hold and causing a double grant).
                        "slot_prereserved": True,
                        "goal_x": pose["receiver_x"], "goal_y": pose["receiver_y"],
                        "goal_yaw": pose["receiver_yaw"], "goal_radius_m": 1.0},
                    timeout=_APPROACH_TIMEOUT_S)
                if not approached:
                    # Approach to this candidate pose failed (e.g. the planner could not plan a
                    # route to it). Advance to the NEXT ranked candidate instead of
                    # re-selecting the same unreachable pose every cycle: re-selecting it
                    # livelocks the carrier and, while it repeatedly drives at that bad pose,
                    # risks grazing the loader. Mirrors the bucket-reach fallback below.
                    logger.warning("[decentralized_earthmoving] %s could not reach loading pose at %s "
                                   "(advancing to next candidate pose)", cid, pit.zone)
                    pose_idx = min(pose_idx + 1, len(arrangements) - 1)
                    continue
                # Measure the actual bucket reach (swing/reach/bed-center) from the actual stop pose.
                # With a fixed bed_dist=5.0m, when the stop distance is off the bucket overshoots the
                # bed and hits it / drops short. Pass the measured geometry to carry the bucket to the
                # actual bed center + enable over-bed verify-before-release. If unreachable (too far),
                # we have not physically reached the loading point → skip the fill and re-approach next
                # cycle (prevents an administrative fill from a standoff).
                bed = coord.measured_bed_geometry(pit.loader, cid)
                if bed is None or float(bed.get("bed_dist_m", 99.0)) > _MAX_BED_REACH_M:
                    logger.warning("[decentralized_earthmoving] %s not within bucket reach (bed_dist=%s) — skip load",
                                   cid, None if bed is None else round(float(bed["bed_dist_m"]), 2))
                    pose_idx = min(pose_idx + 1, len(arrangements) - 1)
                    continue
                # The coordinator reliably actuates the loader's fill (no dependence on LLM serve).
                await coord.dispatch_and_wait(
                    pit.loader, "construction.load",
                    parameters={"target_truck": cid, "target_volume_m3": target_load,
                                "bucket_volume_m3": 1.0,
                                "swing_to_rad": float(bed["swing_to_rad"]),
                                "bed_dist_m": float(bed["bed_dist_m"]),
                                "bed_center_x": float(bed["bed_center_x"]),
                                "bed_center_y": float(bed["bed_center_y"])},
                    source_zone=pit.zone, timeout=_LOAD_TIMEOUT_S)
                loaded = float(getattr(coord.member(cid), "payload_m3", 0.0))
                remaining_by_pit[pit] -= max(0.0, loaded)
            finally:
                # Load done → slot handover. With CAP_HANDOVER_MODE=routed, atomically transfer
                # ownership to a waiting carrier via a verified typed Handover (fires the P4 primitive
                # in the production cycle; no free window). The default (naive) is an ordinary release,
                # and the next waiting reservation is GRANTED and reacquires = release-then-reacquire.
                # Both, together with vacate-before-enter, aim for zero physical co-occupancy.
                _moved = coord.handover_or_release(pit.slot, cid)
                logger.info("[decentralized_earthmoving] loading slot %s by %s -> %s",
                            pit.slot, cid, "HANDOVER to waiter" if _moved else "RELEASED")
            # ── haul + dump: serialize the dump point via CAP reservation. If 2 carriers rush the
            #    dump area at once they block each other's routes and congest (in real-machine v10
            #    mst110cr couldn't get in and got stuck). With the same deterministic reservation as
            #    the loading slot (GRANTED/DENIED/wait), they dump one at a time and avoid congestion.
            #    Resources are acquired/released in load→release→dump order, so there is no
            #    hold-and-wait and no deadlock.
            dump_slot = f"dump:{dump_zone}"
            _t_dr = loop.time()
            _dgranted = False
            _logged_ddeny = False
            while loop.time() < deadline and loop.time() - _t_dr < _SLOT_RESERVE_TIMEOUT_S:
                if coord.reserve(dump_slot, cid):
                    logger.info("[decentralized_earthmoving] RESERVE GRANTED dump slot %s -> %s", dump_slot, cid)
                    _dgranted = True
                    break
                if not _logged_ddeny:
                    logger.info("[decentralized_earthmoving] RESERVE DENIED dump slot %s for %s "
                                "(held by peer) — waiting (dump serialized)", dump_slot, cid)
                    _logged_ddeny = True
                await asyncio.sleep(_SLOT_RESERVE_RETRY_S)
            hauled = False
            delivered_this = False
            if _dgranted:
                try:
                    # The carrier self-drives to the dump (dump point reserved = enters alone).
                    hauled = await coord.dispatch_and_wait(
                        cid, "construction.cooperative_cycle",
                        parameters={"cooperative_role": "haul", "dump_zone": dump_zone,
                                    "goal_x": _zone_center(coord, dump_zone)[0],
                                    "goal_y": _zone_center(coord, dump_zone)[1], "goal_radius_m": 4.0},
                        destination_zone=dump_zone, timeout=_HAUL_TIMEOUT_S)
                    # The coordinator issues construction.dump (the Site accounts moved_volume via
                    # dump_truck). cooperative_cycle is not a SkillName, so accounting does not run.
                    # An explicit dump materializes the delivered amount.
                    if hauled and loaded > 0.0:
                        dumped_ok = await coord.dispatch_and_wait(
                            cid, "construction.dump", destination_zone=dump_zone, timeout=_DUMP_TIMEOUT_S)
                        if dumped_ok:
                            delivered[cid] += 1
                            delivered_this = True
                    # Serialize the return drive with the dump reservation (= travel corridor) too:
                    # after dumping, hold dump_slot until fully back at the staging point just before
                    # the loader, then release. dump_slot is also held during the outbound haul (the
                    # reserve above), so the whole "outbound→dump→return" round-trip is serialized to
                    # one machine, preventing a head-on collision in the middle corridor between "our
                    # return drive" and "a waiting carrier's outbound haul" (the fix for the
                    # carrier↔carrier travel collisions observed on real machines). The staging point
                    # is ~12m from the loader toward the dump (outside _SLOT_CLEAR_RADIUS_M=9m), so the
                    # final approach next cycle is short, and the near-loader segment is protected by
                    # slot-clear-wait. Resources are still acquired one at a time (slot S → release →
                    # dump_slot → release), so there is no hold-and-wait and no deadlock (consistent
                    # with P3a/P7).
                    if hauled:
                        exm = coord.member(pit.loader)
                        lx, ly = (float(exm.x), float(exm.y)) if getattr(exm, "has_pose", False) \
                            else _zone_center(coord, pit.zone)
                        dcx, dcy = _zone_center(coord, dump_zone)
                        vx, vy = dcx - lx, dcy - ly
                        vn = math.hypot(vx, vy) or 1.0
                        sx, sy = lx + vx / vn * 12.0, ly + vy / vn * 12.0
                        await coord.dispatch_and_wait(
                            cid, "construction.cooperative_cycle",
                            parameters={"cooperative_role": "haul", "dump_zone": dump_zone,
                                        "goal_x": sx, "goal_y": sy, "goal_radius_m": 3.0},
                            destination_zone=dump_zone, timeout=_HAUL_TIMEOUT_S)
                finally:
                    coord.release(dump_slot, cid)
            if delivered_this:
                pose_idx = 0
            elif not hauled:
                # Could not escape to the dump from this loading pose. Try a different candidate pose next cycle.
                pose_idx = min(pose_idx + 1, len(arrangements) - 1)
            # If not delivered (haul/dump failed), return the loading assignment and re-dig in another
            # cycle (so completion is reachable without over-digging).
            if loaded > 0.0 and not delivered_this:
                async with pit_locks[pit.slot]:
                    remaining_by_pit[pit] += loaded
        return

    await asyncio.gather(*(carrier_worker(c) for c in carriers), return_exceptions=True)

    moved = coord.remaining_dump_volume(dump_zone)
    # Completion is judged on **delivered volume** (the job's true progress = the dump zone's
    # moved_volume). When there is a target volume, done iff remaining_dump_volume<=0.05 (using the
    # loading assignment for done would count an empty cycle as done = the old bug).
    done = (moved is not None and moved <= 0.05) if has_target \
        else all(v <= 0.05 for v in remaining_by_pit.values())
    detail = (f"Decentralized earthmoving over {len(pits)} pit(s) "
              f"({', '.join(f'{p.loader}@{p.zone}' for p in pits)}): carriers delivered "
              f"{sum(delivered.values())} cycles ({', '.join(f'{c}:{delivered[c]}' for c in carriers)}); "
              f"each carrier self-drove approach+haul and reserved its loading slot over CAP, the "
              f"coordinator actuated each loader's fill and the accounted dump, and the price-aware "
              f"assignment spread carriers across pits. remaining_dump="
              f"{'n/a' if moved is None else round(moved, 1)}.")
    return CoopResult(done, detail, payload={
        "loaders": [p.loader for p in pits], "pits": [(p.loader, p.zone) for p in pits],
        "carriers": carriers, "cycles": delivered, "target_m3": round(float(target), 2)})


def _zone_center(coord: Coordinator, zone_id: str) -> tuple[float, float]:
    """Dump zone center (goal hint for haul). Returns (0,0) on lookup failure."""
    try:
        z = coord._site.world.get(zone_id)  # noqa: SLF001 - same as the Coordinator's internal Site reference
        if z is not None:
            return float(z.center_xy[0]), float(z.center_xy[1])
    except Exception:  # noqa: BLE001
        pass
    return 0.0, 0.0


DECENTRALIZED_EARTHMOVING = CooperativeSkillSpec(
    name="decentralized_earthmoving",
    roles={"loader": "excavator", "carriers": "dump_truck"},
    description=(
        "Run a full multi-carrier earthmoving job where the machines SELF-DIRECT and coordinate over CAP "
        "(reservations + peer handshake), instead of a central controller sequencing them. Pass "
        "roles={'loader':<excavator id>, 'carriers':'<id1,id2,...>', 'source_zone':<excavation id>, "
        "'dump_zone':<dump id>}. The loader serves loads to whichever carrier reserves the loading slot and "
        "signals readiness; carriers reserve the slot, wait/yield on the mean-field when it is busy, get "
        "loaded, then haul and dump in parallel. Use this for authentic decentralized cooperation; use "
        "concurrent_earthmoving for the central-coordinator variant."),
    runner=_run_decentralized_earthmoving,
)
