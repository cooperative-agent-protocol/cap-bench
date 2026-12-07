"""cooperative_load — cooperative loading skill for excavator + carrier (the first CooperativeSkill implementation).

Roles: loader=excavator, receiver=carrier. Steps:
  (1) Joint precondition: from the excavation area, dump area, and both machines' poses, the
      cooperative task chooses a loading arrangement and places the receiver so its bed faces
      the excavator -> ready to start once placement completes.
  (2) Cooperative execution: the loader fills until full (the receiver's remaining capacity)
      (swinging toward the bed direction).
  (3) Joint postcondition: judge whether the receiver is full **across both machines** (placement
      success + load amount reached).

Drawing on irvs loading (DUMP_MOVE: swing -> follow_waypoints -> swing / excavate_and_release),
this benchmark bundles cooperative-arrangement selection + single-machine skills (move/load) via the Coordinator.
"""

from __future__ import annotations

from .base import CooperativeSkillSpec, CoopResult, Coordinator


async def _run_cooperative_load(coord: Coordinator, roles: dict[str, str]) -> CoopResult:
    loader = roles.get("loader", "zx200")
    receiver = roles.get("receiver", "mst110cr")
    source_zone = roles.get("source_zone", roles.get("excavation_zone", ""))
    dump_zone = roles.get("dump_zone", roles.get("destination_zone", ""))
    if not source_zone or not dump_zone:
        return CoopResult(False, "cooperative_load requires source_zone and dump_zone roles.")
    # Physical loading is not a fixed site-authored stop point. Reserve the
    # semantic cooperative work resource so another truck does not enter the same
    # loader/source interaction, while the loading arrangement itself is selected
    # below from machine pose and area context.
    resource_id = roles.get("resource_id", f"cooperative-load:{source_zone}:{loader}")
    if not coord.reserve(resource_id, receiver):
        return CoopResult(False, f"Cooperative loading resource '{resource_id}' is already reserved.")
    try:
        ready_check = getattr(coord, "loader_ready_at_source", None)
        if callable(ready_check):
            try:
                ready, dist_m, radius_m = ready_check(loader, source_zone)
            except ValueError as exc:
                return CoopResult(False, str(exc))
            if not ready:
                return CoopResult(
                    False,
                    f"Loader {loader} is not at source_zone {source_zone}: "
                    f"distance {dist_m:.1f}m from center, source radius {radius_m:.1f}m. "
                    "Move the loader into the excavation/source area before cooperative_load.")

        # (1) Joint precondition: the cooperative task chooses a loading arrangement and places the receiver.
        # The receiver's Machine operator autonomously plans the route from the shared canvas.
        try:
            choose_many = getattr(coord, "choose_loading_arrangements", None)
            poses = choose_many(
                loader, receiver, source_zone=source_zone, dump_zone=dump_zone, max_candidates=4,
            ) if callable(choose_many) else [
                coord.choose_loading_arrangement(loader, receiver, source_zone=source_zone, dump_zone=dump_zone)
            ]
        except ValueError as exc:
            return CoopResult(False, str(exc))
        placement_failures: list[str] = []
        pose = poses[0]
        placed = False
        for idx, candidate in enumerate(poses, start=1):
            pose = candidate
            placed = await coord.dispatch_and_wait(
                receiver, "construction.move",
                parameters={
                    "goal_x": pose["receiver_x"],
                    "goal_y": pose["receiver_y"],
                    "goal_yaw": pose["receiver_yaw"],
                    "goal_radius_m": 1.0,
                },
                timeout=120.0)
            if placed:
                break
            placement_failures.append(
                f"#{idx} ({pose['receiver_x']:.2f},{pose['receiver_y']:.2f}, yaw={pose['receiver_yaw']:.2f})")
        if not placed:
            return CoopResult(
                False,
                f"Receiver {receiver} could not reach any cooperative loading pose "
                f"(attempted {', '.join(placement_failures)}).")

        # (2) Cooperative execution: by default load until full. If the dump zone has a target soil volume, cap it at the remaining job amount.
        cap = coord.remaining_capacity(receiver)
        remaining_job = coord.remaining_dump_volume(dump_zone)
        target_load = min(cap, remaining_job) if remaining_job is not None else cap
        if target_load <= 0.0:
            return CoopResult(
                True,
                f"Cooperative loading skipped: dump target for {dump_zone} is already satisfied.",
                payload={"receiver_full": coord.truck_full(receiver),
                         "receiver_payload_m3": round(coord.member(receiver).payload_m3, 2),
                         "target_load_m3": round(target_load, 2)})
        # Recompute swing/reach from the receiver's **actual parked pose** (absorbs ~0.75m+yaw stopping
        # error vs. the planned value, placing the release at the actual bed center). Falls back to the planned value when measurement is impossible.
        load_params = {"target_truck": receiver, "target_volume_m3": target_load,
                       "bucket_volume_m3": 1.0, "swing_to_rad": pose["loader_swing_to_rad"],
                       "bed_dist_m": pose["bed_dist_from_loader_m"]}
        measured = getattr(coord, "measured_bed_geometry", None)
        geom = measured(loader, receiver) if measured is not None else None
        if geom is not None:
            load_params["swing_to_rad"] = geom["swing_to_rad"]
            load_params["bed_dist_m"] = geom["bed_dist_m"]
            # WorkOrder parameters are stringified as scalars, so pass x/y individually rather than a list
            load_params["bed_center_x"] = geom["bed_center_x"]
            load_params["bed_center_y"] = geom["bed_center_y"]
        await coord.dispatch_and_wait(
            loader, "construction.load",
            parameters=load_params,
            source_zone=source_zone)

        # (3) Joint postcondition: whether the receiver is full (placement OK + load amount reached, judged across both machines).
        full = coord.truck_full(receiver)
        pm = coord.member(receiver).payload_m3
        enough_for_job = remaining_job is not None and pm >= max(0.0, target_load) * 0.95
        success = full if remaining_job is None else enough_for_job
        return CoopResult(
            success, f"Cooperative loading {'completed' if success else 'not complete'}: "
                     f"{receiver} payload {pm:.1f}m3 / target {target_load:.1f}m3 "
                     f"(loader={loader} dumped into the bed).",
            payload={"receiver_full": full, "receiver_payload_m3": round(pm, 2),
                     "target_load_m3": round(target_load, 2),
                     "bed_dist_m": pose.get("bed_dist_from_loader_m"),
                     "loading_arrangement": pose})
    finally:
        coord.release(resource_id, receiver)  # release the cooperative work resource whether loading succeeds or fails


COOPERATIVE_LOAD = CooperativeSkillSpec(
    name="cooperative_load",
    roles={"loader": "excavator", "receiver": "dump_truck"},
    description=("Two-machine cooperative loading. The loader excavator fills the receiver dump truck. "
                 "The cooperative task chooses a receiver pose from the excavation area, dump area, and "
                 "machine poses so the bed faces the excavator within bucket reach. Each machine still "
                 "plans its own route from the shared canvas. Completion is judged by receiver payload."),
    runner=_run_cooperative_load,
)
