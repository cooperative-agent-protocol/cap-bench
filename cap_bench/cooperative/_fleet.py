"""Multi-pit fleet helpers for five-machine earthmoving (WS3) + price-aware assignment (WS4 live).

A *pit* is one (loader, excavation-zone) pair. Supporting several pits lets two excavators
(e.g. zx200 + zx120) load at two dig zones while carriers haul to a shared dump — a genuine
five-machine concurrent operation. Each pit has its own loading slot, so loading at different
pits proceeds in parallel (the coordinator gives each pit its own asyncio.Lock).

`assign_carrier_to_pit` is also the live realisation of the mean-field price-aware ASSIGNMENT:
it ranks the open pits for a carrier with the `BestResponseScorer`, whose externality term carries
the dig-zone congestion shadow price, so under congestion carriers spread across pits (deconfliction)
instead of all queueing at one loader. With `w_ext=0` it reverts to nearest/cheapest-geometric.

These helpers are pure (no asyncio, no I/O) so they unit-test without a running loop; the per-pit
Locks live in the async runner, not here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pit:
    """One (loader, excavation-zone) loading site. Frozen so it is hashable (dict key)."""

    loader: str
    zone: str

    @property
    def slot(self) -> str:
        # Logical loading-slot resource id (machine-side CAP reservation key); unique per (zone, loader).
        return f"loading:{self.zone}:{self.loader}"


def _csv(s: Any) -> list[str]:
    return [x.strip() for x in str(s or "").split(",") if x.strip()]


def parse_pits(roles: dict[str, str]) -> list[Pit]:
    """Build the pit list from roles. Backward compatible: a single loader+source_zone -> one pit.

    Accepts `loaders`/`loader` and `source_zones`/`source_zone`/`excavation_zone` (comma lists).
    Equal-length lists are paired positionally; a length-1 side is broadcast over the other.
    Raises ValueError on a genuine length mismatch (so the runner can report it). Returns [] when
    no source zone is given (runner reports the missing-zone error with its standard message).
    """
    loaders = _csv(roles.get("loaders") or roles.get("loader"))
    zones = _csv(roles.get("source_zones") or roles.get("source_zone") or roles.get("excavation_zone"))
    if not loaders:
        loaders = ["zx200"]
    if not zones:
        return []
    if len(loaders) != len(zones):
        if len(loaders) == 1:
            loaders = loaders * len(zones)
        elif len(zones) == 1:
            zones = zones * len(loaders)
        else:
            raise ValueError(
                f"loaders ({len(loaders)}) and source_zones ({len(zones)}) length mismatch; "
                "pass equal-length lists or a single value to broadcast.")
    pits: list[Pit] = []
    seen: set[str] = set()
    for ld, z in zip(loaders, zones, strict=True):
        p = Pit(ld, z)
        if p.slot in seen:
            continue
        seen.add(p.slot)
        pits.append(p)
    return pits


def split_target_across_pits(coord: Any, dump_zone: str, pits: list[Pit]) -> dict[Pit, float] | None:
    """Split the dump zone's target volume across pits proportional to each loader's dig rate.

    Returns {Pit: allotment} (sum == target, last pit gets the remainder so rounding cannot
    over/under-shoot), or None when no positive target is defined (caller uses an allotment fallback).
    """
    total = coord.remaining_dump_volume(dump_zone)
    if total is None or total <= 0.0 or not pits:
        return None
    from cap_bench.machine_profiles import profile_for
    rates: list[float] = []
    for p in pits:
        try:
            r = float(getattr(profile_for(p.loader), "dig_rate_m3_per_min", 0.0))
        except Exception:  # noqa: BLE001
            r = 0.0
        rates.append(r if r > 0.0 else 1.0)
    s = sum(rates) or float(len(pits))
    out: dict[Pit, float] = {}
    acc = 0.0
    for i, p in enumerate(pits):
        share = round(total - acc, 3) if i == len(pits) - 1 else round(total * rates[i] / s, 3)
        acc += share
        out[p] = max(0.0, share)
    return out


def assign_carrier_to_pit(coord: Any, carrier: str, pits: list[Pit],
                          remaining_by_pit: dict[Pit, float] | None, *,
                          busy_slots: frozenset[str] = frozenset()) -> Pit | None:
    """Choose the best open pit for a carrier (price-aware best response).

    Open = allotment still > 0.05 (or all pits when no allotment split). With >1 open pit, rank by
    `BestResponseScorer` so the dig-zone congestion shadow price (externality) + a commitment cost for
    a currently-busy slot push the carrier toward the less-congested pit. Falls back to the first open
    pit if the mean-field/scorer is unavailable. Returns None when no pit has remaining allotment.
    """
    if remaining_by_pit:
        open_pits = [p for p in pits if remaining_by_pit.get(p, 0.0) > 0.05]
    else:
        open_pits = list(pits)
    if not open_pits:
        return None
    if len(open_pits) == 1:
        return open_pits[0]
    try:
        from cap_bench.machine_profiles import profile_for
        from cap_bench.mean_field import BestResponseScorer, Candidate, MachineCaps, ScoreWeights
    except Exception:  # noqa: BLE001
        return open_pits[0]
    try:
        snapshot = coord.mean_field_snapshot()
    except Exception:  # noqa: BLE001
        snapshot = None
    try:
        w_ext = float(coord.best_response_w_ext())
    except Exception:  # noqa: BLE001
        w_ext = 1.0
    scorer = BestResponseScorer(snapshot, ScoreWeights(w_ext=w_ext))
    live_cap = float(getattr(coord.member(carrier), "payload_capacity_m3", 0.0)) or None
    caps = {carrier: MachineCaps.from_profile(profile_for(carrier), payload_capacity_m3=live_cap)}
    remaining_total = sum(remaining_by_pit.values()) if remaining_by_pit else None
    cands = [
        Candidate(candidate_id=str(i), machine_id=carrier,
                  route_len_m=coord.distance_to_zone(carrier, p.zone),
                  zones_entered=(p.zone,), load_volume_m3=caps[carrier].payload_capacity_m3,
                  reserved_by_other=(p.slot in busy_slots), round_trip=True)
        for i, p in enumerate(open_pits)
    ]
    res = scorer.rank(cands, caps, remaining_job_m3=remaining_total)
    try:
        return open_pits[int(res.selected_candidate_id)]
    except (ValueError, IndexError):
        return open_pits[0]
