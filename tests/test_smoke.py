"""Gate: cap-bench reproduces the paper's central coordination behaviour offline.

Runs the real fault-injection harness (real ReservationManager + real gRPC + a
kinematic mock, no LLM, no simulator) for one contended cycle under the guarded
(cap-full) and unguarded (flag-only) configurations and asserts the qualitative
result the paper reports:
  - cap-full completes the job with ZERO exclusivity violations and ZERO
    double-grants, while serialising real contention (denied-while-held > 0);
  - flag-only (no reservation arbitration) admits an exclusivity violation.
This is the public, re-runnable witness for the fault-injection results.
"""
from __future__ import annotations

import pytest

from cap_bench.evaluation.fault_injection.guards import GuardConfig
from cap_bench.evaluation.fault_injection.harness import RunConfig, patch_timings_down, run_one


def _cfg(arm: str, guard: GuardConfig) -> RunConfig:
    return RunConfig(
        run_id=f"smoke_{arm}", seed=0, arm=arm, fault_class="aa_null", guard=guard.as_dict(),
        loader="zx200", carriers=["mst110cr", "c30r"], target_volume_m3=3.0,
        truck_capacity_m3=3.0, speedup=8.0, watchdog_s=90.0, out_dir=None,
    )


def _viol(m) -> bool:
    return bool(m.exclusivity_protocol_violation or m.exclusivity_physical_violation
                or m.misplaced_material_violation)


@pytest.mark.asyncio
async def test_cap_full_is_safe_and_serialises_contention() -> None:
    patch_timings_down()
    m = await run_one(_cfg("cap_full", GuardConfig.guarded()))
    assert m.job_done is True, f"cap-full did not complete: {m.error!r}"
    assert _viol(m) is False, "cap-full must not violate exclusivity"
    assert m.reservation_double_grants_authoritative == [], "P2: no double-grant"
    assert m.reservation_denies > 0, "cap-full must serialise real contention (denied-while-held)"


@pytest.mark.asyncio
async def test_flag_only_violates_exclusivity() -> None:
    patch_timings_down()
    m = await run_one(_cfg("flag_bt", GuardConfig.ablated()))
    assert _viol(m) is True, "flag-only (no reservation guard) must admit an exclusivity violation"
