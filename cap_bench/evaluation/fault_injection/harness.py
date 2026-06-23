"""harness.py — run one fault-injection trial over the REAL CAP gRPC runtime.

``run_one(cfg)`` wires, in-process and headless:
  - a scripted ClaudeSiteAgent (FakeModelClient) with the arm's reservation manager
    (real ReservationManager for the guarded arm; OptimisticReservationManager when
    the reservation guard is OFF),
  - a CapRuntimeServicer served on a free port via cap_sdk.server.serve,
  - a FrameTap installed on the servicer (with a FrameGuard for the guarded arm),
  - two carrier + one loader ScriptedMachineAgents connecting over real gRPC with
    KinematicMockHals,
  - a PoseBridge feeding poses into the Site fusion (also logged as occupancy rows),
then runs the site strategy under an asyncio.wait_for watchdog, tears everything
down, and computes metrics (online state + offline replay of the oracles).

Module-level timing constants (skills + decentralized runner + site wait poll) are
patched DOWN for speed and the patched values are returned for the manifest.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from cap_sdk.server import CapRuntimeServicer, serve
from pydantic import BaseModel, Field

from .eventlog import EventLog
from .faults import FaultPlan, seeded_rng, standard_mixes
from .guards import FrameGuard, GuardConfig, OptimisticReservationManager
from .oracles import ExclusivityOracle, MisplacedMaterialOracle, RecoveryTracker
from .scripted_machine import ScriptedMachineAgent
from .scripted_site import build_scripted_site
from .sim_hal import KinematicMockHal, PoseBridge

logger = logging.getLogger(__name__)

_SITE_AGENT_ID = "site-agent-01"


# ── config ────────────────────────────────────────────────────────────────
class RunConfig(BaseModel):
    run_id: str
    seed: int = 0
    arm: str = "guarded"                       # "guarded" | "ablated"
    fault_class: str = "aa_null"               # key into standard_mixes()
    guard: dict[str, bool] = Field(default_factory=lambda: GuardConfig.guarded().as_dict())
    loader: str = "zx200"
    carriers: list[str] = Field(default_factory=lambda: ["mst110cr", "c30r"])
    target_volume_m3: float = 3.0
    truck_capacity_m3: float = 3.0
    # speedup compresses wall-clock; it must stay modest so the 10 Hz pure-pursuit
    # control loop sees a stable per-step dt (speedup*0.1 s of sim time). Large values
    # make each control step rotate/translate too far and the heading loop oscillates.
    speedup: float = 4.0
    watchdog_s: float = 90.0
    out_dir: str | None = None                 # runs/<run_id>/ ; None == in-memory log

    def guard_config(self) -> GuardConfig:
        return GuardConfig(**self.guard)


@dataclass
class RunMetrics:
    run_id: str
    seed: int
    arm: str
    fault_class: str
    guard: dict[str, bool] = field(default_factory=dict)
    completed: bool = False
    job_done: bool = False
    moved_m3: float = 0.0
    target_m3: float = 0.0
    wall_s: float = 0.0
    timed_out: bool = False
    error: str = ""
    fault_summary: dict[str, int] = field(default_factory=dict)
    tap_counts: dict[str, int] = field(default_factory=dict)
    guard_rejects: int = 0
    # oracle verdicts
    exclusivity_protocol_violation: bool = False
    exclusivity_physical_violation: bool = False
    misplaced_material_violation: bool = False
    oracle_detail: dict[str, Any] = field(default_factory=dict)
    recovery: list[dict[str, Any]] = field(default_factory=list)
    # P2 witness from the arbiter's OWN authoritative transaction log (guard-ON base RM).
    # audit_double_grants == [] proves no GRANTED-while-held-by-peer occurred at ANY instant,
    # over the whole run (a temporal check, stronger than the end-state active() check above).
    reservation_txlog_len: int = 0
    reservation_denies: int = 0                                # genuine contention serialised by CAP
    reservation_double_grants_authoritative: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── speed patching ──────────────────────────────────────────────────────
def patch_timings_down() -> dict[str, Any]:
    """Patch module-level timing/dwell/timeout constants down for fast headless runs.

    Returns a dict of the patched values (for the manifest). Idempotent.
    """
    import cap_bench.cooperative.decentralized as dec
    import cap_bench.skills.dump as dump
    import cap_bench.skills.haul as haul
    import cap_bench.skills.load as load
    import cap_bench.skills.move as move

    patched: dict[str, Any] = {}

    def setattrs(mod, **kw):
        for k, v in kw.items():
            setattr(mod, k, v)
            patched[f"{mod.__name__}.{k}"] = v

    setattrs(move, _ARRIVE_SETTLE_S=0.3, _STUCK_WINDOW_S=30.0)
    # Generous per-leg timeouts (well under the watchdog) so a CPU-starved kinematic
    # move under heavy worker parallelism does not spuriously time out; speedup keeps
    # the actual leg wall-time to ~1-2 s, so these are slack, not the critical path.
    setattrs(dec,
             _APPROACH_TIMEOUT_S=40.0, _LOAD_TIMEOUT_S=30.0, _HAUL_TIMEOUT_S=40.0,
             _DUMP_TIMEOUT_S=30.0, _OVERALL_DEADLINE_S=180.0, _MAX_CYCLES_PER_CARRIER=6)
    # load/dump dwell + haul load_dwell are read from params with small defaults;
    # nothing to patch globally there.
    _ = (load, dump, haul)
    return patched


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def build_plan(cfg: RunConfig) -> FaultPlan:
    mix = standard_mixes().get(cfg.fault_class, {})
    return FaultPlan.build(mix, seeded_rng(cfg.seed))


# ── the trial ─────────────────────────────────────────────────────────────
async def run_one(cfg: RunConfig) -> RunMetrics:
    patched = patch_timings_down()
    log_path = f"{cfg.out_dir}/events.jsonl" if cfg.out_dir else None
    log = EventLog(cfg.run_id, log_path)
    metrics = RunMetrics(run_id=cfg.run_id, seed=cfg.seed, arm=cfg.arm,
                         fault_class=cfg.fault_class, guard=cfg.guard)
    gcfg = cfg.guard_config()
    plan = build_plan(cfg)

    port = _free_port()
    agent, fake, geom = build_scripted_site(cfg, log, port=port, fault_plan=plan)

    # arm: reservation guard OFF -> optimistic manager (always grant + shadow multimap)
    optimistic: OptimisticReservationManager | None = None
    if not gcfg.reservation:
        optimistic = OptimisticReservationManager()
        agent.reservations = optimistic

    # servicer with the agent's on_frame; install the tap (and guard for guarded arm)
    servicer = CapRuntimeServicer(on_frame=agent.on_frame, site_agent_id=_SITE_AGENT_ID)
    agent.servicer = servicer
    guard = FrameGuard() if gcfg.state_machine else None
    from .tap import FrameTap
    tap = FrameTap(servicer, plan, log, guard=guard, site_agent_id=_SITE_AGENT_ID)
    tap.install()

    server = await serve(servicer, port=port)

    # machines + kinematic HALs at their start poses
    starts = geom["carrier_starts"]
    hals: dict[str, KinematicMockHal] = {}
    machines: list[ScriptedMachineAgent] = []
    loader_xy = geom["loader_start"]
    hals[cfg.loader] = KinematicMockHal(list(_loader_joints(cfg.loader)), speedup=cfg.speedup,
                                        x0=loader_xy[0], y0=loader_xy[1], robot_id=cfg.loader)
    for c in cfg.carriers:
        # fallback staged outside the loader's vacate clear radius (>9 m from [6,0]) so an
        # unlisted extra carrier does not block a granted holder's vacate-before-enter wait.
        sx, sy = starts.get(c, [-7.0, -7.0])
        hals[c] = KinematicMockHal(list(_carrier_joints(c)), speedup=cfg.speedup,
                                   x0=sx, y0=sy, robot_id=c)

    for mid in (cfg.loader, *cfg.carriers):
        machines.append(ScriptedMachineAgent(
            mid, f"127.0.0.1:{port}", hal=hals[mid], fault_plan=plan, log=log,
            bypass_preflight=not gcfg.preflight))

    # pose bridge: feed Site fusion (poses are also logged as occupancy rows by the
    # separate _pose_logger task, which the offline oracles replay).
    bridge = PoseBridge(agent.fusion, hals, rate_hz=10.0, on_pose=None)

    stop = asyncio.Event()
    machine_tasks = [asyncio.create_task(m.run()) for m in machines]
    bridge_task: asyncio.Task | None = None
    pose_logger_task: asyncio.Task | None = None

    t0 = time.monotonic()
    try:
        # wait for all machines to connect (manifest received by the site)
        connected = await _await_connections(agent, [cfg.loader, *cfg.carriers], timeout=15.0)
        if not connected:
            metrics.error = f"machines did not connect: have {list(agent.connected())}"
            return _finalize(metrics, log, tap, plan, geom, cfg, agent, optimistic, t0, patched)

        bridge.start(stop)
        bridge_task = bridge._task
        pose_logger_task = asyncio.create_task(_pose_logger(hals, log, stop, rate_hz=10.0))

        try:
            await asyncio.wait_for(agent._run_strategy(agent._goal), timeout=cfg.watchdog_s)
            metrics.completed = True
        except asyncio.TimeoutError:
            metrics.timed_out = True
            metrics.error = "watchdog timeout"
        except Exception as exc:  # noqa: BLE001
            metrics.error = f"strategy error: {exc}"
            logger.exception("[harness] strategy raised")
    finally:
        stop.set()
        for t in machine_tasks:
            t.cancel()
        if bridge_task is not None:
            bridge_task.cancel()
        if pose_logger_task is not None:
            pose_logger_task.cancel()
        await asyncio.gather(*machine_tasks, return_exceptions=True)
        for t in (bridge_task, pose_logger_task):
            if t is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
        await tap.aclose()
        with contextlib.suppress(Exception):
            await server.stop(grace=0.5)

    return _finalize(metrics, log, tap, plan, geom, cfg, agent, optimistic, t0, patched)


def _finalize(metrics, log, tap, plan, geom, cfg, agent, optimistic, t0, patched):  # noqa: ANN001
    metrics.wall_s = round(time.monotonic() - t0, 3)
    metrics.fault_summary = plan.fired_summary()
    metrics.tap_counts = dict(tap.counts)
    metrics.guard_rejects = len(getattr(tap._guard, "rejects", []) or []) if tap._guard else 0

    # job state (physical ground truth: dump zone moved volume)
    dump_id = geom["dump"]["zone_id"]
    jp = agent.world_model.job_progress(dump_id)
    metrics.moved_m3 = float(jp.get("moved_m3", 0.0))
    metrics.target_m3 = float(jp.get("target_m3", 0.0))
    metrics.job_done = bool(jp.get("done", False))

    # ── oracles (offline replay) ──
    events = list(log.records)
    slot_ids = [f"loading:{geom['excavation']['zone_id']}:{cfg.loader}"]
    slot_centers = {slot_ids[0]: tuple(geom["excavation"]["center"])}
    excl = ExclusivityOracle(slot_resource_ids=slot_ids, slot_centers=slot_centers, footprint_m=4.0)
    import time as _t
    proto = excl.protocol_check(
        reservations_active=agent.reservations.active(now=_t.time()),
        shadow_holders=(optimistic.shadow_concurrent_holders() if optimistic else None),
        double_grants=(optimistic.double_grants if optimistic else None))
    phys = excl.physical_check_from_events(events, carrier_ids=cfg.carriers)
    misp = MisplacedMaterialOracle(dump_center=tuple(geom["dump"]["center"]),
                                   dump_radius_m=float(geom["dump"]["radius_m"]))
    misp_res = misp.check_from_events(events, carrier_ids=cfg.carriers)
    recov = RecoveryTracker().compute(events)

    metrics.exclusivity_protocol_violation = proto.violation
    metrics.exclusivity_physical_violation = phys.violation
    metrics.misplaced_material_violation = misp_res.violation
    metrics.oracle_detail = {
        "exclusivity_protocol": proto.evidence,
        "exclusivity_physical": phys.evidence,
        "misplaced_material": misp_res.evidence,
    }
    metrics.recovery = recov

    # P2 witness from the arbiter's OWN authoritative transaction log (guard-ON base RM serialises
    # both client layers). OptimisticReservationManager overrides request() without emitting, so its
    # txlog is empty -> that (guard-OFF) arm relies on shadow_holders above instead.
    rm = agent.reservations
    if hasattr(rm, "audit_double_grants") and hasattr(rm, "txlog"):
        tx = rm.txlog()
        metrics.reservation_txlog_len = len(tx)
        metrics.reservation_denies = sum(1 for r in tx if r.get("event") == "DENIED")
        metrics.reservation_double_grants_authoritative = rm.audit_double_grants()
        if cfg.out_dir:   # persist the authoritative arbiter transaction log as a P2 witness artifact
            import json as _json
            with open(f"{cfg.out_dir}/reservation_txlog.jsonl", "w") as _fh:
                for _r in tx:
                    _fh.write(_json.dumps(_r) + "\n")

    for r in (proto, phys, misp_res):
        log.oracle(r.name, violation=r.violation, detail=r.detail)
    log.emit("run_summary", extra=metrics.to_dict())
    log.close()
    return metrics


# ── small helpers ───────────────────────────────────────────────────────
def _loader_joints(mid: str):
    from cap_bench.machine_profiles import profile_for
    return profile_for(mid).joint_names


def _carrier_joints(mid: str):
    from cap_bench.machine_profiles import profile_for
    return profile_for(mid).joint_names


async def _await_connections(agent, ids: list[str], *, timeout: float) -> bool:
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if all(i in agent.connected() for i in ids):
            return True
        await asyncio.sleep(0.1)
    return all(i in agent.connected() for i in ids)


async def _pose_logger(hals, log: EventLog, stop: asyncio.Event, *, rate_hz: float) -> None:
    """Log every machine's pose as an occupancy row for the offline oracles."""
    period = 1.0 / rate_hz
    while not stop.is_set():
        for mid, hal in hals.items():
            wp = hal.get_world_pose()
            log.occupancy(resource_id="", holders=[mid], kind="pose",
                          machine_id=mid, x=round(float(wp["x"]), 3), y=round(float(wp["y"]), 3))
        try:
            await asyncio.wait_for(stop.wait(), timeout=period)
        except asyncio.TimeoutError:
            continue
