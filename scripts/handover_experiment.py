#!/usr/bin/env python3
"""Comparative load-point handover experiment: CAP vacate-before-enter vs a naive
release-then-reacquire mutex, in the in-process harness (real CAP code + real
ReservationManager + KinematicMockHal with transit time).

Both arms hold the SAME single-holder loading-slot reservation (no double-grant in
either -- lock exclusivity). They differ ONLY in the vacate-before-enter choreography:
  - cap   : a granted carrier waits for the peer's confirmed physical vacate before
            approaching the load point  (CAP_DISABLE_VACATE_BEFORE_ENTER unset).
  - naive : a granted carrier enters as soon as it holds the slot (release-then-
            reacquire mutex; CAP_DISABLE_VACATE_BEFORE_ENTER=1).

This is the real-code, statistical counterpart of the deterministic tick model
(handover_choreography.py): it quantifies the load-point PHYSICAL co-occupancy that a
plain mutex admits but the typed handover discipline prevents -- the operational
reading of P4 (HandoverReceiverOwnership). Physical timing is kinematic (mock), not a
field claim; min inter-carrier separation is NOT used (the mock has no collision model
-- machines pass through each other -- so separation is meaningless; the meaningful
metric is the number of carriers simultaneously inside the load-point footprint).

Metrics per run (from the harness pose log + authoritative arbiter txlog):
  - load_point_worst : max carriers simultaneously within --loading-radius m of the loader
  - cooc_fraction    : fraction of pose samples with >=2 carriers within that radius
  - completed/job_done/moved_m3
  - double_grants    : authoritative no-double-grant audit (expected 0 in BOTH arms)
  - denies           : loading-slot reservation denials (genuine contention)

Usage:
  PYTHONPATH=../cooperative-agent-protocol/cap-spec/gen/python \
    python scripts/handover_experiment.py --out docs/research/handover_experiment \
      --seeds 8 --fault-classes aa_null,delay,drop_status --loading-radius 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from cap_bench.evaluation.fault_injection.harness import RunConfig, run_one

ARMS = {"cap": "0", "naive": "1"}  # CAP_DISABLE_VACATE_BEFORE_ENTER value


def load_point_cooccupancy(events_path: str, loader: str, carriers: list[str], radius: float):
    """From the harness pose log, max simultaneous carriers within `radius` of the loader
    and the fraction of samples co-occupied (>=2). Pose rows: kind==occupancy, extra.kind==pose,
    machine in machine_id, x/y in extra."""
    by_t: dict[float, dict[str, tuple[float, float]]] = defaultdict(dict)
    for ln in open(events_path):
        try:
            e = json.loads(ln)
        except (json.JSONDecodeError, ValueError):
            continue
        if e.get("kind") == "occupancy" and (e.get("extra") or {}).get("kind") == "pose":
            m, ex = e.get("machine_id"), e["extra"]
            if m and "x" in ex:
                by_t[round(float(e.get("t", 0)), 1)][m] = (float(ex["x"]), float(ex["y"]))
    lxs = sorted(p[loader][0] for p in by_t.values() if loader in p)
    lys = sorted(p[loader][1] for p in by_t.values() if loader in p)
    if not lxs:
        return {"load_point_worst": None, "cooc_samples": 0, "samples": 0, "cooc_fraction": None}
    lx, ly = lxs[len(lxs) // 2], lys[len(lys) // 2]
    worst = cooc = n = 0
    for poses in by_t.values():
        within = sum(1 for c in carriers
                     if c in poses and math.hypot(poses[c][0] - lx, poses[c][1] - ly) <= radius)
        n += 1
        worst = max(worst, within)
        if within >= 2:
            cooc += 1
    return {"load_point_worst": worst, "cooc_samples": cooc, "samples": n,
            "cooc_fraction": round(cooc / n, 3) if n else None}


def second_carrier_min_dist(events_path: str, loader: str, carriers: list[str]):
    """Radius-free standoff metric: over every 0.1 s bucket in which BOTH carriers and
    the loader are present (same basis as load_point_cooccupancy, no stale-pose hold), the
    distance of the *second-closest* carrier to the loader -- i.e. how close the system ever
    let a second machine approach the load point while its peer worked it. Returns the minimum
    over the run (m) and the number of contributing buckets. This is the operational reading
    of P4: vacate-before-enter keeps the second carrier outside the slot-clearance radius,
    whereas a release-then-reacquire mutex lets it crowd to the loading pose."""
    by_t: dict[float, dict[str, tuple[float, float]]] = defaultdict(dict)
    for ln in open(events_path):
        try:
            e = json.loads(ln)
        except (json.JSONDecodeError, ValueError):
            continue
        if e.get("kind") == "occupancy" and (e.get("extra") or {}).get("kind") == "pose":
            m, ex = e.get("machine_id"), e["extra"]
            if m and "x" in ex:
                by_t[round(float(e.get("t", 0)), 1)][m] = (float(ex["x"]), float(ex["y"]))
    lxs = sorted(p[loader][0] for p in by_t.values() if loader in p)
    lys = sorted(p[loader][1] for p in by_t.values() if loader in p)
    if not lxs:
        return {"second_carrier_min_dist_m": None, "dist_buckets": 0}
    lx, ly = lxs[len(lxs) // 2], lys[len(lys) // 2]
    md = None
    n = 0
    for poses in by_t.values():
        ds = sorted(math.hypot(poses[c][0] - lx, poses[c][1] - ly)
                    for c in carriers if c in poses)
        if len(ds) >= 2:
            n += 1
            if md is None or ds[1] < md:
                md = ds[1]
    return {"second_carrier_min_dist_m": round(md, 3) if md is not None else None,
            "dist_buckets": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/research/handover_experiment"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--fault-classes", default="aa_null,delay,drop_status")
    ap.add_argument("--loading-radius", type=float, default=8.0,
                    help="load-point footprint radius (m); carriers load at the 7.4-8.2 m ring")
    ap.add_argument("--carriers", nargs="+", default=["mst110cr", "c30r"])
    ap.add_argument("--reanalyze", action="store_true",
                    help="do not re-run the harness; recompute summary.json from the per-run "
                         "pose logs already on disk (used to add a metric to an existing campaign)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fault_classes = [c.strip() for c in args.fault_classes.split(",") if c.strip()]

    if args.reanalyze:
        _reanalyze(args)
        return

    rows = []
    for arm, disable in ARMS.items():
        for fc in fault_classes:
            for seed in range(args.seeds):
                os.environ["CAP_DISABLE_VACATE_BEFORE_ENTER"] = disable
                run_dir = args.out / f"{arm}_{fc}_seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                cfg = RunConfig(run_id=f"ho_{arm}_{fc}_s{seed}", seed=seed, arm="guarded",
                                fault_class=fc, carriers=list(args.carriers), out_dir=str(run_dir))
                m = asyncio.run(run_one(cfg))
                co = load_point_cooccupancy(f"{run_dir}/events.jsonl", "zx200",
                                            list(args.carriers), args.loading_radius)
                sd = second_carrier_min_dist(f"{run_dir}/events.jsonl", "zx200", list(args.carriers))
                dg = len(m.reservation_double_grants_authoritative)
                row = {"arm": arm, "fault_class": fc, "seed": seed,
                       "completed": m.completed, "job_done": m.job_done, "moved_m3": m.moved_m3,
                       "load_point_worst": co["load_point_worst"], "cooc_fraction": co["cooc_fraction"],
                       "cooc_samples": co["cooc_samples"], "samples": co["samples"],
                       "second_carrier_min_dist_m": sd["second_carrier_min_dist_m"],
                       "dist_buckets": sd["dist_buckets"],
                       "double_grants": dg, "reservation_denies": m.reservation_denies}
                rows.append(row)
                print(f"[{arm} {fc} s{seed}] done={m.job_done} moved={m.moved_m3} "
                      f"load_point_worst={co['load_point_worst']} cooc_frac={co['cooc_fraction']} "
                      f"2nd_carrier_min={sd['second_carrier_min_dist_m']}m "
                      f"double_grants={dg} denies={m.reservation_denies}")
    os.environ.pop("CAP_DISABLE_VACATE_BEFORE_ENTER", None)

    _write_summary(rows, args, fault_classes)


def _agg(rows: list, arm: str) -> dict:
    rs = [r for r in rows if r["arm"] == arm]
    dists = [r["second_carrier_min_dist_m"] for r in rs if r.get("second_carrier_min_dist_m") is not None]
    return {
        "runs": len(rs),
        "completed": sum(r["completed"] for r in rs),
        "job_done": sum(r["job_done"] for r in rs),
        "max_load_point_worst": max((r["load_point_worst"] or 0) for r in rs),
        "runs_with_cooccupancy": sum(1 for r in rs if (r["load_point_worst"] or 0) >= 2),
        "mean_cooc_fraction": round(sum((r["cooc_fraction"] or 0) for r in rs) / len(rs), 3) if rs else None,
        # radius-free standoff: closest the second carrier ever got to the loader
        "second_carrier_min_dist_m": round(min(dists), 3) if dists else None,
        "second_carrier_max_dist_m": round(max(dists), 3) if dists else None,
        "second_carrier_dist_identical_to_0p1m": (len({round(d, 1) for d in dists}) == 1) if dists else None,
        "total_double_grants": sum(r["double_grants"] for r in rs),
        "total_denies": sum(r["reservation_denies"] for r in rs),
    }


def _write_summary(rows: list, args, fault_classes: list) -> None:
    summary = {
        "experiment": "load-point handover: CAP vacate-before-enter vs naive release-then-reacquire mutex",
        "backend": "in-process harness (real CAP code + real ReservationManager + KinematicMockHal transit; "
                   "kinematic, not physics; no collision model so separation is not used)",
        "loading_radius_m": args.loading_radius, "fault_classes": fault_classes, "seeds_per_config": args.seeds,
        "by_arm": {arm: _agg(rows, arm) for arm in ARMS},
        "rows": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== BY ARM ===")
    for arm in ARMS:
        print(f"  {arm}: {_agg(rows, arm)}")
    print(f"wrote {args.out}/summary.json")


def _reanalyze(args) -> None:
    """Recompute summary.json from the per-run pose logs already on disk, without re-running
    the harness. Reuses the committed per-run rows (completion, co-occupancy, double-grants,
    denies) and augments each with the radius-free second-carrier standoff metric, so a
    quantity reported in the paper becomes reproducible from the committed campaign."""
    summary_path = args.out / "summary.json"
    prev = json.loads(summary_path.read_text())
    rows = prev["rows"]
    fault_classes = prev.get("fault_classes", [c.strip() for c in args.fault_classes.split(",") if c.strip()])
    for r in rows:
        ev = args.out / f"{r['arm']}_{r['fault_class']}_seed{r['seed']}" / "events.jsonl"
        if ev.exists():
            sd = second_carrier_min_dist(str(ev), "zx200", list(args.carriers))
            r["second_carrier_min_dist_m"] = sd["second_carrier_min_dist_m"]
            r["dist_buckets"] = sd["dist_buckets"]
        else:
            r.setdefault("second_carrier_min_dist_m", None)
            r.setdefault("dist_buckets", 0)
    _write_summary(rows, args, fault_classes)


if __name__ == "__main__":
    main()
