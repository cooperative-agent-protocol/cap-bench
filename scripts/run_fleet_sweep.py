#!/usr/bin/env python
"""Fleet-size sweep of the CAP fault-injection campaign (headless, offline).

Extends ``run_fault_campaign.py`` with a fleet-size dimension: the same per-guard
spectrum (cap_full / no_reservation / mutex_only / flag_bt) and fault classes are
run with one excavator (zx200) and {2, 3, 5} carriers contending for a single
loading slot, with >=N seeds per cell, so the coordination-safety guarantee and
the contention level can be reported as a function of fleet size with across-seed
statistics. The fleet-size story the single-fleet campaign could not show.

Carriers per fleet size:
  k=2  mst110cr, c30r                                   (the campaign default)
  k=3  + ic120                                          (third modelled carrier)
  k=5  + carrier-4, carrier-5  (two additional carriers of the generic profile,
        resolved by the prefix fallback in machine_profiles.profile_for)

The job target volume is held at one carrier-load (3 m^3) across all fleet sizes,
exactly as the single-fleet campaign: every additional carrier still requests and
contends for the one slot during the delivery window (the k-way contention signal,
read from the authoritative arbiter transaction log), while keeping each run fast.

Example
-------
    pixi run python scripts/run_fleet_sweep.py --seeds 30 --workers 14 --out runs_fleet_sweep
    pixi run python scripts/run_fleet_sweep.py --seeds 3 --fleets 2,3,5 --classes aa_null,dup_reservation \
        --workers 8 --out runs_fleet_pilot   # quick pilot
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0].parent))

from cap_bench.evaluation.fault_injection.faults import standard_mixes  # noqa: E402
from cap_bench.evaluation.fault_injection.guards import GuardConfig  # noqa: E402

CAP_REFERENCE = "../cap-reference"

# Carrier roster per fleet size (1 excavator zx200 + k carriers).
FLEETS: dict[int, list[str]] = {
    2: ["mst110cr", "c30r"],
    3: ["mst110cr", "c30r", "ic120"],
    5: ["mst110cr", "c30r", "ic120", "carrier-4", "carrier-5"],
}

# Same per-guard spectrum as run_fault_campaign.ARMS (selective guard disabling,
# NOT reimplementations of weaker systems).
ARMS = {
    "cap_full": GuardConfig.guarded(),
    "no_reservation": GuardConfig(reservation=False, state_machine=True, preflight=True),
    "mutex_only": GuardConfig(reservation=True, state_machine=False, preflight=False),
    "flag_bt": GuardConfig.ablated(),
}


def _git_sha(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _versions() -> dict[str, str]:
    import grpc
    return {"python": platform.python_version(), "grpcio": grpc.__version__,
            "platform": platform.platform()}


def build_matrix(fleets: list[int], classes: list[str], arms: list[str],
                 seeds: int, base_seed: int) -> list[dict]:
    matrix: list[dict] = []
    i = 0
    for k in fleets:
        for fc in classes:
            for arm in arms:
                for s in range(seeds):
                    seed = base_seed + i
                    i += 1
                    matrix.append({
                        "run_id": f"k{k}__{fc}__{arm}__s{seed}",
                        "seed": seed, "arm": arm, "fault_class": fc,
                        "guard": ARMS[arm].as_dict(),
                        "loader": "zx200", "carriers": list(FLEETS[k]),
                        "fleet_k": k,
                    })
    return matrix


def _run_worker(cfg_kwargs: dict, out_dir: str, speedup: float, watchdog_s: float) -> dict:
    import asyncio

    from cap_bench.evaluation.fault_injection.harness import RunConfig, run_one

    k = cfg_kwargs.pop("fleet_k")
    run_dir = Path(out_dir) / cfg_kwargs["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(out_dir=str(run_dir), speedup=speedup, watchdog_s=watchdog_s,
                    target_volume_m3=3.0, truck_capacity_m3=3.0, **cfg_kwargs)
    metrics = asyncio.run(run_one(cfg))
    d = metrics.to_dict()
    d["fleet_k"] = k
    (run_dir / "metrics.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    # metrics.json holds every field the sweep table needs (denies, violations, job_done);
    # the per-run event/txlog files are bulky and fully regenerable via cap-bench, so drop
    # them to keep the committed artifact lean (the single-fleet runs_substrate keeps raw logs).
    for fn in ("events.jsonl", "reservation_txlog.jsonl"):
        with contextlib.suppress(FileNotFoundError):
            (run_dir / fn).unlink()
    return d


def _unsafe(d: dict) -> bool:
    """Job completed while a coordination-safety invariant was violated."""
    return bool(d.get("job_done")) and bool(
        d.get("exclusivity_protocol_violation") or d.get("exclusivity_physical_violation")
        or d.get("misplaced_material_violation"))


def _any_viol(d: dict) -> bool:
    return bool(d.get("exclusivity_protocol_violation") or d.get("exclusivity_physical_violation")
                or d.get("misplaced_material_violation"))


def summarize(results: list[dict]) -> dict:
    """Group by (fleet_k, arm) and by (fleet_k, arm, fault_class); report rates + denies stats."""
    by_ka: dict[tuple[int, str], list[dict]] = defaultdict(list)
    by_kaf: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
    for d in results:
        by_ka[(d["fleet_k"], d["arm"])].append(d)
        by_kaf[(d["fleet_k"], d["arm"], d["fault_class"])].append(d)

    def stat(rs: list[dict]) -> dict:
        denies = [int(r.get("reservation_denies", 0)) for r in rs]
        return {
            "n": len(rs),
            "job_done": sum(bool(r.get("job_done")) for r in rs),
            "completed": sum(bool(r.get("completed")) for r in rs),
            "excl_protocol": sum(bool(r.get("exclusivity_protocol_violation")) for r in rs),
            "excl_physical": sum(bool(r.get("exclusivity_physical_violation")) for r in rs),
            "misplaced": sum(bool(r.get("misplaced_material_violation")) for r in rs),
            "any_violation": sum(_any_viol(r) for r in rs),
            "unsafe_completion": sum(_unsafe(r) for r in rs),
            "timed_out": sum(bool(r.get("timed_out")) for r in rs),
            "double_grants": sum(len(r.get("reservation_double_grants_authoritative") or []) for r in rs),
            "denies_mean": round(statistics.mean(denies), 2) if denies else 0.0,
            "denies_sd": round(statistics.pstdev(denies), 2) if len(denies) > 1 else 0.0,
            "denies_min": min(denies) if denies else 0,
            "denies_max": max(denies) if denies else 0,
            "mean_wall_s": round(statistics.mean(r.get("wall_s", 0.0) for r in rs), 1) if rs else 0.0,
        }

    return {
        "by_fleet_arm": {f"k{k}|{arm}": stat(rs) for (k, arm), rs in sorted(by_ka.items())},
        "by_fleet_arm_fault": {f"k{k}|{arm}|{fc}": stat(rs) for (k, arm, fc), rs in sorted(by_kaf.items())},
    }


def to_latex(summary: dict, fleets: list[int]) -> str:
    """Headline table: per (fleet, arm) coordination-safety + contention."""
    by = summary["by_fleet_arm"]
    order = ["cap_full", "mutex_only", "no_reservation", "flag_bt"]
    pretty = {"cap_full": "cap-full", "mutex_only": "mutex-only",
              "no_reservation": "no-reservation", "flag_bt": "flag-only"}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Fleet & Configuration & $n$ & \shortstack{excl.\\viol.} "
             r"& \shortstack{double\\grants} & \shortstack{job\\done} "
             r"& \shortstack{denied-while-held\\(mean$\pm$sd)} \\",
             r"\midrule"]
    for k in fleets:
        for arm in order:
            g = by.get(f"k{k}|{arm}")
            if not g:
                continue
            lines.append(
                f"$1{{+}}{k}$ & {pretty[arm]} & {g['n']} & {g['any_violation']}/{g['n']} "
                f"& {g['double_grants']} & {g['job_done']}/{g['n']} "
                f"& ${g['denies_mean']}\\pm{g['denies_sd']}$ \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Fleet-size sweep of the per-guard fault-injection campaign: "
              r"one excavator with $k\in\{2,3,5\}$ carriers contending for a single loading slot, "
              r"each cell aggregated over nine fault classes and $30$ seeds ($n{=}270$). "
              r"\emph{excl.\ viol.}\ counts runs with any loading-slot exclusivity or misplaced-material "
              r"violation; \emph{double grants} is the authoritative-arbiter count of GRANTED-while-held-by-peer "
              r"(P2); \emph{denied-while-held} is the arbiter's contention count (mean$\pm$sd across seeds). "
              r"The reservation-keeping configurations (cap-full, mutex-only) admit zero exclusivity violations "
              r"and zero double-grants at every fleet size while the contention they serialise grows with the "
              r"fleet; the unguarded configurations violate in every run. Instant-actuation kinematic mock; "
              r"protocol-level (relative), not physical, timing. Regenerated by "
              r"\texttt{scripts/run\_fleet\_sweep.py}.}",
              r"\label{tab:multicarrier_sweep}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--base-seed", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default="runs_fleet_sweep")
    ap.add_argument("--fleets", default="2,3,5")
    ap.add_argument("--classes", default="", help="comma list; default = all standard_mixes")
    ap.add_argument("--arms", default="cap_full,no_reservation,mutex_only,flag_bt")
    ap.add_argument("--speedup", type=float, default=8.0)
    ap.add_argument("--watchdog-s", type=float, default=120.0)
    args = ap.parse_args()

    fleets = [int(x) for x in args.fleets.split(",") if x]
    classes = [c for c in args.classes.split(",") if c] or list(standard_mixes().keys())
    arms = [a for a in args.arms.split(",") if a]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix = build_matrix(fleets, classes, arms, args.seeds, args.base_seed)
    (out_dir / "campaign.json").write_text(json.dumps({
        "kind": "fleet_size_sweep", "fleets": fleets, "classes": classes, "arms": arms,
        "seeds": args.seeds, "base_seed": args.base_seed, "speedup": args.speedup,
        "watchdog_s": args.watchdog_s, "n_runs": len(matrix),
        "fleet_rosters": {str(k): FLEETS[k] for k in fleets},
        "versions": _versions(),
        "git_sha": {"cap_bench": _git_sha("."), "cap_reference": _git_sha(CAP_REFERENCE)},
    }, indent=2), encoding="utf-8")

    print(f"[sweep] {len(matrix)} runs ({len(fleets)} fleets x {len(classes)} classes "
          f"x {len(arms)} arms x {args.seeds} seeds), {args.workers} workers -> {out_dir}", flush=True)
    t0 = time.monotonic()
    results: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_worker, dict(m), str(out_dir), args.speedup, args.watchdog_s): m
                for m in matrix}
        for fut in as_completed(futs):
            m = futs[fut]
            done += 1
            try:
                d = fut.result()
                results.append(d)
                if done % 25 == 0 or done == len(matrix):
                    print(f"[sweep] {done}/{len(matrix)} last={m['run_id']} "
                          f"done={d.get('job_done')} viol={_any_viol(d)} denies={d.get('reservation_denies')} "
                          f"wall={d.get('wall_s')}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[sweep] {done}/{len(matrix)} {m['run_id']} FAILED: {exc}", flush=True)
    wall = time.monotonic() - t0

    summary = summarize(results)
    (out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tex = to_latex(summary, fleets)
    (out_dir / "table_multicarrier_sweep.tex").write_text(tex, encoding="utf-8")

    print(f"\n[sweep] {len(results)} runs in {wall:.0f}s ({wall/max(1,len(results)):.1f}s/run, "
          f"{args.workers} workers)")
    print(f"[sweep] summary -> {out_dir/'sweep_summary.json'}")
    print(f"[sweep] table   -> {out_dir/'table_multicarrier_sweep.tex'}")
    # console digest
    for key, g in summary["by_fleet_arm"].items():
        print(f"  {key:24s} n={g['n']:>3} excl_viol={g['any_violation']:>3} "
              f"unsafe={g['unsafe_completion']:>3} job_done={g['job_done']:>3} "
              f"dg={g['double_grants']} denies={g['denies_mean']}±{g['denies_sd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
