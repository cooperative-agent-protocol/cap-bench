#!/usr/bin/env python
"""Run the CAP protocol-level fault-injection campaign (headless, offline).

Builds a matrix of runs (fault class x arm x seed), executes them with
process-level parallelism (each worker process allocates its own free gRPC port
and runs one trial in-process over the real CAP runtime), writes a per-run
``manifest.json`` + ``metrics.json`` under ``runs/<run_id>/``, then summarizes and
emits ``runs/table_fault_injection.tex``.

Examples
--------
    # 12-run pilot, 4 workers
    pixi run python scripts/run_fault_campaign.py --runs 12 --workers 4 --out runs

    # full ~300-run campaign
    pixi run python scripts/run_fault_campaign.py --runs 300 --workers 8 --out runs

    # A/A null-fault calibration (both arms, only the null mix)
    pixi run python scripts/run_fault_campaign.py --runs 40 --workers 4 --aa-null --out runs_aa
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# allow `python scripts/run_fault_campaign.py` without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[0].parent))

from cap_bench.evaluation.fault_injection import analyze  # noqa: E402
from cap_bench.evaluation.fault_injection.faults import standard_mixes  # noqa: E402
from cap_bench.evaluation.fault_injection.guards import GuardConfig  # noqa: E402

CAP_REFERENCE = "../cap-reference"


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


# A per-guard spectrum that models the coordination guarantees of weaker
# substrates by selectively disabling CAP's guards (NOT reimplementations of
# those systems):
#   cap_full       -- full CAP protocol layer (all guards on)
#   no_reservation -- optimistic grant: no exclusive-ownership enforcement
#                     (models a layer with typed messages but no reservation
#                      arbitration / handover ownership transfer)
#   mutex_only     -- exclusive reservation only, no state-machine/dedup or
#                     preflight validation (models a central mutex lock)
#   flag_bt        -- no protocol validation; act on messages as received
#                     (models flag-/behaviour-tree-style coordination)
ARMS = {
    "cap_full": GuardConfig.guarded(),
    "no_reservation": GuardConfig(reservation=False, state_machine=True, preflight=True),
    "mutex_only": GuardConfig(reservation=True, state_machine=False, preflight=False),
    "flag_bt": GuardConfig.ablated(),
}


def build_matrix(n_runs: int, base_seed: int, *, aa_null: bool) -> list[dict]:
    """Build the run matrix as a list of RunConfig kwargs (dicts, picklable)."""
    if aa_null:
        classes = ["aa_null"]
    else:
        classes = list(standard_mixes().keys())  # includes aa_null
    arms = list(ARMS.keys())
    cells = [(fc, arm) for fc in classes for arm in arms]

    matrix: list[dict] = []
    i = 0
    while len(matrix) < n_runs:
        fc, arm = cells[i % len(cells)]
        rep = i // len(cells)
        seed = base_seed + i
        run_id = f"{fc}__{arm}__s{seed}__r{rep}"
        matrix.append({
            "run_id": run_id, "seed": seed, "arm": arm, "fault_class": fc,
            "guard": ARMS[arm].as_dict(),
        })
        i += 1
    return matrix


def _run_worker(cfg_kwargs: dict, out_dir: str, speedup: float, watchdog_s: float) -> dict:
    """Worker entry point (runs in a child process). Returns the metrics dict."""
    import asyncio

    from cap_bench.evaluation.fault_injection.harness import (
        RunConfig,
        build_plan,
        patch_timings_down,
        run_one,
    )

    run_dir = Path(out_dir) / cfg_kwargs["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig(out_dir=str(run_dir), speedup=speedup, watchdog_s=watchdog_s, **cfg_kwargs)

    # manifest (written before the run so a crash still leaves a record)
    patched = patch_timings_down()
    plan = build_plan(cfg)
    manifest = {
        "run_id": cfg.run_id, "seed": cfg.seed, "arm": cfg.arm,
        "fault_class": cfg.fault_class, "guard_flags": cfg.guard,
        "fault_plan": plan.to_manifest(),
        "fleet": {"loader": cfg.loader, "carriers": cfg.carriers},
        "target_volume_m3": cfg.target_volume_m3, "truck_capacity_m3": cfg.truck_capacity_m3,
        "speedup": cfg.speedup, "watchdog_s": cfg.watchdog_s,
        "patched_constants": patched,
        "git_sha": {"cap_bench": _git_sha("."),
                    "cap_reference": _git_sha(CAP_REFERENCE)},
        "versions": _versions(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    metrics = asyncio.run(run_one(cfg))
    d = metrics.to_dict()
    (run_dir / "metrics.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--speedup", type=float, default=8.0,
                    help="wall-clock compression; kept modest for control-loop stability "
                         "(the kinematic HAL caps a single integration step regardless)")
    ap.add_argument("--watchdog-s", type=float, default=90.0)
    ap.add_argument("--aa-null", action="store_true", help="A/A calibration: only the null mix")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = build_matrix(args.runs, args.base_seed, aa_null=args.aa_null)
    (out_dir / "campaign.json").write_text(json.dumps({
        "runs": args.runs, "base_seed": args.base_seed, "workers": args.workers,
        "speedup": args.speedup, "watchdog_s": args.watchdog_s, "aa_null": args.aa_null,
        "matrix": matrix, "versions": _versions(),
        "git_sha": {"cap_bench": _git_sha("."), "cap_reference": _git_sha(CAP_REFERENCE)},
    }, indent=2), encoding="utf-8")

    print(f"[campaign] {len(matrix)} runs, {args.workers} workers, out={out_dir}", flush=True)
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_worker, m, str(out_dir), args.speedup, args.watchdog_s): m
                for m in matrix}
        for fut in as_completed(futs):
            m = futs[fut]
            done += 1
            try:
                d = fut.result()
                viol = d.get("exclusivity_protocol_violation") or d.get("exclusivity_physical_violation") \
                    or d.get("misplaced_material_violation")
                print(f"[campaign] {done}/{len(matrix)} {m['run_id']} "
                      f"done={d.get('job_done')} viol={bool(viol)} wall={d.get('wall_s')}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[campaign] {done}/{len(matrix)} {m['run_id']} FAILED: {exc}", flush=True)
    wall = time.monotonic() - t0

    runs = analyze.load_runs(out_dir)
    summary = analyze.summarize(runs)
    rows = analyze.summary_rows(summary)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    tex = analyze.write_table(summary, out_dir / "table_fault_injection.tex")

    print(f"\n[campaign] {len(runs)} runs in {wall:.1f}s "
          f"({wall / max(1, len(runs)):.1f}s/run wall, {args.workers} workers)")
    print(f"[campaign] summary -> {out_dir/'summary.json'}")
    print(f"[campaign] LaTeX   -> {out_dir/'table_fault_injection.tex'}")
    print("\n" + tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
