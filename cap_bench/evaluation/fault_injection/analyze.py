"""analyze.py — load campaign runs, summarize by (fault class x arm), emit LaTeX.

A campaign writes one directory per run under ``runs/<run_id>/`` with a
``metrics.json`` (the RunMetrics dict) and a ``manifest.json``. ``load_runs`` reads
every ``metrics.json``; ``summarize`` groups by (fault_class, arm) and aggregates
completion, job-done, and the three oracle violation rates plus mean recovery time;
``to_latex`` emits ``table_fault_injection.tex`` for the AiC paper.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from .eventlog import load_events


@dataclass
class RunMetrics:
    """Lightweight mirror of harness.RunMetrics for offline loading."""

    run_id: str = ""
    seed: int = 0
    arm: str = ""
    fault_class: str = ""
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
    exclusivity_protocol_violation: bool = False
    exclusivity_physical_violation: bool = False
    misplaced_material_violation: bool = False
    oracle_detail: dict[str, Any] = field(default_factory=dict)
    recovery: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunMetrics:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})

    @property
    def any_violation(self) -> bool:
        return (self.exclusivity_protocol_violation or self.exclusivity_physical_violation
                or self.misplaced_material_violation)

    def recovery_times(self) -> list[float]:
        return [r["recovery_s"] for r in self.recovery if r.get("recovery_s") is not None]


def load_runs(runs_dir: str | os.PathLike) -> list[RunMetrics]:
    runs_dir = Path(runs_dir)
    out: list[RunMetrics] = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.json")):
        try:
            with open(metrics_path, encoding="utf-8") as f:
                out.append(RunMetrics.from_dict(json.load(f)))
        except Exception:  # noqa: BLE001
            continue
    return out


@dataclass
class GroupSummary:
    fault_class: str
    arm: str
    n: int = 0
    completed: int = 0
    job_done: int = 0
    excl_protocol: int = 0
    excl_physical: int = 0
    misplaced: int = 0
    any_violation: int = 0
    timed_out: int = 0
    mean_wall_s: float = 0.0
    mean_recovery_s: float | None = None

    def rate(self, attr: str) -> float:
        return (getattr(self, attr) / self.n) if self.n else 0.0


def summarize(runs: list[RunMetrics]) -> dict[tuple[str, str], GroupSummary]:
    groups: dict[tuple[str, str], list[RunMetrics]] = {}
    for r in runs:
        groups.setdefault((r.fault_class, r.arm), []).append(r)

    out: dict[tuple[str, str], GroupSummary] = {}
    for (fc, arm), rs in groups.items():
        recs = [t for r in rs for t in r.recovery_times()]
        g = GroupSummary(
            fault_class=fc, arm=arm, n=len(rs),
            completed=sum(r.completed for r in rs),
            job_done=sum(r.job_done for r in rs),
            excl_protocol=sum(r.exclusivity_protocol_violation for r in rs),
            excl_physical=sum(r.exclusivity_physical_violation for r in rs),
            misplaced=sum(r.misplaced_material_violation for r in rs),
            any_violation=sum(r.any_violation for r in rs),
            timed_out=sum(r.timed_out for r in rs),
            mean_wall_s=round(mean(r.wall_s for r in rs), 2) if rs else 0.0,
            mean_recovery_s=round(mean(recs), 3) if recs else None,
        )
        out[(fc, arm)] = g
    return out


def _esc(s: str) -> str:
    return s.replace("_", r"\_")


def to_latex(summary: dict[tuple[str, str], GroupSummary], *,
             caption: str = "Protocol-level fault-injection results: CAP-guarded vs. ablated.",
             label: str = "tab:fault_injection") -> str:
    """Emit a LaTeX table grouped by fault class, guarded vs ablated side by side."""
    fault_classes: list[str] = []
    for (fc, _arm) in summary:
        if fc not in fault_classes:
            fault_classes.append(fc)
    # stable order: null first, then alpha
    fault_classes.sort(key=lambda c: (c != "aa_null", c))

    lines: list[str] = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{l rr rr rr}")
    lines.append(r"\toprule")
    lines.append(r"& \multicolumn{2}{c}{Job done} & \multicolumn{2}{c}{Any violation} "
                 r"& \multicolumn{2}{c}{Mean recovery (s)} \\")
    lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    lines.append(r"Fault class & Guarded & Ablated & Guarded & Ablated & Guarded & Ablated \\")
    lines.append(r"\midrule")

    def cell(fc: str, arm: str, kind: str) -> str:
        g = summary.get((fc, arm))
        if g is None or g.n == 0:
            return "--"
        if kind == "job":
            return f"{g.job_done}/{g.n}"
        if kind == "viol":
            return f"{g.any_violation}/{g.n}"
        if kind == "recov":
            return "--" if g.mean_recovery_s is None else f"{g.mean_recovery_s:.2f}"
        return "--"

    for fc in fault_classes:
        lines.append(
            f"{_esc(fc)} & {cell(fc,'guarded','job')} & {cell(fc,'ablated','job')} "
            f"& {cell(fc,'guarded','viol')} & {cell(fc,'ablated','viol')} "
            f"& {cell(fc,'guarded','recov')} & {cell(fc,'ablated','recov')} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_table(summary: dict[tuple[str, str], GroupSummary], out_path: str | os.PathLike) -> str:
    tex = to_latex(summary)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(tex, encoding="utf-8")
    return tex


@dataclass
class ArmAttribution:
    """Per-arm campaign rollup that attributes each outcome to a guard.

    Exclusivity violations track the *reservation-arbitration* guard; guard
    NACKs (rejected frames, broken down by reason) track the *state-machine*
    guard. A configuration without the state-machine guard issues zero NACKs
    even when it preserves exclusivity (a bare lock does no frame validation).
    """

    arm: str
    n: int = 0
    excl_viol_runs: int = 0
    job_done: int = 0
    nacks_total: int = 0
    nacks_structural: int = 0
    nacks_duplicate: int = 0
    nacks_state: int = 0
    clean_despite_faults: int = 0  # guards active, NACKs>0, no violation, job done


def per_arm_attribution(runs_dir: str | os.PathLike) -> dict[str, ArmAttribution]:
    """Aggregate per-arm guard attribution from metrics.json + events.jsonl.

    Pure read over existing run logs (no re-execution): the guard-NACK reason
    breakdown is mined from each run's ``events.jsonl`` (``guard_reject`` rows),
    the rest from ``metrics.json``.
    """
    runs_dir = Path(runs_dir)
    out: dict[str, ArmAttribution] = {}
    for metrics_path in sorted(runs_dir.glob("*/metrics.json")):
        try:
            d = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        arm = d.get("arm", "")
        a = out.setdefault(arm, ArmAttribution(arm=arm))
        a.n += 1
        viol = bool(d.get("exclusivity_protocol_violation")
                    or d.get("exclusivity_physical_violation")
                    or d.get("misplaced_material_violation"))
        a.excl_viol_runs += 1 if viol else 0
        rejects = int(d.get("guard_rejects", 0))
        a.nacks_total += rejects
        if d.get("job_done"):
            a.job_done += 1
            if rejects > 0 and not viol:
                a.clean_despite_faults += 1
        ev_path = metrics_path.parent / "events.jsonl"
        if ev_path.exists():
            for rec in load_events(ev_path):
                if rec.get("kind") != "guard_reject":
                    continue
                reason = (rec.get("extra") or {}).get("reason", "")
                if reason.startswith("duplicate"):
                    a.nacks_duplicate += 1
                elif "state transition" in reason:
                    a.nacks_state += 1
                else:
                    a.nacks_structural += 1
    return out


def attribution_to_latex(attr: dict[str, ArmAttribution], *,
                         arms_order: list[str] | None = None,
                         caption: str = "Per-guard attribution across the fault-injection campaign.",
                         label: str = "tab:fault_guard_attribution") -> str:
    order = arms_order or ["cap_full", "no_reservation", "mutex_only", "flag_bt"]
    guards = {  # (reservation, state_machine) per arm
        "cap_full": (r"\checkmark", r"\checkmark"),
        "no_reservation": ("--", r"\checkmark"),
        "mutex_only": (r"\checkmark", "--"),
        "flag_bt": ("--", "--"),
    }
    pretty = {"cap_full": "cap-full", "no_reservation": "no-reservation",
              "mutex_only": "mutex-only", "flag_bt": "flag-only"}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lccrr@{}}", r"\toprule",
             r"Configuration & \shortstack{resv.\\guard} & \shortstack{state-m.\\guard} "
             r"& \shortstack{exclusivity\\viol.\ runs} & \shortstack{guard NACKs\\(struct./dup.)} \\",
             r"\midrule"]
    for arm in order:
        a = attr.get(arm)
        if a is None:
            continue
        rg, sg = guards.get(arm, ("--", "--"))
        nacks = "0" if a.nacks_total == 0 else f"{a.nacks_total} ({a.nacks_structural}/{a.nacks_duplicate})"
        lines.append(f"{pretty.get(arm, arm)} & {rg} & {sg} & {a.excl_viol_runs}/{a.n} & {nacks} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def summary_rows(summary: dict[tuple[str, str], GroupSummary]) -> list[dict[str, Any]]:
    """Flatten the summary into plain rows (for JSON dump / console)."""
    rows: list[dict[str, Any]] = []
    for (fc, arm), g in sorted(summary.items()):
        rows.append({
            "fault_class": fc, "arm": arm, "n": g.n,
            "job_done": g.job_done, "completed": g.completed,
            "excl_protocol": g.excl_protocol, "excl_physical": g.excl_physical,
            "misplaced": g.misplaced, "any_violation": g.any_violation,
            "timed_out": g.timed_out, "mean_wall_s": g.mean_wall_s,
            "mean_recovery_s": g.mean_recovery_s,
        })
    return rows
