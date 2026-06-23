"""EventLog — append-only JSONL trace of every frame, fault, and oracle event.

One file per run at ``runs/<run_id>/events.jsonl``. Every record shares a schema so
the offline analyzer (``analyze.py``) and the oracles (``oracles.py``) can replay a
run without re-executing it:

    {t, wall, run_id, seq, kind, dir, machine_id, body, message_id,
     task_id, reservation_id, resource_id, fault, extra}

- ``t``     : monotonic seconds since the log was opened (deterministic ordering key).
- ``wall``  : wall-clock epoch (debugging only).
- ``seq``   : monotonically increasing per-log sequence number.
- ``kind``  : one of frame|fault|guard_reject|grant|release|dispatch|progress|
              occupancy|safety|oracle (typed emit helpers below).
- ``dir``   : "m2s" (machine->site) | "s2m" (site->machine) | "" .
- ``body``  : CapFrame oneof body field name, or a domain string for non-frame kinds.

The log can also be opened in-memory (``path=None``) for unit tests; records are then
only retained in ``self.records``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

# kind constants
KIND_FRAME = "frame"
KIND_FAULT = "fault"
KIND_GUARD_REJECT = "guard_reject"
KIND_GRANT = "grant"
KIND_RELEASE = "release"
KIND_DISPATCH = "dispatch"
KIND_PROGRESS = "progress"
KIND_OCCUPANCY = "occupancy"
KIND_SAFETY = "safety"
KIND_ORACLE = "oracle"


class EventLog:
    """Thread-safe append-only JSONL writer with typed emit helpers."""

    def __init__(self, run_id: str, path: str | os.PathLike | None) -> None:
        self.run_id = run_id
        self.records: list[dict[str, Any]] = []
        self._seq = 0
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._fh = None
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(p, "w", buffering=1, encoding="utf-8")
        self.path = str(path) if path is not None else None

    # ── core ────────────────────────────────────────────────────────────
    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            rec = {
                "t": round(time.monotonic() - self._t0, 6),
                "wall": round(time.time(), 6),
                "run_id": self.run_id,
                "seq": self._seq,
                "kind": kind,
                "dir": fields.pop("dir", ""),
                "machine_id": fields.pop("machine_id", ""),
                "body": fields.pop("body", ""),
                "message_id": fields.pop("message_id", ""),
                "task_id": fields.pop("task_id", ""),
                "reservation_id": fields.pop("reservation_id", ""),
                "resource_id": fields.pop("resource_id", ""),
                "fault": fields.pop("fault", ""),
                "extra": fields.pop("extra", {}),
            }
            if fields:  # any leftover named fields fold into extra
                rec["extra"] = {**rec["extra"], **fields}
            self._seq += 1
            self.records.append(rec)
            if self._fh is not None:
                self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
                self._fh.close()
                self._fh = None

    # ── typed helpers ───────────────────────────────────────────────────
    def frame(self, direction: str, machine_id: str, body: str, *, message_id: str = "",
              task_id: str = "", reservation_id: str = "", resource_id: str = "",
              **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_FRAME, dir=direction, machine_id=machine_id, body=body,
                         message_id=message_id, task_id=task_id,
                         reservation_id=reservation_id, resource_id=resource_id, extra=extra)

    def fault(self, fault_kind: str, direction: str, machine_id: str, body: str, *,
              message_id: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_FAULT, fault=fault_kind, dir=direction, machine_id=machine_id,
                         body=body, message_id=message_id, extra=extra)

    def guard_reject(self, direction: str, machine_id: str, body: str, *,
                     reason: str = "", message_id: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_GUARD_REJECT, dir=direction, machine_id=machine_id, body=body,
                         message_id=message_id, extra={"reason": reason, **extra})

    def grant(self, machine_id: str, reservation_id: str, resource_id: str, *,
              holder_id: str = "", state: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_GRANT, machine_id=machine_id, reservation_id=reservation_id,
                         resource_id=resource_id, extra={"holder_id": holder_id, "state": state, **extra})

    def release(self, machine_id: str, reservation_id: str, resource_id: str,
                **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_RELEASE, machine_id=machine_id, reservation_id=reservation_id,
                         resource_id=resource_id, extra=extra)

    def dispatch(self, machine_id: str, task_id: str, skill: str, **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_DISPATCH, machine_id=machine_id, task_id=task_id,
                         extra={"skill": skill, **extra})

    def progress(self, machine_id: str, task_id: str, state: str, *,
                 ratio: float = 0.0, summary: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_PROGRESS, machine_id=machine_id, task_id=task_id,
                         extra={"state": state, "ratio": ratio, "summary": summary, **extra})

    def occupancy(self, resource_id: str, holders: list[str], *, machine_id: str = "",
                  **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_OCCUPANCY, resource_id=resource_id, machine_id=machine_id,
                         extra={"holders": list(holders), **extra})

    def safety(self, machine_id: str, event_type: str, *, summary: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_SAFETY, machine_id=machine_id,
                         extra={"event_type": event_type, "summary": summary, **extra})

    def oracle(self, name: str, *, violation: bool, detail: str = "", **extra: Any) -> dict[str, Any]:
        return self.emit(KIND_ORACLE, body=name,
                         extra={"violation": bool(violation), "detail": detail, **extra})


def load_events(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Read a run's events.jsonl back into a list of records."""
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
