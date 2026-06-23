"""Make the benchmark and its public dependencies importable for in-repo testing.

When cap-bench is run from a checkout of the cooperative-agent-protocol monorepo,
its dependencies live in sibling directories. We add them to sys.path so the tests
run without an editable install:
  - cap_bench            : this repo
  - cap_coordination_kit : ../cap-coordination-kit   (ReservationManager, Handover)
  - cap.v0 bindings      : ../cap-spec/gen/python     (generated protobufs)
  - cap_sdk              : ../cap-reference/python     (gRPC runtime / validator / frame)
Installed environments (pip install cap-bench) resolve these via dependencies instead.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]          # cap-bench/
_ORG = _REPO.parent                                   # cooperative-agent-protocol/
for _p in (
    _REPO,
    _ORG / "cap-coordination-kit",
    _ORG / "cap-spec" / "gen" / "python",
    _ORG / "cap-reference" / "python",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
