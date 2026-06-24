#!/usr/bin/env bash
# One-command reproduction of CAP's open-code (protocol-level) paper claims.
#
# Reproduces, from public code only (no closed simulator, no LLM):
#   - the deterministic operational-P4, sensitivity-surface, and lease-lock tables
#     (cap-coordination-kit), bit-exact;
#   - the kit + cap-bench unit/smoke gates (incl. no-private-imports);
#   - a quick pilot of the per-guard fault campaign and the fleet-size sweep
#     (full N documented in README; pass --full to run the paper sizes).
#
# Prereqs: the public sibling repos checked out next to this one, i.e.
#   cap-spec/ cap-reference/ cap-coordination-kit/ cap-bench/   (siblings)
# Python >= 3.10 with: grpcio protobuf numpy pydantic pytest pytest-asyncio
#
# Usage:  bash scripts/run_all_claims.sh          # quick pilot (~minutes)
#         bash scripts/run_all_claims.sh --full    # paper sizes (longer)
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SIB="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$HERE:$SIB/cap-coordination-kit:$SIB/cap-spec/gen/python:$SIB/cap-reference/python"
KIT="$SIB/cap-coordination-kit"
PY="${PYTHON:-python3}"

FULL=0; [ "${1:-}" = "--full" ] && FULL=1
pass=0; fail=0
check () { # name, command...
  local name="$1"; shift
  if "$@" >/tmp/cap_claim.out 2>&1; then echo "  PASS  $name"; pass=$((pass+1));
  else echo "  FAIL  $name"; tail -3 /tmp/cap_claim.out | sed 's/^/        /'; fail=$((fail+1)); fi
}
expect () { # name, needle, command...   (PASS iff stdout contains needle)
  local name="$1" needle="$2"; shift 2
  local out; out="$("$@" 2>/tmp/cap_claim.err)"
  if printf '%s' "$out" | grep -qF "$needle"; then echo "  PASS  $name  [$needle]"; pass=$((pass+1));
  else echo "  FAIL  $name  (expected '$needle')"; printf '%s\n' "$out" | tail -3 | sed 's/^/        /'; fail=$((fail+1)); fi
}

echo "== CAP open-code claim reproduction =="
echo "PYTHONPATH=$PYTHONPATH"
echo
echo "[1] Deterministic arbiter tables (cap-coordination-kit), bit-exact"
expect "operational-P4 (mutex 18/24 vs CAP 0/24)" "18/24" "$PY" -m cap_coordination_kit.handover_choreography
expect "sensitivity surface (mutex 20/30 vs CAP 0/30)" "20/30" "$PY" -m cap_coordination_kit.sensitivity_surface
expect "lease-lock (live-holder steal 15/25 vs CAP 0)" "lease steals total=15/25" "$PY" -m cap_coordination_kit.lease_lock

echo
echo "[2] Unit + smoke gates"
check "cap-coordination-kit unit suite" "$PY" -m pytest "$KIT/tests" -q
check "cap-bench gates (smoke reproduction + no-private-imports)" "$PY" -m pytest "$HERE/tests" -q --asyncio-mode=auto

echo
echo "[3] Fault-injection campaign + fleet sweep"
if [ "$FULL" = 1 ]; then
  check "per-guard fault campaign (612 runs)" "$PY" "$HERE/scripts/run_fault_campaign.py" --runs 612 --workers 12 --out "$HERE/runs"
  check "fleet-size sweep (30 seeds/cell)" "$PY" "$HERE/scripts/run_fleet_sweep.py" --seeds 30 --workers 12 --out "$HERE/runs_sweep"
else
  check "per-guard fault campaign (pilot 24 runs)" "$PY" "$HERE/scripts/run_fault_campaign.py" --runs 24 --workers 4 --out "$HERE/runs"
  check "fleet-size sweep (pilot 3 seeds/cell)" "$PY" "$HERE/scripts/run_fleet_sweep.py" --seeds 3 --workers 4 --out "$HERE/runs_sweep"
fi

echo
echo "== summary: $pass passed, $fail failed =="
[ "$fail" = 0 ]
