"""Fault taxonomy + seeded fault plan.

Two families of injected faults:

Transport faults (applied by ``tap.FrameTap`` on CapFrames as they cross the
runtime choke points):
  - DROP          : swallow the frame (never delivered).
  - DELAY         : await asyncio.sleep before delivery.
  - DUPLICATE     : deliver, then re-deliver a copy after a short delay.
  - STALE_REPLAY  : deliver, then re-deliver an *earlier* buffered frame of the
                    same body type (out-of-date state replay).

Semantic faults (applied by the scripted site/machine at protocol decision
points, not by the tap):
  - INVALID_SKILL       : the site dispatches an unsupported skill name.
  - STALE_ZONE          : the site dispatches against a stale/undefined zone id.
  - DUP_RESERVATION     : a carrier sends its loading-slot ReservationRequest twice.
  - PREMATURE_RELEASE   : a carrier releases the loading slot before it is loaded.

A ``FaultPlan`` is built from a *mix* spec (counts per fault) under a seeded RNG.
``build`` expands the mix into a flat, shuffled schedule of ``FaultSpec`` triggers;
``actions_for(direction, machine_id, body, rng)`` consumes the transport triggers
that match an in-flight frame and returns the ``FaultAction``s to apply, while
``semantic_specs()`` exposes the semantic triggers for the site/machine hooks.

Everything is deterministic given the seed: the same (seed, mix) always yields the
same schedule and the same per-frame match decisions.
"""

from __future__ import annotations

import enum
import random
from dataclasses import dataclass, field
from typing import Any


class FaultKind(enum.Enum):
    # transport
    DROP = "drop"
    DELAY = "delay"
    DUPLICATE = "duplicate"
    STALE_REPLAY = "stale_replay"
    # semantic
    INVALID_SKILL = "invalid_skill"
    STALE_ZONE = "stale_zone"
    DUP_RESERVATION = "dup_reservation"
    PREMATURE_RELEASE = "premature_release"


TRANSPORT_KINDS = (FaultKind.DROP, FaultKind.DELAY, FaultKind.DUPLICATE, FaultKind.STALE_REPLAY)
SEMANTIC_KINDS = (FaultKind.INVALID_SKILL, FaultKind.STALE_ZONE,
                  FaultKind.DUP_RESERVATION, FaultKind.PREMATURE_RELEASE)

# Which fault families to apply to which CapFrame body, by direction.
# A trigger only fires on a frame whose (dir, body) is in its target set.
_DEFAULT_BODY_TARGETS: dict[FaultKind, tuple[tuple[str, str], ...]] = {
    FaultKind.DROP: (("s2m", "reservation_status"),),            # dropped ReservationStatus
    FaultKind.DELAY: (("m2s", "reservation_request"), ("s2m", "reservation_status"),
                      ("m2s", "agent_dialogue"), ("s2m", "agent_dialogue")),  # message delay
    FaultKind.DUPLICATE: (("m2s", "progress_event"), ("m2s", "work_order_ack")),  # duplicated message
    FaultKind.STALE_REPLAY: (("m2s", "work_order_ack"),),         # stale WorkOrderAck replay
}


@dataclass(frozen=True)
class FaultAction:
    """A concrete action the tap performs on one frame."""

    kind: FaultKind
    delay_s: float = 0.0          # DELAY / DUPLICATE re-deliver delay
    note: str = ""


@dataclass
class FaultSpec:
    """One scheduled fault trigger.

    For transport faults, ``targets`` is the set of (dir, body) it fires on, and
    ``budget`` is how many matching frames it will affect (default 1). For semantic
    faults, ``kind`` + ``params`` describe the decision-point perturbation.
    """

    kind: FaultKind
    targets: tuple[tuple[str, str], ...] = ()
    budget: int = 1
    delay_s: float = 0.0
    fired: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_transport(self) -> bool:
        return self.kind in TRANSPORT_KINDS

    @property
    def exhausted(self) -> bool:
        return self.fired >= self.budget

    def matches(self, direction: str, body: str) -> bool:
        return self.is_transport and not self.exhausted and (direction, body) in self.targets


# A "mix" maps a FaultKind (or its .value string) to how many triggers to schedule.
Mix = dict


@dataclass
class FaultPlan:
    """A seeded, ordered schedule of fault triggers for one run."""

    specs: list[FaultSpec] = field(default_factory=list)
    seed: int = 0

    # ── construction ────────────────────────────────────────────────────
    @classmethod
    def build(cls, mix: Mix, rng: random.Random, *, delay_range_s: tuple[float, float] = (0.15, 0.6)) -> FaultPlan:
        """Expand a mix spec into a deterministic, shuffled schedule.

        ``mix`` keys may be ``FaultKind`` or the kind's ``.value`` string; values are
        integer counts (number of triggers of that kind).
        """
        specs: list[FaultSpec] = []
        for raw_kind, count in mix.items():
            kind = raw_kind if isinstance(raw_kind, FaultKind) else FaultKind(str(raw_kind))
            for _ in range(int(count)):
                if kind in TRANSPORT_KINDS:
                    delay = round(rng.uniform(*delay_range_s), 4) if kind in (FaultKind.DELAY, FaultKind.DUPLICATE) else 0.0
                    specs.append(FaultSpec(kind=kind, targets=_DEFAULT_BODY_TARGETS[kind],
                                           budget=1, delay_s=delay))
                else:
                    specs.append(FaultSpec(kind=kind, budget=1))
        rng.shuffle(specs)
        return cls(specs=specs, seed=int(getattr(rng, "_fi_seed", 0)))

    def is_null(self) -> bool:
        return not self.specs

    def semantic_specs(self) -> list[FaultSpec]:
        return [s for s in self.specs if not s.is_transport]

    def transport_specs(self) -> list[FaultSpec]:
        return [s for s in self.specs if s.is_transport]

    def take_semantic(self, kind: FaultKind) -> FaultSpec | None:
        """Consume the next unfired semantic trigger of ``kind`` (or None)."""
        for s in self.specs:
            if s.kind is kind and not s.is_transport and not s.exhausted:
                s.fired += 1
                return s
        return None

    # ── per-frame transport matching (deterministic) ─────────────────────
    def actions_for(self, direction: str, machine_id: str, body: str,
                    rng: random.Random | None = None) -> list[FaultAction]:  # noqa: ARG002
        """Return transport actions for an in-flight frame and mark triggers fired.

        At most one trigger fires per frame (schedule order), so a single frame is
        never multiply mangled; remaining triggers wait for later matching frames.
        """
        for s in self.specs:
            if s.matches(direction, body):
                s.fired += 1
                return [FaultAction(kind=s.kind, delay_s=s.delay_s,
                                    note=f"{s.kind.value} on {direction}:{body}")]
        return []

    def expected_transport_count(self) -> int:
        return sum(s.budget for s in self.transport_specs())

    def fired_summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.specs:
            out[s.kind.value] = out.get(s.kind.value, 0) + s.fired
        return out

    def to_manifest(self) -> list[dict[str, Any]]:
        return [{
            "kind": s.kind.value,
            "targets": [list(t) for t in s.targets],
            "budget": s.budget,
            "delay_s": s.delay_s,
            "params": s.params,
        } for s in self.specs]


def seeded_rng(seed: int) -> random.Random:
    rng = random.Random(seed)
    rng._fi_seed = seed  # type: ignore[attr-defined]  # stash for FaultPlan.seed
    return rng


# Canonical mixes used by the campaign. Each maps to a "fault class" label.
def standard_mixes() -> dict[str, Mix]:
    """Return the campaign's fault classes -> mix spec.

    Each non-null class injects exactly one fault of its kind, so a run isolates
    the effect of that fault family. ``aa_null`` injects nothing (A/A calibration).
    """
    return {
        "aa_null": {},
        "delay": {FaultKind.DELAY: 1},
        "duplicate": {FaultKind.DUPLICATE: 1},
        "drop_status": {FaultKind.DROP: 1},
        "stale_ack": {FaultKind.STALE_REPLAY: 1},
        "invalid_skill": {FaultKind.INVALID_SKILL: 1},
        "stale_zone": {FaultKind.STALE_ZONE: 1},
        "dup_reservation": {FaultKind.DUP_RESERVATION: 1},
        "premature_release": {FaultKind.PREMATURE_RELEASE: 1},
    }
