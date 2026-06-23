"""cooperative — first-class skills where multiple machines coordinate (N machines + roles + joint start/stop decision).

An abstraction alongside the single-machine skills (skills/). The Site invokes them via the
run_cooperative_skill tool. New cooperative tasks can be added simply by defining a
CooperativeSkillSpec and registering it in COOPERATIVE_SKILLS.
"""

from __future__ import annotations

from .base import CooperativeSkillSpec, CoopResult, Coordinator
from .decentralized import DECENTRALIZED_EARTHMOVING
from .earthmoving import CONCURRENT_EARTHMOVING
from .loading import COOPERATIVE_LOAD

#: registry of name -> CooperativeSkillSpec
COOPERATIVE_SKILLS: dict[str, CooperativeSkillSpec] = {
    s.name: s for s in [COOPERATIVE_LOAD, CONCURRENT_EARTHMOVING, DECENTRALIZED_EARTHMOVING]
}

__all__ = [
    "CONCURRENT_EARTHMOVING",
    "DECENTRALIZED_EARTHMOVING",
    "COOPERATIVE_LOAD",
    "COOPERATIVE_SKILLS",
    "CoopResult",
    "Coordinator",
    "CooperativeSkillSpec",
]
