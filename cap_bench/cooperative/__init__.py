"""cooperative — 複数機が協調する 1 級スキル (N機+ロール+共同 開始/終了判定)。

単機スキル (skills/) と並ぶ抽象。Site が run_cooperative_skill ツールで発動する。
新しい協調作業は CooperativeSkillSpec を定義し COOPERATIVE_SKILLS に登録するだけで増やせる。
"""

from __future__ import annotations

from .base import CooperativeSkillSpec, CoopResult, Coordinator
from .decentralized import DECENTRALIZED_EARTHMOVING
from .earthmoving import CONCURRENT_EARTHMOVING
from .loading import COOPERATIVE_LOAD

#: name -> CooperativeSkillSpec の登録簿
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
