"""Mutable battle state for one fighter, plus the action types both sides can take."""
from __future__ import annotations

from dataclasses import dataclass, field

STAGE_MIN, STAGE_MAX = -3, 3


def stage_multiplier(stage: int) -> float:
    """+1 = x1.5, +2 = x2, +3 = x2.5; -1 = x0.67, -2 = x0.5, -3 = x0.4."""
    if stage >= 0:
        return 1 + 0.5 * stage
    return 1 / (1 + 0.5 * -stage)


# ---- actions -------------------------------------------------------------

@dataclass(frozen=True)
class UseMove:
    move_id: str


@dataclass(frozen=True)
class Switch:
    index: int


@dataclass(frozen=True)
class ShellChange:
    new_type: str


@dataclass(frozen=True)
class Recharge:
    """Forced skip after a move like Kıyamet."""


Action = UseMove | Switch | ShellChange | Recharge


@dataclass(frozen=True)
class Intent:
    """What the boss telegraphs before the player chooses."""
    category: str            # saldiri | agir | kontrol | destek | kabuk
    move_type: str | None    # attack type with Öngörü; always the new type for 'kabuk'


# ---- fighter -------------------------------------------------------------

@dataclass
class Combatant:
    id: str
    name: str
    type: str
    max_hp: int
    atk: int
    def_: int
    spd: int
    passive: str | None
    moves: list[str]
    is_boss: bool = False

    hp: int = 0
    stages: dict = field(default_factory=lambda: {"atk": 0, "def": 0, "spd": 0})
    status: str | None = None          # yanik | zehir | sersem | donmus | kafa | korku
    status_turns: int = 0
    marks: dict = field(default_factory=dict)  # islak | kok | golge -> turns left
    poison_counter: int = 0
    poison_blocks_heal: bool = False
    burn_boost: bool = False
    donmus_immune: int = 0
    status_resist: dict = field(default_factory=dict)  # boss only: status -> times taken

    protect_streak: int = 0
    charged: bool = False
    must_recharge: bool = False
    ofke_gained: int = 0

    # reset every turn
    protecting: bool = False
    thorns: float = 0.0
    reflect: float = 0.0
    damage_taken_this_turn: int = 0
    hit_this_turn: bool = False
    switched_in_this_turn: bool = False

    def __post_init__(self):
        if self.hp == 0:
            self.hp = self.max_hp

    @property
    def fainted(self) -> bool:
        return self.hp <= 0

    @property
    def hp_ratio(self) -> float:
        return max(self.hp, 0) / self.max_hp

    def change_stage(self, stat: str, delta: int) -> int:
        old = self.stages[stat]
        self.stages[stat] = max(STAGE_MIN, min(STAGE_MAX, old + delta))
        return self.stages[stat] - old

    def reset_stages(self):
        self.stages = {"atk": 0, "def": 0, "spd": 0}

    def reset_turn_flags(self):
        self.protecting = False
        self.thorns = 0.0
        self.reflect = 0.0
        self.damage_taken_this_turn = 0
        self.hit_this_turn = False
        self.switched_in_this_turn = False
