"""Loads the JSON game data (types, characters, moves, boss) into typed objects."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

CATEGORY_DEFAULTS = {
    #           power, energy, priority
    "hafif":   (40, 0, 0),
    "normal":  (70, 2, 0),
    "hizli":   (40, 2, 1),
    "agir":    (110, 4, -1),
    "destek":  (0, 2, 0),
    "kontrol": (0, 2, 0),
    "koruma":  (0, 1, 2),
}

# What the boss's telegraph shows for each move category.
CATEGORY_INTENT = {
    "hafif": "saldiri",
    "normal": "saldiri",
    "hizli": "saldiri",
    "agir": "agir",
    "destek": "destek",
    "kontrol": "kontrol",
    "koruma": "savunma",
}


@dataclass(frozen=True)
class Move:
    id: str
    name: str
    type: str
    category: str
    power: int
    energy: int
    priority: int
    intent: str
    min_phase: int = 1
    effects: tuple = ()

    def has(self, kind: str) -> bool:
        return any(e["kind"] == kind for e in self.effects)

    def effect(self, kind: str) -> dict | None:
        for e in self.effects:
            if e["kind"] == kind:
                return e
        return None

    @property
    def is_damaging(self) -> bool:
        return self.power > 0 or self.has("counter")


@dataclass(frozen=True)
class Species:
    id: str
    name: str
    type: str
    role: str
    hp: int
    atk: int
    def_: int
    spd: int
    passive: str
    moves: tuple

    @property
    def stat_total(self) -> int:
        return self.hp + self.atk + self.def_ + self.spd


@dataclass(frozen=True)
class BossSpec:
    id: str
    name: str
    type: str
    hp: int
    atk: int
    def_: int
    spd: int
    max_energy: int
    moves: tuple
    shell_energy: int
    shell_cooldown: int
    shell_min_phase: int
    phases: tuple  # ((phase, above_ratio), ...) sorted high -> low
    sudden_death_turn: int | None = None   # ruleset 'durus': player protects/heals fail from here


@dataclass(frozen=True)
class GameData:
    type_names: dict
    chart: dict
    passives: dict
    species: dict
    moves: dict
    boss: BossSpec
    ruleset: str = "base"

    @property
    def stances(self) -> tuple:
        """Stances the boss can take in this ruleset, in move order (empty in 'base')."""
        return tuple(e["stance"] for m in self.boss.moves for e in self.moves[m].effects
                     if e["kind"] == "stance")

    @property
    def types(self) -> list[str]:
        return list(self.type_names)

    def type_multiplier(self, attack_type: str, defend_type: str) -> float:
        if attack_type == "none":
            return 1.0
        row = self.chart[attack_type]
        if defend_type in row["immune"]:
            return 0.0
        if defend_type in row["strong"]:
            return 2.0
        if defend_type in row["weak"]:
            return 0.5
        return 1.0


def _load_json(name: str) -> dict:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _build_move(raw: dict) -> Move:
    power, energy, priority = CATEGORY_DEFAULTS[raw["category"]]
    return Move(
        id=raw["id"],
        name=raw["name"],
        type=raw["type"],
        category=raw["category"],
        power=raw.get("power", power),
        energy=raw.get("energy", energy),
        priority=raw.get("priority", priority),
        intent=raw.get("intent", CATEGORY_INTENT[raw["category"]]),
        min_phase=raw.get("min_phase", 1),
        effects=tuple(raw.get("effects", ())),
    )


RULESETS = {"base": "boss.json", "durus": "boss_durus.json"}


@lru_cache(maxsize=None)
def load_data(ruleset: str = "base") -> GameData:
    """'base' is the game as balanced in v1 (Experiments 1-3). 'durus' (Experiment 4) swaps
    the boss's reactive counters for four stances; heroes, moves and types are shared."""
    types = _load_json("types.json")
    chars = _load_json("characters.json")
    moves_raw = _load_json("moves.json")["moves"]
    boss_raw = _load_json(RULESETS[ruleset])

    moves = {m["id"]: _build_move(m) for m in moves_raw}
    species = {
        c["id"]: Species(
            id=c["id"], name=c["name"], type=c["type"], role=c["role"],
            hp=c["hp"], atk=c["atk"], def_=c["def"], spd=c["spd"],
            passive=c["passive"], moves=tuple(c["moves"]),
        )
        for c in chars["characters"]
    }
    boss = BossSpec(
        id=boss_raw["id"], name=boss_raw["name"], type=boss_raw["type"],
        hp=boss_raw["hp"], atk=boss_raw["atk"], def_=boss_raw["def"], spd=boss_raw["spd"],
        max_energy=boss_raw["max_energy"], moves=tuple(boss_raw["moves"]),
        shell_energy=boss_raw["shell"]["energy"],
        shell_cooldown=boss_raw["shell"]["cooldown"],
        shell_min_phase=boss_raw["shell"]["min_phase"],
        phases=tuple(sorted(((p["phase"], p["above"]) for p in boss_raw["phases"]),
                            key=lambda x: -x[1])),
        sudden_death_turn=boss_raw.get("sudden_death_turn"),
    )
    return GameData(
        type_names=types["names"], chart=types["chart"], passives=chars["passives"],
        species=species, moves=moves, boss=boss, ruleset=ruleset,
    )
