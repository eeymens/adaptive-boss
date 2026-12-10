"""Archetype bots: scripted players that each follow one strategy from the design doc.

They are the opponents the boss is balanced (and later trained) against. Each bot
comes with the team it is built around.
"""
from __future__ import annotations

from .engine import compute_damage
from .models import Recharge, Switch, UseMove

ATTACK_INTENTS = ("saldiri", "agir")


# ---- shared helpers -------------------------------------------------------

def expected_damage(battle, user, target, move_id):
    move = battle.data.moves[move_id]
    if move.power <= 0:
        return 0
    return compute_damage(battle.data, user, target, move, roll=0.95)


def best_attack(battle, legal):
    hero, boss = battle.active_hero, battle.boss
    moves = [a for a in legal if isinstance(a, UseMove) and battle.data.moves[a.move_id].power > 0]
    if not moves:
        return None
    return max(moves, key=lambda a: expected_damage(battle, hero, boss, a.move_id))


def has(legal, move_id):
    return UseMove(move_id) in legal


def incoming_mult(battle, hero):
    """How hard the boss's moves (all of the boss's current type) hit this hero."""
    return battle.data.type_multiplier(battle.boss.type, hero.type)


def switch_to(legal, battle, hero_id):
    for a in legal:
        if isinstance(a, Switch) and battle.team[a.index].id == hero_id:
            return a
    return None


class ArchetypeBot:
    name = "base"
    team: tuple = ()

    def choose(self, battle, legal):
        if legal == [Recharge()]:
            return legal[0]
        return self.decide(battle, legal) or best_attack(battle, legal) or legal[0]

    def decide(self, battle, legal):
        raise NotImplementedError

    def replace(self, battle, options):
        """Pick the replacement that takes the least from the boss, then hits hardest."""
        def score(i):
            h = battle.team[i]
            dmg = max(expected_damage(battle, h, battle.boss, m) for m in h.moves)
            return (-incoming_mult(battle, h), dmg)
        return max(options, key=score)


# ---- the five archetypes ----------------------------------------------------

class SweeperBot(ArchetypeBot):
    """Boost ATK while healthy, then hit as hard as possible."""
    name = "supurucu"
    team = ("kor", "pence", "kadim")
    SETUP = ("guc_topla", "odaklan", "ejder_dansi")

    def decide(self, battle, legal):
        hero, intent = battle.active_hero, battle.intent
        safe = hero.hp_ratio > 0.6 and intent.category != "agir"
        if safe and hero.stages["atk"] < 2:
            for m in self.SETUP:
                if has(legal, m):
                    return UseMove(m)
        return None


class WallBot(ArchetypeBot):
    """Protect against big hits, heal, and let poison/burn do the work."""
    name = "duvar"
    team = ("filiz", "akrep", "celik")
    PROTECT = ("diken_kalkani", "ayna_zirh", "buz_duvari", "telekinez_kalkani", "kalkan")
    HEAL = ("ozsu", "panzehir", "sifa_isigi", "arinma_yagmuru")

    def decide(self, battle, legal):
        hero, boss, intent = battle.active_hero, battle.boss, battle.intent
        danger = intent.category == "agir" or (intent.category == "saldiri" and hero.hp_ratio < 0.6)
        if danger and hero.protect_streak == 0:
            for m in self.PROTECT:
                if has(legal, m):
                    return UseMove(m)
        if hero.hp_ratio < 0.5 and not battle.player_heal_block:
            for m in self.HEAL:
                if has(legal, m):
                    return UseMove(m)
        if boss.status is None and has(legal, "toksin"):
            return UseMove("toksin")
        if boss.stages["def"] > -2 and has(legal, "paslandir"):
            return UseMove("paslandir")
        return None


class PivotBot(ArchetypeBot):
    """Switch into whoever resists the boss's current type when it attacks."""
    name = "pivot"
    team = ("esinti", "celik", "dalga")

    def decide(self, battle, legal):
        hero, intent = battle.active_hero, battle.intent
        data = battle.data
        if intent.category == "kabuk" and intent.move_type:
            # The boss announced its new type: get the best answer in now.
            def taken(h):
                return data.type_multiplier(intent.move_type, h.type)
            options = [a for a in legal if isinstance(a, Switch) and battle.team[a.index].hp_ratio > 0.3]
            if options:
                best = min(options, key=lambda a: taken(battle.team[a.index]))
                if taken(battle.team[best.index]) < taken(hero):
                    return best
            return None
        here = incoming_mult(battle, hero)
        if (intent.category == "agir" and here >= 1) or (intent.category in ATTACK_INTENTS and here >= 2):
            options = [a for a in legal if isinstance(a, Switch)
                       and battle.team[a.index].hp_ratio > 0.3]
            better = [a for a in options if incoming_mult(battle, battle.team[a.index]) < here]
            if better:
                return min(better, key=lambda a: incoming_mult(battle, battle.team[a.index]))
        return None


class ComboBot(ArchetypeBot):
    """Wet the boss, then cash in with Şimşek (Elektroşok, x2) or Buz (Donma).

    Uses the Hamle Kütüphanesi rule: every hero learns one off-type move so it can
    run the whole combo alone, without spending turns on switches.
    """
    name = "kombo"
    team = ("dalga", "volt", "ayaz")
    movesets = {
        "dalga": ["su_sicratma", "sok", "gelgit", "tsunami"],
        "volt": ["su_sicratma", "sok", "yildirim_hucumu", "gok_gurultusu"],
        "ayaz": ["su_sicratma", "buz_parcasi", "buz_duvari", "cig"],
    }
    PAYOFF_TYPES = ("simsek", "buz")

    def decide(self, battle, legal):
        hero, boss, data = battle.active_hero, battle.boss, battle.data
        if boss.marks.get("islak"):
            payoffs = [a for a in legal if isinstance(a, UseMove)
                       and data.moves[a.move_id].type in self.PAYOFF_TYPES
                       and data.moves[a.move_id].power > 0]
            if payoffs:
                return max(payoffs, key=lambda a: expected_damage(battle, hero, boss, a.move_id))
        elif has(legal, "su_sicratma"):
            return UseMove("su_sicratma")
        return None


class ControlBot(ArchetypeBot):
    """Keep the boss confused/scared/weakened; punish with Fırsatçı and Pusu."""
    name = "kontrol"
    team = ("medyum", "safak", "gece")

    def decide(self, battle, legal):
        hero, boss, intent = battle.active_hero, battle.boss, battle.intent
        if boss.status is None:
            for m in ("kafa_karistir", "korkut"):
                if has(legal, m):
                    return UseMove(m)
        if hero.id == "safak":
            if hero.hp_ratio < 0.5 and has(legal, "sifa_isigi") and not battle.player_heal_block:
                return UseMove("sifa_isigi")
            if boss.stages["atk"] > -2 and has(legal, "kor_edici_parlama"):
                return UseMove("kor_edici_parlama")
        if hero.id == "gece":
            if intent.category in ATTACK_INTENTS and has(legal, "pusu"):
                return UseMove("pusu")
            if not boss.marks.get("golge") and has(legal, "golge_ortusu") and boss.status is None:
                return UseMove("golge_ortusu")
        return None


ARCHETYPES = {cls.name: cls for cls in (SweeperBot, WallBot, PivotBot, ComboBot, ControlBot)}


# ---- non-stationary players ---------------------------------------------------
# Built for the player-model experiment (Experiment 2): a behaviour model can only pay
# off against players whose strategy is not given away by their team and changes, or is
# mixed, inside one fight. These bots play random teams and keep the strategy currently
# in use in `.archetype` (evaluation and the oracle observation read it).
# Combo is excluded: its logic needs its own moveset.

MIXABLE = ("supurucu", "duvar", "pivot", "kontrol")


class _TwoArchetypeBot:
    """Shared plumbing: two archetype bots, one of them in charge of each decision."""

    team = None        # random team: the team must not reveal the strategy
    movesets = None

    def __init__(self, a: str, b: str):
        for x in (a, b):
            if x not in MIXABLE:
                raise ValueError(f"{x!r} cannot be mixed (choose from {MIXABLE})")
        if a == b:
            raise ValueError("a and b must differ")
        self.a, self.b = a, b
        self._bots = {a: ARCHETYPES[a](), b: ARCHETYPES[b]()}
        self.archetype = a          # strategy that made the latest decision (a before any)

    def _active_bot(self):
        return self._bots[self.archetype]

    def replace(self, battle, options):
        return self._active_bot().replace(battle, options)

    def archetype_weights(self) -> dict:
        """Probability that the next decision is made by each archetype, as far as the
        bot's *current* state goes. Used by the oracle observation."""
        return {self.archetype: 1.0}


class SwitchingBot(_TwoArchetypeBot):
    """Plays archetype A, then switches to B for good at a random turn in [4, 12].

    The switch turn is drawn from the battle's rng on the first decision, so the same
    battle seed always gives the same switch turn.
    """

    SWITCH_MIN, SWITCH_MAX = 4, 12

    def __init__(self, a: str, b: str):
        super().__init__(a, b)
        self.name = f"switch_{a}_{b}"
        self.switch_turn: int | None = None

    def choose(self, battle, legal):
        if self.switch_turn is None:
            self.switch_turn = battle.rng.randint(self.SWITCH_MIN, self.SWITCH_MAX)
        self.archetype = self.b if battle.turn >= self.switch_turn else self.a
        return self._active_bot().choose(battle, legal)


class MixedBot(_TwoArchetypeBot):
    """Every turn, plays A's decision with probability p and B's with probability 1 - p."""

    def __init__(self, a: str, b: str, p: float = 0.7):
        super().__init__(a, b)
        if not 0.0 < p < 1.0:
            raise ValueError("p must be in (0, 1)")
        self.p = p
        self.name = f"mix_{a}_{b}"

    def choose(self, battle, legal):
        self.archetype = self.a if battle.rng.random() < self.p else self.b
        return self._active_bot().choose(battle, legal)

    def archetype_weights(self) -> dict:
        # The per-turn draw happens inside choose(), after the boss has observed, so the
        # best a perfect observer can know is the mixture itself.
        return {self.a: self.p, self.b: 1.0 - self.p}


# ---- Experiment 3: common moveset ----------------------------------------------
# With random teams the archetype bots of Experiment 2 could only play their plan on
# 6-34% of turns: a team without a protect, set-up or status move simply cannot show it.
# Experiment 3 gives every hero the SAME utility block, so every archetype can play its
# plan with any team, and neither the team nor the moves give the strategy away; only how
# the moves are used does. Each hero keeps its own damaging moves (a function of the hero
# alone, which the observation already shows), so damage and type matchups stay as in the
# game. Passed to the engine only through Battle(movesets=...); data and rules untouched.

COMMON_UTILITY = (
    "kalkan",          # protect (typeless)          -> duvar
    "guc_topla",       # ATK +2                      -> supurucu
    "sifa_isigi",      # heal 40%                    -> duvar
    "toksin",          # poison (100%)               -> duvar
    "paslandir",       # foe DEF -1                  -> duvar
    "kafa_karistir",   # confusion (100%)            -> kontrol
    "korkut",          # fear (100%)                 -> kontrol
)
# pivot needs no move: its plan is the Switch action, which every team has.


def common_moveset(data, hero_id: str) -> list[str]:
    """The hero's own damaging moves followed by the shared utility block."""
    own = [m for m in data.species[hero_id].moves if data.moves[m].is_damaging]
    return own + [m for m in COMMON_UTILITY if m not in own]


def common_movesets(data=None) -> dict:
    from .data import load_data
    data = data or load_data()
    return {sid: common_moveset(data, sid) for sid in data.species}


def with_common_moveset(bot):
    """Give a bot instance the common moveset (the env and evaluation read `.movesets`)."""
    bot.movesets = common_movesets()
    return bot
