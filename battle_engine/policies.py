"""Simple scripted policies. The RL boss will plug into the same `choose(battle, legal)` interface."""
from __future__ import annotations

from .engine import compute_damage
from .models import ShellChange, Switch, UseMove


class RandomPolicy:
    """Uniform over legal actions. Works for either side."""

    def choose(self, battle, legal):
        return battle.rng.choice(legal)


class ScriptedPolicy:
    """Plays a fixed list of actions in order (used in tests)."""

    def __init__(self, actions):
        self.actions = list(actions)

    def choose(self, battle, legal):
        return self.actions.pop(0)


def _expected(battle, user, target, move_id):
    move = battle.data.moves[move_id]
    if not move.is_damaging or move.has("counter"):
        return 0
    return compute_damage(battle.data, user, target, move, roll=0.95)


class GreedyPlayer:
    """Picks the highest-expected-damage move; switches to a better-typed hero when stuck."""

    def choose(self, battle, legal):
        hero, boss = battle.active_hero, battle.boss
        moves = [a for a in legal if isinstance(a, UseMove)]
        best = max(moves, key=lambda a: _expected(battle, hero, boss, a.move_id), default=None)
        best_dmg = _expected(battle, hero, boss, best.move_id) if best else 0

        switches = [a for a in legal if isinstance(a, Switch)]
        if switches:
            def switch_value(a):
                h = battle.team[a.index]
                return max(_expected(battle, h, boss, m) for m in h.moves)
            best_switch = max(switches, key=switch_value)
            if switch_value(best_switch) > best_dmg * 1.6:
                return best_switch
        return best if best else legal[0]


class GreedyBoss:
    """Highest expected damage on the active hero; changes shell to resist the hero's type."""

    def choose(self, battle, legal):
        boss, hero = battle.boss, battle.active_hero
        data = battle.data
        shells = [a for a in legal if isinstance(a, ShellChange)]
        if shells and data.type_multiplier(hero.type, boss.type) >= 2:
            resist = [a for a in shells if data.type_multiplier(hero.type, a.new_type) < 1]
            if resist:
                return battle.rng.choice(resist)
        moves = [a for a in legal if isinstance(a, UseMove)]
        return max(moves, key=lambda a: _expected(battle, boss, hero, a.move_id))
