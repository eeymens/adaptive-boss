from battle_engine.engine import Battle
from battle_engine.policies import ScriptedPolicy


class FixedRNG:
    """Deterministic stand-in for random.Random: no crits, max roll, chance rolls fail unless 1.0."""

    def __init__(self, value=0.99):
        self.value = value

    def random(self):
        return self.value

    def uniform(self, a, b):
        return b

    def randint(self, a, b):
        return a

    def choice(self, seq):
        return seq[0]


def make_battle(team=("kor", "dalga", "filiz"), boss_actions=(), rng_value=0.99, **kw):
    b = Battle(list(team), seed=0, boss_policy=ScriptedPolicy(boss_actions), **kw)
    b.rng = FixedRNG(rng_value)
    b.boss.type = "psisik"  # fixed type so unit tests don't depend on the start-type rule
    return b
