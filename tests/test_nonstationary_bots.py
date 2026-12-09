"""SwitchingBot / MixedBot: deterministic switch turn, mixing ratio, archetype bookkeeping."""
import random

import pytest

from battle_engine.bots import ARCHETYPES, MixedBot, SwitchingBot
from battle_engine.engine import Battle
from battle_engine.policies import GreedyBoss

TEAM = ["kor", "filiz", "esinti"]


def play(bot, seed, turns=30, team=TEAM):
    """Play up to `turns` turns; return the archetype used on each turn."""
    b = Battle(list(team), seed=seed, boss_policy=GreedyBoss())
    used = []
    while not b.over and b.turn < turns:
        b.begin_turn()
        b.play_turn(bot.choose(b, b.player_legal_actions()))
        used.append(bot.archetype)
        while b.awaiting_replacement and not b.over:
            b.replace(bot.replace(b, b.replacement_options()))
    return used


def test_switch_turn_is_deterministic_per_seed():
    for seed in range(20):
        x, y = SwitchingBot("duvar", "supurucu"), SwitchingBot("duvar", "supurucu")
        ux, uy = play(x, seed), play(y, seed)
        assert x.switch_turn == y.switch_turn
        assert ux == uy


def test_switch_turn_range_and_varies_with_seed():
    turns = set()
    for seed in range(200):
        bot = SwitchingBot("pivot", "kontrol")
        play(bot, seed, turns=1)
        assert SwitchingBot.SWITCH_MIN <= bot.switch_turn <= SwitchingBot.SWITCH_MAX
        turns.add(bot.switch_turn)
    assert len(turns) >= 7  # not stuck on one value


def test_switch_happens_exactly_once_at_switch_turn():
    for seed in range(30):
        bot = SwitchingBot("supurucu", "duvar")
        used = play(bot, seed)
        k = bot.switch_turn
        # turn t (1-based) is used[t - 1]
        assert all(a == "supurucu" for a in used[:k - 1])
        assert all(a == "duvar" for a in used[k - 1:])


def test_mixed_bot_ratio_close_to_p():
    for p in (0.7, 0.3):
        counts = {"duvar": 0, "pivot": 0}
        for seed in range(150):
            for a in play(MixedBot("duvar", "pivot", p), seed):
                counts[a] += 1
        n = sum(counts.values())
        assert n > 1000
        share = counts["duvar"] / n
        # binomial std at n > 1000 is < 1.5 pp; allow ~3.5 sigma
        assert abs(share - p) < 0.05, (p, share, n)


def test_mixed_bot_is_deterministic_per_seed():
    assert play(MixedBot("kontrol", "supurucu"), 7) == play(MixedBot("kontrol", "supurucu"), 7)


def test_bots_use_random_teams_and_reject_combo():
    assert SwitchingBot("duvar", "pivot").team is None
    assert MixedBot("duvar", "pivot").team is None
    with pytest.raises(ValueError):
        SwitchingBot("kombo", "duvar")
    with pytest.raises(ValueError):
        MixedBot("duvar", "duvar")


def test_decision_matches_the_active_archetype():
    """The action a two-archetype bot plays equals the active archetype bot's action."""
    rng = random.Random(0)
    species = None
    for seed in range(15):
        b = Battle(["filiz", "akrep", "celik"], seed=seed, boss_policy=GreedyBoss())
        species = species or list(b.data.species)
        team = rng.sample(species, 3)
        b = Battle(team, seed=seed, boss_policy=GreedyBoss())
        bot = MixedBot("duvar", "supurucu", 0.5)
        while not b.over and b.turn < 20:
            b.begin_turn()
            legal = b.player_legal_actions()
            act = bot.choose(b, legal)
            assert act == ARCHETYPES[bot.archetype]().choose(b, legal)
            b.play_turn(act)
            while b.awaiting_replacement and not b.over:
                b.replace(bot.replace(b, b.replacement_options()))


def test_archetype_weights():
    s = SwitchingBot("duvar", "pivot")
    assert s.archetype_weights() == {"duvar": 1.0}
    m = MixedBot("duvar", "pivot", 0.7)
    w = m.archetype_weights()
    assert w["duvar"] == pytest.approx(0.7) and w["pivot"] == pytest.approx(0.3)
