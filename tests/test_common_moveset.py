"""Experiment 3: the common moveset must not reveal the strategy."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from battle_engine.bots import (ARCHETYPES, COMMON_UTILITY, MIXABLE, MixedBot,  # noqa: E402
                                SwitchingBot, common_movesets, with_common_moveset)
from battle_engine.data import load_data  # noqa: E402
from battle_engine.envs import BossEnv  # noqa: E402
from battle_engine.envs.boss_env import Opponent  # noqa: E402


def test_every_hero_gets_the_utility_block_and_only_its_own_attacks():
    data = load_data()
    for sid, moves in common_movesets(data).items():
        assert set(COMMON_UTILITY) <= set(moves)
        extra = [m for m in moves if m not in COMMON_UTILITY]
        assert extra and all(m in data.species[sid].moves and data.moves[m].is_damaging for m in extra)


def _bots():
    out = {a: (lambda a=a: with_common_moveset(ARCHETYPES[a]())) for a in MIXABLE}
    out["switch"] = lambda: with_common_moveset(SwitchingBot("duvar", "supurucu"))
    out["mix"] = lambda: with_common_moveset(MixedBot("pivot", "kontrol", 0.7))
    return out


@pytest.mark.parametrize("pm", [True, False])
def test_first_observation_identical_across_archetypes(pm):
    opps = [Opponent(name, make, None) for name, make in _bots().items()]
    for seed in range(10):
        team = list(np.random.default_rng(seed).choice(list(load_data().species), 3, replace=False))
        first = []
        for o in opps:
            env = BossEnv(opps, use_player_model=pm)
            obs, _ = env.reset(seed=seed, options={"opponent": o.name, "team": team})
            first.append(obs)
        for obs in first[1:]:
            np.testing.assert_array_equal(obs, first[0])


def test_train3_heldout3_pools():
    from battle_engine.envs import heldout3_opponents, train3_opponents
    from battle_engine.envs.boss_env import HELD_OUT_PAIRS, default_opponents
    train, held = train3_opponents(), heldout3_opponents()
    names = {o.name for o in train}
    assert {o.name for o in default_opponents()} <= names
    assert not names & {o.name for o in held}
    assert {f"switch3_{a}_{b}" for a, b in HELD_OUT_PAIRS} <= {o.name for o in held}
    total = sum(o.weight for o in train)
    sweeper = next(o for o in train if o.name == "supurucu")
    assert sweeper.weight / total == pytest.approx(1 / 8.5)
    # every Experiment 3 bot plays with the common moveset; the old pool is untouched
    for o in train + held:
        mv = getattr(o.make_policy(), "movesets", None)
        if o.name.endswith("_ortak") or o.name.startswith(("switch3_", "mix3_")):
            assert mv == common_movesets()
        elif o.name != "kombo":
            assert mv is None
    assert [o.weight for o in default_opponents() if o.name == "supurucu"] == [1.0]


def test_oracle_labels_common_moveset_bots():
    from battle_engine.envs import heldout3_opponents, train3_opponents
    from battle_engine.envs.boss_env import ORACLE_CLASSES
    env = BossEnv(train3_opponents() + heldout3_opponents(), use_player_model=False, use_oracle=True)
    obs, _ = env.reset(seed=0, options={"opponent": "pivot_ortak"})
    assert obs[-len(ORACLE_CLASSES) + ORACLE_CLASSES.index("pivot")] == 1.0
    obs, _ = env.reset(seed=0, options={"opponent": "mix3_kontrol_duvar"})
    assert obs[-len(ORACLE_CLASSES) + ORACLE_CLASSES.index("kontrol")] == pytest.approx(0.7)
