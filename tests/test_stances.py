"""Experiment 4: boss stances (ruleset 'durus'). The base ruleset is untouched (the golden
file test in test_oracle_and_pools.py covers its observation)."""
from battle_engine.data import load_data
from battle_engine.models import Switch, UseMove

from helpers import make_battle

DURUS = load_data("durus")
HIT = UseMove("yanki_vurusu")


def stance(name):
    return UseMove({"yansitma": "yansitma_durusu", "kirici": "kirici_durus",
                    "gozcu": "gozcu_durusu", "irade": "irade_durusu"}[name])


def durus_battle(**kw):
    return make_battle(data=DURUS, **kw)


def test_rulesets():
    base = load_data()
    assert base.ruleset == "base" and base.stances == () and base.boss.sudden_death_turn is None
    assert "arinma_dalgasi" in base.boss.moves
    assert DURUS.stances == ("yansitma", "kirici", "gozcu", "irade")
    assert DURUS.boss.sudden_death_turn == 40
    for m in ("arinma_dalgasi", "temizleme", "delici_vurus", "iyilesme_engeli", "diken_tuzagi"):
        assert m not in DURUS.boss.moves


def test_stance_lasts_four_turns_and_goes_up_before_the_player():
    b = durus_battle(team=("hoyuk",), boss_actions=[stance("yansitma"), HIT, HIT, HIT, HIT],
                     movesets={"hoyuk": ["guc_topla", "tas_atisi"]})
    b.play_turn(UseMove("guc_topla"))          # same turn: the stance (priority 3) is already up
    assert b.active_hero.stages["atk"] == 0 and b.boss.stages["atk"] == 2
    for _ in range(3):
        assert b.stance == "yansitma"
        b.play_turn(UseMove("tas_atisi"))
    assert b.stance is None


def test_kirici_breaks_protect_and_steals_heals():
    b = durus_battle(team=("hoyuk",), boss_actions=[stance("kirici"), HIT],
                     movesets={"hoyuk": ["kalkan", "sifa_isigi", "tas_atisi"]})
    b.active_hero.hp = 50
    b.boss.hp = 400
    b.play_turn(UseMove("sifa_isigi"))
    assert b.active_hero.hp == 50 and b.boss.hp == 400 + int(b.active_hero.max_hp * 0.4)
    b.play_turn(UseMove("kalkan"))
    assert b.active_hero.hp < 50                 # the protect failed, the hit landed


def test_gozcu_punishes_voluntary_switches_only():
    b = durus_battle(team=("kor", "dalga"), boss_actions=[stance("gozcu"), stance("gozcu")])
    b.play_turn(UseMove("kivilcim"))
    b.play_turn(Switch(1))
    dalga = b.active_hero
    assert dalga.max_hp - dalga.hp == int(dalga.max_hp * 0.35)


def test_irade_blocks_mind_effects_but_not_poison():
    b = durus_battle(team=("medyum",), boss_actions=[stance("irade"), HIT],
                     movesets={"medyum": ["kafa_karistir", "toksin", "zihin_dalgasi"]}, rng_value=0.0)
    b.play_turn(UseMove("kafa_karistir"))
    assert b.boss.status is None
    b.play_turn(UseMove("toksin"))
    assert b.boss.status == "zehir"


def test_sudden_death_from_turn_40():
    b = durus_battle(team=("hoyuk",), boss_actions=[HIT], movesets={"hoyuk": ["kalkan", "tas_atisi"]})
    b.turn = 39                                  # begin_turn makes it turn 40
    b.play_turn(UseMove("kalkan"))
    assert b.active_hero.hp < b.active_hero.max_hp


def test_stance_observation_block():
    import numpy as np
    from battle_engine.envs import BossEnv
    from battle_engine.envs.boss_env import observation_size
    assert observation_size(DURUS) == observation_size(load_data()) + 5
    env = BossEnv(data=DURUS)
    env.reset(seed=0)
    obs, *_ = env.step(env.actions.index(stance("irade")))
    assert env.battle.stance == "irade"
    assert len(obs) == observation_size(DURUS) and np.isfinite(obs).all()
