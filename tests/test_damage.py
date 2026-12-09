import pytest

from battle_engine.data import load_data
from battle_engine.engine import compute_damage
from battle_engine.models import Combatant, stage_multiplier

data = load_data()


def fighter(type_, atk=100, def_=100, **kw):
    return Combatant(id="x", name="X", type=type_, max_hp=100, atk=atk, def_=def_, spd=100,
                     passive=kw.pop("passive", None), moves=[], **kw)


@pytest.mark.parametrize("stage,mult", [(0, 1), (1, 1.5), (2, 2), (3, 2.5), (-2, 0.5), (-3, 0.4)])
def test_stage_multipliers(stage, mult):
    assert stage_multiplier(stage) == pytest.approx(mult)


def test_base_formula_with_stab():
    # 0.5 * 40 * 1 * 1 * 1.25 (STAB) = 25
    dmg = compute_damage(data, fighter("ates"), fighter("psisik"), data.moves["kivilcim"])
    assert dmg == 25


def test_super_effective_and_resisted():
    neutral = compute_damage(data, fighter("su"), fighter("psisik"), data.moves["gelgit"])
    strong = compute_damage(data, fighter("su"), fighter("ates"), data.moves["gelgit"])
    weak = compute_damage(data, fighter("su"), fighter("doga"), data.moves["gelgit"])
    assert strong == pytest.approx(2 * neutral, abs=1)
    assert weak == pytest.approx(neutral / 2, abs=1)


def test_immunity_is_zero():
    assert compute_damage(data, fighter("simsek"), fighter("toprak"), data.moves["sok"]) == 0


def test_crit_ignores_own_atk_drop():
    user = fighter("ates")
    user.stages["atk"] = -2
    normal = compute_damage(data, user, fighter("psisik"), data.moves["kivilcim"])
    crit = compute_damage(data, user, fighter("psisik"), data.moves["kivilcim"], crit=True)
    assert crit == int(25 * 1.5)
    assert normal < crit


def test_burn_cuts_attack():
    burned = fighter("ates", status="yanik")
    assert compute_damage(data, burned, fighter("psisik"), data.moves["kivilcim"]) == int(25 * 0.75)


def test_wet_plus_lightning_reaction():
    wet = fighter("psisik")
    wet.marks["islak"] = 3
    dry = compute_damage(data, fighter("simsek"), fighter("psisik"), data.moves["sok"])
    shocked = compute_damage(data, fighter("simsek"), wet, data.moves["sok"])
    assert shocked == int(dry * 1.5)


def test_boss_moves_use_current_type():
    boss = fighter("psisik", is_boss=True)
    vs_dovus = compute_damage(data, boss, fighter("dovus"), data.moves["yanki_vurusu"])
    boss.type = "su"
    vs_dovus_after_shell = compute_damage(data, boss, fighter("dovus"), data.moves["yanki_vurusu"])
    assert vs_dovus == 2 * vs_dovus_after_shell
