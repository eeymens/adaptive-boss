from battle_engine.engine import SPIKES_FRACTION, Battle
from battle_engine.models import ShellChange, Switch, UseMove
from battle_engine.policies import GreedyBoss, GreedyPlayer, RandomPolicy
from battle_engine.sim import run_battle

from helpers import make_battle

HIT = UseMove("yanki_vurusu")
REST = UseMove("temizleme")


def test_switch_goes_before_moves_and_boss_hits_new_hero():
    b = make_battle(boss_actions=[HIT])
    b.play_turn(Switch(1))
    assert b.active_hero.id == "dalga"
    assert b.team[1].hp < b.team[1].max_hp
    assert b.team[0].hp == b.team[0].max_hp


def test_priority_beats_speed():
    # Höyük (SPD 25) uses Kalkan (+2) and blocks the faster boss.
    b = make_battle(team=("hoyuk",), boss_actions=[HIT], movesets={"hoyuk": ["kalkan", "tas_atisi"]})
    b.play_turn(UseMove("kalkan"))
    assert b.active_hero.hp == b.active_hero.max_hp


def test_protect_fails_when_spammed():
    b = make_battle(team=("hoyuk",), boss_actions=[HIT, HIT], rng_value=0.6,
                    movesets={"hoyuk": ["kalkan", "tas_atisi"]})
    b.play_turn(UseMove("kalkan"))     # chance 1.0 > 0.6, works
    assert b.active_hero.hp == b.active_hero.max_hp
    b.play_turn(UseMove("kalkan"))     # chance 0.5 < 0.6, fails
    assert b.active_hero.hp < b.active_hero.max_hp


def test_piercing_move_partly_goes_through_protect():
    def taken(protect):
        b = make_battle(team=("hoyuk",), boss_actions=[UseMove("delici_vurus")],
                        movesets={"hoyuk": ["kalkan", "tas_atisi"]})
        b.play_turn(UseMove("kalkan" if protect else "tas_atisi"))
        return b.active_hero.max_hp - b.active_hero.hp
    assert 0 < taken(True) < taken(False)


def test_energy_is_spent_and_regenerates():
    b = make_battle(boss_actions=[REST])
    b.play_turn(UseMove("volkan"))  # 4 EN
    assert b.player_energy == 4 - 4 + 2
    assert UseMove("volkan") not in b.player_legal_actions()


def test_kok_blocks_switching():
    b = make_battle(boss_actions=[REST])
    b.active_hero.marks["kok"] = 3
    assert not any(isinstance(a, Switch) for a in b.player_legal_actions())


def test_wet_mark_consumed_by_reaction():
    b = make_battle(team=("volt",), boss_actions=[REST])
    b.boss.marks["islak"] = 3
    b.play_turn(UseMove("sok"))
    assert "islak" not in b.boss.marks
    assert any("Elektroşok" in line for line in b.log)


def test_boss_cannot_freeze_but_slows():
    b = make_battle()
    b._try_status(b.boss, "donmus", source=None)
    assert b.boss.status is None
    assert b.boss.stages["spd"] == -2


def test_boss_status_resistance_grows():
    b = make_battle(rng_value=0.2)
    assert b._try_status(b.boss, "yanik", source=None)        # resist 0% -> applied
    b._clear_status(b.boss)
    assert b._try_status(b.boss, "yanik", source=None)        # resist 15%, roll 0.2 -> applied
    b._clear_status(b.boss)
    assert not b._try_status(b.boss, "yanik", source=None)    # resist 30%, roll 0.2 -> resisted


def test_poison_escalates_and_blocks_heal_from_bulasici():
    b = make_battle(team=("filiz",), boss_actions=[REST, REST])
    akrep = Battle(["akrep"], seed=0).active_hero
    b._try_status(b.active_hero, "zehir", source=akrep)
    b.active_hero.hp = 60
    b.play_turn(UseMove("yaprak_bicagi"))
    first = 60 - b.active_hero.hp
    hp = b.active_hero.hp
    b.play_turn(UseMove("yaprak_bicagi"))
    second = hp - b.active_hero.hp
    assert second > first                       # 4% then 8%
    assert any("Zehir iyileşmeyi" in line for line in b.log)  # Fotosentez blocked


def test_spikes_hurt_switch_ins():
    b = make_battle(boss_actions=[UseMove("diken_tuzagi"), REST])
    b.boss_energy = 5
    b.play_turn(UseMove("kivilcim"))
    b.play_turn(Switch(1))
    assert b.team[1].hp == b.team[1].max_hp - int(b.team[1].max_hp * SPIKES_FRACTION)


def test_predict_hit_punishes_switch():
    plain = make_battle(boss_actions=[UseMove("tahmin_vurusu")])
    plain.active = 1
    plain.play_turn(UseMove("su_sicratma"))
    stay_dmg = plain.team[1].max_hp - plain.team[1].hp

    punished = make_battle(boss_actions=[UseMove("tahmin_vurusu")])
    punished.play_turn(Switch(1))
    switch_dmg = punished.team[1].max_hp - punished.team[1].hp
    # Akışkan (x0.75) also applies on the switch-in turn
    assert switch_dmg == int(stay_dmg * 1.5 * 0.75) or abs(switch_dmg - stay_dmg * 1.125) <= 1


def test_shell_change_needs_phase_two_and_has_cooldown():
    b = make_battle()
    assert not any(isinstance(a, ShellChange) for a in b.boss_legal_actions())
    b.phase = 2
    shells = [a for a in b.boss_legal_actions() if isinstance(a, ShellChange)]
    assert len(shells) == 14
    b.boss_policy.actions = [ShellChange("metal"), REST]
    b.play_turn(UseMove("kivilcim"))
    assert b.boss.type == "metal"
    assert b.shell_cooldown == 3
    assert not any(isinstance(a, ShellChange) for a in b.boss_legal_actions())


def test_ongoru_reveals_move_type():
    b = make_battle(team=("medyum",), boss_actions=[HIT])
    assert b.begin_turn().move_type == "psisik"
    b2 = make_battle(team=("kor",), boss_actions=[HIT])
    assert b2.begin_turn().move_type is None


def test_same_seed_same_battle():
    a = run_battle(["kor", "dalga", "filiz"], RandomPolicy(), RandomPolicy(), seed=42)
    b = run_battle(["kor", "dalga", "filiz"], RandomPolicy(), RandomPolicy(), seed=42)
    assert a == b


def test_random_battles_always_finish():
    for seed in range(150):
        winner, turns = run_battle(["volt", "hoyuk", "medyum"], RandomPolicy(), RandomPolicy(), seed)
        assert winner in ("player", "boss"), f"seed {seed} did not finish"


def test_greedy_battles_finish():
    for seed in range(30):
        winner, _ = run_battle(["kor", "dalga", "filiz"], GreedyPlayer(), GreedyBoss(), seed)
        assert winner in ("player", "boss")


def test_counter_boss_pierces_protect_spam():
    from battle_engine.policies import CounterBoss

    class ProtectSpammer:
        def choose(self, battle, legal):
            if battle.intent.category in ("saldiri", "agir") and UseMove("kalkan") in legal \
                    and battle.active_hero.protect_streak == 0:
                return UseMove("kalkan")
            return next(a for a in legal if isinstance(a, UseMove) and a.move_id != "kalkan")

    b = Battle(["hoyuk"], seed=1, boss_policy=CounterBoss(),
               movesets={"hoyuk": ["kalkan", "tas_atisi"]})
    bot = ProtectSpammer()
    used = set()
    while not b.over and b.turn < 40:
        b.begin_turn()
        used.add(getattr(b._boss_action, "move_id", "shell"))
        b.play_turn(bot.choose(b, b.player_legal_actions()))
    assert "delici_vurus" in used


def test_archetype_bots_only_pick_legal_actions():
    from battle_engine.bots import ARCHETYPES
    from battle_engine.policies import CounterBoss
    for bot_cls in ARCHETYPES.values():
        for seed in range(10):
            winner, _ = run_battle(list(bot_cls.team), bot_cls(), CounterBoss(), seed)
            assert winner in ("player", "boss")


def test_shell_change_announces_new_type():
    b = make_battle(boss_actions=[ShellChange("simsek")])
    b.phase = 2
    intent = b.begin_turn()
    assert intent.category == "kabuk" and intent.move_type == "simsek"
