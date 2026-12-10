"""Turn-based battle engine: one player team of heroes vs the adaptive boss.

Flow per turn:
    intent = battle.begin_turn()        # boss secretly picks, telegraphs category
    battle.play_turn(player_action)     # both actions resolve
    if battle.awaiting_replacement:     # active hero fainted
        battle.replace(index)
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .data import GameData, Move, load_data
from .models import (Combatant, Intent, Recharge, ShellChange, Switch, UseMove,
                     stage_multiplier)

DAMAGE_SCALE = 0.5
STAB = 1.25
CRIT_CHANCE = 0.06
CRIT_MULT = 1.5
START_ENERGY = 4
PLAYER_MAX_ENERGY = 10
ENERGY_REGEN = 2
BOSS_ENERGY_REGEN = 2
SPIKES_FRACTION = 0.08
MARK_TURNS = 3
STATUS_TURNS = {"yanik": 4, "zehir": 5, "sersem": 3, "korku": 2}  # kafa: 2-4, donmus: until it skips a turn
BOSS_RESIST_STEP = 0.15
BOSS_RESIST_CAP = 0.6
SWITCH_PRIORITY = 10
BOSS_DOT_MULT = 0.5  # burn/poison/thorns are % of max HP; the boss's huge HP would make them broken

# Stances (ruleset 'durus' only; the base boss has no stance moves, so none of this fires).
# A stance lasts STANCE turns including the one it is taken in (stance moves have priority 3,
# so it is up before the player acts that turn). Each one only pays off against one plan,
# and only for what the player does while it is up: it is a bet on who the player is.
STANCE_NAMES = {"yansitma": "Yansıtma", "kirici": "Kırıcı", "gozcu": "Gözcü", "irade": "İrade"}
GOZCU_FRACTION = 0.35     # Gözcü: a hero switching in voluntarily takes 35% of its max HP,
#                           and the boss's resisted hits land at x1 (immunities still hold)
IRADE_BLOCKS = ("kafa", "korku", "sersem", "donmus")   # İrade: mind effects + ATK/SPD drops
# Kırıcı: the player's protects fail, and a blocked heal goes to the boss instead.

REACTION_MULT = {"elektrosok": 2.0, "buhar": 0.5, "orman_yangini": 2.0, "tutulma": 1.5}
REACTION_NAMES = {
    "elektrosok": "Elektroşok", "donma": "Donma", "buhar": "Buhar",
    "alev_firtinasi": "Alev Fırtınası", "orman_yangini": "Orman Yangını",
    "zehirli_duman": "Zehirli Duman", "tutulma": "Tutulma",
}
STATUS_NAMES = {
    "yanik": "Yanık", "zehir": "Zehirli", "sersem": "Sersem", "donmus": "Donmuş",
    "kafa": "Kafa Karışık", "korku": "Korku",
}


# ---- pure helpers (also used by policies to estimate damage) --------------

def resolve_move_type(user: Combatant, move: Move) -> str:
    return user.type if move.type == "boss" else move.type


def find_reaction(move_type: str, target: Combatant) -> str | None:
    if target.marks.get("islak"):
        if move_type == "simsek":
            return "elektrosok"
        if move_type == "buz":
            return "donma"
        if move_type == "ates":
            return "buhar"
    if target.status == "yanik" and move_type == "hava":
        return "alev_firtinasi"
    if target.marks.get("kok") and move_type == "ates":
        return "orman_yangini"
    if target.status == "zehir" and move_type == "ates":
        return "zehirli_duman"
    if target.marks.get("golge") and move_type == "isik":
        return "tutulma"
    return None


def compute_damage(data: GameData, user: Combatant, target: Combatant, move: Move, *,
                   crit: bool = False, roll: float = 1.0, extra_mult: float = 1.0) -> int:
    """Damage before protection. 0 means immune."""
    mtype = resolve_move_type(user, move)
    eff = data.type_multiplier(mtype, target.type)
    if eff == 0 or move.power <= 0:
        return 0

    atk_stage, def_stage = user.stages["atk"], target.stages["def"]
    if crit:
        atk_stage, def_stage = max(0, atk_stage), min(0, def_stage)
    if move.has("ignore_def_boost"):
        def_stage = min(0, def_stage)

    atk = user.atk * stage_multiplier(atk_stage)
    if user.status == "yanik":
        atk *= 0.75
    dfn = target.def_ * stage_multiplier(def_stage)

    mult = extra_mult
    if mtype == user.type:
        mult *= STAB
    if user.passive == "kozlenme" and mtype == "ates" and user.hp < user.max_hp / 3:
        mult *= 1.3
    if user.passive == "soguk_kanli" and (target.status == "donmus" or target.stages["spd"] < 0):
        mult *= 1.25
    if user.passive == "firsatci" and target.status is not None:
        mult *= 1.3
    if user.charged and mtype == "simsek":
        mult *= 2
    if target.passive == "akiskan" and target.switched_in_this_turn:
        mult *= 0.75
    reaction = find_reaction(mtype, target)
    mult *= REACTION_MULT.get(reaction, 1.0)
    if crit:
        mult *= CRIT_MULT

    dmg = DAMAGE_SCALE * move.power * (atk / dfn) * eff * mult * roll
    return max(1, int(dmg))


@dataclass
class TurnRecord:
    turn: int
    player_action: object
    boss_action: object
    intent: Intent
    active_hero: str


class Battle:
    def __init__(self, team: list[str], *, seed: int | None = None, data: GameData | None = None,
                 boss_policy=None, movesets: dict[str, list[str]] | None = None):
        from .policies import RandomPolicy  # local import avoids a cycle

        if not 1 <= len(team) <= 3:
            raise ValueError("Takım 1-3 karakter olmalı")
        self.data = data or load_data()
        self.rng = random.Random(seed)
        movesets = movesets or {}
        self.team = [self._make_hero(cid, movesets.get(cid)) for cid in team]
        self.active = 0
        self.boss = self._make_boss()
        self.boss.type = self.choose_start_type()
        self.player_energy = START_ENERGY
        self.boss_energy = START_ENERGY
        self.turn = 0
        self.phase = 1
        self.winner: str | None = None
        self.awaiting_replacement = False
        self.boss_policy = boss_policy or RandomPolicy()

        self.intent: Intent | None = None
        self._boss_action = None
        self.shell_cooldown = 0
        self.tailwind = 0
        self.player_heal_block = 0
        self.spikes = 0
        self.stance: str | None = None
        self.stance_turns = 0
        self.player_switched_this_turn = False

        self.log: list[str] = []
        self.history: list[TurnRecord] = []

    # ---- setup ------------------------------------------------------------

    def _make_hero(self, cid: str, moves: list[str] | None) -> Combatant:
        sp = self.data.species[cid]
        moves = list(moves or sp.moves)
        for m in moves:
            if m not in self.data.moves:
                raise ValueError(f"Bilinmeyen hamle: {m}")
        return Combatant(id=sp.id, name=sp.name, type=sp.type, max_hp=sp.hp, atk=sp.atk,
                         def_=sp.def_, spd=sp.spd, passive=sp.passive, moves=moves)

    def _make_boss(self) -> Combatant:
        b = self.data.boss
        return Combatant(id=b.id, name=b.name, type=b.type, max_hp=b.hp, atk=b.atk,
                         def_=b.def_, spd=b.spd, passive=None, moves=list(b.moves), is_boss=True)

    def team_threat(self, boss_type: str, active: Combatant | None = None) -> float:
        """How good a boss type is against the player's living team: offense minus
        defense per hero, the active hero counted double."""
        mult = self.data.type_multiplier
        return sum((2 if h is active else 1) * (mult(boss_type, h.type) - mult(h.type, boss_type))
                   for h in self.team if not h.fainted)

    def choose_start_type(self) -> str:
        """The boss sees the player's team before the fight and starts in the type that
        threatens it most (ties: data order). This also stops a single immune hero from
        walling a fixed starting type."""
        return max(self.data.types, key=lambda t: self.team_threat(t))

    # ---- queries ----------------------------------------------------------

    @property
    def active_hero(self) -> Combatant:
        return self.team[self.active]

    @property
    def over(self) -> bool:
        return self.winner is not None

    def say(self, text: str):
        self.log.append(text)

    def effective_speed(self, c: Combatant) -> float:
        stage = c.stages["spd"]
        if not c.is_boss and self.tailwind:
            stage += 1
        if c.marks.get("golge"):
            stage -= 1
        return c.spd * stage_multiplier(max(-3, min(3, stage)))

    def _can_use(self, user: Combatant, move: Move, energy: int) -> bool:
        if move.energy > energy:
            return False
        if user.status == "korku" and move.category in ("destek", "koruma"):
            return False
        if move.min_phase > self.phase:
            return False
        return True

    def player_legal_actions(self) -> list:
        hero = self.active_hero
        if hero.must_recharge:
            return [Recharge()]
        acts = [UseMove(m) for m in hero.moves
                if self._can_use(hero, self.data.moves[m], self.player_energy)]
        if not hero.marks.get("kok"):
            acts += [Switch(i) for i, h in enumerate(self.team) if i != self.active and not h.fainted]
        if not acts:  # only happens if korku blocks everything a moveset has
            acts.append(UseMove("dinlen"))
        return acts

    def boss_legal_actions(self) -> list:
        acts = [UseMove(m) for m in self.boss.moves
                if self._can_use(self.boss, self.data.moves[m], self.boss_energy)]
        spec = self.data.boss
        if (self.phase >= spec.shell_min_phase and self.shell_cooldown == 0
                and self.boss_energy >= spec.shell_energy):
            acts += [ShellChange(t) for t in self.data.types if t != self.boss.type]
        return acts

    def replacement_options(self) -> list[int]:
        return [i for i, h in enumerate(self.team) if not h.fainted and i != self.active]

    # ---- turn flow --------------------------------------------------------

    def begin_turn(self) -> Intent:
        if self.over:
            raise RuntimeError("Savaş bitti")
        if self.awaiting_replacement:
            raise RuntimeError("Önce bayılan karakterin yerine birini seç (replace)")
        if self.intent is not None:
            return self.intent
        self.turn += 1
        action = self.boss_policy.choose(self, self.boss_legal_actions())
        if action not in self.boss_legal_actions():
            raise ValueError(f"Boss geçersiz aksiyon seçti: {action}")
        self._boss_action = action
        self.intent = self._make_intent(action)
        return self.intent

    def _make_intent(self, action) -> Intent:
        if isinstance(action, ShellChange):
            # Pivot fix (design decision): the new type is announced before the player
            # chooses, so they can switch into an answer while the boss spends its turn.
            return Intent("kabuk", action.new_type)
        move = self.data.moves[action.move_id]
        reveal = None
        if self.active_hero.passive == "ongoru" and move.is_damaging:
            reveal = resolve_move_type(self.boss, move)
        return Intent(move.intent, reveal)

    def play_turn(self, player_action) -> list[str]:
        if self.intent is None:
            self.begin_turn()
        if player_action not in self.player_legal_actions():
            raise ValueError(f"Geçersiz aksiyon: {player_action}")
        start = len(self.log)
        boss_action, intent = self._boss_action, self.intent
        hero_at_start = self.active_hero

        self.player_switched_this_turn = False
        for c in (*self.team, self.boss):
            c.reset_turn_flags()

        queue = [
            (self._priority(player_action), self.effective_speed(hero_at_start), self.rng.random(),
             "player", hero_at_start, player_action),
            (self._priority(boss_action), self.effective_speed(self.boss), self.rng.random(),
             "boss", self.boss, boss_action),
        ]
        queue.sort(key=lambda e: (-e[0], -e[1], e[2]))

        for *_, side, actor, action in queue:
            if self.over:
                break
            self._execute(side, actor, action, intent)

        if not self.over:
            self._end_of_turn()

        self.history.append(TurnRecord(self.turn, player_action, boss_action, intent, hero_at_start.id))
        self.intent = None
        self._boss_action = None
        return self.log[start:]

    def replace(self, index: int) -> list[str]:
        if not self.awaiting_replacement:
            raise RuntimeError("Şu an değişim gerekmiyor")
        if index not in self.replacement_options():
            raise ValueError("Geçersiz seçim")
        start = len(self.log)
        self.awaiting_replacement = False
        self._switch_in(index, voluntary=False)
        self._check_faints()
        return self.log[start:]

    def _priority(self, action) -> int:
        if isinstance(action, Switch):
            return SWITCH_PRIORITY
        if isinstance(action, UseMove):
            return self.data.moves[action.move_id].priority
        return 0

    # ---- execution --------------------------------------------------------

    def _execute(self, side: str, actor: Combatant, action, intent: Intent):
        if actor.fainted:
            return
        if isinstance(action, Switch):
            self._switch_in(action.index, voluntary=True)
            return
        if isinstance(action, Recharge):
            actor.must_recharge = False
            self.say(f"{actor.name} toparlanıyor.")
            return
        if not self._can_act(actor):
            return
        if isinstance(action, ShellChange):
            self._shell_change(action.new_type)
            return

        move = self.data.moves[action.move_id]
        if side == "player":
            self.player_energy -= move.energy
            target = self.boss
        else:
            self.boss_energy -= move.energy
            target = self.active_hero
        self._use_move(side, actor, target, move, intent)

    def _breaker(self) -> str | None:
        """Why the player's protects and heals fail right now, if they do (ruleset 'durus')."""
        if self.stance == "kirici":
            return "Kırıcı Duruş"
        sd = self.data.boss.sudden_death_turn
        if sd is not None and self.turn >= sd:
            return "Tükeniş"
        return None

    def _can_act(self, c: Combatant) -> bool:
        if c.status == "donmus":
            self.say(f"{c.name} donmuş, hareket edemiyor!")
            self._clear_status(c)
            c.donmus_immune = 2
            return False
        if c.status == "sersem" and self.rng.random() < 0.3:
            self.say(f"{c.name} sersem, hareket edemedi!")
            return False
        if c.status == "kafa" and self.rng.random() < 1 / 3:
            atk = c.atk * stage_multiplier(c.stages["atk"])
            dfn = c.def_ * stage_multiplier(c.stages["def"])
            dmg = max(1, int(DAMAGE_SCALE * 40 * atk / dfn))
            self.say(f"{c.name} kafası karıştı, kendine vurdu! (-{dmg})")
            self._apply_damage(c, dmg, attacker=None)
            return False
        return True

    def _use_move(self, side: str, user: Combatant, target: Combatant, move: Move, intent: Intent):
        self.say(f"{user.name} → {move.name}!")

        if move.category == "koruma" and side == "player" and self._breaker() is not None:
            user.protect_streak = 0
            self.say(f"{self._breaker()} korumayı kırdı!")
            return
        if move.category == "koruma":
            chance = 0.5 ** user.protect_streak
            if self.rng.random() < chance:
                user.protecting = True
                user.protect_streak += 1
                if (e := move.effect("thorns")):
                    user.thorns = e["fraction"]
                if (e := move.effect("reflect")):
                    user.reflect = e["fraction"]
                self.say(f"{user.name} kendini koruyor.")
                self._apply_self_effects(side, user, move)
            else:
                user.protect_streak = 0
                self.say("Ama koruma başarısız oldu!")
            return
        user.protect_streak = 0

        if move.has("focus") and user.hit_this_turn:
            self.say(f"{user.name} odağını kaybetti!")
            return

        if move.has("ambush") and intent.category not in ("saldiri", "agir"):
            self.say("Pusu boşa çıktı, boss saldırmıyordu!")
            return

        landed = True
        if move.is_damaging:
            landed = self._attack(side, user, target, move)
            if self.over:
                return
        elif move.effects and self._foe_targeted(move) and target.protecting \
                and not move.has("pierce_protect"):
            self.say(f"{target.name} korundu!")
            landed = False

        self._apply_self_effects(side, user, move)
        if landed and not target.fainted:
            self._apply_foe_effects(side, user, target, move)

    def _foe_targeted(self, move: Move) -> bool:
        for e in move.effects:
            if e["kind"] in ("status", "mark", "clear_foe_boosts") or \
                    (e["kind"] == "stage" and e.get("target") == "foe"):
                return True
        return False

    def _attack(self, side: str, user: Combatant, target: Combatant, move: Move) -> bool:
        """Returns True if the hit connected (for secondary effects)."""
        mtype = resolve_move_type(user, move)

        if move.has("counter"):
            if user.damage_taken_this_turn <= 0:
                self.say("Ama karşılık verecek bir saldırı yoktu!")
                return False
            dmg = int(user.damage_taken_this_turn * move.effect("counter")["multiplier"])
            reaction = None
        else:
            eff = self.data.type_multiplier(mtype, target.type)
            if eff == 0:
                self.say(f"{target.name} etkilenmedi!")
                return False
            extra = 1.0
            if side == "boss" and self.stance == "gozcu" and 0 < eff < 1:
                extra /= eff
                self.say("Gözcü Duruşu direnci okudu!")
            if (e := move.effect("punish_switch")) and side == "boss" and self.player_switched_this_turn:
                extra *= e["multiplier"]
                self.say("Tahmin tuttu! Gelen karaktere vurdu!")
            crit = (not target.passive == "zirh") and self.rng.random() < CRIT_CHANCE
            roll = self.rng.uniform(0.9, 1.0)
            reaction = find_reaction(mtype, target)
            dmg = compute_damage(self.data, user, target, move, crit=crit, roll=roll, extra_mult=extra)
            if crit:
                self.say("Kritik vuruş!")
            if eff >= 2:
                self.say("Süper etkili!")
            elif eff < 1:
                self.say("Pek etkili değil...")
            if user.charged and mtype == "simsek":
                user.charged = False

        if target.protecting and (e := move.effect("pierce_protect")):
            dmg = max(1, int(dmg * e.get("fraction", 1.0)))
            self.say("Delici! Koruma kısmen aşıldı.")
        elif target.protecting:
            if user.passive == "sizma":
                dmg = max(1, dmg // 2)
                self.say("Sızma! Koruma yarı yarıya delindi.")
            else:
                self.say(f"{target.name} korundu!")
                if target.reflect:
                    back = max(1, int(dmg * target.reflect))
                    self.say(f"Ayna Zırh hasarı yansıttı! (-{back})")
                    self._apply_damage(user, back, attacker=None)
                if target.thorns:
                    scale = BOSS_DOT_MULT if user.is_boss else 1.0
                    back = max(1, int(user.max_hp * target.thorns * scale))
                    self.say(f"Dikenler batıyor! (-{back})")
                    self._apply_damage(user, back, attacker=None)
                return False

        dealt = self._apply_damage(target, dmg, attacker=user, announce=True)

        if (e := move.effect("drain")) and dealt > 0:
            self._heal(side, user, int(dealt * e["fraction"]) / user.max_hp)

        if reaction and not target.fainted:
            self._apply_reaction(reaction, target)

        if user.passive == "statik" and move.category == "hizli" and not target.fainted \
                and self.rng.random() < 0.2:
            self._try_status(target, "sersem", source=user)

        if move.has("recharge"):
            user.must_recharge = True
        return True

    def _apply_damage(self, target: Combatant, dmg: int, attacker: Combatant | None,
                      announce: bool = False) -> int:
        saved = target.passive == "saglam_zemin" and target.hp == target.max_hp and dmg >= target.hp
        if saved:
            dmg = target.hp - 1
        target.hp -= dmg
        if announce:
            self.say(f"{target.name} {dmg} hasar aldı. ({max(target.hp, 0)}/{target.max_hp})")
        if saved:
            self.say(f"{target.name} Sağlam Zemin ile ayakta kaldı!")
        if attacker is not None:
            target.damage_taken_this_turn += dmg
            target.hit_this_turn = True
            if target.passive == "ofke" and dmg > 0 and target.ofke_gained < 2 and not target.fainted:
                target.ofke_gained += 1
                target.change_stage("atk", 1)
                self.say(f"{target.name} öfkeleniyor! ATK +1")
        if target.fainted:
            target.hp = 0
            self.say(f"{target.name} bayıldı!")
        self._check_faints()
        return dmg

    def _apply_reaction(self, reaction: str, target: Combatant):
        self.say(f"Reaksiyon: {REACTION_NAMES[reaction]}!")
        if reaction == "elektrosok":
            target.marks.pop("islak", None)
            if self.rng.random() < 0.3:
                self._try_status(target, "sersem", source=None)
        elif reaction == "donma":
            target.marks.pop("islak", None)
            self._try_status(target, "donmus", source=None)
        elif reaction == "buhar":
            target.marks.pop("islak", None)
        elif reaction == "alev_firtinasi":
            target.status_turns += 2
            target.burn_boost = True
        elif reaction == "orman_yangini":
            target.marks.pop("kok", None)
        elif reaction == "zehirli_duman":
            target.poison_counter += 2
        elif reaction == "tutulma":
            target.marks.pop("golge", None)
            for s, v in target.stages.items():
                if v > 0:
                    target.stages[s] = 0

    # ---- effects ----------------------------------------------------------

    def _apply_self_effects(self, side: str, user: Combatant, move: Move):
        for e in move.effects:
            k = e["kind"]
            if k == "stage" and e.get("target") == "self" and side == "player" \
                    and e["delta"] > 0 and self.stance == "yansitma":
                if self.boss.change_stage(e["stat"], e["delta"]):
                    self.say(f"Yansıtma Duruşu! {self.boss.name} güçlendirmeyi aldı: "
                             f"{e['stat'].upper()} {e['delta']:+d}")
                else:
                    self.say("Yansıtma Duruşu güçlendirmeyi boşa çıkardı!")
            elif k == "stage" and e.get("target") == "self":
                if user.change_stage(e["stat"], e["delta"]):
                    self.say(f"{user.name} {e['stat'].upper()} {e['delta']:+d}")
            elif k == "heal":
                self._heal(side, user, e["fraction"])
            elif k == "cleanse":
                if user.status or user.marks:
                    self._clear_status(user)
                    user.marks.clear()
                    self.say(f"{user.name} arındı.")
            elif k == "clear_own_drops":
                if any(v < 0 for v in user.stages.values()):
                    for st, v in user.stages.items():
                        if v < 0:
                            user.stages[st] = 0
                    self.say(f"{user.name} zayıflatmalardan kurtuldu.")
            elif k == "charge":
                user.charged = True
                self.say(f"{user.name} şarj oluyor!")
            elif k == "tailwind" and side == "player":
                self.tailwind = e["turns"]
                self.say("Kuyruk rüzgarı esiyor! Takımın hızı arttı.")
            elif k == "gain_energy":
                if side == "player":
                    self.player_energy = min(PLAYER_MAX_ENERGY, self.player_energy + e["amount"])
                else:
                    self.boss_energy = min(self.data.boss.max_energy, self.boss_energy + e["amount"])
                self.say(f"{user.name} dinleniyor. +{e['amount']} enerji")
            elif k == "heal_block" and side == "boss":
                self.player_heal_block = e["turns"]
                self.say(f"Takımın {e['turns']} tur iyileşemez!")
            elif k == "spikes" and side == "boss":
                self.spikes = e["turns"]
                self.say("Sahaya dikenler serpildi!")
            elif k == "stance" and side == "boss":
                self.stance, self.stance_turns = e["stance"], e["turns"]
                self.say(f"{user.name} {STANCE_NAMES[e['stance']]} Duruşu'na geçti.")

    def _apply_foe_effects(self, side: str, user: Combatant, target: Combatant, move: Move):
        for e in move.effects:
            k = e["kind"]
            if k == "status":
                if self.rng.random() < e["chance"]:
                    self._try_status(target, e["status"], source=user)
            elif k == "mark":
                self._apply_mark(target, e["mark"])
            elif k == "stage" and e.get("target") == "foe":
                if self.rng.random() >= e.get("chance", 1.0):
                    continue
                if target.is_boss and e["delta"] < 0 and self.stance == "irade" \
                        and e["stat"] in ("atk", "spd"):
                    self.say("İrade Duruşu! Zayıflatma işlemedi.")
                    continue
                if target.change_stage(e["stat"], e["delta"]):
                    self.say(f"{target.name} {e['stat'].upper()} {e['delta']:+d}")
            elif k == "clear_foe_boosts":
                if any(v > 0 for v in target.stages.values()):
                    for s, v in target.stages.items():
                        if v > 0:
                            target.stages[s] = 0
                    self.say(f"{target.name} güçlendirmeleri silindi!")

    def _apply_mark(self, target: Combatant, mark: str):
        # On the boss, Kök has no switch-lock meaning but still primes Orman Yangını.
        target.marks[mark] = MARK_TURNS + (1 if mark == "islak" else 0)
        names = {"islak": "Islak", "kok": "Kök", "golge": "Gölge"}
        self.say(f"{target.name}: {names[mark]}")

    def _try_status(self, target: Combatant, status: str, source: Combatant | None) -> bool:
        if target.fainted or target.status is not None:
            return False
        if status == "donmus" and target.donmus_immune:
            return False
        if target.is_boss and self.stance == "irade" and status in IRADE_BLOCKS:
            self.say(f"İrade Duruşu! {target.name} {STATUS_NAMES[status]} etkisine kapalı.")
            return False
        if target.is_boss:
            if status == "donmus":
                target.change_stage("spd", -2)
                self.say(f"{target.name} donmadı ama yavaşladı! SPD -2")
                return True
            taken = target.status_resist.get(status, 0)
            if self.rng.random() < min(BOSS_RESIST_CAP, BOSS_RESIST_STEP * taken):
                self.say(f"{target.name} {STATUS_NAMES[status]} etkisine direndi!")
                return False
            target.status_resist[status] = taken + 1
        if target.passive == "ejder_kani" and self.rng.random() < 0.5:
            self.say(f"{target.name} Ejder Kanı ile direndi!")
            return False
        target.status = status
        target.status_turns = self.rng.randint(2, 4) if status == "kafa" else STATUS_TURNS.get(status, 1)
        if status == "zehir":
            target.poison_counter = 1
            target.poison_blocks_heal = source is not None and source.passive == "bulasici"
        self.say(f"{target.name}: {STATUS_NAMES[status]}!")
        return True

    def _clear_status(self, c: Combatant):
        c.status = None
        c.status_turns = 0
        c.poison_counter = 0
        c.poison_blocks_heal = False
        c.burn_boost = False

    def _heal(self, side: str, c: Combatant, fraction: float) -> int:
        if c.fainted:
            return 0
        if side == "player" and self.player_heal_block:
            self.say("İyileşme engellendi!")
            return 0
        if side == "player" and self._breaker() is not None:
            self.say(f"{self._breaker()} iyileşmeyi engelledi!")
            if self.stance == "kirici":
                stolen = min(self.boss.max_hp - self.boss.hp, int(c.max_hp * fraction))
                if stolen > 0:
                    self.boss.hp += stolen
                    self.say(f"{self.boss.name} çalınan şifayla {stolen} iyileşti.")
            return 0
        if c.poison_blocks_heal and c.status == "zehir":
            self.say("Zehir iyileşmeyi engelliyor!")
            return 0
        amount = min(c.max_hp - c.hp, int(c.max_hp * fraction))
        if amount > 0:
            c.hp += amount
            self.say(f"{c.name} {amount} iyileşti.")
        return amount

    # ---- switching & shell --------------------------------------------------

    def _switch_in(self, index: int, voluntary: bool):
        old = self.active_hero
        bless = voluntary and old.passive == "kutsanma" and not old.fainted
        old.reset_stages()
        old.charged = False
        old.protect_streak = 0
        if old.status == "zehir":
            old.poison_counter = 1

        self.active = index
        new = self.active_hero
        new.switched_in_this_turn = True
        self.player_switched_this_turn = self.player_switched_this_turn or voluntary
        self.say(f"Geri gel {old.name}! Sahaya çık {new.name}!")

        if self.spikes:
            dmg = max(1, int(new.max_hp * SPIKES_FRACTION))
            self.say(f"{new.name} dikenlere bastı! (-{dmg})")
            self._apply_damage(new, dmg, attacker=None)
            if new.fainted:
                return
        if voluntary and self.stance == "gozcu":
            dmg = max(1, int(new.max_hp * GOZCU_FRACTION))
            self.say(f"Gözcü Duruşu! {new.name} sahaya girerken vuruldu! (-{dmg})")
            self._apply_damage(new, dmg, attacker=None)
            if new.fainted:
                return
        if bless:
            self._heal("player", new, 0.10)
        if new.passive == "ruzgarla_gelen" and new.change_stage("spd", 1):
            self.say(f"{new.name} rüzgarla geldi! SPD +1")

    def _shell_change(self, new_type: str):
        spec = self.data.boss
        self.boss_energy -= spec.shell_energy
        self.boss.type = new_type
        self.boss.reset_stages()
        self.shell_cooldown = spec.shell_cooldown + 1  # +1: this turn's end-of-turn tick
        self.say(f"{self.boss.name} kabuğunu değiştirdi! Yeni tür: {self.data.type_names[new_type]}")

    # ---- end of turn --------------------------------------------------------

    def _end_of_turn(self):
        for c in (self.active_hero, self.boss):
            if c.fainted:
                continue
            side = "boss" if c.is_boss else "player"
            dot = BOSS_DOT_MULT if c.is_boss else 1.0
            if c.status == "yanik":
                frac = 0.12 if c.burn_boost else 0.06
                dmg = max(1, int(c.max_hp * frac * dot))
                self.say(f"{c.name} yanıyor! (-{dmg})")
                self._apply_damage(c, dmg, attacker=None)
            elif c.status == "zehir":
                dmg = max(1, int(c.max_hp * 0.04 * c.poison_counter * dot))
                c.poison_counter += 1
                self.say(f"{c.name} zehirden etkilendi! (-{dmg})")
                self._apply_damage(c, dmg, attacker=None)
            if self.over:
                return
            if c.passive == "fotosentez" and not c.fainted:
                self._heal(side, c, 0.04)

            if c.status and c.status != "donmus":
                c.status_turns -= 1
                if c.status_turns <= 0:
                    self.say(f"{c.name} artık {STATUS_NAMES[c.status]} değil.")
                    self._clear_status(c)
            for m in list(c.marks):
                c.marks[m] -= 1
                if c.marks[m] <= 0:
                    del c.marks[m]
            if c.donmus_immune:
                c.donmus_immune -= 1

        self.player_energy = min(PLAYER_MAX_ENERGY, self.player_energy + ENERGY_REGEN)
        self.boss_energy = min(self.data.boss.max_energy, self.boss_energy + BOSS_ENERGY_REGEN)
        for attr in ("shell_cooldown", "tailwind", "player_heal_block", "spikes"):
            if getattr(self, attr):
                setattr(self, attr, getattr(self, attr) - 1)
        if self.stance_turns:
            self.stance_turns -= 1
            if not self.stance_turns:
                self.say(f"{STANCE_NAMES[self.stance]} Duruşu sona erdi.")
                self.stance = None

        self._update_phase()
        self._check_faints()

    def _update_phase(self):
        ratio = self.boss.hp_ratio
        for phase, above in self.data.boss.phases:
            if ratio > above:
                break
        if phase > self.phase:
            self.phase = phase
            self.say(f"=== {self.boss.name} Faz {phase}'e geçti! ===")

    def _check_faints(self):
        if self.winner:
            return
        if self.boss.fainted:
            self.winner = "player"
            self.say("Boss yenildi! Kazandın!")
            return
        if all(h.fainted for h in self.team):
            self.winner = "boss"
            self.say("Takımın tamamen düştü. Boss kazandı.")
            return
        if self.active_hero.fainted:
            self.awaiting_replacement = True
