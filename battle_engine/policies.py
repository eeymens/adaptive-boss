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
    """Highest expected damage on the active hero. Changes shell when the matchup is bad:
    picks the type that best combines hitting the hero hard and resisting it."""

    def choose(self, battle, legal):
        boss, hero = battle.boss, battle.active_hero
        data = battle.data
        shells = [a for a in legal if isinstance(a, ShellChange)]
        if shells:
            def matchup(t):
                return data.type_multiplier(t, hero.type) - data.type_multiplier(hero.type, t)
            best = max(shells, key=lambda a: matchup(a.new_type))
            if matchup(best.new_type) > matchup(boss.type) + 0.5:
                return best
        moves = [a for a in legal if isinstance(a, UseMove)]
        return max(moves, key=lambda a: _expected(battle, boss, hero, a.move_id))


class CounterBoss(GreedyBoss):
    """Scripted 'adaptive' boss: counts the player's recent habits and picks the counter
    from the design doc's archetype table. It is the hand-written baseline the RL boss
    has to beat.
    """

    WINDOW = 8

    def tendencies(self, battle):
        data = battle.data
        recent = battle.history[-self.WINDOW:]
        n = max(1, len(recent))
        attack_turns = [r for r in recent if r.intent.category in ("saldiri", "agir")]
        protects = sum(1 for r in attack_turns if isinstance(r.player_action, UseMove)
                       and data.moves[r.player_action.move_id].category == "koruma")
        switches = sum(1 for r in recent if isinstance(r.player_action, Switch))
        heals = sum(1 for r in recent if isinstance(r.player_action, UseMove)
                    and data.moves[r.player_action.move_id].has("heal"))
        return {
            "protect": protects / max(1, len(attack_turns)),
            "switch": switches / n,
            "heal": heals / n,
        }

    def choose(self, battle, legal):
        boss, hero = battle.boss, battle.active_hero
        data = battle.data
        t = self.tendencies(battle)

        def pick(*move_ids):
            for m in move_ids:
                if UseMove(m) in legal:
                    return UseMove(m)
            return None

        # 1. Clean up heavy status/debuffs.
        debuffed = sum(v for v in boss.stages.values() if v < 0) <= -3
        if (boss.status in ("kafa", "zehir", "yanik") or debuffed) and (a := pick("temizleme")):
            return a
        # 2. Kill set-up.
        if sum(v for v in hero.stages.values() if v > 0) >= 2 and (a := pick("arinma_dalgasi")):
            return a
        # 3. Protect spam: pierce it, or don't waste a hit into a guaranteed protect.
        has_protect = any(data.moves[m].category == "koruma" for m in hero.moves)
        if has_protect and t["protect"] >= 0.4 and hero.protect_streak == 0:
            if (a := pick("delici_vurus", "iyilesme_engeli", "diken_tuzagi")):
                if not (a.move_id == "iyilesme_engeli" and battle.player_heal_block) and \
                        not (a.move_id == "diken_tuzagi" and battle.spikes):
                    return a
        # 4. Heal spam.
        if t["heal"] >= 0.25 and not battle.player_heal_block and (a := pick("iyilesme_engeli")):
            return a
        # 5. Shell into the type that threatens the whole remaining team (not just the active hero).
        shells = [a for a in legal if isinstance(a, ShellChange)]
        if shells:
            best = max(shells, key=lambda a: battle.team_threat(a.new_type, hero))
            if battle.team_threat(best.new_type, hero) > battle.team_threat(boss.type, hero) + 1:
                return best
        # 6. Switch spam: spikes, then predict-hits.
        if t["switch"] >= 0.3:
            if not battle.spikes and (a := pick("diken_tuzagi")):
                return a
            if (a := pick("tahmin_vurusu")):
                return a
        return super().choose(battle, legal)


class TrainedBoss:
    """A MaskablePPO boss trained in BossEnv, behind the same choose(battle, legal) interface.

    It rebuilds the env observation from the battle (see envs.boss_env.build_observation)
    and masks the network's output with `legal`. Needs sb3-contrib at runtime only.

    use_oracle=True is for the Experiment 2 oracle models only (an upper-bound measurement,
    never used in the game): the observation then includes the opponent's true current
    strategy, so the opponent bot must be passed in with set_opponent() before each battle.
    """

    def __init__(self, model_path, use_player_model: bool = True, deterministic: bool = True,
                 max_turns: int = 100, device: str = "cpu", use_oracle: bool = False):
        from sb3_contrib import MaskablePPO  # lazy: the engine itself has no ML dependency

        self.model = MaskablePPO.load(str(model_path), device=device)
        self.use_player_model = use_player_model
        self.use_oracle = use_oracle
        self.opponent = None
        self.deterministic = deterministic
        self.max_turns = max_turns
        self._actions = None
        self._data = None

    def set_opponent(self, player):
        """The player bot of the next battle (read only when use_oracle=True)."""
        self.opponent = player

    def _setup(self, data):
        from .envs.boss_env import boss_action_list

        self._data = data
        self._actions = boss_action_list(data)
        self._index = {a: i for i, a in enumerate(self._actions)}

    def choose(self, battle, legal):
        import numpy as np

        from .envs.boss_env import build_observation

        if self._data is not battle.data:
            self._setup(battle.data)
        oracle = None
        if getattr(self, "use_oracle", False):
            from .envs.boss_env import oracle_features

            if self.opponent is None:
                raise RuntimeError("oracle boss: call set_opponent(player_bot) before the battle")
            oracle = oracle_features(self.opponent)
        # begin_turn() has already incremented battle.turn; the env observed it before that.
        obs = build_observation(battle, battle.data, use_player_model=self.use_player_model,
                                max_turns=self.max_turns, turn=battle.turn - 1, oracle=oracle)
        mask = np.zeros(len(self._actions), dtype=bool)
        for a in legal:
            mask[self._index[a]] = True
        idx, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        return self._actions[int(idx)]
