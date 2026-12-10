"""Gymnasium environment where the agent IS the boss.

Each step = one battle turn: the agent picks the boss's action (that becomes the
telegraphed intent), a scripted opponent bot answers, the turn resolves.

    from battle_engine.envs import BossEnv
    env = BossEnv()
    obs, info = env.reset(seed=0)
    mask = env.action_masks()          # MaskablePPO (sb3-contrib) reads this

Action space: Discrete(len(boss moves) + 15). The first ids are the boss's moves in
boss.json order, the rest are ShellChange(type) in types.json order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import player_model
from ..bots import (ARCHETYPES, MIXABLE, ArchetypeBot, MixedBot, SwitchingBot,
                    with_common_moveset)
from ..data import load_data
from ..engine import Battle
from ..models import ShellChange, UseMove
from ..policies import GreedyPlayer, RandomPolicy

STATUSES = ("yanik", "zehir", "sersem", "donmus", "kafa", "korku")
MARKS = ("islak", "kok", "golge")

WIN_REWARD = 1.0
LOSS_REWARD = -1.0
TRUNCATION_REWARD = -0.5
INVALID_ACTION_PENALTY = -0.1
HP_SHAPING = 0.5          # x (team HP fraction removed - boss HP fraction lost) each turn
LONG_FIGHT_TURN = 25
LONG_FIGHT_PENALTY = 0.002  # per turn beyond LONG_FIGHT_TURN


# ---- shared observation / action helpers -------------------------------------
# Module-level so that a trained policy (policies.TrainedBoss) can rebuild exactly
# the observation the agent saw during training, outside the env.

def boss_action_list(data) -> list:
    """Index -> boss action, in the order of the Discrete action space."""
    return [UseMove(m) for m in data.boss.moves] + [ShellChange(t) for t in data.types]


# Oracle observation (Experiment 2 upper bound, never used in the game): the opponent's
# true current strategy, appended after the player-model block.
ORACLE_CLASSES = ("supurucu", "duvar", "pivot", "kombo", "kontrol", "greedy", "random")


def observation_size(data, use_oracle: bool = False) -> int:
    nt, ns = len(data.types), len(data.species)
    boss = 1 + 1 + nt + 3 + len(STATUSES) + 1 + len(MARKS) + 3 + 1 + len(STATUSES)
    hero = 1 + ns + nt + 3 + len(STATUSES) + 1 + len(MARKS) + 4
    bench = 2 * (1 + 1 + nt)
    glob = 5
    stance = len(data.stances) + 1 if data.stances else 0   # ruleset 'durus' only
    return (boss + hero + bench + glob + stance + player_model.N_FEATURES
            + (len(ORACLE_CLASSES) if use_oracle else 0))


def oracle_features(player) -> np.ndarray:
    """One-hot of the strategy the opponent is playing right now.

    Single-archetype bots, GreedyPlayer and RandomPolicy are constant. SwitchingBot reports
    the archetype of its latest decision (A before its first one), so the switch shows up
    one turn after it happens. MixedBot reports its mixture (p on A, 1 - p on B): the
    per-turn coin is flipped after the boss observes, so nothing more is knowable.
    """
    out = np.zeros(len(ORACLE_CLASSES), dtype=np.float32)
    if hasattr(player, "archetype_weights"):
        weights = player.archetype_weights()
    elif isinstance(player, ArchetypeBot):
        weights = {player.name: 1.0}
    elif isinstance(player, GreedyPlayer):
        weights = {"greedy": 1.0}
    elif isinstance(player, RandomPolicy):
        weights = {"random": 1.0}
    else:
        raise TypeError(f"no oracle label for {type(player).__name__}")
    for k, v in weights.items():
        out[ORACLE_CLASSES.index(k)] = v
    return out


def _onehot(value, options) -> list[float]:
    return [1.0 if value == o else 0.0 for o in options]


def _status_block(c) -> list[float]:
    return (_onehot(c.status, STATUSES) + [min(c.status_turns, 5) / 5]
            + [min(c.marks.get(m, 0), 4) / 4 for m in MARKS])


def build_observation(b, data, *, use_player_model: bool = True, max_turns: int = 100,
                      turn: int | None = None, oracle: np.ndarray | None = None) -> np.ndarray:
    """The env observation for battle `b`. `turn` overrides b.turn: Battle.begin_turn
    increments the counter before asking the boss policy, so a policy called from
    inside the engine passes b.turn - 1 to match what the env showed the agent."""
    types, species = list(data.types), list(data.species)
    boss, hero = b.boss, b.active_hero
    turn = b.turn if turn is None else turn
    st = lambda c: [c.stages[s] / 3 for s in ("atk", "def", "spd")]

    v: list[float] = []
    # boss
    v += [boss.hp_ratio, b.boss_energy / data.boss.max_energy]
    v += _onehot(boss.type, types) + st(boss) + _status_block(boss)
    v += _onehot(b.phase, (1, 2, 3)) + [min(b.shell_cooldown, 4) / 4]
    v += [min(boss.status_resist.get(s, 0), 4) / 4 for s in STATUSES]
    # active hero
    v += [hero.hp_ratio] + _onehot(hero.id, species) + _onehot(hero.type, types)
    v += st(hero) + _status_block(hero)
    v += [min(hero.protect_streak, 2) / 2, float(hero.must_recharge), float(hero.charged),
          float(any(data.moves[m].category == "koruma" for m in hero.moves))]
    # bench (2 slots, team order)
    bench = [h for i, h in enumerate(b.team) if i != b.active]
    for i in range(2):
        if i < len(bench):
            h = bench[i]
            v += [float(not h.fainted), h.hp_ratio] + _onehot(h.type, types)
        else:
            v += [0.0, 0.0] + [0.0] * len(types)
    # globals
    v += [b.player_energy / 10, b.tailwind / 3, b.player_heal_block / 3, b.spikes / 4,
          min(turn, max_turns) / max_turns]
    # the boss's own stance (ruleset 'durus' only; absent in 'base', so its obs is unchanged)
    if data.stances:
        v += _onehot(b.stance, data.stances) + [b.stance_turns / 4]
    # player model (zeros in the ablation)
    pm = player_model.features(b) if use_player_model else np.zeros(player_model.N_FEATURES)
    parts = [np.asarray(v, dtype=np.float32), pm.astype(np.float32)]
    if oracle is not None:   # oracle variant only; absent by default, so the obs is unchanged
        parts.append(np.asarray(oracle, dtype=np.float32))
    return np.clip(np.concatenate(parts), -1.0, 1.0)


@dataclass(frozen=True)
class Opponent:
    """A player bot plus the team it uses. team=None samples 3 random characters."""
    name: str
    make_policy: Callable[[], object]
    team: tuple | None = None
    weight: float = 1.0


def default_opponents() -> list[Opponent]:
    opps = [Opponent(name, cls, cls.team) for name, cls in ARCHETYPES.items()]
    # the same strategies with random teams, so the boss can't just memorise 5 teams
    opps += [Opponent(f"{name}_rastgele", cls, None, 0.5) for name, cls in ARCHETYPES.items()
             if name != "kombo"]  # combo logic needs its moveset
    opps += [Opponent("greedy_rastgele", GreedyPlayer, None, 1.0),
             Opponent("random_rastgele", RandomPolicy, None, 0.5)]
    return opps


# ---- Experiment 2 opponent pools ---------------------------------------------------
# All ordered pairs of the four mixable archetypes (12). HELD_OUT_PAIRS are never seen in
# training, in either form (switching or mixed), in that order. Each archetype appears
# once as A and once as B among them. Fixed list; documented in the README.
HELD_OUT_PAIRS = (("duvar", "supurucu"), ("supurucu", "pivot"), ("pivot", "kontrol"), ("kontrol", "duvar"))
ALL_PAIRS = tuple((a, b) for a in MIXABLE for b in MIXABLE if a != b)
TRAIN_PAIRS = tuple(p for p in ALL_PAIRS if p not in HELD_OUT_PAIRS)
MIX_P = 0.7
NONSTATIONARY_WEIGHT = 0.5


def _switching(a, b, weight=NONSTATIONARY_WEIGHT):
    return Opponent(f"switch_{a}_{b}", lambda a=a, b=b: SwitchingBot(a, b), None, weight)


def _mixed(a, b, weight=NONSTATIONARY_WEIGHT):
    return Opponent(f"mix_{a}_{b}", lambda a=a, b=b: MixedBot(a, b, MIX_P), None, weight)


def nonstationary_opponents(pairs) -> list[Opponent]:
    return [_switching(a, b) for a, b in pairs] + [_mixed(a, b) for a, b in pairs]


def train_opponents() -> list[Opponent]:
    """TRAIN pool: the default pool + switching/mixed bots for the 8 training pairs."""
    return default_opponents() + nonstationary_opponents(TRAIN_PAIRS)


def heldout_opponents() -> list[Opponent]:
    """HELD-OUT pool: switching/mixed bots for the 4 pairs never trained on."""
    return nonstationary_opponents(HELD_OUT_PAIRS)


# ---- Experiment 3 opponent pools ---------------------------------------------------
# The same split as Experiment 2 (same HELD-OUT pairs), but every Experiment 3 bot plays a
# random team with the common moveset (bots.with_common_moveset), so the strategy shows
# only in how the moves are used. Names: "<archetype>_ortak", "switch3_A_B", "mix3_A_B".
COMMON_SINGLE_WEIGHT = 0.5
# Experiment 2 cut the own-team Sweeper to 1/16.5 of the training weight and 7 of 9 models
# lost >= 70% to it. TRAIN3 gives it the share it had in Experiment 1 (1/8.5):
# w / (17.5 + w) = 1 / 8.5  ->  w = 17.5 / 7.5.
SWEEPER_OWN_TEAM_WEIGHT3 = 17.5 / 7.5


def _common(make):
    return lambda: with_common_moveset(make())


def common_single_opponents() -> list[Opponent]:
    return [Opponent(f"{a}_ortak", _common(ARCHETYPES[a]), None, COMMON_SINGLE_WEIGHT) for a in MIXABLE]


def nonstationary3_opponents(pairs) -> list[Opponent]:
    sw = [Opponent(f"switch3_{a}_{b}", _common(lambda a=a, b=b: SwitchingBot(a, b)), None,
                   NONSTATIONARY_WEIGHT) for a, b in pairs]
    mx = [Opponent(f"mix3_{a}_{b}", _common(lambda a=a, b=b: MixedBot(a, b, MIX_P)), None,
                   NONSTATIONARY_WEIGHT) for a, b in pairs]
    return sw + mx


def train3_opponents() -> list[Opponent]:
    """TRAIN3: the Experiment 1 pool (own Sweeper re-weighted to ~1/8.5 of the total), the 4
    single archetypes with the common moveset and the 16 switching/mixed bots of the 8
    training pairs with the common moveset."""
    base = [Opponent(o.name, o.make_policy, o.team, SWEEPER_OWN_TEAM_WEIGHT3) if o.name == "supurucu"
            else o for o in default_opponents()]
    return base + common_single_opponents() + nonstationary3_opponents(TRAIN_PAIRS)


def heldout3_opponents() -> list[Opponent]:
    """HELD-OUT3: switching/mixed bots (common moveset) of the 4 held-out pairs."""
    return nonstationary3_opponents(HELD_OUT_PAIRS)


def opponent_pool(name: str) -> list[Opponent]:
    return {"default": default_opponents, "train": train_opponents,
            "heldout": heldout_opponents, "train3": train3_opponents,
            "heldout3": heldout3_opponents}[name]()


class _ExternalBoss:
    """Boss policy whose next action is set by the environment."""

    def __init__(self):
        self.next = None

    def choose(self, battle, legal):
        return self.next


@dataclass
class _Tracker:
    team_hp: float = 1.0
    boss_hp: float = 1.0
    stats: dict = field(default_factory=dict)


class BossEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, opponents: list[Opponent] | None = None, *, use_player_model: bool = True,
                 use_oracle: bool = False, max_turns: int = 100, render_mode: str | None = None,
                 data=None):
        self.data = data or load_data()
        self.opponents = opponents or default_opponents()
        self.use_player_model = use_player_model
        self.use_oracle = use_oracle
        self.max_turns = max_turns
        self.render_mode = render_mode

        self.types = list(self.data.types)
        self.species = list(self.data.species)
        self.boss_moves = list(self.data.boss.moves)
        self.actions = boss_action_list(self.data)
        self._action_index = {a: i for i, a in enumerate(self.actions)}

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.obs_size,), dtype=np.float32)

        self.battle: Battle | None = None
        self.opponent: Opponent | None = None
        self.player = None
        self._boss = _ExternalBoss()
        self._t = _Tracker()
        self._last_log: list[str] = []

    # ---- sizes --------------------------------------------------------------

    @property
    def obs_size(self) -> int:
        return observation_size(self.data, self.use_oracle)

    # ---- gym API --------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "opponent" in options:
            self.opponent = next(o for o in self.opponents if o.name == options["opponent"])
        else:
            w = np.array([o.weight for o in self.opponents], dtype=np.float64)
            self.opponent = self.opponents[self.np_random.choice(len(self.opponents), p=w / w.sum())]
        team = list(options.get("team") or self.opponent.team or
                    self.np_random.choice(self.species, size=3, replace=False).tolist())
        self.player = self.opponent.make_policy()
        self.battle = Battle(team, seed=int(self.np_random.integers(2**31)), data=self.data,
                             boss_policy=self._boss, movesets=getattr(self.player, "movesets", None))
        self._t = _Tracker(team_hp=self._team_hp(), boss_hp=self.battle.boss.hp_ratio)
        self._last_log = []
        return self._obs(), self._info()

    def step(self, action):
        b = self.battle
        if b is None or b.over:
            raise RuntimeError("reset() first")
        reward = 0.0
        chosen = self.actions[int(action)]
        legal = b.boss_legal_actions()
        invalid = chosen not in legal
        if invalid:
            reward += INVALID_ACTION_PENALTY
            chosen = legal[0]

        self._boss.next = chosen
        b.begin_turn()
        log = b.play_turn(self.player.choose(b, b.player_legal_actions()))
        while b.awaiting_replacement and not b.over:
            opts = b.replacement_options()
            pick = self.player.replace(b, opts) if hasattr(self.player, "replace") \
                else opts[int(self.np_random.integers(len(opts)))]
            log += b.replace(pick)
        self._last_log = log

        team_hp, boss_hp = self._team_hp(), b.boss.hp_ratio
        reward += HP_SHAPING * ((self._t.team_hp - team_hp) - (self._t.boss_hp - boss_hp))
        self._t.team_hp, self._t.boss_hp = team_hp, boss_hp
        if b.turn > LONG_FIGHT_TURN:
            reward -= LONG_FIGHT_PENALTY

        terminated = b.over
        truncated = not terminated and b.turn >= self.max_turns
        if terminated:
            reward += WIN_REWARD if b.winner == "boss" else LOSS_REWARD
        elif truncated:
            reward += TRUNCATION_REWARD

        info = self._info()
        info["invalid_action"] = invalid
        return self._obs(), float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(len(self.actions), dtype=bool)
        for a in self.battle.boss_legal_actions():
            mask[self._action_index[a]] = True
        return mask

    def render(self):
        if self.render_mode == "ansi":
            return "\n".join(self._last_log)
        return None

    # ---- observation ------------------------------------------------------------

    def _team_hp(self) -> float:
        team = self.battle.team
        return sum(max(h.hp, 0) for h in team) / sum(h.max_hp for h in team)

    def _obs(self) -> np.ndarray:
        oracle = oracle_features(self.player) if self.use_oracle else None
        return build_observation(self.battle, self.data, use_player_model=self.use_player_model,
                                 max_turns=self.max_turns, oracle=oracle)

    def _info(self) -> dict:
        b = self.battle
        return {"action_mask": self.action_masks(), "turn": b.turn, "winner": b.winner,
                "opponent": self.opponent.name, "team": [h.id for h in b.team],
                "archetype": getattr(self.player, "archetype", None)}
