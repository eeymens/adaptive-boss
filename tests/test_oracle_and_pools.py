"""Experiment 2: oracle observation (off by default, obs unchanged) and opponent pools."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from battle_engine.bots import MixedBot, SwitchingBot  # noqa: E402
from battle_engine.envs import BossEnv, heldout_opponents, train_opponents  # noqa: E402
from battle_engine.envs.boss_env import (  # noqa: E402
    ALL_PAIRS, HELD_OUT_PAIRS, ORACLE_CLASSES, TRAIN_PAIRS, build_observation, default_opponents)
from battle_engine.policies import TrainedBoss  # noqa: E402

GOLDEN = Path(__file__).parent / "data" / "obs_v1_golden.npz"


def rollout(env, seed, options=None):
    obs, _ = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(seed)
    seq, done = [obs], False
    while not done:
        a = rng.choice(np.flatnonzero(env.action_masks()))
        obs, _, term, trunc, _ = env.step(a)
        seq.append(obs)
        done = term or trunc
    return np.stack(seq)


@pytest.mark.parametrize("kwargs", [{}, {"use_oracle": False}])
def test_oracle_off_observation_is_byte_identical_to_v1(kwargs):
    """Golden file recorded with the code before Experiment 2 (commit b9ef2a8)."""
    golden = np.load(GOLDEN)
    for pm in (True, False):
        for seed in range(8):
            env = BossEnv(use_player_model=pm, **kwargs)
            assert env.observation_space.shape == (145,)
            np.testing.assert_array_equal(rollout(env, seed), golden[f"pm{int(pm)}_s{seed}"])


def test_oracle_appends_one_hot_and_leaves_the_rest_alone():
    n = len(ORACLE_CLASSES)
    for seed in range(6):
        base = rollout(BossEnv(), seed)
        orc = rollout(BossEnv(use_oracle=True), seed)
        assert orc.shape[1] == base.shape[1] + n
        np.testing.assert_array_equal(orc[:, :-n], base)       # same battle, same features
        assert np.allclose(orc[:, -n:].sum(axis=1), 1.0)


def test_oracle_tracks_switching_bot():
    env = BossEnv(train_opponents(), use_oracle=True)
    name = "switch_supurucu_duvar"
    for seed in range(10):
        env.reset(seed=seed, options={"opponent": name})
        i_a, i_b = ORACLE_CLASSES.index("supurucu"), ORACLE_CLASSES.index("duvar")
        while True:
            obs, _, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            if term or trunc:
                break
            # the obs after turn t carries the archetype that played turn t
            expected = i_b if info["turn"] >= env.player.switch_turn else i_a
            assert obs[-len(ORACLE_CLASSES) + expected] == 1.0


def test_oracle_mixed_bot_shows_mixture():
    env = BossEnv(train_opponents(), use_oracle=True)
    obs, _ = env.reset(seed=0, options={"opponent": "mix_supurucu_duvar"})
    tail = obs[-len(ORACLE_CLASSES):]
    assert tail[ORACLE_CLASSES.index("supurucu")] == pytest.approx(0.7)
    assert tail[ORACLE_CLASSES.index("duvar")] == pytest.approx(0.3)


def test_pools():
    assert len(ALL_PAIRS) == 12 and len(HELD_OUT_PAIRS) == 4 and len(TRAIN_PAIRS) == 8
    assert not set(TRAIN_PAIRS) & set(HELD_OUT_PAIRS)
    train = {o.name for o in train_opponents()}
    held = {o.name for o in heldout_opponents()}
    assert {o.name for o in default_opponents()} <= train
    assert not train & held
    assert "switch_duvar_supurucu" in held and "mix_duvar_supurucu" in held
    for o in train_opponents() + heldout_opponents():
        if o.name.startswith(("switch_", "mix_")):
            assert o.team is None   # random teams: the team does not reveal the strategy
            bot = o.make_policy()
            assert isinstance(bot, SwitchingBot if o.name.startswith("switch_") else MixedBot)


def test_every_new_opponent_can_be_played():
    env = BossEnv(train_opponents() + heldout_opponents(), use_oracle=True)
    for o in env.opponents:
        if o.name.startswith(("switch_", "mix_")):
            rollout(env, 2, options={"opponent": o.name})


class _RecordingBoss:
    def __init__(self, inner, player):
        self.inner, self.player, self.seen = inner, player, []

    def choose(self, battle, legal):
        from battle_engine.envs.boss_env import oracle_features
        self.seen.append(build_observation(battle, battle.data, turn=battle.turn - 1,
                                           oracle=oracle_features(self.player)))
        return self.inner.choose(battle, legal)


def test_in_engine_oracle_observation_matches_env():
    for seed in range(5):
        env = BossEnv(train_opponents(), use_oracle=True)
        obs, _ = env.reset(seed=seed, options={"opponent": "switch_pivot_duvar"})
        rec = _RecordingBoss(env._boss, env.player)
        env.battle.boss_policy = rec
        rng = np.random.default_rng(seed)
        env_obs, done = [obs], False
        while not done:
            obs, _, term, trunc, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
            done = term or trunc
            env_obs.append(obs)
        for seen, expected in zip(rec.seen, env_obs):
            np.testing.assert_array_equal(seen, expected)


class _StubModel:
    def predict(self, obs, action_masks, deterministic):
        self.obs = obs
        return np.flatnonzero(action_masks)[0], None


def test_trained_boss_oracle_needs_opponent_and_uses_it():
    env = BossEnv(train_opponents())
    env.reset(seed=1, options={"opponent": "mix_kontrol_pivot"})
    boss = TrainedBoss.__new__(TrainedBoss)
    boss.model, boss.use_player_model, boss.deterministic, boss.max_turns = _StubModel(), True, True, 100
    boss._data, boss.use_oracle, boss.opponent = None, True, None
    env.battle.boss_policy = boss
    with pytest.raises(RuntimeError):
        env.battle.begin_turn()
    env.reset(seed=1, options={"opponent": "mix_kontrol_pivot"})
    boss.set_opponent(env.player)
    env.battle.boss_policy = boss
    env.battle.begin_turn()
    assert boss.model.obs.shape == (145 + len(ORACLE_CLASSES),)
    assert boss.model.obs[-len(ORACLE_CLASSES) + ORACLE_CLASSES.index("kontrol")] == pytest.approx(0.7)
