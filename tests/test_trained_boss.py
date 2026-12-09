"""TrainedBoss must rebuild, from inside the engine, the exact observation the env gave the agent."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from battle_engine.envs import BossEnv  # noqa: E402
from battle_engine.envs.boss_env import boss_action_list, build_observation  # noqa: E402
from battle_engine.policies import TrainedBoss  # noqa: E402


class _RecordingBoss:
    """Stands in for the env's external boss and records what TrainedBoss would observe."""

    def __init__(self, inner, use_pm):
        self.inner, self.use_pm, self.seen = inner, use_pm, []

    def choose(self, battle, legal):
        self.seen.append(build_observation(battle, battle.data, use_player_model=self.use_pm,
                                           turn=battle.turn - 1))
        return self.inner.choose(battle, legal)


@pytest.mark.parametrize("use_pm", [True, False])
def test_in_engine_observation_matches_env(use_pm):
    for seed in range(5):
        env = BossEnv(use_player_model=use_pm)
        obs, _ = env.reset(seed=seed)
        rec = _RecordingBoss(env._boss, use_pm)
        env.battle.boss_policy = rec
        rng = np.random.default_rng(seed)
        env_obs, done = [obs], False
        while not done:
            a = rng.choice(np.flatnonzero(env.action_masks()))
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
            env_obs.append(obs)
        assert len(rec.seen) == len(env_obs) - 1
        for seen, expected in zip(rec.seen, env_obs):
            np.testing.assert_array_equal(seen, expected)


class _StubModel:
    """Returns the highest-index legal action, and remembers what it was given."""

    def predict(self, obs, action_masks, deterministic):
        self.obs, self.mask = obs, action_masks
        return np.flatnonzero(action_masks)[-1], None


def test_trained_boss_masks_and_maps_actions():
    env = BossEnv()
    env.reset(seed=3)
    boss = TrainedBoss.__new__(TrainedBoss)  # skip loading a real model
    boss.model, boss.use_player_model, boss.deterministic, boss.max_turns = _StubModel(), True, True, 100
    boss._data = None
    b = env.battle
    b.boss_policy = boss
    b.begin_turn()
    legal = b.boss_legal_actions()
    assert boss.model.mask.sum() == len(legal)
    actions = boss_action_list(b.data)
    assert all(actions[i] in legal for i in np.flatnonzero(boss.model.mask))
    assert boss.model.obs.shape == env.observation_space.shape
