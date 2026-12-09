import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from battle_engine import player_model  # noqa: E402
from battle_engine.envs import BossEnv  # noqa: E402
from battle_engine.models import ShellChange  # noqa: E402


def masked_random_episode(env, seed, options=None):
    obs, info = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(seed)
    total, steps = 0.0, 0
    while True:
        mask = env.action_masks()
        action = rng.choice(np.flatnonzero(mask))
        obs, r, term, trunc, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert not info["invalid_action"]
        total += r
        steps += 1
        if term or trunc:
            return total, steps, info


def test_passes_gymnasium_checker():
    check_env(BossEnv(), skip_render_check=True)


def test_registered_id_makes_env():
    env = gym.make("AdaptiveBoss-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape


def test_mask_matches_engine_legality():
    env = BossEnv()
    env.reset(seed=3)
    for _ in range(30):
        mask = env.action_masks()
        legal = set(env.battle.boss_legal_actions())
        assert {env.actions[i] for i in np.flatnonzero(mask)} == legal
        _, _, term, trunc, _ = env.step(int(np.flatnonzero(mask)[0]))
        if term or trunc:
            break


def test_shell_actions_only_from_phase_two():
    env = BossEnv()
    env.reset(seed=0)
    shells = [i for i, a in enumerate(env.actions) if isinstance(a, ShellChange)]
    assert not env.action_masks()[shells].any()


def test_invalid_action_is_penalised_not_crashing():
    env = BossEnv()
    env.reset(seed=0)
    shell = next(i for i, a in enumerate(env.actions) if isinstance(a, ShellChange))
    _, r, _, _, info = env.step(shell)
    assert info["invalid_action"] and r < 0.5


def test_episodes_end_with_terminal_reward():
    env = BossEnv()
    for seed in range(40):
        total, steps, info = masked_random_episode(env, seed)
        assert steps <= env.max_turns
        if info["winner"] == "boss":
            assert total > 0
        elif info["winner"] == "player":
            assert total < 0


def test_same_seed_same_episode():
    a = masked_random_episode(BossEnv(), 11)
    b = masked_random_episode(BossEnv(), 11)
    assert a[:2] == b[:2] and a[2]["winner"] == b[2]["winner"]


def test_every_opponent_can_be_played():
    env = BossEnv()
    for opp in env.opponents:
        _, _, info = masked_random_episode(env, 1, options={"opponent": opp.name})
        assert info["opponent"] == opp.name


def test_player_model_ablation_zeroes_features():
    on, off = BossEnv(), BossEnv(use_player_model=False)
    for env in (on, off):
        env.reset(seed=5)
        for _ in range(6):
            _, _, term, trunc, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
            if term or trunc:
                break
    n = player_model.N_FEATURES
    assert on._obs()[-n:].any()
    assert not off._obs()[-n:].any()


def test_player_model_sees_protect_spam():
    from battle_engine.engine import Battle
    from battle_engine.models import UseMove
    from battle_engine.policies import ScriptedPolicy

    b = Battle(["hoyuk"], seed=0, boss_policy=ScriptedPolicy([UseMove("yanki_vurusu")] * 4),
               movesets={"hoyuk": ["kalkan", "tas_atisi"]})
    for move in ("kalkan", "tas_atisi", "kalkan", "tas_atisi"):
        b.begin_turn()
        b.play_turn(UseMove(move))
    f = dict(zip(player_model.FEATURE_NAMES, player_model.features(b)))
    assert 0.3 < f["protect_when_attacked"] < 0.7
    assert f["last_hafif"] == 1.0
