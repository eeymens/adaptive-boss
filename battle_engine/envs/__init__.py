"""Gymnasium environments."""
from gymnasium.envs.registration import register

from .boss_env import (BossEnv, Opponent, default_opponents, heldout_opponents, opponent_pool,
                       train_opponents)

register(id="AdaptiveBoss-v0", entry_point="battle_engine.envs.boss_env:BossEnv")

__all__ = ["BossEnv", "Opponent", "default_opponents", "heldout_opponents", "opponent_pool",
           "train_opponents"]
