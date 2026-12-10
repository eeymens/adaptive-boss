"""Train the boss with MaskablePPO (sb3-contrib) in BossEnv.

    python -m training.train --player-model on --seed 0 --steps 1000000 --out pm_on_s0

Experiment 2 (non-stationary opponents): --variant off|on|oracle trains on the TRAIN pool
(--pool train) and the periodic evaluation also covers the HELD-OUT pool:

    python -m training.train --variant oracle --seed 0      # -> models/exp2_oracle_s0.zip

Experiment 3 (common-moveset opponents): --exp3 --variant off|oracle trains on TRAIN3:

    python -m training.train --exp3 --variant oracle --seed 0   # -> models/exp3_oracle_s0.zip

Writes:
    models/<out>.zip            final policy
    runs/<out>/                 TensorBoard logs
    results/curves/<out>.csv    periodic evaluation (every --eval-every steps, and at step 0)
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from battle_engine.data import load_data
from battle_engine.envs import BossEnv, default_opponents, opponent_pool

ROOT = Path(__file__).resolve().parent.parent

HYPERPARAMS = dict(
    learning_rate=3e-4,
    n_steps=1024,          # per env
    batch_size=2048,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.01,
    clip_range=0.2,
    policy_kwargs=dict(net_arch=[256, 256]),
)

EVAL_SEED_BASE = 1_000_000  # evaluation battles use seeds never drawn on purpose in training


def make_env(use_player_model: bool, seed: int, rank: int, pool: str = "default",
             use_oracle: bool = False, ruleset: str = "base"):
    def _init():
        # BossEnv directly (not gym.make) so action_masks() stays reachable.
        env = Monitor(BossEnv(opponent_pool(pool), use_player_model=use_player_model,
                              use_oracle=use_oracle, data=load_data(ruleset)))
        env.reset(seed=seed * 1000 + rank)
        return env
    return _init


def evaluate_policy(model, use_player_model: bool, n_per_opponent: int = 50,
                    opponents=None, seed_base: int = EVAL_SEED_BASE, deterministic: bool = True,
                    pool=None, use_oracle: bool = False, ruleset: str = "base"):
    """Deterministic, masked play against each opponent. Returns a list of dict rows.
    `pool` is a list of Opponent (default: the default pool); `opponents` names a subset."""
    pool = pool or default_opponents()
    env = BossEnv(pool, use_player_model=use_player_model, use_oracle=use_oracle,
                  data=load_data(ruleset))
    opponents = opponents or [o.name for o in pool]
    rows = []
    for name in opponents:
        boss_wins = player_wins = 0
        turns, returns = [], []
        for i in range(n_per_opponent):
            obs, _ = env.reset(seed=seed_base + i, options={"opponent": name})
            ret, done = 0.0, False
            while not done:
                action, _ = model.predict(obs, action_masks=env.action_masks(),
                                          deterministic=deterministic)
                obs, r, term, trunc, info = env.step(int(action))
                ret += r
                done = term or trunc
            boss_wins += info["winner"] == "boss"
            player_wins += info["winner"] == "player"
            turns.append(info["turn"])
            returns.append(ret)
        rows.append(dict(opponent=name, n=n_per_opponent,
                         boss_win=boss_wins / n_per_opponent,
                         player_win=player_wins / n_per_opponent,
                         mean_turns=float(np.mean(turns)), mean_return=float(np.mean(returns))))
    return rows


class PeriodicEval(BaseCallback):
    def __init__(self, every: int, n_per_opponent: int, use_player_model: bool, csv_path: Path,
                 pool=None, use_oracle: bool = False, groups=None, ruleset: str = "base"):
        super().__init__()
        self.ruleset = ruleset
        self.every, self.n = every, n_per_opponent
        self.use_player_model = use_player_model
        self.pool, self.use_oracle = pool, use_oracle
        self.groups = groups or {}     # opponent name -> group label (for the printout)
        self.csv_path = csv_path
        self.next_at = 0
        self.t0 = time.time()

    def _run(self):
        rows = evaluate_policy(self.model, self.use_player_model, self.n, pool=self.pool,
                               use_oracle=self.use_oracle, ruleset=self.ruleset)
        for r in rows:
            r["group"] = self.groups.get(r["opponent"], "")
        new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", *rows[0].keys()])
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({"step": self.num_timesteps, **r})
        mean_boss = np.mean([r["boss_win"] for r in rows])
        self.logger.record("eval/boss_win_mean", mean_boss)
        for r in rows:
            self.logger.record(f"eval_boss_win/{r['opponent']}", r["boss_win"])
        by_group = ""
        if self.groups:
            gs = sorted({r["group"] for r in rows})
            by_group = "  " + " ".join(
                f"{g}={100 * np.mean([r['boss_win'] for r in rows if r['group'] == g]):5.1f}%" for g in gs)
        print(f"[eval] step={self.num_timesteps:>8d}  boss win (mean over opponents)="
              f"{100 * mean_boss:5.1f}%{by_group}  elapsed={time.time() - self.t0:6.0f}s", flush=True)

    def _on_training_start(self):
        if self.csv_path.exists():
            self.csv_path.unlink()
        self._run()
        self.next_at = self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self._run()
            self.next_at += self.every
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player-model", choices=("on", "off"), default="on")
    ap.add_argument("--variant", choices=("off", "on", "oracle"), default=None,
                    help="Experiment 2: off / on (player model) / oracle (player model + true "
                         "opponent strategy). Implies --pool train; overrides --player-model.")
    ap.add_argument("--exp3", action="store_true",
                    help="Experiment 3: --variant off|oracle on the TRAIN3 pool (common-moveset "
                         "bots). Both variants get zeros for the player model, so oracle - off "
                         "isolates the oracle input. -> models/exp3_<variant>_s<seed>.zip")
    ap.add_argument("--exp4", action="store_true",
                    help="Experiment 4: as --exp3 but with the stance rules (ruleset 'durus') "
                         "-> models/exp4_<variant>_s<seed>.zip")
    ap.add_argument("--pool", choices=("default", "train", "train3"), default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--out", default=None, help="run name (default pm_<on|off>_s<seed>)")
    ap.add_argument("--n-envs", type=int, default=min(os.cpu_count() or 1, 8))
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--eval-n", type=int, default=50, help="battles per opponent per evaluation")
    args = ap.parse_args()

    use_oracle = args.variant == "oracle"
    ruleset = "durus" if args.exp4 else "base"
    if args.exp3 or args.exp4:
        if args.variant not in ("off", "oracle"):
            ap.error("--exp3/--exp4 need --variant off or oracle")
        use_pm = False
        pool = args.pool or "train3"
        name = args.out or f"{'exp4' if args.exp4 else 'exp3'}_{args.variant}_s{args.seed}"
    elif args.variant:
        use_pm = args.variant in ("on", "oracle")
        pool = args.pool or "train"
        name = args.out or f"exp2_{args.variant}_s{args.seed}"
    else:
        use_pm = args.player_model == "on"
        pool = args.pool or "default"
        name = args.out or f"pm_{args.player_model}_s{args.seed}"
    eval_pool, groups = opponent_pool(pool), {}
    if pool == "train":   # also track the held-out opponents during training
        eval_pool = eval_pool + opponent_pool("heldout")
        from training.evaluate import group_of
        groups = {o.name: group_of(o.name) for o in eval_pool}
    if pool == "train3":
        eval_pool = eval_pool + opponent_pool("heldout3")
        from training.evaluate import group_of3
        groups = {o.name: group_of3(o.name) for o in eval_pool}
    for d in ("models", "runs", "results/curves"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    fns = [make_env(use_pm, args.seed, i, pool, use_oracle, ruleset) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns, start_method="fork") if args.n_envs > 1 else DummyVecEnv(fns)

    model = MaskablePPO("MlpPolicy", venv, seed=args.seed, verbose=0, device="cpu",
                        tensorboard_log=str(ROOT / "runs"), **HYPERPARAMS)
    cb = PeriodicEval(args.eval_every, args.eval_n, use_pm, ROOT / "results/curves" / f"{name}.csv",
                      pool=eval_pool, use_oracle=use_oracle, groups=groups, ruleset=ruleset)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, tb_log_name=name, reset_num_timesteps=True)
    model.save(ROOT / "models" / f"{name}.zip")
    venv.close()
    dt = time.time() - t0
    print(f"done: {name}  {model.num_timesteps} steps in {dt:.0f}s ({model.num_timesteps / dt:.0f} steps/s)")


if __name__ == "__main__":
    main()
