"""Batch simulation: run many battles between scripted policies and report win rates.

    python -m battle_engine.sim --n 2000 --player greedy --boss random
"""
from __future__ import annotations

import argparse
import statistics

from .engine import Battle
from .policies import GreedyBoss, GreedyPlayer, RandomPolicy

PLAYERS = {"random": RandomPolicy, "greedy": GreedyPlayer}
BOSSES = {"random": RandomPolicy, "greedy": GreedyBoss}
MAX_TURNS = 200


def run_battle(team, player_policy, boss_policy, seed, data=None):
    b = Battle(team, seed=seed, boss_policy=boss_policy, data=data,
               movesets=getattr(player_policy, "movesets", None))
    while not b.over and b.turn < MAX_TURNS:
        if b.awaiting_replacement:
            opts = b.replacement_options()
            pick = player_policy.replace(b, opts) if hasattr(player_policy, "replace") \
                else b.rng.choice(opts)
            b.replace(pick)
            continue
        b.begin_turn()
        b.play_turn(player_policy.choose(b, b.player_legal_actions()))
    return b.winner or "draw", b.turn


def simulate(n, team, player="greedy", boss="random", seed=0):
    results = {"player": 0, "boss": 0, "draw": 0}
    turns = []
    for i in range(n):
        w, t = run_battle(team, PLAYERS[player](), BOSSES[boss](), seed + i)
        results[w] += 1
        turns.append(t)
    return results, turns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--team", nargs=3, default=["kor", "dalga", "filiz"])
    ap.add_argument("--player", choices=PLAYERS, default="greedy")
    ap.add_argument("--boss", choices=BOSSES, default="random")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    results, turns = simulate(args.n, args.team, args.player, args.boss, args.seed)
    print(f"Takım: {' '.join(args.team)} | oyuncu={args.player} boss={args.boss} | {args.n} savaş")
    for k, v in results.items():
        print(f"  {k:6s}: {v:5d}  ({100 * v / args.n:.1f}%)")
    print(f"  tur: ort {statistics.mean(turns):.1f}, medyan {statistics.median(turns)}")


if __name__ == "__main__":
    main()
