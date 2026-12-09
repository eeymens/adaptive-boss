"""Win-rate matrix: every archetype bot (with its own team) vs each boss policy.

    python -m battle_engine.balance --n 500
    python -m battle_engine.balance --n 400 --trained models/x.zip [--player-model off]
"""
from __future__ import annotations

import argparse
import statistics

from .bots import ARCHETYPES
from .data import load_data
from .policies import CounterBoss, GreedyBoss, RandomPolicy, TrainedBoss
from .sim import run_battle

BOSSES = {"random": RandomPolicy, "greedy": GreedyBoss, "counter": CounterBoss}


def matrix(n=500, data=None, bosses=("random", "greedy", "counter"), seed=0):
    """Returns {(archetype, boss): (player_win_rate, mean_turns)}."""
    out = {}
    for name, bot_cls in ARCHETYPES.items():
        for boss in bosses:
            wins, turns = 0, []
            for i in range(n):
                w, t = run_battle(list(bot_cls.team), bot_cls(), BOSSES[boss](), seed + i, data=data)
                wins += w == "player"
                turns.append(t)
            out[(name, boss)] = (wins / n, statistics.mean(turns))
    return out


def print_matrix(res, bosses=("random", "greedy", "counter")):
    print(f"{'arketip':10s} " + " ".join(f"{b:>18s}" for b in bosses))
    for name in ARCHETYPES:
        cells = [f"{100 * res[(name, b)][0]:5.1f}% / {res[(name, b)][1]:4.1f} tur" for b in bosses]
        print(f"{name:10s} " + " ".join(f"{c:>18s}" for c in cells))
    for b in bosses:
        avg = statistics.mean(res[(a, b)][0] for a in ARCHETYPES)
        print(f"ortalama oyuncu kazanma ({b}): {100 * avg:.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--trained", metavar="MODEL_ZIP", help="add a trained MaskablePPO boss column")
    ap.add_argument("--player-model", choices=("on", "off"), default="on",
                    help="whether the trained model was trained with player-model features")
    args = ap.parse_args()
    bosses = ("random", "greedy", "counter")
    if args.trained:
        trained = TrainedBoss(args.trained, use_player_model=args.player_model == "on")
        BOSSES["trained"] = lambda: trained  # stateless between battles, load the model once
        bosses += ("trained",)
    print_matrix(matrix(args.n, load_data(), bosses=bosses), bosses=bosses)


if __name__ == "__main__":
    main()
