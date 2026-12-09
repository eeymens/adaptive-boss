"""Does the oracle boss actually *use* the oracle input? Control for Experiment 2.

    python -m training.oracle_control --n 400 --workers 2

Plays each models/exp2_oracle_s<seed>.zip against the switching/mixed opponents (TRAIN and
HELD-OUT) with the oracle input
    true      the real current strategy (as in training)
    swapped   A and B exchanged (a switching bot looks like B before the switch and A after;
              a mixed bot looks like 0.3 A + 0.7 B)
    frozen_a  always A (the switch is never revealed; a mixed bot looks like pure A)
If win rates barely move, the oracle model's advantage does not come from reading who
the opponent is. Writes results/exp2_oracle_control.csv/.md.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import re

import numpy as np

from training.evaluate import (EXP2_HELDOUT, EXP2_MIX, EXP2_SWITCH, ROOT, SEED_BASE, group_of,
                               play_traced, welch_ci, write_csv)

CONDITIONS = ("true", "swapped", "frozen_a")


class _Relabel:
    """Stands in for the opponent bot when the oracle boss reads its strategy."""

    def __init__(self, player, mode):
        self.player, self.mode = player, mode

    def archetype_weights(self):
        w = self.player.archetype_weights()
        a, b = self.player.a, self.player.b
        if self.mode == "swapped":
            return {(b if k == a else a): v for k, v in w.items()}
        if self.mode == "frozen_a":
            return {a: 1.0}
        return w


class _RelabelBoss:
    def __init__(self, inner, mode):
        self.inner, self.mode = inner, mode

    def set_opponent(self, player):
        self.inner.set_opponent(_Relabel(player, self.mode))

    def choose(self, battle, legal):
        return self.inner.choose(battle, legal)


def _job(args):
    path, seed, mode, n = args
    import torch

    from battle_engine.data import load_data
    from battle_engine.envs import heldout_opponents, train_opponents
    from battle_engine.policies import TrainedBoss
    torch.set_num_threads(1)
    data = load_data()
    opps = {o.name: o for o in train_opponents() + heldout_opponents()}
    boss = _RelabelBoss(TrainedBoss(path, use_player_model=True, use_oracle=True), mode)
    rows = []
    for name in EXP2_SWITCH + EXP2_MIX + EXP2_HELDOUT:
        wins = sum(play_traced(boss, opps[name], SEED_BASE + i, data)[0] == "player" for i in range(n))
        rows.append(dict(seed=seed, condition=mode, opponent=name, group=group_of(name),
                         player_win=wins / n))
    print(f"oracle s{seed} {mode:9s} mean player win {100 * np.mean([r['player_win'] for r in rows]):.1f}%",
          flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    jobs = []
    for p in sorted((ROOT / "models").glob("exp2_oracle_s*.zip")):
        seed = re.search(r"_s(\d+)$", p.stem).group(1)
        jobs += [(str(p), seed, m, args.n) for m in CONDITIONS]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = [r for rs in pool.map(_job, jobs, chunksize=1) for r in rs]
    out = ROOT / "results"
    write_csv(out / "exp2_oracle_control.csv", rows)

    import pandas as pd
    d = pd.DataFrame(rows)
    gm = d.groupby(["condition", "seed", "group"]).player_win.mean().mul(100).reset_index()
    md = ["| Group | true | swapped | frozen_a | swapped − true [95% CI] | frozen_a − true [95% CI] |",
          "|---|---|---|---|---|---|"]
    for g in ("switching", "mixed", "held-out", "all"):
        sel = gm if g == "all" else gm[gm.group == g]
        if g == "all":
            sel = sel.groupby(["condition", "seed"]).player_win.mean().reset_index()
        v = {c: sel[sel.condition == c].sort_values("seed").player_win.to_numpy() for c in CONDITIONS}
        cells = [f"{v[c].mean():.1f}±{v[c].std(ddof=1):.1f}" for c in CONDITIONS]
        for c in ("swapped", "frozen_a"):
            dd, lo, hi = welch_ci(v[c], v["true"])
            cells.append(f"{dd:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        md.append(f"| {g} | " + " | ".join(cells) + " |")
    (out / "exp2_oracle_control.md").write_text(
        "RL-oracle player win rate (%), mean±std over 3 seeds, with the oracle input true / "
        "A↔B swapped / frozen at A. 400 battles per opponent.\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
