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

Experiment 3: --exp3 does the same for models/exp3_oracle_s<seed>.zip (player model zeros)
against the TRAIN3 / HELD-OUT3 switching and mixed bots -> results/exp3_oracle_control.*
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import re

import numpy as np

from training.evaluate import (EXP2_HELDOUT, EXP2_MIX, EXP2_SWITCH, EXP3_HELDOUT, EXP3_MIX,
                               EXP3_SWITCH, ROOT, SEED_BASE, group_of, group_of3, play_traced,
                               welch_ci, write_csv)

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
    path, seed, mode, n, exp3, ruleset = args
    import torch

    from battle_engine.data import load_data
    from battle_engine.envs import (heldout3_opponents, heldout_opponents, train3_opponents,
                                    train_opponents)
    from battle_engine.policies import TrainedBoss
    torch.set_num_threads(1)
    data = load_data(ruleset)
    if exp3:
        opps = {o.name: o for o in train3_opponents() + heldout3_opponents()}
        names, grp = EXP3_SWITCH + EXP3_MIX + EXP3_HELDOUT, group_of3
    else:
        opps = {o.name: o for o in train_opponents() + heldout_opponents()}
        names, grp = EXP2_SWITCH + EXP2_MIX + EXP2_HELDOUT, group_of
    boss = _RelabelBoss(TrainedBoss(path, use_player_model=not exp3, use_oracle=True), mode)
    rows = []
    for name in names:
        wins = sum(play_traced(boss, opps[name], SEED_BASE + i, data)[0] == "player" for i in range(n))
        rows.append(dict(seed=seed, condition=mode, opponent=name, group=grp(name),
                         player_win=wins / n))
    print(f"oracle s{seed} {mode:9s} mean player win {100 * np.mean([r['player_win'] for r in rows]):.1f}%",
          flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--exp3", action="store_true")
    ap.add_argument("--exp4", action="store_true", help="as --exp3, stance rules, models/exp4_*")
    args = ap.parse_args()
    tag = "exp4" if args.exp4 else "exp3" if args.exp3 else "exp2"
    ruleset = "durus" if args.exp4 else "base"
    jobs = []
    for p in sorted((ROOT / "models").glob(f"{tag}_oracle_s*.zip")):
        seed = re.search(r"_s(\d+)$", p.stem).group(1)
        jobs += [(str(p), seed, m, args.n, args.exp3 or args.exp4, ruleset) for m in CONDITIONS]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = [r for rs in pool.map(_job, jobs, chunksize=1) for r in rs]
    out = ROOT / "results"
    write_csv(out / f"{tag}_oracle_control.csv", rows)

    import pandas as pd
    d = pd.DataFrame(rows)
    gm = d.groupby(["condition", "seed", "group"]).player_win.mean().mul(100).reset_index()
    paired = tag in ("exp3", "exp4")
    head = "| Group | true | swapped | frozen_a | swapped − true [95% CI] | frozen_a − true [95% CI] |"
    if paired:
        head += " swapped − true, paired [95% CI] | frozen_a − true, paired [95% CI] |"
    md = [head, "|" + "---|" * (head.count("|") - 1)]
    for g in ("switching", "mixed", "held-out", "all"):
        sel = gm if g == "all" else gm[gm.group == g]
        if g == "all":
            sel = sel.groupby(["condition", "seed"]).player_win.mean().reset_index()
        v = {c: sel[sel.condition == c].sort_values("seed").player_win.to_numpy() for c in CONDITIONS}
        cells = [f"{v[c].mean():.1f}±{v[c].std(ddof=1):.1f}" for c in CONDITIONS]
        for c in ("swapped", "frozen_a"):
            dd, lo, hi = welch_ci(v[c], v["true"])
            cells.append(f"{dd:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        if paired:   # same models, same battles: the per-seed difference is the natural unit
            from scipy import stats
            for c in ("swapped", "frozen_a"):
                diff = v[c] - v["true"]
                h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                cells.append(f"{diff.mean():+.1f} [{diff.mean() - h:+.1f}, {diff.mean() + h:+.1f}]")
        md.append(f"| {g} | " + " | ".join(cells) + " |")
    n_seeds = d.seed.nunique()
    (out / f"{tag}_oracle_control.md").write_text(
        f"RL-oracle player win rate (%), mean±std over {n_seeds} seeds, with the oracle input true / "
        "A↔B swapped / frozen at A. 400 battles per opponent. CIs: Welch t over seeds"
        + ("; paired t over seeds (same model, same battles)" if paired else "") + ".\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
