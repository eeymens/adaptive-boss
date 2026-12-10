"""Experiment 4 gates (ruleset 'durus', boss stances), run before any training.

    python -m training.exp4_checks --n 400 --workers 2

Does knowing the opponent *in advance* pay under the stance rules? Every boss below is
GreedyBoss plus a stance habit, so the only thing that differs is which stance is up when:

    Greedy             no stances at all
    Heavy              Greedy + Ağır Çöküş whenever affordable, no stances
    Always-<stance>    keeps one stance up all fight, against everybody (no knowledge)
    Reactive           takes the stance that answers what the player has *done* in the last
                       8 turns (boosts, protects/heals, switches, status/debuff moves); plays
                       Greedy until there is evidence. A hand-written behaviour model.
    Oracle             takes the stance that answers the player's true current archetype
                       from turn 1 (for a mixed bot: its majority archetype A); see ANSWER.

Opponents: the 4 single archetypes and the 24 switching/mixed bots, common moveset, random
teams (the Experiment 3 bots, unchanged). --n battles per cell; battle i uses the same seed
and team in every cell. Value of knowing in advance = best no-knowledge boss − Oracle.
Writes results/exp4_profit.csv/.md and results/exp4_distinguish.md.
"""
from __future__ import annotations

import argparse
import collections
import multiprocessing as mp
from pathlib import Path

import numpy as np

from battle_engine.data import load_data
from battle_engine.models import Switch, UseMove
from battle_engine.policies import GreedyBoss
from training.exp3_checks import SEED_BASE, FixedBoss, _heavy, run_battle

ROOT = Path(__file__).resolve().parent.parent
STANCE_MOVE = {"yansitma": "yansitma_durusu", "kirici": "kirici_durus",
               "gozcu": "gozcu_durusu", "irade": "irade_durusu"}
# The answer to each archetype, from the probe runs: Gözcü (designed against Pivot) lost to
# plain Heavy against Pivot in every probe, because a stance costs a turn and Pivot switches
# only on ~14% of turns. So the oracle plays no stance (Heavy) against Pivot.
ANSWER = {"supurucu": "yansitma", "duvar": "kirici", "pivot": None, "kontrol": "irade"}


class StanceBoss(GreedyBoss):
    """Heavy (GreedyBoss + Ağır Çöküş whenever affordable, the best stance-free boss) that
    keeps `want(battle)` up as its stance whenever it can."""

    def __init__(self, want):
        self.want = want
        self.player = None

    def set_opponent(self, player):
        self.player = player

    def choose(self, battle, legal):
        w = self.want(self, battle)
        if w and battle.stance != w and UseMove(STANCE_MOVE[w]) in legal:
            return UseMove(STANCE_MOVE[w])
        return _heavy(battle, legal) or super().choose(battle, legal)


def _always(stance):
    return lambda self, battle: stance


def _oracle(self, battle):
    w = self.player.archetype_weights() if hasattr(self.player, "archetype_weights") \
        else {getattr(self.player, "name", None): 1.0}
    return ANSWER.get(max(w, key=w.get))   # no answer (kombo, greedy/random players): Heavy


def _evidence(battle, window=8):
    data = battle.data
    c = collections.Counter()
    for r in battle.history[-window:]:
        a = r.player_action
        if isinstance(a, Switch):
            c["gozcu"] += 1
        elif isinstance(a, UseMove):
            m = data.moves[a.move_id]
            if any(e["kind"] == "stage" and e.get("target") == "self" and e["delta"] > 0 for e in m.effects):
                c["yansitma"] += 1
            if m.category == "koruma" or m.has("heal"):
                c["kirici"] += 1
            if not m.is_damaging and any(e["kind"] == "status" or (e["kind"] == "stage" and e.get("target") == "foe")
                                         for e in m.effects):
                c["irade"] += 1
    return c


def _reactive(self, battle):
    c = _evidence(battle)
    return max(c, key=c.get) if c else None


BOSSES = {"Greedy": lambda: GreedyBoss(),
          **{f"Always-{s}": (lambda s=s: StanceBoss(_always(s))) for s in STANCE_MOVE},
          "Heavy": lambda: FixedBoss(_heavy),
          "Reactive": lambda: StanceBoss(_reactive),
          "Oracle": lambda: StanceBoss(_oracle)}


def _job(job):
    boss_name, opp_name, n = job
    from battle_engine.envs import heldout3_opponents, train3_opponents
    data = load_data("durus")
    opp = {o.name: o for o in train3_opponents() + heldout3_opponents()}[opp_name]
    wins, turns, draws = 0, [], 0
    for i in range(n):
        boss, player = BOSSES[boss_name](), opp.make_policy()
        if hasattr(boss, "set_opponent"):
            boss.set_opponent(player)
        w, t = run_battle(boss, player, SEED_BASE + i, data)
        wins += w == "player"
        draws += w == "draw"
        turns.append(t)
    return dict(boss=boss_name, opponent=opp_name, n=n, player_win=wins / n, draw=draws / n,
                mean_turns=float(np.mean(turns)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    from training.evaluate import COMMON_SINGLES, EXP3_HELDOUT, EXP3_MIX, EXP3_SWITCH, write_csv
    groups = {"single": COMMON_SINGLES, "switching": EXP3_SWITCH, "mixed": EXP3_MIX, "held-out": EXP3_HELDOUT}
    opps = [o for g in groups.values() for o in g]
    jobs = [(b, o, args.n) for b in BOSSES for o in opps]
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    write_csv(ROOT / "results" / "exp4_profit.csv", rows)
    pw = {(r["boss"], r["opponent"]): 100 * r["player_win"] for r in rows}
    dr = {(r["boss"], r["opponent"]): 100 * r["draw"] for r in rows}

    md = ["| Boss | " + " | ".join(o.removesuffix("_ortak") for o in COMMON_SINGLES)
          + " | single mean | switching | mixed | held-out |", "|---|" + "---|" * 8]
    for b in BOSSES:
        cells = [f"{pw[(b, o)]:.1f}" for o in COMMON_SINGLES]
        gmeans = [np.mean([pw[(b, o)] for o in g]) for g in groups.values()]
        md.append(f"| {b} | " + " | ".join(cells) + " | " + " | ".join(f"{x:.1f}" for x in gmeans) + " |")
    no_know = [b for b in BOSSES if b not in ("Reactive", "Oracle")]

    def mean_over(b, names):
        return np.mean([pw[(b, o)] for o in names])
    summary = []
    for g, names in list(groups.items()) + [("all", opps)]:
        best = min(no_know, key=lambda b: mean_over(b, names))
        summary.append(f"| {g} | {best} {mean_over(best, names):.1f} | {mean_over('Reactive', names):.1f} | "
                       f"{mean_over('Oracle', names):.1f} | {mean_over(best, names) - mean_over('Oracle', names):+.1f} | "
                       f"{mean_over(best, names) - mean_over('Reactive', names):+.1f} |")
    best_per = {o: min(no_know, key=lambda b: pw[(b, o)]) for o in COMMON_SINGLES}
    md += ["", "Best no-knowledge boss per single archetype: "
           + ", ".join(f"{o.removesuffix('_ortak')} → {b} ({pw[(b, o)]:.1f})" for o, b in best_per.items()),
           "", "| Group | best no-knowledge boss | Reactive | Oracle | value of knowing in advance "
           "(best − Oracle, pp) | value of reading behaviour (best − Reactive, pp) |", "|---|---|---|---|---|---|",
           *summary,
           "", "Draws (100-turn cut-off), % of battles, single archetypes: "
           + "; ".join(f"{b}: " + " ".join(f"{dr[(b, o)]:.0f}" for o in COMMON_SINGLES) for b in BOSSES)]
    text = (f"Ruleset 'durus'. Player win rate (%), common-moveset bots, random teams, {args.n} battles "
            "per cell (battle i: same seed and team in every cell). Lower = stronger boss.\n\n"
            + "\n".join(md) + "\n")
    (ROOT / "results" / "exp4_profit.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
