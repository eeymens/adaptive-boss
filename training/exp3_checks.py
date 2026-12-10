"""Experiment 3 gates, run before any training.

    python -m training.exp3_checks distinguish --n 300     # gate 1: do the archetypes play differently?
    python -m training.exp3_checks profit --n 400          # gate 2: does knowing the archetype pay?

distinguish: each single-archetype bot (random team, with and without the common moveset)
plays --n battles against GreedyBoss. Reports the share of the bot's decisions where its
archetype logic (decide()) chose the action, rather than the shared "best attack" fallback,
and the pairwise total-variation distance between the archetypes' player-action
distributions. Writes results/exp3_distinguish.csv/.md.

profit: Greedy, Counter and a set of fixed, hand-written boss variants (VARIANTS below)
against each archetype with the common moveset (random teams), --n battles per cell.
Battle i uses the same seed and team in every cell. Writes results/exp3_profit.csv/.md.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import multiprocessing as mp
from pathlib import Path

import numpy as np

from battle_engine.bots import ARCHETYPES, MIXABLE, with_common_moveset
from battle_engine.data import load_data
from battle_engine.engine import Battle
from battle_engine.models import Recharge, ShellChange, Switch, UseMove
from battle_engine.policies import CounterBoss, GreedyBoss

ROOT = Path(__file__).resolve().parent.parent
MAX_TURNS = 100
SEED_BASE = 3_000_000


# ---- shared battle loop ---------------------------------------------------------------

def run_battle(boss, player, seed, data, on_player_action=None):
    rng = np.random.default_rng(seed)
    team = rng.choice(list(data.species), size=3, replace=False).tolist()
    b = Battle(team, seed=seed, data=data, boss_policy=boss,
               movesets=getattr(player, "movesets", None))
    while not b.over and b.turn < MAX_TURNS:
        b.begin_turn()
        a = player.choose(b, b.player_legal_actions())
        if on_player_action:
            on_player_action(b, a)
        b.play_turn(a)
        while b.awaiting_replacement and not b.over:
            b.replace(player.replace(b, b.replacement_options()))
    return b.winner or "draw", b.turn


# ---- gate 1: distinguishability --------------------------------------------------------

class _DecideCounter:
    """Wraps an archetype bot and records whether decide() made each decision."""

    def __init__(self, bot):
        self.bot = bot
        self.movesets = getattr(bot, "movesets", None)
        self.decisions = self.specific = 0

    def choose(self, battle, legal):
        if legal == [Recharge()]:
            return legal[0]
        d = self.bot.decide(battle, legal)
        self.decisions += 1
        self.specific += d is not None
        return self.bot.choose(battle, legal)

    def replace(self, battle, options):
        return self.bot.replace(battle, options)


def action_label(data, a) -> str:
    if isinstance(a, Switch):
        return "switch"
    if isinstance(a, Recharge):
        return "recharge"
    m = data.moves[a.move_id]
    return f"attack_{m.category}" if m.is_damaging else a.move_id


def tv(p: collections.Counter, q: collections.Counter) -> float:
    sp, sq = sum(p.values()), sum(q.values())
    return 0.5 * sum(abs(p[k] / sp - q[k] / sq) for k in set(p) | set(q))


def distinguish(n: int, ruleset: str = "base"):
    data = load_data(ruleset)
    rows, md = [], []
    dists = {}
    for moveset in ("none", "common"):
        for arch in MIXABLE:
            bot = ARCHETYPES[arch]()
            if moveset == "common":
                bot = with_common_moveset(bot)
            w = _DecideCounter(bot)
            acts = collections.Counter()
            wins = 0
            for i in range(n):
                winner, _ = run_battle(GreedyBoss(), w, SEED_BASE + i, data,
                                       lambda b, a: acts.update([action_label(data, a)]))
                wins += winner == "player"
            dists[(moveset, arch)] = acts
            rows.append(dict(moveset=moveset, archetype=arch, n=n, decisions=w.decisions,
                             specific_rate=w.specific / w.decisions, player_win=wins / n,
                             top_actions=" ".join(f"{k}:{v / sum(acts.values()):.2f}"
                                                  for k, v in acts.most_common(5))))
    tv_rows = []
    for moveset in ("none", "common"):
        for a, b in itertools.combinations(MIXABLE, 2):
            tv_rows.append(dict(moveset=moveset, a=a, b=b, tv=tv(dists[(moveset, a)], dists[(moveset, b)])))

    import pandas as pd
    from training.evaluate import write_csv
    tag = "exp3" if ruleset == "base" else "exp4"
    write_csv(ROOT / "results" / f"{tag}_distinguish.csv", rows)
    write_csv(ROOT / "results" / f"{tag}_distinguish_tv.csv", tv_rows)
    r, t = pd.DataFrame(rows), pd.DataFrame(tv_rows)
    md += ["| Archetype | specific-decision rate, own moves (Exp. 2) | with common moveset | "
           "player win vs Greedy (own → common) | most common actions (common moveset) |",
           "|---|---|---|---|---|"]
    for arch in MIXABLE:
        o = r[(r.moveset == "none") & (r.archetype == arch)].iloc[0]
        c = r[(r.moveset == "common") & (r.archetype == arch)].iloc[0]
        md.append(f"| {arch} | {100 * o.specific_rate:.0f}% | **{100 * c.specific_rate:.0f}%** | "
                  f"{100 * o.player_win:.1f}% → {100 * c.player_win:.1f}% | {c.top_actions} |")
    md += ["", "Pairwise total variation of the player-action distributions "
           "(own moves → common moveset):", "",
           "| Pair | TV own moves | TV common moveset |", "|---|---|---|"]
    for a, b in itertools.combinations(MIXABLE, 2):
        o = t[(t.moveset == "none") & (t.a == a) & (t.b == b)].tv.iloc[0]
        c = t[(t.moveset == "common") & (t.a == a) & (t.b == b)].tv.iloc[0]
        md.append(f"| {a} – {b} | {o:.2f} | **{c:.2f}** |")
    text = (f"Random teams, {n} battles per archetype against GreedyBoss. Specific-decision rate = "
            "share of the bot's (non-forced) decisions made by its archetype logic rather than "
            "the shared best-attack fallback. Action labels: switch, each utility move by id, "
            "damaging moves by category (attack_hafif, attack_agir, ...).\n\n" + "\n".join(md) + "\n")
    if ruleset != "base":
        text = f"Ruleset '{ruleset}'. " + text
    (ROOT / "results" / f"{tag}_distinguish.md").write_text(text)
    print(text)


# ---- gate 2: profitability without training -------------------------------------------

def _pick(legal, *ids):
    for m in ids:
        if UseMove(m) in legal:
            return UseMove(m)
    return None


class FixedBoss(GreedyBoss):
    """GreedyBoss with one fixed habit layered on top. These are the hand-written answers a
    boss could play against each strategy, with no adaptation: they do the same thing
    against everybody. `prefer` is tried first every turn (when legal and sensible)."""

    def __init__(self, prefer):
        self.prefer = prefer

    def choose(self, battle, legal):
        a = self.prefer(battle, legal)
        return a if a is not None else super().choose(battle, legal)


def _anti_setup(b, legal):
    # wipe the hero's boosts as soon as it has any
    if any(v > 0 for v in b.active_hero.stages.values()):
        return _pick(legal, "arinma_dalgasi")
    return None


def _anti_protect(b, legal):
    # never hit into a fresh protect: Delici Vuruş goes 60% through it
    if b.active_hero.protect_streak == 0:
        return _pick(legal, "delici_vurus")
    return None


def _anti_heal(b, legal):
    # keep healing blocked at all times
    if not b.player_heal_block:
        return _pick(legal, "iyilesme_engeli")
    return None


def _anti_status(b, legal):
    # clear any status or debuff immediately
    if b.boss.status is not None or any(v < 0 for v in b.boss.stages.values()):
        return _pick(legal, "temizleme")
    return None


def _anti_switch(b, legal):
    # spikes up at all times, otherwise predict-hits that punish switching
    if not b.spikes:
        return _pick(legal, "diken_tuzagi")
    return _pick(legal, "tahmin_vurusu")


def _heavy(b, legal):
    # all-in: heavy hit whenever affordable
    return _pick(legal, "agir_cokus")


VARIANTS = {
    "Greedy": lambda: GreedyBoss(),
    "Counter": lambda: CounterBoss(),
    "AntiSetup": lambda: FixedBoss(_anti_setup),
    "AntiProtect": lambda: FixedBoss(_anti_protect),
    "AntiHeal": lambda: FixedBoss(_anti_heal),
    "AntiStatus": lambda: FixedBoss(_anti_status),
    "AntiSwitch": lambda: FixedBoss(_anti_switch),
    "Heavy": lambda: FixedBoss(_heavy),
}


def _profit_job(job):
    variant, arch, n = job
    data = load_data()
    wins, turns = 0, []
    for i in range(n):
        w, t = run_battle(VARIANTS[variant](), with_common_moveset(ARCHETYPES[arch]()),
                          SEED_BASE + i, data)
        wins += w == "player"
        turns.append(t)
    return dict(boss=variant, archetype=arch, n=n, player_win=wins / n, mean_turns=float(np.mean(turns)))


def profit(n: int, workers: int):
    jobs = [(v, a, n) for v in VARIANTS for a in MIXABLE]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(_profit_job, jobs, chunksize=1)
    from training.evaluate import write_csv
    write_csv(ROOT / "results" / "exp3_profit.csv", rows)
    pw = {(r["boss"], r["archetype"]): 100 * r["player_win"] for r in rows}
    md = ["| Boss | " + " | ".join(MIXABLE) + " | mean |", "|---|" + "---|" * (len(MIXABLE) + 1)]
    for v in VARIANTS:
        vals = [pw[(v, a)] for a in MIXABLE]
        md.append(f"| {v} | " + " | ".join(f"{x:.1f}" for x in vals) + f" | {np.mean(vals):.1f} |")
    best = {a: min(VARIANTS, key=lambda v: pw[(v, a)]) for a in MIXABLE}
    md += ["", "| Archetype | best boss (lowest player win) | its player win | "
           "best boss of the other archetypes played here | cost of the wrong counter (pp) |",
           "|---|---|---|---|---|"]
    for a in MIXABLE:
        others = [best[o] for o in MIXABLE if o != a and best[o] != best[a]]
        cost = [f"{v}: +{pw[(v, a)] - pw[(best[a], a)]:.1f}" for v in dict.fromkeys(others)]
        md.append(f"| {a} | {best[a]} | {pw[(best[a], a)]:.1f} | "
                  f"{', '.join(dict.fromkeys(others)) or '(same)'} | {'; '.join(cost) or '0'} |")
    # value of knowing the archetype: best fixed boss per archetype vs the best single boss for all
    single = min(VARIANTS, key=lambda v: np.mean([pw[(v, a)] for a in MIXABLE]))
    oracle_mean = np.mean([pw[(best[a], a)] for a in MIXABLE])
    single_mean = np.mean([pw[(single, a)] for a in MIXABLE])
    md += ["", f"Best single boss for everyone: **{single}** ({single_mean:.1f}% mean player win). "
           f"Picking the best boss per archetype (needs to know the archetype): "
           f"**{oracle_mean:.1f}%**. Value of knowing the archetype: "
           f"**{single_mean - oracle_mean:.1f} pp**."]
    text = (f"Player win rate (%), common moveset, random teams, {n} battles per cell "
            "(battle i: same seed and team in every cell). Lower = stronger boss.\n\n"
            + "\n".join(md) + "\n")
    (ROOT / "results" / "exp3_profit.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("distinguish", "profit"))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ruleset", default="base", help="distinguish only: 'base' or 'durus'")
    args = ap.parse_args()
    if args.check == "distinguish":
        distinguish(args.n or 300, args.ruleset)
    else:
        profit(args.n or 400, args.workers)


if __name__ == "__main__":
    main()
