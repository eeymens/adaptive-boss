"""Evaluate trained bosses against the scripted baselines.

    python -m training.evaluate --n 400

For every boss (GreedyBoss, CounterBoss, each models/pm_<on|off>_s<seed>.zip) and every
opponent (5 archetypes with their own teams, greedy_rastgele, random_rastgele) it plays
--n battles. Battle i uses the same seed (and, for random teams, the same team) for
every boss, so the bosses face identical fights.

Writes to results/:
    eval_raw.csv        one row per (boss, opponent)
    eval_table.csv/.md  Greedy, Counter, RL-off mean±std, RL-on mean±std
    pm_effect.csv/.md   on − off per opponent: mean, std, Welch 95% CI
    action_dist.csv     boss action frequencies per (boss, opponent)
"""
from __future__ import annotations

import argparse
import collections
import csv
import re
from pathlib import Path

import numpy as np
from scipy import stats

from battle_engine.data import load_data
from battle_engine.engine import Battle
from battle_engine.envs import default_opponents
from battle_engine.models import ShellChange, UseMove
from battle_engine.policies import CounterBoss, GreedyBoss, TrainedBoss

ROOT = Path(__file__).resolve().parent.parent
OPPONENTS = ["supurucu", "duvar", "pivot", "kombo", "kontrol", "greedy_rastgele", "random_rastgele"]
MAX_TURNS = 100   # same cut-off as BossEnv
SEED_BASE = 2_000_000


class CountingBoss:
    """Wraps a boss policy and counts its actions."""

    def __init__(self, inner):
        self.inner = inner
        self.counts = collections.Counter()

    def choose(self, battle, legal):
        a = self.inner.choose(battle, legal)
        self.counts["shell_change" if isinstance(a, ShellChange) else a.move_id] += 1
        if isinstance(a, ShellChange):
            self.counts["_shell_legal"] += 1
        elif any(isinstance(x, ShellChange) for x in legal):
            self.counts["_shell_legal"] += 1
        return a


def play(boss_policy, opponent, seed, data):
    rng = np.random.default_rng(seed)
    team = list(opponent.team or rng.choice(list(data.species), size=3, replace=False).tolist())
    player = opponent.make_policy()
    b = Battle(team, seed=seed, data=data, boss_policy=boss_policy,
               movesets=getattr(player, "movesets", None))
    while not b.over and b.turn < MAX_TURNS:
        b.begin_turn()
        b.play_turn(player.choose(b, b.player_legal_actions()))
        while b.awaiting_replacement and not b.over:
            opts = b.replacement_options()
            pick = player.replace(b, opts) if hasattr(player, "replace") \
                else opts[int(rng.integers(len(opts)))]
            b.replace(pick)
    return b.winner or "draw", b.turn


def evaluate_boss(make_boss, n, data, opponents=OPPONENTS):
    opps = {o.name: o for o in default_opponents()}
    rows, dists = [], []
    for name in opponents:
        boss = CountingBoss(make_boss())
        res = collections.Counter()
        turns = []
        for i in range(n):
            w, t = play(boss, opps[name], SEED_BASE + i, data)
            res[w] += 1
            turns.append(t)
        rows.append(dict(opponent=name, n=n, player_win=res["player"] / n, boss_win=res["boss"] / n,
                         draw=res["draw"] / n, mean_turns=float(np.mean(turns))))
        dists.append((name, boss.counts))
    return rows, dists


def welch_ci(a, b, level=0.95):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff = a.mean() - b.mean()
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.5 + level / 2, df) * se
    return diff, diff - h, diff + h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--models", default="models")
    ap.add_argument("--opponents", nargs="+", default=OPPONENTS)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _random_teams")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild the tables from an existing results/eval_raw.csv")
    args = ap.parse_args()
    data = load_data()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if args.summarize_only:
        with open(out / f"eval_raw{args.tag}.csv") as f:
            raw = [{**r, "player_win": float(r["player_win"]), "mean_turns": float(r["mean_turns"])}
                   for r in csv.DictReader(f)]
        summarize(raw, out, args.opponents, args.tag)
        return

    bosses = [("Greedy", "", "", lambda: GreedyBoss()), ("Counter", "", "", lambda: CounterBoss())]
    for p in sorted((ROOT / args.models).glob("pm_*_s*.zip")):
        m = re.match(r"pm_(on|off)_s(\d+)", p.stem)
        pm = m.group(1)
        model = TrainedBoss(p, use_player_model=pm == "on")
        bosses.append((f"RL-{pm}", pm, m.group(2), lambda model=model: model))

    raw, dist_rows = [], []
    for label, pm, seed, make in bosses:
        rows, dists = evaluate_boss(make, args.n, data, args.opponents)
        for r in rows:
            raw.append(dict(boss=label, player_model=pm, seed=seed, **r))
        for opp, c in dists:
            total = sum(v for k, v in c.items() if not k.startswith("_"))
            for k, v in sorted(c.items()):
                if k.startswith("_"):
                    continue
                dist_rows.append(dict(boss=label, seed=seed, opponent=opp, action=k, count=v,
                                      share=v / total, shell_legal_turns=c["_shell_legal"]))
        mean_pw = np.mean([r["player_win"] for r in rows])
        print(f"{label:8s} seed={seed or '-':>2}  mean player win {100 * mean_pw:5.1f}%", flush=True)

    write_csv(out / f"eval_raw{args.tag}.csv", raw)
    write_csv(out / f"action_dist{args.tag}.csv", dist_rows)
    summarize(raw, out, args.opponents, args.tag)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def summarize(raw, out, opponents=OPPONENTS, tag=""):
    OPPONENTS = opponents  # noqa: N806 (local override of the default column set)
    by = collections.defaultdict(list)
    for r in raw:
        by[(r["boss"], r["opponent"])].append(r)
    labels = [b for b in ("Greedy", "Counter", "RL-off", "RL-on") if any(k[0] == b for k in by)]

    table_rows, md = [], []
    md.append("| Boss | " + " | ".join(OPPONENTS) + " | **mean** |")
    md.append("|---|" + "---|" * (len(OPPONENTS) + 1))
    for b in labels:
        cells, rec = [], dict(boss=b)
        per_seed_means = collections.defaultdict(list)
        for o in OPPONENTS:
            rs = by[(b, o)]
            pw = np.array([r["player_win"] for r in rs]) * 100
            tu = np.array([r["mean_turns"] for r in rs])
            for r in rs:
                per_seed_means[r["seed"]].append(r["player_win"] * 100)
            rec[f"{o}_player_win_mean"], rec[f"{o}_turns_mean"] = pw.mean(), tu.mean()
            if len(rs) > 1:
                rec[f"{o}_player_win_std"] = pw.std(ddof=1)
                cells.append(f"{pw.mean():.1f}±{pw.std(ddof=1):.1f}% / {tu.mean():.1f}")
            else:
                cells.append(f"{pw.mean():.1f}% / {tu.mean():.1f}")
        means = np.array([np.mean(v) for v in per_seed_means.values()])
        rec["mean_player_win"] = means.mean()
        tail = f"{means.mean():.1f}±{means.std(ddof=1):.1f}%" if len(means) > 1 else f"{means.mean():.1f}%"
        n_seeds = len(per_seed_means)
        name = f"{b} (n={n_seeds} seeds)" if b.startswith("RL") else b
        md.append(f"| {name} | " + " | ".join(cells) + f" | **{tail}** |")
        table_rows.append(rec)
    write_csv(out / f"eval_table{tag}.csv", table_rows)
    (out / f"eval_table{tag}.md").write_text(
        "Player win rate (mean±std over training seeds) / mean turns. Lower win rate = stronger boss.\n\n"
        + "\n".join(md) + "\n")

    eff, md = [], ["| Opponent | RL-on | RL-off | on − off | 95% CI (Welch t) |", "|---|---|---|---|---|"]
    for o in OPPONENTS + ["mean"]:
        if o == "mean":
            on = [np.mean([r["player_win"] for r in raw if r["boss"] == "RL-on" and r["seed"] == s])
                  for s in sorted({r["seed"] for r in raw if r["boss"] == "RL-on"})]
            off = [np.mean([r["player_win"] for r in raw if r["boss"] == "RL-off" and r["seed"] == s])
                   for s in sorted({r["seed"] for r in raw if r["boss"] == "RL-off"})]
        else:
            on = [r["player_win"] for r in by[("RL-on", o)]]
            off = [r["player_win"] for r in by[("RL-off", o)]]
        if len(on) < 2 or len(off) < 2:
            continue
        on, off = np.array(on) * 100, np.array(off) * 100
        d, lo, hi = welch_ci(on, off)
        eff.append(dict(opponent=o, on_mean=on.mean(), on_std=on.std(ddof=1), off_mean=off.mean(),
                        off_std=off.std(ddof=1), diff=d, ci_low=lo, ci_high=hi))
        md.append(f"| {o} | {on.mean():.1f}±{on.std(ddof=1):.1f} | {off.mean():.1f}±{off.std(ddof=1):.1f} "
                  f"| {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    if eff:
        write_csv(out / f"pm_effect{tag}.csv", eff)
        (out / f"pm_effect{tag}.md").write_text(
            "Player win rate in percentage points; negative = the player-model boss is stronger.\n\n"
            + "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
