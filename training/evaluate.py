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
    ap.add_argument("--exp2", action="store_true", help="Experiment 2 evaluation (see below)")
    ap.add_argument("--exp3", action="store_true", help="Experiment 3 evaluation (see below)")
    ap.add_argument("--exp4", action="store_true",
                    help="Experiment 4: as --exp3, ruleset 'durus', models/exp4_*")
    ap.add_argument("--workers", type=int, default=1, help="--exp2/--exp3: parallel bosses")
    args = ap.parse_args()
    if args.exp2:
        return main_exp2(args)
    if args.exp3:
        return main_exp3(args)
    if args.exp4:
        return main_exp3(args, prefix="exp4", ruleset="durus")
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



# ==== Experiment 2: non-stationary opponents ==========================================
#
#     python -m training.evaluate --exp2 --n 400 --workers 2
#
# Bosses: Greedy, Counter, models/exp2_<off|on|oracle>_s<seed>.zip (RL-off/on/oracle) and
# the Experiment 1 models models/pm_<on|off>_s<seed>.zip (v1-off/v1-on, for the regression
# check). Opponents: the 7 old ones, the 4 single-archetype random-team bots (reference
# distributions for the adaptation curve), the 16 switching/mixed TRAIN opponents and the
# 8 HELD-OUT ones. Writes results/exp2_*.csv|md; training.plots draws the figures.

from battle_engine.envs.boss_env import (HELD_OUT_PAIRS, TRAIN_PAIRS,  # noqa: E402
                                         heldout_opponents, train_opponents)

RANDOM_TEAM_SINGLES = ["supurucu_rastgele", "duvar_rastgele", "pivot_rastgele", "kontrol_rastgele"]
EXP2_SWITCH = [f"switch_{a}_{b}" for a, b in TRAIN_PAIRS]
EXP2_MIX = [f"mix_{a}_{b}" for a, b in TRAIN_PAIRS]
EXP2_HELDOUT = ([f"switch_{a}_{b}" for a, b in HELD_OUT_PAIRS]
                + [f"mix_{a}_{b}" for a, b in HELD_OUT_PAIRS])
EXP2_OPPONENTS = OPPONENTS + RANDOM_TEAM_SINGLES + EXP2_SWITCH + EXP2_MIX + EXP2_HELDOUT
GROUPS = ("old", "switching", "mixed", "held-out")
EXP2_LABELS = ("Greedy", "Counter", "v1-off", "v1-on", "RL-off", "RL-on", "RL-oracle")
ADAPT_REL = range(-4, 11)     # turns relative to the switch turn in the adaptation curve
ADAPT_MAX_TURN = 30


def group_of(name: str) -> str:
    """Opponent group used in Experiment 2 tables ('' for opponents outside the 4 groups)."""
    if name in OPPONENTS:
        return "old"
    if name in EXP2_HELDOUT:
        return "held-out"
    if name in EXP2_SWITCH:
        return "switching"
    if name in EXP2_MIX:
        return "mixed"
    if name in RANDOM_TEAM_SINGLES:
        return "single-random-team"
    return ""


def action_key(a) -> str:
    return "shell_change" if isinstance(a, ShellChange) else a.move_id


class TracingBoss:
    """Records the boss action of every turn (and passes the opponent to oracle bosses)."""

    def __init__(self, inner):
        self.inner = inner
        self.trace = []

    def set_opponent(self, player):
        if hasattr(self.inner, "set_opponent"):
            self.inner.set_opponent(player)

    def choose(self, battle, legal):
        a = self.inner.choose(battle, legal)
        self.trace.append((battle.turn, action_key(a)))
        return a


def play_traced(boss_policy, opponent, seed, data):
    """Like play(), but returns (winner, turns, [(turn, action)], switch_turn or None)."""
    rng = np.random.default_rng(seed)
    team = list(opponent.team or rng.choice(list(data.species), size=3, replace=False).tolist())
    player = opponent.make_policy()
    boss = TracingBoss(boss_policy)
    boss.set_opponent(player)
    b = Battle(team, seed=seed, data=data, boss_policy=boss,
               movesets=getattr(player, "movesets", None))
    while not b.over and b.turn < MAX_TURNS:
        b.begin_turn()
        b.play_turn(player.choose(b, b.player_legal_actions()))
        while b.awaiting_replacement and not b.over:
            opts = b.replacement_options()
            pick = player.replace(b, opts) if hasattr(player, "replace") \
                else opts[int(rng.integers(len(opts)))]
            b.replace(pick)
    return b.winner or "draw", b.turn, boss.trace, getattr(player, "switch_turn", None)


def _exp2_bosses(models_dir: Path):
    """(label, variant, seed, factory). Factories are picklable-free: built in the worker."""
    out = [("Greedy", "", "", ("greedy", None)), ("Counter", "", "", ("counter", None))]
    for p in sorted(models_dir.glob("pm_*_s*.zip")):
        m = re.match(r"pm_(on|off)_s(\d+)$", p.stem)
        if m:
            out.append((f"v1-{m.group(1)}", m.group(1), m.group(2), ("model", str(p))))
    for p in sorted(models_dir.glob("exp2_*_s*.zip")):
        m = re.match(r"exp2_(off|on|oracle)_s(\d+)$", p.stem)
        if m:
            out.append((f"RL-{m.group(1)}", m.group(1), m.group(2), ("model", str(p))))
    return out


def _make_boss(spec, variant):
    kind, path = spec
    if kind == "greedy":
        return GreedyBoss()
    if kind == "counter":
        return CounterBoss()
    return TrainedBoss(path, use_player_model=variant in ("on", "oracle"), use_oracle=variant == "oracle")


def _eval_one(job):
    """Worker: one boss against every Experiment 2 opponent."""
    label, variant, seed, spec, n, opponents = job
    import torch
    torch.set_num_threads(1)
    data = load_data()
    opps = {o.name: o for o in train_opponents() + heldout_opponents()}
    boss = _make_boss(spec, variant)
    raw, turn_rows = [], collections.Counter()
    for name in opponents:
        res, turns = collections.Counter(), []
        for i in range(n):
            w, t, trace, sw = play_traced(boss, opps[name], SEED_BASE + i, data)
            res[w] += 1
            turns.append(t)
            for turn, a in trace:
                if turn <= ADAPT_MAX_TURN:
                    rel = "" if sw is None else turn - sw
                    turn_rows[(name, turn, rel, a)] += 1
        raw.append(dict(boss=label, variant=variant, seed=seed, opponent=name, group=group_of(name),
                        n=n, player_win=res["player"] / n, boss_win=res["boss"] / n,
                        draw=res["draw"] / n, mean_turns=float(np.mean(turns))))
    turns_out = [dict(boss=label, variant=variant, seed=seed, opponent=o, turn=t, rel_turn=r,
                      action=a, count=c) for (o, t, r, a), c in sorted(turn_rows.items(), key=str)]
    print(f"{label:9s} seed={seed or '-':>2}  mean player win "
          f"{100 * np.mean([r['player_win'] for r in raw]):5.1f}%", flush=True)
    return raw, turns_out


def main_exp2(args):
    import multiprocessing as mp

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if not args.summarize_only:
        jobs = [(label, var, seed, spec, args.n, EXP2_OPPONENTS)
                for label, var, seed, spec in _exp2_bosses(ROOT / args.models)]
        if args.workers > 1:
            with mp.get_context("fork").Pool(args.workers) as pool:
                results = pool.map(_eval_one, jobs, chunksize=1)
        else:
            results = [_eval_one(j) for j in jobs]
        write_csv(out / "exp2_eval_raw.csv", [r for raw, _ in results for r in raw])
        write_csv(out / "exp2_turn_actions.csv", [r for _, t in results for r in t])
    import pandas as pd
    raw = pd.read_csv(out / "exp2_eval_raw.csv", dtype={"seed": str}, keep_default_na=False)
    turns = pd.read_csv(out / "exp2_turn_actions.csv", dtype={"seed": str, "rel_turn": str},
                        keep_default_na=False)
    summarize_exp2(raw, turns, out)


def _fmt(vals, turns):
    vals = np.asarray(vals, float) * 100
    if len(vals) > 1:
        return f"{vals.mean():.1f}±{vals.std(ddof=1):.1f}% / {np.mean(turns):.1f}"
    return f"{vals.mean():.1f}% / {np.mean(turns):.1f}"


def summarize_exp2(raw, turns, out):
    labels = [b for b in EXP2_LABELS if (raw.boss == b).any()]
    cols = [o for o in EXP2_OPPONENTS if (raw.opponent == o).any()]

    # ---- 1. full table: boss x opponent ------------------------------------------------
    table, md = [], []
    for part, names in (("old 7", OPPONENTS), ("single archetype, random team", RANDOM_TEAM_SINGLES),
                        ("switching (TRAIN)", EXP2_SWITCH), ("mixed p=0.7 (TRAIN)", EXP2_MIX),
                        ("HELD-OUT", EXP2_HELDOUT)):
        names = [o for o in names if o in cols]
        md += [f"\n**{part}**\n", "| Boss | " + " | ".join(names) + " | **mean** |",
               "|---|" + "---|" * (len(names) + 1)]
        for b in labels:
            cells = []
            for o in names:
                s = raw[(raw.boss == b) & (raw.opponent == o)]
                cells.append(_fmt(s.player_win, s.mean_turns))
                table.append(dict(boss=b, opponent=o, group=group_of(o), n_seeds=len(s),
                                  player_win_mean=100 * s.player_win.mean(),
                                  player_win_std=100 * s.player_win.std(ddof=1) if len(s) > 1 else 0.0,
                                  turns_mean=s.mean_turns.mean()))
            per_seed = raw[(raw.boss == b) & raw.opponent.isin(names)].groupby("seed").player_win.mean()
            md.append(f"| {b} | " + " | ".join(cells) + f" | **{_fmt(per_seed, [0])[:-6]}** |")
    write_csv(out / "exp2_eval_table.csv", table)
    (out / "exp2_eval_table.md").write_text(
        "Player win rate (mean±std over training seeds) / mean turns, 400 battles per cell. "
        "Lower = stronger boss.\n" + "\n".join(md) + "\n")

    # ---- 2. group means per seed, and the on/oracle effects ---------------------------
    gm = (raw[raw.group.isin(GROUPS)].groupby(["boss", "seed", "group"]).player_win.mean() * 100
          ).reset_index()
    write_csv(out / "exp2_group_means.csv", gm.to_dict("records"))
    eff, md = [], ["| Comparison | Group | A | B | A − B (pp) | 95% CI (Welch t) |",
                   "|---|---|---|---|---|---|"]
    comparisons = [("RL-on", "RL-off"), ("RL-oracle", "RL-off"), ("RL-oracle", "RL-on"),
                   ("RL-off", "v1-off"), ("RL-on", "v1-on")]
    for a_lab, b_lab in comparisons:
        for g in GROUPS + ("all",):
            sel = gm if g == "all" else gm[gm.group == g]
            if g == "all":
                sel = sel.groupby(["boss", "seed"]).player_win.mean().reset_index()
            a = sel[sel.boss == a_lab].player_win.to_numpy()
            b = sel[sel.boss == b_lab].player_win.to_numpy()
            if len(a) < 2 or len(b) < 2:
                continue
            d, lo, hi = welch_ci(a, b)
            eff.append(dict(a=a_lab, b=b_lab, group=g, a_mean=a.mean(), a_std=a.std(ddof=1),
                            b_mean=b.mean(), b_std=b.std(ddof=1), diff=d, ci_low=lo, ci_high=hi))
            md.append(f"| {a_lab} − {b_lab} | {g} | {a.mean():.1f}±{a.std(ddof=1):.1f} | "
                      f"{b.mean():.1f}±{b.std(ddof=1):.1f} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    write_csv(out / "exp2_effects.csv", eff)
    (out / "exp2_effects.md").write_text(
        "Player win rate (pp), group mean per training seed, then mean±std over seeds. "
        "Negative A − B = boss A is stronger. Groups: old = the 7 Experiment 1 opponents; "
        "switching / mixed = TRAIN switching/mixed bots; held-out = switching+mixed bots of "
        "the 4 held-out pairs. v1 = Experiment 1 models (default pool).\n\n" + "\n".join(md) + "\n")

    # ---- 3. adaptation speed after the switch ----------------------------------------
    adaptation(turns, out)


def _dist(counts: dict) -> dict:
    tot = sum(counts.values())
    return {k: v / tot for k, v in counts.items()} if tot else {}


def _tv(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def adaptation(turns, out, singles=RANDOM_TEAM_SINGLES, single_suffix="_rastgele",
               train_switch=EXP2_SWITCH, heldout=EXP2_HELDOUT, filename="exp2_adaptation.csv"):
    """Total variation distance between the boss's action distribution k turns after the
    opponent's switch (A -> B) and the distribution the same boss plays against B alone
    (the B random-team bot), matched on absolute turn: for every switching battle alive at
    turn t = switch + k, the reference adds the boss's turn-t distribution against B.
    The same against A shows how much there is to move. Pooled over all switching
    opponents of a set (TRAIN or HELD-OUT), per boss model."""
    t = turns.copy()
    t["turn"] = t["turn"].astype(int)
    ref = {}   # (boss, seed, archetype) -> {turn: {action: share}}
    for (b, s, o), g in t[t.opponent.isin(singles)].groupby(["boss", "seed", "opponent"]):
        arch = o.removesuffix(single_suffix)
        ref[(b, s, arch)] = {tt: _dist(dict(zip(gg.action, gg["count"]))) for tt, gg in g.groupby("turn")}
    rows = []
    sw = t[t.opponent.str.startswith("switch") & (t.rel_turn != "")].copy()
    sw["rel_turn"] = sw.rel_turn.astype(int)
    for (b, s), g in sw.groupby(["boss", "seed"]):
        for subset, names in (("train", train_switch), ("held-out", [o for o in heldout
                                                                     if o.startswith("switch")])):
            gs = g[g.opponent.isin(names)]
            for k in ADAPT_REL:
                gk = gs[gs.rel_turn == k]
                if gk.empty:
                    continue
                p = collections.Counter()
                qa, qb = collections.Counter(), collections.Counter()
                n_alive = 0
                for (o, tt), gg in gk.groupby(["opponent", "turn"]):
                    _, a_arch, b_arch = o.split("_")
                    n = int(gg["count"].sum())       # battles alive at this (opponent, turn)
                    n_alive += n
                    p.update(dict(zip(gg.action, gg["count"])))
                    for refd, q in ((ref.get((b, s, a_arch), {}), qa), (ref.get((b, s, b_arch), {}), qb)):
                        for act, share in refd.get(tt, {}).items():
                            q[act] += n * share
                rows.append(dict(boss=b, seed=s, subset=subset, rel_turn=k, n=n_alive,
                                 tv_to_B=_tv(_dist(p), _dist(qb)), tv_to_A=_tv(_dist(p), _dist(qa)),
                                 tv_A_B=_tv(_dist(qa), _dist(qb))))
    write_csv(out / filename, rows)



# ==== Experiment 3: distinguishable opponents (common moveset) =========================
#
#     python -m training.evaluate --exp3 --n 400 --workers 2
#
# Bosses: Greedy, Counter, models/exp3_<off|oracle>_s<seed>.zip (RL-off / RL-oracle; both
# with zeros for the player model). Opponents: the 7 old ones, the 4 single archetypes with
# the common moveset (reference for the adaptation curve), the 16 TRAIN3 switching/mixed
# bots and the 8 HELD-OUT3 ones. The regression check on the old 7 reuses the Experiment 2
# numbers in results/exp2_eval_raw.csv (same seeds and teams: SEED_BASE + i).

from battle_engine.envs.boss_env import heldout3_opponents, train3_opponents  # noqa: E402

COMMON_SINGLES = [f"{a}_ortak" for a in ("supurucu", "duvar", "pivot", "kontrol")]
EXP3_SWITCH = [f"switch3_{a}_{b}" for a, b in TRAIN_PAIRS]
EXP3_MIX = [f"mix3_{a}_{b}" for a, b in TRAIN_PAIRS]
EXP3_HELDOUT = ([f"switch3_{a}_{b}" for a, b in HELD_OUT_PAIRS]
                + [f"mix3_{a}_{b}" for a, b in HELD_OUT_PAIRS])
EXP3_OPPONENTS = OPPONENTS + COMMON_SINGLES + EXP3_SWITCH + EXP3_MIX + EXP3_HELDOUT
EXP3_GROUPS = ("old", "single", "switching", "mixed", "held-out")
EXP3_LABELS = ("Greedy", "Counter", "Heavy", "StanceOracle", "RL-off", "RL-oracle")


def group_of3(name: str) -> str:
    if name in OPPONENTS:
        return "old"
    if name in COMMON_SINGLES:
        return "single"
    if name in EXP3_HELDOUT:
        return "held-out"
    if name in EXP3_SWITCH:
        return "switching"
    if name in EXP3_MIX:
        return "mixed"
    return ""


def _exp3_bosses(models_dir: Path, prefix: str = "exp3"):
    out = [("Greedy", "", "", ("greedy", None)), ("Counter", "", "", ("counter", None))]
    if prefix == "exp4":   # scripted references for the stance rules (training/exp4_checks.py)
        out += [("Heavy", "", "", ("heavy", None)), ("StanceOracle", "", "", ("stance_oracle", None))]
    for p in sorted(models_dir.glob(f"{prefix}_*_s*.zip")):
        m = re.match(rf"{prefix}_(off|oracle)_s(\d+)$", p.stem)
        if m:
            out.append((f"RL-{m.group(1)}", m.group(1), m.group(2), ("model", str(p))))
    return out


def _make_boss3(spec, variant):
    kind, path = spec
    if kind == "greedy":
        return GreedyBoss()
    if kind == "counter":
        return CounterBoss()
    if kind in ("heavy", "stance_oracle"):
        from training.exp4_checks import BOSSES
        return BOSSES["Heavy" if kind == "heavy" else "Oracle"]()
    return TrainedBoss(path, use_player_model=False, use_oracle=variant == "oracle")


def _eval_one3(job):
    label, variant, seed, spec, n, opponents, ruleset = job
    import torch
    torch.set_num_threads(1)
    data = load_data(ruleset)
    opps = {o.name: o for o in train3_opponents() + heldout3_opponents()}
    model = _make_boss3(spec, variant) if spec[0] == "model" else None   # load a model once
    raw, turn_rows = [], collections.Counter()
    for name in opponents:
        res, turns = collections.Counter(), []
        for i in range(n):
            boss = model or _make_boss3(spec, variant)   # scripted bosses: fresh per battle
            w, t, trace, sw = play_traced(boss, opps[name], SEED_BASE + i, data)
            res[w] += 1
            turns.append(t)
            for turn, a in trace:
                if turn <= ADAPT_MAX_TURN:
                    rel = "" if sw is None else turn - sw
                    turn_rows[(name, turn, rel, a)] += 1
        raw.append(dict(boss=label, variant=variant, seed=seed, opponent=name, group=group_of3(name),
                        n=n, player_win=res["player"] / n, boss_win=res["boss"] / n,
                        draw=res["draw"] / n, mean_turns=float(np.mean(turns))))
    turns_out = [dict(boss=label, variant=variant, seed=seed, opponent=o, turn=t, rel_turn=r,
                      action=a, count=c) for (o, t, r, a), c in sorted(turn_rows.items(), key=str)]
    print(f"{label:9s} seed={seed or '-':>2}  mean player win "
          f"{100 * np.mean([r['player_win'] for r in raw]):5.1f}%", flush=True)
    return raw, turns_out


def main_exp3(args, prefix: str = "exp3", ruleset: str = "base"):
    import multiprocessing as mp

    out = ROOT / "results"
    if not args.summarize_only:
        jobs = [(label, var, seed, spec, args.n, EXP3_OPPONENTS, ruleset)
                for label, var, seed, spec in _exp3_bosses(ROOT / args.models, prefix)]
        if args.workers > 1:
            with mp.get_context("fork").Pool(args.workers) as pool:
                results = pool.map(_eval_one3, jobs, chunksize=1)
        else:
            results = [_eval_one3(j) for j in jobs]
        write_csv(out / f"{prefix}_eval_raw.csv", [r for raw, _ in results for r in raw])
        write_csv(out / f"{prefix}_turn_actions.csv", [r for _, t in results for r in t])
    import pandas as pd
    raw = pd.read_csv(out / f"{prefix}_eval_raw.csv", dtype={"seed": str}, keep_default_na=False)
    turns = pd.read_csv(out / f"{prefix}_turn_actions.csv", dtype={"seed": str, "rel_turn": str},
                        keep_default_na=False)
    summarize_exp3(raw, turns, out, prefix)


def summarize_exp3(raw, turns, out, prefix):
    import pandas as pd
    labels = [b for b in EXP3_LABELS if (raw.boss == b).any()]

    # ---- 1. full table -----------------------------------------------------------------
    table, md = [], []
    for part, names in (("old 7", OPPONENTS), ("single archetype, common moveset", COMMON_SINGLES),
                        ("switching (TRAIN3)", EXP3_SWITCH), ("mixed p=0.7 (TRAIN3)", EXP3_MIX),
                        ("HELD-OUT3", EXP3_HELDOUT)):
        md += [f"\n**{part}**\n", "| Boss | " + " | ".join(names) + " | **mean** |",
               "|---|" + "---|" * (len(names) + 1)]
        for b in labels:
            cells = []
            for o in names:
                s = raw[(raw.boss == b) & (raw.opponent == o)]
                cells.append(_fmt(s.player_win, s.mean_turns))
                table.append(dict(boss=b, opponent=o, group=group_of3(o), n_seeds=len(s),
                                  player_win_mean=100 * s.player_win.mean(),
                                  player_win_std=100 * s.player_win.std(ddof=1) if len(s) > 1 else 0.0,
                                  turns_mean=s.mean_turns.mean()))
            per_seed = raw[(raw.boss == b) & raw.opponent.isin(names)].groupby("seed").player_win.mean()
            md.append(f"| {b} | " + " | ".join(cells) + f" | **{_fmt(per_seed, [0])[:-6]}** |")
    write_csv(out / f"{prefix}_eval_table.csv", table)
    (out / f"{prefix}_eval_table.md").write_text(
        "Player win rate (mean±std over training seeds) / mean turns, 400 battles per cell. "
        "Lower = stronger boss.\n" + "\n".join(md) + "\n")

    # ---- 2. group means and oracle - off -------------------------------------------------
    gm = (raw[raw.group.isin(EXP3_GROUPS)].groupby(["boss", "seed", "group"]).player_win.mean() * 100
          ).reset_index()
    write_csv(out / f"{prefix}_group_means.csv", gm.to_dict("records"))
    eff, md = [], ["| Group | RL-oracle | RL-off | oracle − off (pp) | 95% CI (Welch t) |",
                   "|---|---|---|---|---|"]
    for g in EXP3_GROUPS + ("nonstationary", "all"):
        if g == "all":
            sel = gm.groupby(["boss", "seed"]).player_win.mean().reset_index()
        elif g == "nonstationary":
            sel = gm[gm.group.isin(("switching", "mixed", "held-out"))]
            sel = sel.groupby(["boss", "seed"]).player_win.mean().reset_index()
        else:
            sel = gm[gm.group == g]
        a = sel[sel.boss == "RL-oracle"].player_win.to_numpy()
        b = sel[sel.boss == "RL-off"].player_win.to_numpy()
        if len(a) < 2 or len(b) < 2:
            continue
        d, lo, hi = welch_ci(a, b)
        eff.append(dict(group=g, oracle_mean=a.mean(), oracle_std=a.std(ddof=1), off_mean=b.mean(),
                        off_std=b.std(ddof=1), diff=d, ci_low=lo, ci_high=hi))
        md.append(f"| {g} | {a.mean():.1f}±{a.std(ddof=1):.1f} | {b.mean():.1f}±{b.std(ddof=1):.1f} | "
                  f"{d:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    write_csv(out / f"{prefix}_effects.csv", eff)
    (out / f"{prefix}_effects.md").write_text(
        "Player win rate (pp), group mean per training seed, then mean±std over seeds. "
        "Negative = the oracle boss is stronger. nonstationary = switching + mixed + held-out "
        "(seed means over the 24 opponents).\n\n" + "\n".join(md) + "\n")

    # ---- 3. regression on the old 7 vs Experiment 1/2 models ------------------------------
    prev_path = out / "exp2_eval_raw.csv"
    if prev_path.exists() and prefix == "exp3":   # other rulesets are not comparable
        prev = pd.read_csv(prev_path, dtype={"seed": str}, keep_default_na=False)
        prev = prev[prev.opponent.isin(OPPONENTS) & prev.boss.isin(("v1-off", "v1-on", "RL-off", "RL-on",
                                                                     "RL-oracle"))].copy()
        prev["boss"] = prev.boss.map(lambda b: b if b.startswith("v1") else "exp2-" + b[3:])
        cur = raw[raw.opponent.isin(OPPONENTS) & raw.boss.str.startswith("RL")].copy()
        cur["boss"] = "exp3-" + cur.boss.str[3:]
        both = pd.concat([prev[cur.columns.intersection(prev.columns)], cur[cur.columns.intersection(prev.columns)]])
        rows, md = [], ["| Model | n | " + " | ".join(OPPONENTS) + " | mean |", "|---|---|" + "---|" * (len(OPPONENTS) + 1)]
        for b in ("v1-off", "v1-on", "exp2-off", "exp2-on", "exp2-oracle", "exp3-off", "exp3-oracle"):
            s = both[both.boss == b]
            if s.empty:
                continue
            cells = []
            for o in OPPONENTS:
                v = 100 * s[s.opponent == o].player_win
                cells.append(f"{v.mean():.1f}±{v.std(ddof=1):.1f}")
                rows.append(dict(model=b, opponent=o, mean=v.mean(), std=v.std(ddof=1), n=len(v)))
            ps = 100 * s.groupby("seed").player_win.mean()
            rows.append(dict(model=b, opponent="mean", mean=ps.mean(), std=ps.std(ddof=1), n=len(ps)))
            md.append(f"| {b} | {len(ps)} | " + " | ".join(cells) + f" | **{ps.mean():.1f}±{ps.std(ddof=1):.1f}** |")
        sup = lambda b: (both[(both.boss == b) & (both.opponent == "supurucu")].player_win >= 0.7).sum()
        md += ["", "Models losing ≥ 70% to the own-team Sweeper: " + ", ".join(
            f"{b} {sup(b)}/{both[both.boss == b].seed.nunique()}"
            for b in ("v1-off", "v1-on", "exp2-off", "exp2-on", "exp2-oracle", "exp3-off", "exp3-oracle")
            if (both.boss == b).any())]
        write_csv(out / f"{prefix}_regression.csv", rows)
        (out / f"{prefix}_regression.md").write_text(
            "Player win rate (%) on the 7 Experiment 1 opponents, mean±std over training seeds, "
            "400 battles per cell, same seeds/teams in every row.\n\n" + "\n".join(md) + "\n")

    # ---- 4. does the boss play differently against each archetype? -----------------------
    # Pairwise TV between the boss's action distributions against the 4 single archetypes
    # (all turns pooled), plus each boss's top actions against each.
    import itertools
    rows = []
    ts = turns[turns.opponent.isin(COMMON_SINGLES)]
    for (b, sd), g in ts.groupby(["boss", "seed"]):
        d = {o: gg.groupby("action")["count"].sum() / gg["count"].sum() for o, gg in g.groupby("opponent")}
        rec = dict(boss=b, seed=sd)
        for x, y in itertools.combinations(COMMON_SINGLES, 2):
            rec[f"{x[:-6]}-{y[:-6]}"] = 0.5 * d[x].sub(d[y], fill_value=0).abs().sum()
        for o in COMMON_SINGLES:
            rec[f"top_vs_{o[:-6]}"] = " ".join(f"{k}:{v:.2f}" for k, v in d[o].nlargest(3).items())
        rows.append(rec)
    write_csv(out / f"{prefix}_boss_archetype_tv.csv", rows)

    # ---- 5. adaptation speed --------------------------------------------------------------
    adaptation(turns, out, singles=COMMON_SINGLES, single_suffix="_ortak", train_switch=EXP3_SWITCH,
               heldout=EXP3_HELDOUT, filename=f"{prefix}_adaptation.csv")


if __name__ == "__main__":
    main()
