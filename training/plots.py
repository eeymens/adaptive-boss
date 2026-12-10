"""Figures for the README.

    python -m training.plots

results/learning_curves.png   boss win rate during training (mean over training opponents)
results/pm_on_off.png         player win rate per opponent, RL-on vs RL-off (+ scripted bosses)

Experiment 2 (when results/exp2_* exist):
results/exp2_learning_curves.png   boss win rate during training, TRAIN vs HELD-OUT, off/on/oracle
results/exp2_groups.png            player win rate per opponent group, off/on/oracle (+ v1, scripted)
results/exp2_adaptation.png        TV distance to the "against B" distribution after the switch

Experiment 3 (when results/exp3_* exist):
results/exp3_learning_curves.png   boss win rate during training, TRAIN3 vs HELD-OUT3, off/oracle
results/exp3_groups.png            player win rate per opponent group, off/oracle (+ scripted)
results/exp3_adaptation.png        TV distance to the "against B" distribution after the switch
Experiment 4 (stance rules): the same three figures as results/exp4_*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from training.evaluate import OPPONENTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1-2 (validated palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"on": BLUE, "off": ORANGE}
LABELS = {"on": "RL, player model on", "off": "RL, player model off"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def learning_curves():
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for pm in ("on", "off"):
        curves = []
        for f in sorted((RES / "curves").glob(f"pm_{pm}_s*.csv")):
            d = pd.read_csv(f).groupby("step")["boss_win"].mean() * 100
            curves.append(d)
            ax.plot(d.index / 1e3, d.values, color=COLORS[pm], linewidth=1, alpha=0.35)
        if not curves:
            continue
        m = pd.concat(curves, axis=1).mean(axis=1)
        ax.plot(m.index / 1e3, m.values, color=COLORS[pm], linewidth=2,
                label=f"{LABELS[pm]} (mean of {len(curves)} seeds)")
    ax.set_xlabel("training steps (thousands)", color=TEXT2)
    ax.set_ylabel("boss win rate, % (mean over 11 opponents)", color=TEXT2)
    ax.set_ylim(0, 100)
    ax.set_title("Learning curves (thin lines: individual seeds)", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(RES / "learning_curves.png")
    plt.close(fig)


def on_off_bars():
    raw = pd.read_csv(RES / "eval_raw.csv")
    raw["player_win"] *= 100
    x = np.arange(len(OPPONENTS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.0), dpi=150)
    for k, pm in enumerate(("on", "off")):
        g = raw[raw.boss == f"RL-{pm}"].groupby("opponent")["player_win"]
        mean, std = g.mean().reindex(OPPONENTS), g.std().reindex(OPPONENTS)
        pos = x + (k - 0.5) * (w + 0.02)
        ax.bar(pos, mean, width=w, color=COLORS[pm], label=f"{LABELS[pm]} (mean ± std, 3 seeds)")
        ax.errorbar(pos, mean, yerr=std, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for px, v in zip(pos, mean):
            if v < 0.5:  # a zero-height bar is invisible; say it
                ax.text(px, 1, "0%", ha="center", va="bottom", fontsize=8, color=TEXT2)
    for boss, marker in (("Greedy", "_"), ("Counter", "x")):
        s = raw[raw.boss == boss].set_index("opponent")["player_win"].reindex(OPPONENTS)
        ax.scatter(x, s, marker=marker, s=120 if marker == "_" else 40, color=TEXT, linewidths=2,
                   zorder=5, label=f"{boss}Boss (scripted)")
    ax.set_xticks(x, OPPONENTS, rotation=15)
    ax.set_ylabel("player win rate, % (lower = stronger boss)", color=TEXT2)
    ax.set_ylim(0, 105)
    ax.set_title("Player model on vs off, 400 battles per cell", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(RES / "pm_on_off.png")
    plt.close(fig)


# ---- Experiment 2 --------------------------------------------------------------------
AQUA = "#14a37f"   # categorical slot 3
EXP2_COLORS = {"off": ORANGE, "on": BLUE, "oracle": AQUA}
EXP2_NAMES = {"off": "RL-off", "on": "RL-on (player model v0)", "oracle": "RL-oracle (true strategy)"}


def exp2_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=150, sharey=True)
    for ax, (title, groups) in zip(axes, (("TRAIN pool (all 28 opponents)", None),
                                          ("HELD-OUT pairs (8 opponents)", ["held-out"]))):
        for v in ("off", "on", "oracle"):
            curves = []
            for f in sorted((RES / "curves").glob(f"exp2_{v}_s*.csv")):
                d = pd.read_csv(f)
                d = d[d.group != "held-out"] if groups is None else d[d.group.isin(groups)]
                c = d.groupby("step")["boss_win"].mean() * 100
                curves.append(c)
                ax.plot(c.index / 1e3, c.values, color=EXP2_COLORS[v], linewidth=1, alpha=0.3)
            if curves:
                m = pd.concat(curves, axis=1).mean(axis=1)
                ax.plot(m.index / 1e3, m.values, color=EXP2_COLORS[v], linewidth=2,
                        label=f"{EXP2_NAMES[v]}, mean of {len(curves)}")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("training steps (thousands)", color=TEXT2)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("boss win rate, %", color=TEXT2)
    axes[1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    fig.suptitle("Experiment 2 learning curves (thin lines: seeds; 50 battles per opponent per eval)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "exp2_learning_curves.png")
    plt.close(fig)


def exp2_groups():
    gm = pd.read_csv(RES / "exp2_group_means.csv", dtype={"seed": str})
    groups = ["old", "switching", "mixed", "held-out"]
    rl = [("RL-off", ORANGE), ("RL-on", BLUE), ("RL-oracle", AQUA)]
    x = np.arange(len(groups))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    for k, (b, col) in enumerate(rl):
        g = gm[gm.boss == b].groupby("group").player_win
        mean, std = g.mean().reindex(groups), g.std().reindex(groups)
        pos = x + (k - 1) * (w + 0.02)
        ax.bar(pos, mean, width=w, color=col, label=f"{b} (mean ± std, 3 seeds)")
        ax.errorbar(pos, mean, yerr=std, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for px, v in zip(pos, mean):
            ax.text(px, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
    for b, marker in (("Greedy", "_"), ("Counter", "x"), ("v1-off", "^")):
        s = gm[gm.boss == b].groupby("group").player_win.mean().reindex(groups)
        if s.notna().any():
            ax.scatter(x, s, marker=marker, s=120 if marker == "_" else 36, color=TEXT, linewidths=2,
                       zorder=5, label={"v1-off": "Exp. 1 model, PM off (mean)"}.get(b, f"{b}Boss"))
    ax.set_xticks(x, ["old 7", "switching (train)", "mixed (train)", "held-out pairs"])
    ax.set_ylabel("player win rate, % (lower = stronger boss)", color=TEXT2)
    ax.set_ylim(0, 100)
    ax.set_title("Player model off / on / oracle per opponent group, 400 battles per opponent",
                 color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(RES / "exp2_groups.png")
    plt.close(fig)


def exp2_adaptation():
    a = pd.read_csv(RES / "exp2_adaptation.csv", dtype={"seed": str})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150, sharey=True)
    for ax, subset in zip(axes, ("train", "held-out")):
        d = a[a.subset == subset]
        for b, col in (("RL-off", ORANGE), ("RL-on", BLUE), ("RL-oracle", AQUA)):
            g = d[d.boss == b].groupby("rel_turn")
            for metric, ls in (("tv_to_B", "-"), ("tv_to_A", ":")):
                m = g[metric].mean()
                ax.plot(m.index, m.values, color=col, linestyle=ls, linewidth=1.8 if ls == "-" else 1.2,
                        label=f"{b}, to B" if ls == "-" else f"{b}, to A")
        ref = d[d.boss == "RL-off"].groupby("rel_turn").tv_A_B.mean()
        ax.plot(ref.index, ref.values, color=TEXT2, linewidth=1, linestyle="--", label="A vs B reference (RL-off)")
        ax.axvline(0, color=GRID, linewidth=1)
        ax.set_title(f"Switching opponents, {subset} pairs", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("turns since the opponent switched (0 = first turn as B)", color=TEXT2)
        _style(ax)
    axes[0].set_ylabel("total variation distance of boss actions", color=TEXT2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, labelcolor=TEXT, loc="lower center", ncol=4)
    fig.suptitle("Adaptation after a strategy switch (lower solid = closer to how the boss plays B)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(RES / "exp2_adaptation.png")
    plt.close(fig)



# ---- Experiment 3 --------------------------------------------------------------------
EXP3 = (("off", "RL-off", ORANGE), ("oracle", "RL-oracle (true strategy)", AQUA))


def exp3_learning_curves(prefix="exp3"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=150, sharey=True)
    for ax, (title, held) in zip(axes, (("TRAIN3 pool (all training opponents)", False),
                                        ("HELD-OUT3 pairs (8 opponents)", True))):
        for v, name, col in EXP3:
            curves = []
            for f in sorted((RES / "curves").glob(f"{prefix}_{v}_s*.csv")):
                d = pd.read_csv(f, keep_default_na=False)
                d = d[d.group == "held-out"] if held else d[d.group != "held-out"]
                c = d.groupby("step")["boss_win"].mean() * 100
                curves.append(c)
                ax.plot(c.index / 1e3, c.values, color=col, linewidth=1, alpha=0.3)
            if curves:
                m = pd.concat(curves, axis=1).mean(axis=1)
                ax.plot(m.index / 1e3, m.values, color=col, linewidth=2, label=f"{name}, mean of {len(curves)}")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("training steps (thousands)", color=TEXT2)
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("boss win rate, %", color=TEXT2)
    axes[1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    fig.suptitle(f"Experiment {prefix[-1]} learning curves (thin lines: seeds; 50 battles per opponent per eval)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / f"{prefix}_learning_curves.png")
    plt.close(fig)


def exp3_groups(prefix="exp3"):
    gm = pd.read_csv(RES / f"{prefix}_group_means.csv", dtype={"seed": str})
    groups = ["old", "single", "switching", "mixed", "held-out"]
    x = np.arange(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    for k, (v, name, col) in enumerate(EXP3):
        g = gm[gm.boss == f"RL-{v}"].groupby("group").player_win
        mean, std = g.mean().reindex(groups), g.std().reindex(groups)
        n = gm[gm.boss == f"RL-{v}"].seed.nunique()
        pos = x + (k - 0.5) * (w + 0.02)
        ax.bar(pos, mean, width=w, color=col, label=f"{name} (mean ± std, {n} seeds)")
        ax.errorbar(pos, mean, yerr=std, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for px, val in zip(pos, mean):   # inside the bar foot, clear of the error bars
            ax.text(px, 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="white",
                    fontweight="bold")
    refs = (("Greedy", "_"), ("Counter", "x")) if prefix == "exp3" else \
        (("Greedy", "_"), ("Heavy", "x"), ("StanceOracle", "^"))
    for b, marker in refs:
        s = gm[gm.boss == b].groupby("group").player_win.mean().reindex(groups)
        name = {"StanceOracle": "scripted oracle (right stance from turn 1)",
                "Heavy": "Heavy (scripted, no stances)"}.get(b, f"{b}Boss")
        ax.scatter(x, s, marker=marker, s=120 if marker == "_" else 36, color=TEXT, linewidths=2,
                   zorder=5, label=name)
    ax.set_xticks(x, ["old 7", "single archetype", "switching (train)", "mixed (train)", "held-out pairs"])
    ax.set_ylabel("player win rate, % (lower = stronger boss)", color=TEXT2)
    ax.set_ylim(0, 100)
    ax.set_title(f"Experiment {prefix[-1]}: player win rate per opponent group, 400 battles per opponent",
                 color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(RES / f"{prefix}_groups.png")
    plt.close(fig)


def exp3_adaptation(prefix="exp3"):
    a = pd.read_csv(RES / f"{prefix}_adaptation.csv", dtype={"seed": str})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=150, sharey=True)
    for ax, subset in zip(axes, ("train", "held-out")):
        d = a[a.subset == subset]
        for v, name, col in EXP3:
            g = d[d.boss == f"RL-{v}"].groupby("rel_turn")
            for metric, ls in (("tv_to_B", "-"), ("tv_to_A", ":")):
                m = g[metric].mean()
                ax.plot(m.index, m.values, color=col, linestyle=ls, linewidth=1.8 if ls == "-" else 1.2,
                        label=f"RL-{v}, to B" if ls == "-" else f"RL-{v}, to A")
            ref = g.tv_A_B.mean()
            ax.plot(ref.index, ref.values, color=col, linewidth=1, linestyle="--",
                    label=f"A vs B reference (RL-{v})")
        ax.axvline(0, color=GRID, linewidth=1)
        ax.set_title(f"Switching opponents, {subset} pairs", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("turns since the opponent switched (0 = first turn as B)", color=TEXT2)
        _style(ax)
    axes[0].set_ylabel("total variation distance of boss actions", color=TEXT2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, labelcolor=TEXT, loc="lower center", ncol=3)
    fig.suptitle(f"Experiment {prefix[-1]}: adaptation after a strategy switch (mean over seeds)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(RES / f"{prefix}_adaptation.png")
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    if (RES / "eval_raw.csv").exists():
        on_off_bars()
    if any((RES / "curves").glob("exp2_*_s*.csv")):
        exp2_learning_curves()
    if (RES / "exp2_group_means.csv").exists():
        exp2_groups()
    if (RES / "exp2_adaptation.csv").exists():
        exp2_adaptation()
    if any((RES / "curves").glob("exp3_*_s*.csv")):
        exp3_learning_curves()
    if (RES / "exp3_group_means.csv").exists():
        exp3_groups()
    if (RES / "exp3_adaptation.csv").exists():
        exp3_adaptation()
    if any((RES / "curves").glob("exp4_*_s*.csv")):
        exp3_learning_curves("exp4")
    if (RES / "exp4_group_means.csv").exists():
        exp3_groups("exp4")
    if (RES / "exp4_adaptation.csv").exists():
        exp3_adaptation("exp4")
