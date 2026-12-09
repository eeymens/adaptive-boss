"""Figures for the README.

    python -m training.plots

results/learning_curves.png   boss win rate during training (mean over training opponents)
results/pm_on_off.png         player win rate per opponent, RL-on vs RL-off (+ scripted bosses)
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


if __name__ == "__main__":
    learning_curves()
    if (RES / "eval_raw.csv").exists():
        on_off_bars()
