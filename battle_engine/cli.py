"""Play against the boss in the terminal.

    python -m battle_engine.cli --team kor dalga filiz --seed 7 --boss greedy
"""
from __future__ import annotations

import argparse

from .engine import STATUS_NAMES, Battle
from .models import Recharge, ShellChange, Switch, UseMove
from .policies import GreedyBoss, RandomPolicy

INTENT_TEXT = {
    "saldiri": "⚔  saldırmaya hazırlanıyor",
    "agir": "💥 AĞIR bir saldırı için güç topluyor",
    "kontrol": "🌀 bir şeyler planlıyor (kontrol)",
    "destek": "✨ kendine odaklanıyor (destek)",
    "savunma": "🛡  savunmaya geçiyor",
    "kabuk": "🥚 Kabuk çatlıyor…",
}


def bar(c, width=20):
    filled = round(width * c.hp_ratio)
    return "█" * filled + "·" * (width - filled)


def describe(c, data):
    extras = []
    if c.status:
        extras.append(STATUS_NAMES[c.status])
    extras += [f"{m}({t})" for m, t in c.marks.items()]
    extras += [f"{s.upper()}{v:+d}" for s, v in c.stages.items() if v]
    tag = f" [{', '.join(extras)}]" if extras else ""
    return f"{c.name:8s} {data.type_names[c.type]:9s} {bar(c)} {c.hp:3d}/{c.max_hp}{tag}"


def label(battle, action):
    data = battle.data
    if isinstance(action, UseMove):
        m = data.moves[action.move_id]
        t = data.type_names.get(m.type, "-")
        eff = ""
        if m.power > 0 and m.type != "none":
            x = data.type_multiplier(m.type, battle.boss.type)
            eff = {0: " (etkisiz!)", 0.5: " (zayıf)", 2: " (SÜPER)"}.get(x, "")
        power = f"güç {m.power}" if m.power else m.category
        return f"{m.name} — {t}, {power}, {m.energy} EN{eff}"
    if isinstance(action, Switch):
        h = battle.team[action.index]
        return f"Değiştir → {h.name} ({data.type_names[h.type]}, {h.hp}/{h.max_hp})"
    if isinstance(action, Recharge):
        return "Toparlan (zorunlu)"
    return str(action)


def ask(options, prompt="> "):
    while True:
        raw = input(prompt).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print(f"1-{len(options)} arası bir sayı gir.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--team", nargs="+", default=["kor", "dalga", "filiz"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--boss", choices=["random", "greedy"], default="greedy")
    args = ap.parse_args()

    policy = GreedyBoss() if args.boss == "greedy" else RandomPolicy()
    b = Battle(args.team, seed=args.seed, boss_policy=policy)
    data = b.data

    while not b.over:
        if b.awaiting_replacement:
            print("\nKarakterin bayıldı. Kimi gönderiyorsun?")
            opts = b.replacement_options()
            for i, idx in enumerate(opts, 1):
                print(f"  {i}. {describe(b.team[idx], data)}")
            for line in b.replace(ask(opts)):
                print("  " + line)
            continue

        intent = b.begin_turn()
        print(f"\n────────── Tur {b.turn} · Faz {b.phase} ──────────")
        print("BOSS  " + describe(b.boss, data) + f"  EN {b.boss_energy}")
        print("SEN   " + describe(b.active_hero, data) + f"  EN {b.player_energy}")
        bench = [h for i, h in enumerate(b.team) if i != b.active]
        print("Yedek " + " | ".join(f"{h.name} {h.hp}/{h.max_hp}" for h in bench))
        if intent.category == "kabuk" and intent.move_type:
            reveal = f" Yeni tür: {data.type_names[intent.move_type]}!"
        else:
            reveal = f" [{data.type_names[intent.move_type]}]" if intent.move_type else ""
        print(f"\n{b.boss.name} {INTENT_TEXT.get(intent.category, intent.category)}{reveal}")

        legal = b.player_legal_actions()
        for i, a in enumerate(legal, 1):
            print(f"  {i}. {label(b, a)}")
        for line in b.play_turn(ask(legal)):
            print("  " + line)

    print("\n" + ("🏆 KAZANDIN!" if b.winner == "player" else "💀 Boss kazandı.")
          + f" ({b.turn} tur)")


if __name__ == "__main__":
    main()
