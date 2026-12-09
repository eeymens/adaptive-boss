# adaptive-boss

A Pokémon-style, turn-based boss fight where the boss **learns how you play**: it builds a model of your habits during the fight and adapts its tactics, and it remembers you between runs.

This repo is step 1: a headless, deterministic **battle engine** in pure Python. Reinforcement-learning training runs on top of it, because a turn-based simulator plays thousands of battles per second. A Godot 4 front-end comes last.

> In-game text is in Turkish (the game is made in Turkey). Code and docs are in English.

## What's in the engine

- **15 types** with a full effectiveness chart (×2 / ×0.5 / ×0). Every type has at least one weakness, and there are 6 immunities.
- **15 playable characters**, one per type. Each has a stat budget of 360 (390 for the Dragon), a passive ability and 4 signature moves.
- **Simultaneous turns** as in Pokémon: switching resolves first, then move priority (+2 protect, +1 quick, 0, −1 heavy), then speed.
- **Shared energy** instead of PP: start at 4, max 10, +2 per turn. Heavy moves cost 4.
- **Status effects**: burn, escalating poison, stun, freeze, confusion and fear. There are also **marks** (Wet, Root, Shadow) that trigger **type reactions**, such as Wet + Lightning = Electroshock (×1.5 and a stun chance).
- **The boss, "Yankı"** (Echo):
  - It telegraphs the *category* of its next move before you choose. The move's type stays hidden unless you field Medyum.
  - It has 3 HP-based phases.
  - From phase 2 it can **shell-change into any of the 15 types**. A shell change costs its turn and 3 energy, has a 3-turn cooldown and is telegraphed.
  - Its status resistance stacks every time a status is applied to it.
- **Deterministic**: the same seed always produces the same battle.

The full design doc (mechanics, archetypes, AI plan) is kept separately. The data lives in `battle_engine/data/*.json`, so balance changes don't touch code.

## Quick start

```bash
pip install pytest          # the engine itself has no dependencies
python -m pytest            # 37 tests
python -m battle_engine.balance --n 400                            # archetype × boss matrix
python -m battle_engine.cli --team kor dalga filiz --boss greedy   # play in the terminal
python -m battle_engine.sim --n 1000 --player greedy --boss greedy # batch simulation
```

## Balance v1

Five **archetype bots** (`battle_engine/bots.py`) each play one strategy from the design doc with their own team. They face three bosses:

- **random**: uniform over legal actions.
- **greedy**: maximum expected damage, and shell-changes when the matchup is bad. It does not adapt.
- **counter**: a hand-written *adaptive* baseline. It counts the player's recent protects, switches and heals and plays the matching counter: Delici Vuruş against protect spam, İyileşme Engeli against healing, spikes, a team-aware shell and predict-hits against switching, and Arınma Dalgası/Temizleme against set-up and debuffs. The RL boss will have to beat it.

The balance target is that every strategy is viable against a boss that does not adapt, while fixed strategies lose more often to a boss that does. That gap is the point of the game.

`python -m battle_engine.balance --n 400` (player win % / avg turns):

| Archetype (team) | vs greedy | vs counter |
|---|---|---|
| Sweeper (Kor, Pençe, Kadim) | 89.8% / 7.3 | 37.5% / 11.3 |
| Wall (Filiz, Akrep, Çelik) | 90.2% / 22.8 | 68.5% / 30.4 |
| Pivot (Esinti, Çelik, Dalga) | 100.0% / 10.3 | **0.0%** / 10.9 |
| Combo (Dalga, Volt, Ayaz) | **21.5%** / 10.6 | 35.5% / 9.8 |
| Control (Medyum, Şafak, Gece) | 76.8% / 14.7 | 51.2% / 15.2 |
| **Mean** | **75.6%** | **38.6%** |

Changes made to reach this point:

- **Boss:** HP 650→600, ATK 100→65→70, DEF 95→80.
- **Çelik:** HP 105, ATK 90, DEF 115, SPD 50 (was 100/85/130/45). It was in every team that won 100% of its fights.
- **Burn, poison and thorns on the boss:** these scale with max HP, so the boss takes them at ×0.5.
- **Boss status resistance:** grows 15% per application, capped at 60%.
- **Tahmin Vuruşu:** now typeless, power 55. At 70 power the greedy boss picked it every turn and punished switches by accident.
- **Delici Vuruş:** now typeless, and 60% of its damage goes through protect instead of 100%. Full pierce made Wall win either 0% or 100% of its fights, depending on energy.
- **Temizleme:** costs 3 energy and also clears stat drops.
- **Reactions:** Elektroşok and Orman Yangını ×2 (from ×1.5 and ×1.75). Wet lasts 4 turns on the boss.
- **Spikes:** 8% per switch-in, 4 turns.

Known open problems, left for the next steps on purpose:

- **Pivot vs an adaptive boss is 0%.** The boss can become any of the 15 types and picks the one that threatens the whole team, and 3 heroes cannot cover 15 types. This is a design question: one fix is to telegraph the new type one turn early, another is a pivot-specific passive.
- **Combo vs greedy is weak.** The greedy boss shells to a type that resists both water and the payoff types. A better combo bot (switching payoff type) or the RL boss will tell whether this is real.

## Roadmap

1. ✅ Battle engine, data, tests, CLI, batch simulator
2. ✅ 5 archetype bots + scripted adaptive boss; balance pass v1
3. Gymnasium environment
4. In-fight player model (n-gram + archetype scores)
5. Boss policy with MaskablePPO, with vs. without the player-model input (ablation)
6. Archetype × boss win-rate matrix for the trained boss
7. Godot 4 front-end, policy exported to ONNX

## Layout

```
battle_engine/
  data/        types, characters, moves, boss (JSON)
  data.py      loads JSON into typed objects
  models.py    Combatant state + action types
  engine.py    Battle: turn resolution, damage, statuses, reactions, passives, shell change
  policies.py  random / greedy / counter (scripted adaptive) bosses, same interface the RL boss will use
  bots.py      5 archetype player bots
  balance.py   archetype × boss win-rate matrix
  sim.py       batch simulation
  cli.py       play in the terminal
tests/
```
