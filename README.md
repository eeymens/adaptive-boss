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
python -m pytest            # 35 tests
python -m battle_engine.cli --team kor dalga filiz --boss greedy   # play in the terminal
python -m battle_engine.sim --n 1000 --player greedy --boss greedy # batch simulation
```

## Baseline balance (scripted bots, 1000 battles each, team Kor/Dalga/Filiz)

| Player bot | Boss bot | Player win % | Avg turns |
|---|---|---|---|
| random | random | 22.8 | 28.2 |
| random | greedy | 0.2 | 9.7 |
| greedy | random | 71.5 | 14.3 |
| greedy | greedy | 0.0 | 8.6 |

A greedy boss (max damage + resisting shell changes) crushes a greedy player. Part of that is intended, because a damage-only player is exactly what an adaptive boss should punish. The numbers still say the boss's raw stats are too high. They will be tuned against archetype bots (sweeper, wall, pivot, combo, control) in step 2.

## Roadmap

1. ✅ Battle engine, data, tests, CLI, batch simulator
2. Gymnasium environment + 5 archetype bots; balance pass
3. In-fight player model (n-gram + archetype scores)
4. Boss policy with MaskablePPO, with vs. without the player-model input (ablation)
5. Archetype × boss win-rate matrix
6. Godot 4 front-end, policy exported to ONNX

## Layout

```
battle_engine/
  data/        types, characters, moves, boss (JSON)
  data.py      loads JSON into typed objects
  models.py    Combatant state + action types
  engine.py    Battle: turn resolution, damage, statuses, reactions, passives, shell change
  policies.py  random / greedy / scripted bots (same interface the RL boss will use)
  sim.py       batch simulation
  cli.py       play in the terminal
tests/
```
