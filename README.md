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
pip install -r requirements.txt   # gymnasium + numpy (the engine alone needs nothing)
python -m pytest            # 48 tests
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
| Sweeper (Kor, Pençe, Kadim) | 98.8% / 5.5 | 51.0% / 17.8 |
| Wall (Filiz, Akrep, Çelik) | 73.5% / 24.1 | 62.3% / 28.4 |
| Pivot (Esinti, Çelik, Dalga) | 16.2% / 11.0 | 48.5% / 11.9 |
| Combo (Dalga, Volt, Ayaz) | 32.0% / 7.8 | 32.0% / 7.8 |
| Control (Medyum, Şafak, Gece) | 96.5% / 17.4 | 79.5% / 25.5 |
| **Mean** | **63.4%** | **54.6%** |

Hand-balancing against scripted bots tops out here. Results swing a lot with team and seed, because the bots are deterministic. The next real measurement is the trained boss against these bots.

Changes made to reach this point:

- **Boss:** HP 650→500, ATK 100→55, DEF 95→75. It **picks its starting type after seeing your team**, choosing the type that threatens the team most. With a fixed Psychic start, a single Dark hero (immune to it) carried the whole fight. Shell changes still unlock in phase 2.
- **Shell change announces the new type** in the telegraph before you choose (design decision for pivot play).
- **Çelik:** HP 105, ATK 90, DEF 115, SPD 50 (was 100/85/130/45). It was in every team that won 100% of its fights.
- **Burn, poison and thorns on the boss:** these scale with max HP, so the boss takes them at ×0.5.
- **Boss status resistance:** grows 15% per application, capped at 60%.
- **Tahmin Vuruşu:** typeless, power 55. At 70 power the greedy boss picked it every turn and punished switches by accident.
- **Delici Vuruş:** typeless, and 60% of its damage goes through protect. Full pierce made Wall win either 0% or 100% of its fights.
- **Temizleme:** costs 3 energy and also clears stat drops.
- **Reactions:** Elektroşok and Orman Yangını ×2. Wet lasts 4 turns on the boss.
- **Asit:** power 50, and its DEF drop is now a 30% chance. Stacking DEF −3 won fights on its own.
- **Kör Edici Parlama:** costs 3 energy.
- **Spikes:** 8% per switch-in, 4 turns.

Known open problems:

- **Control is the strongest fixed strategy.** It wins 80% even against the adaptive script, because confusion self-hits and ATK drops trade well against a boss that cleans only every few turns.
- **Combo and Pivot are the weakest against greedy.** Greedy's start type and shells happen to resist their main attacks.

## Gymnasium environment

`battle_engine/envs/boss_env.py`: **the agent is the boss.** One step is one battle turn.

- **Action:** `Discrete(23)`, the 8 boss moves plus a shell change into each of the 15 types. Use `env.action_masks()` (the MaskablePPO / sb3-contrib convention), which is also returned as `info["action_mask"]`. An illegal action costs −0.1 and is replaced by a legal one.
- **Observation:** `Box(145,)` in [−1, 1]. It contains:
  - boss state, including type, stages, status, marks, phase, cooldown and resistances
  - the active hero, as species and type one-hots plus its state
  - the bench
  - globals
  - **player-model features** (`battle_engine/player_model.py`): decayed rates of protect-when-attacked, switch, heal, set-up, control, heavy, reaction set-up and switch-on-shell, plus the last action category. Pass `use_player_model=False` to zero them; this is the ablation.
- **Reward:** ±1 for a win or loss, plus 0.5 × the per-turn HP swing (team HP fraction removed minus boss HP fraction lost). A small per-turn penalty applies after turn 25, and −0.5 if the fight is cut off at 100 turns.
- **Opponents:** the 5 archetype bots with their teams, the same bots with random teams, a greedy player and a random player, sampled by weight. Pin one with `reset(options={"opponent": name})`.
- **Speed:** ~9,000 steps/s on one CPU core. A masked-random boss wins ~0.6% of fights, which is the floor the trained boss starts from.

```python
import gymnasium as gym
import battle_engine.envs  # registers AdaptiveBoss-v0
env = gym.make("AdaptiveBoss-v0")
```

## Roadmap

1. ✅ Battle engine, data, tests, CLI, batch simulator
2. ✅ 5 archetype bots + scripted adaptive boss; balance pass v1
3. ✅ Gymnasium environment (boss as agent, action masks, player-model features v0)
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
  player_model.py  in-fight player features (v0)
  envs/        Gymnasium env (AdaptiveBoss-v0)
  sim.py       batch simulation
  cli.py       play in the terminal
tests/
```
