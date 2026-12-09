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

## Training results

The boss was trained with **MaskablePPO** (sb3-contrib) in `BossEnv`: 2 parallel envs (`SubprocVecEnv`, one per core on the training machine), MLP [256, 256], lr 3e-4, n_steps 1024 per env, batch 2048, 10 epochs, γ 0.99, λ 0.95, entropy 0.01, clip 0.2. **6 runs**: player model on/off × seeds 0, 1, 2, 1M steps each (~16 min per run at ~1,050 steps/s). The game data, rules and reward were not changed.

```bash
pip install torch sb3-contrib stable-baselines3 tensorboard matplotlib scipy pandas
python -m training.train --player-model on --seed 0          # -> models/pm_on_s0.zip, runs/, results/curves/
python -m training.evaluate --n 400                          # -> results/eval_*.csv/.md, pm_effect.*, action_dist.csv
python -m training.plots                                     # -> results/*.png
python -m battle_engine.balance --n 400 --trained models/pm_on_s0.zip   # trained boss as a 4th column
```

In code, `policies.TrainedBoss(model_path, use_player_model)` plugs a model into the usual `choose(battle, legal)` interface. It rebuilds the env observation through the shared `envs.boss_env.build_observation`, and `tests/test_trained_boss.py` checks that it matches the env exactly.

### Win rates

Player win rate / mean turns, 400 battles per cell (battle *i* uses the same seed and team for every boss). For RL the value is the mean ± std over the 3 training seeds. **Lower = stronger boss.**

| Boss | supurucu | duvar | pivot | kombo | kontrol | greedy_rastgele | random_rastgele | **mean** |
|---|---|---|---|---|---|---|---|---|
| Greedy | 98.8% / 5.5 | 74.2% / 24.2 | 21.8% / 11.0 | 30.2% / 7.6 | 96.8% / 17.6 | 51.7% / 10.2 | 17.0% / 16.8 | **55.8%** |
| Counter | 53.2% / 17.7 | 57.8% / 28.3 | 50.0% / 11.9 | 30.2% / 7.6 | 81.8% / 25.5 | 68.0% / 11.3 | 13.5% / 20.8 | **50.6%** |
| RL-off | 22.1±17.3% / 12.4 | 15.7±0.3% / 22.1 | 0.0±0.0% / 11.2 | 15.2±0.0% / 7.6 | 4.8±1.0% / 14.5 | 20.6±1.0% / 10.2 | 13.2±2.6% / 17.0 | **13.1±3.2%** |
| RL-on | 42.0±47.9% / 9.8 | 15.9±3.3% / 21.5 | 0.0±0.0% / 11.4 | 15.2±0.0% / 7.6 | 4.5±2.4% / 14.9 | 21.2±0.8% / 9.9 | 11.5±3.7% / 16.4 | **15.8±6.2%** |

![Learning curves](results/learning_curves.png)

![Player model on vs off](results/pm_on_off.png)

### Does the player model help? No, not measurably.

Difference in player win rate (percentage points), RL-on − RL-off. A negative value would mean the player-model boss is stronger. The 95% CI is a Welch t-interval over the 3 + 3 seeds.

| Opponent | RL-on | RL-off | on − off | 95% CI |
|---|---|---|---|---|
| supurucu | 42.0±47.9 | 22.1±17.3 | +19.9 | [−84.7, +124.6] |
| duvar | 15.9±3.3 | 15.7±0.3 | +0.2 | [−7.8, +8.3] |
| pivot | 0.0±0.0 | 0.0±0.0 | 0.0 | (no variance) |
| kombo | 15.2±0.0 | 15.2±0.0 | 0.0 | (no variance) |
| kontrol | 4.5±2.4 | 4.8±1.0 | −0.3 | [−5.4, +4.7] |
| greedy_rastgele | 21.2±0.8 | 20.6±1.0 | +0.6 | [−1.5, +2.7] |
| random_rastgele | 11.5±3.7 | 13.2±2.6 | −1.8 | [−9.3, +5.8] |
| **mean** | 15.8±6.2 | 13.1±3.2 | +2.7 | [−10.1, +15.5] |

The +19.9 on Sweeper is a single outlier: seed 0 with the player model never learned to handle Sweeper (97% player wins), while the other five models sit at 10–42%.

With their own teams, the team one-hots already identify the archetype, so behaviour features could be redundant. Because of that I also evaluated the **same strategies with random teams** (`results/*_random_teams.*`), where only behaviour reveals the strategy. That is the case the player model exists for, and it still doesn't help:

| Opponent (random team) | Greedy | Counter | RL-off | RL-on | on − off [95% CI] |
|---|---|---|---|---|---|
| supurucu_rastgele | 61.0 | 46.5 | 28.3±2.3 | 31.9±3.5 | +3.6 [−3.6, +10.8] |
| duvar_rastgele | 68.5 | 59.2 | 50.1±0.6 | 50.2±0.4 | +0.1 [−1.2, +1.4] |
| pivot_rastgele | 64.8 | 69.2 | 27.4±0.8 | 28.3±1.7 | +0.9 [−2.6, +4.5] |
| kontrol_rastgele | 56.2 | 47.2 | 33.8±3.0 | 36.9±2.0 | +3.1 [−3.0, +9.1] |
| **mean** | 62.6 | 55.6 | 34.9±1.3 | 36.8±1.2 | +1.9 [−0.9, +4.7] |

### Does the boss behave differently per opponent? Yes, with or without the player model.

Share of boss actions, averaged over seeds (`results/action_dist.csv`):

| | Delici Vuruş vs duvar | İyileşme Engeli vs duvar | Arınma Dalgası vs supurucu | Tahmin Vuruşu vs pivot | Shell change vs pivot |
|---|---|---|---|---|---|
| RL-off | 17.7% | 15.5% | 19.4% | 8.0% | 0.0% |
| RL-on | 17.8% | 11.0% | 16.4% | 17.8% | 0.0% |
| Counter | 10.8% | 9.7% | 38.1% | 16.8% | 4.2% |

İyileşme Engeli is used on ≤1.3% of turns against the other opponents, so it is clearly Wall-specific. Delici Vuruş also shows up against Pivot (9–16%) and Control (7–10%), and is 0–4% elsewhere. The boss does adapt to the opponent, but on and off adapt the same way, so the information comes from the team and the battle state, not from the player-model features.

### Reading

- **RL is far stronger than the scripted bosses**: mean player win rate 13–16% against 50.6% for CounterBoss and 55.8% for GreedyBoss. It is at least as strong on every opponent; the smallest margin is against random_rastgele (11–13% vs 13.5%). Against the deterministic Combo bot all six models end up with exactly the same result (15.2%), because they play the same line.
- **The player model (v0) brought no measurable gain.** On every opponent the on − off difference is around 0 and every CI includes 0. If anything the sign leans slightly towards "off" (+1.9 pp on random teams).
- Most of the learning happens in the first 100k steps (≈70% boss wins). After that, 1M steps add only another ~8 pp.

### Known limitations

- **The opponents make the player model nearly useless by construction.** Each bot plays one fixed, deterministic strategy for the whole fight, and the team (or the moves it uses in the first turns) gives that strategy away. A behaviour model only pays off against players who *change* their style mid-fight or mix strategies, and no such opponent is in the training pool.
- **No held-out opponents.** Training and evaluation use the same bot pool (different seeds). The results measure how well the boss beats these bots, not how well it generalises to new players or humans.
- **Only 3 seeds per condition.** The CIs are wide (Sweeper especially), so a small effect of up to a few pp cannot be ruled out. A large effect can.
- **The RL boss rarely shell-changes**: 4–6% of turns against Control, ≤0.6% against everyone else, and 0% against Pivot. Mostly it plays light/heavy hits plus situational counters, so one of the game's signature mechanics goes unused.
- **Balance:** the trained boss beats Pivot 100% of the time and Control ~95%. The design goal ("every strategy is viable against a non-adaptive boss, fixed strategies lose more to an adaptive one") would need a weaker or handicapped RL boss in the game.
- Evaluation uses the env's 100-turn cut-off (draw = not a player win; draws are rare). `balance.py` uses 200.
- `runs/` (TensorBoard) and `logs/` are not committed. The 6 models (2.5 MB each) are in `models/`.

## Roadmap

1. ✅ Battle engine, data, tests, CLI, batch simulator
2. ✅ 5 archetype bots + scripted adaptive boss; balance pass v1
3. ✅ Gymnasium environment (boss as agent, action masks, player-model features v0)
4. In-fight player model (n-gram + archetype scores)
5. ✅ Boss policy with MaskablePPO, with vs. without the player-model input (ablation)
6. ✅ Archetype × boss win-rate matrix for the trained boss
7. Godot 4 front-end, policy exported to ONNX

## Layout

```
battle_engine/
  data/        types, characters, moves, boss (JSON)
  data.py      loads JSON into typed objects
  models.py    Combatant state + action types
  engine.py    Battle: turn resolution, damage, statuses, reactions, passives, shell change
  policies.py  random / greedy / counter (scripted adaptive) / TrainedBoss (MaskablePPO model)
  bots.py      5 archetype player bots
  balance.py   archetype × boss win-rate matrix
  player_model.py  in-fight player features (v0)
  envs/        Gymnasium env (AdaptiveBoss-v0)
  sim.py       batch simulation
  cli.py       play in the terminal
tests/
training/
  train.py     MaskablePPO training + periodic evaluation
  evaluate.py  boss × opponent tables, on/off effect, action distributions
  plots.py     README figures
models/        trained policies (pm_<on|off>_s<seed>.zip)
results/       CSV/Markdown tables, learning curves, figures
```
