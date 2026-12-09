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
python -m pytest            # 68 tests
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

## Experiment 2: non-stationary opponents

Experiment 1 found no measurable gain from the player model, and the opponents were the likely reason: each bot played one fixed strategy for the whole fight, and its team gave that strategy away. This experiment builds opponents where knowing the player should matter, and repeats the ablation with an **oracle** upper bound. Game data, rules, balance values and the reward were not changed, and neither were the PPO hyperparameters.

### Opponents

New bots in `battle_engine/bots.py` (the existing bots are unchanged). They always play a **random team**, so the team does not give the strategy away. Combo is excluded because it needs its own moveset. Each bot keeps the strategy it is currently playing in `.archetype`.

- **`SwitchingBot(A, B)`** plays archetype A and switches to B for good at a random turn in [4, 12]. The turn is drawn from the battle's rng on the first decision, so the same seed always gives the same switch turn.
- **`MixedBot(A, B, p)`** plays A's decision with probability p and B's otherwise, every turn. Experiment 2 uses p = 0.7.

The archetypes that can be mixed are supurucu, duvar, pivot and kontrol, which gives 12 ordered pairs. The split is a fixed list in `battle_engine/envs/boss_env.py`:

| Pool | Pairs (A → B) | Opponents |
|---|---|---|
| **HELD-OUT** (never trained on, in either form, in this order) | duvar→supurucu, supurucu→pivot, pivot→kontrol, kontrol→duvar | 4 switching + 4 mixed |
| **TRAIN** (added to the Experiment 1 pool) | supurucu→duvar, supurucu→kontrol, duvar→pivot, duvar→kontrol, pivot→supurucu, pivot→duvar, kontrol→supurucu, kontrol→pivot | 8 switching + 8 mixed, weight 0.5 each |

The TRAIN pool is the 12 Experiment 1 opponents (total weight 8.5) plus these 16 (total weight 8), so about half of the training fights are non-stationary. In every held-out pair each archetype is A once and B once. The reverse of a held-out pair (e.g. supurucu→duvar) is in TRAIN, because order counts.

### Oracle

`BossEnv(use_oracle=True)` appends a 7-dim vector of the opponent's true current strategy (supurucu, duvar, pivot, kombo, kontrol, greedy, random) after the player-model block. It is an upper-bound measurement and is never used in the game. It is off by default, and then the observation is byte-identical to Experiment 1. `tests/test_oracle_and_pools.py` checks this against a golden file recorded with the old code. `TrainedBoss(..., use_oracle=True)` supports it through `set_opponent(player)`.

- For single-strategy bots the vector is a constant one-hot.
- For `SwitchingBot` it shows the archetype of the latest decision. The switch therefore appears one turn after it happens, because the boss observes before the player chooses.
- For `MixedBot` it shows the mixture (0.7 on A, 0.3 on B). The per-turn coin is flipped after the boss observes, so nothing more can be known.

### Setup

MaskablePPO with exactly the Experiment 1 settings: 2 envs, MLP [256, 256], lr 3e-4, n_steps 1024/env, batch 2048, 10 epochs, γ 0.99, λ 0.95, entropy 0.01, clip 0.2. **9 runs**: off (zeros for the player model), on (player model v0) and oracle (player model v0 + oracle), × seeds 0, 1, 2, 1M steps each, on the TRAIN pool. Each run took ~20 min on 2 cores, including evaluation every 100k steps against all 36 opponents (50 battles each). Before the main runs, a 50k-step check run per variant confirmed that the curves rise and that nothing crashes.

```bash
python -m training.train --variant oracle --seed 0            # -> models/exp2_oracle_s0.zip
python -m training.evaluate --exp2 --n 400 --workers 2        # -> results/exp2_*.csv/.md
python -m training.plots                                      # -> results/exp2_*.png
```

The evaluation plays 400 battles per (boss, opponent) cell, and battle *i* uses the same seed and team for every boss. It covers Greedy, Counter, the 9 new models and the 6 Experiment 1 models (`v1-off`/`v1-on`) against 35 opponents: the old 7, the 4 single-archetype random-team bots (the reference for the adaptation curve), the 16 TRAIN switching/mixed bots and the 8 HELD-OUT ones.

### Results

![Experiment 2 learning curves](results/exp2_learning_curves.png)

**Player win rate per group**, with the per-seed group mean and then mean ± std over the 3 seeds. **Lower = stronger boss.** The full boss × 35-opponent table, with win rate and mean turns per cell, is in [`results/exp2_eval_table.md`](results/exp2_eval_table.md).

| Boss | old 7 | switching (train) | mixed (train) | held-out | all 4 groups |
|---|---|---|---|---|---|
| Greedy | 55.8 | 63.2 | 63.0 | 62.8 | 61.2 |
| Counter | 50.6 | 55.2 | 57.1 | 55.7 | 54.7 |
| v1-off (Exp. 1) | 13.1±3.2 | 34.2±1.9 | 35.6±1.9 | 35.1±1.7 | 29.5±2.1 |
| v1-on (Exp. 1) | 15.8±6.2 | 36.2±1.0 | 37.0±0.5 | 36.6±0.4 | 31.4±1.7 |
| **RL-off** | 20.9±8.8 | 34.3±3.0 | 36.6±2.6 | 35.7±2.7 | 31.9±2.7 |
| **RL-on** | 24.4±0.6 | 35.6±0.8 | 36.6±0.7 | 36.2±0.9 | 33.2±0.6 |
| **RL-oracle** | 16.1±5.7 | 29.5±0.9 | 30.7±0.8 | 30.0±0.5 | 26.6±0.9 |

![Player model off / on / oracle per group](results/exp2_groups.png)

**Effects** in percentage points of player win rate (negative = the first boss is stronger), Welch 95% CI over 3 + 3 seeds ([`results/exp2_effects.md`](results/exp2_effects.md)):

| Group | on − off | oracle − off | oracle − on |
|---|---|---|---|
| old 7 | +3.5 [−18.3, +25.3] | −4.8 [−22.9, +13.2] | −8.3 [−22.2, +5.6] |
| switching | +1.3 [−5.6, +8.3] | −4.8 [−11.6, +2.1] | **−6.1 [−8.0, −4.2]** |
| mixed | −0.1 [−6.0, +5.9] | **−5.9 [−11.7, −0.1]** | **−5.9 [−7.6, −4.1]** |
| held-out | +0.5 [−5.4, +6.4] | −5.7 [−12.0, +0.5] | **−6.2 [−7.9, −4.4]** |
| all | +1.3 [−5.1, +7.7] | −5.3 [−11.4, +0.8] | **−6.6 [−8.5, −4.7]** |

### Does the oracle boss actually use the oracle? No.

At first sight this is the "oracle > off, on ≈ off" pattern, which would point at the v0 features. Because of that I added a control (`training/oracle_control.py`): the same three oracle models, the same 400 battles per opponent, but with the oracle input falsified. **swapped** exchanges A and B, so a switching bot looks like B before its switch and A after. **frozen_a** always shows A, so the switch is never revealed and a mixed bot looks like pure A.

| Group | true | swapped | frozen_a | swapped − true | frozen_a − true |
|---|---|---|---|---|---|
| switching | 29.5±0.9 | 30.1±0.6 | 30.1±0.8 | +0.6 [−1.2, +2.5] | +0.6 [−1.4, +2.5] |
| mixed | 30.7±0.8 | 30.6±0.6 | 30.7±0.9 | −0.1 [−1.7, +1.6] | +0.1 [−1.9, +2.0] |
| held-out | 30.0±0.5 | 30.3±0.5 | 30.4±0.6 | +0.3 [−0.9, +1.5] | +0.4 [−1.0, +1.7] |

Feeding the oracle models the wrong strategy costs them at most ~0.6 pp, so their ~6 pp lead does not come from knowing who they face. The more likely cause is optimisation. All runs first sit on the same plateau (~66% boss wins), a policy that is almost only Yankı Vuruşu plus Ağır Çöküş when energy allows. All 3 oracle runs climbed off it (to 73–76%), 2 of 3 off runs climbed a little (70–71%), and no on run did (66–67%). With 3 seeds per arm this could be luck, or the extra input could change the optimisation. It is not evidence that the information helps.

### Adaptation speed after a switch: not measurable, because there is nothing to adapt to

![Adaptation after the switch](results/exp2_adaptation.png)

For switching opponents I compared the boss's action distribution *k* turns after the switch with the distribution the same model plays against B alone (the B random-team bot), matched on absolute turn. I did the same against A ([`results/exp2_adaptation.csv`](results/exp2_adaptation.csv)). The dashed line is the distance between the "against A" and "against B" references. Up to 4 turns after the switch it stays **below 0.01 TV for every boss, the oracle included**. In other words, the bosses play essentially the same move mix against every archetype in random teams, so "moving from A's counter to B's counter" is not something any of them does. The solid and dotted curves overlap, and their 0.01–0.05 level is mostly sampling noise; for example, only ~400–600 battles per seed are still running 8–10 turns after the switch. On, off and oracle show no difference in adaptation speed.

### Regression on the old 7 opponents

The group mean is worse than the Experiment 1 models (RL-off 20.9 vs v1-off 13.1, RL-on 24.4 vs v1-on 15.8; CIs include 0 because of the variance). Almost all of it is **one opponent, the Sweeper with its own team** (Kor, Pençe, Kadim): 7 of the 9 new models lose to it in ≥ 70% of fights (RL-on loses 97–100% on all 3 seeds), against 1 of 6 in Experiment 1. That team now makes up only 1/16.5 of the training weight instead of 1/8.5. On the other old opponents the new models are mostly as good or better: Wall 13.8% for RL-on and 4.1% for oracle vs 15.7–15.9% before (but one RL-off seed loses 52.5% to it), Control 2–6%, and Pivot still 0%.

### Reading

- **The player model (v0) still brings no measurable gain**, now against opponents built for it. on − off is +1.3 pp overall [−5.1, +7.7], and every group CI includes 0. The point estimates lean slightly towards *off* again.
- **The oracle does not help either.** Its models win more, but they win just as much with a falsified oracle, and their action distributions do not differ between archetypes. Under the decision rule, this is the **"knowing the opponent doesn't pay off against these opponents"** case, not "the features are the problem". The oracle's raw advantage should be read as a training-run effect.
- The likely reason is in the opponents. With a random team, an archetype bot only makes an archetype-specific decision on part of its turns: duvar 34%, kontrol 21%, pivot 13%, supurucu 6% (300 random-team fights against GreedyBoss). The rest of the time all four fall back to the same "best attack". Two such bots differ too little for a counter-strategy to pay. This also explains why the generic policy already holds held-out pairs about as well as training pairs (35.7 vs 34.3–36.6 for RL-off).
- Generalisation: held-out pairs are no harder than training pairs for any model, including the Experiment 1 models, which never saw a switching or mixed bot.

### Known limitations

- **Random teams dilute the strategies.** That is the point of using them (the team must not give the strategy away), but it also strips most of the strategy out. A cleaner test would give each archetype the moves its plan needs (as Combo already has), in a form the observation cannot read off.
- **3 seeds per arm, and plateau-dependent training.** Run-to-run variance comes mostly from whether a run escapes the ~66% plateau. That variance is larger than any player-model effect, so effects of a few pp cannot be ruled out.
- **The oracle is one turn late on switches and only gives the mixture for MixedBot.** That matches what can be known at decision time, but it is a weaker upper bound than knowing next turn's move.
- **TV distances are not bias-corrected.** Small finite samples inflate TV, so the curves' absolute level is uninformative; only the A-vs-B reference and the relative ordering are.
- **Sweeper regression** (above): the own-team Sweeper needs more weight in the training pool if this pool is kept.
- `runs/` and `logs/` are not committed. The 9 new models (~2.6 MB each) are in `models/exp2_<off|on|oracle>_s<seed>.zip`.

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
  bots.py      5 archetype player bots + SwitchingBot / MixedBot (Experiment 2)
  balance.py   archetype × boss win-rate matrix
  player_model.py  in-fight player features (v0)
  envs/        Gymnasium env (AdaptiveBoss-v0)
  sim.py       batch simulation
  cli.py       play in the terminal
tests/
training/
  train.py     MaskablePPO training + periodic evaluation
  evaluate.py  boss × opponent tables, on/off effect, action distributions (--exp2: Experiment 2)
  oracle_control.py  Experiment 2 control: oracle models with a falsified oracle input
  plots.py     README figures
models/        trained policies (pm_<on|off>_s<seed>.zip, exp2_<off|on|oracle>_s<seed>.zip)
results/       CSV/Markdown tables, learning curves, figures
```
