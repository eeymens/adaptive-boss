Random teams, 300 battles per archetype against GreedyBoss. Specific-decision rate = share of the bot's (non-forced) decisions made by its archetype logic rather than the shared best-attack fallback. Action labels: switch, each utility move by id, damaging moves by category (attack_hafif, attack_agir, ...).

| Archetype | specific-decision rate, own moves (Exp. 2) | with common moveset | player win vs Greedy (own → common) | most common actions (common moveset) |
|---|---|---|---|---|
| supurucu | 6% | **23%** | 54.7% → 76.0% | attack_agir:0.34 attack_hafif:0.28 guc_topla:0.23 attack_normal:0.11 attack_hizli:0.03 |
| duvar | 33% | **96%** | 59.7% → 71.0% | kalkan:0.38 sifa_isigi:0.26 toksin:0.18 paslandir:0.15 attack_agir:0.02 |
| pivot | 14% | **14%** | 62.0% → 62.0% | attack_agir:0.40 attack_hafif:0.29 switch:0.14 attack_normal:0.13 recharge:0.03 |
| kontrol | 21% | **49%** | 45.3% → 20.7% | kafa_karistir:0.35 attack_hafif:0.25 attack_normal:0.13 attack_agir:0.12 korkut:0.10 |

Pairwise total variation of the player-action distributions (own moves → common moveset):

| Pair | TV own moves | TV common moveset |
|---|---|---|
| supurucu – duvar | 0.34 | **0.96** |
| supurucu – pivot | 0.20 | **0.24** |
| supurucu – kontrol | 0.18 | **0.49** |
| duvar – pivot | 0.34 | **0.96** |
| duvar – kontrol | 0.31 | **0.95** |
| pivot – kontrol | 0.26 | **0.48** |
