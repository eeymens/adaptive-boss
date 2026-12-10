Ruleset 'durus'. Random teams, 300 battles per archetype against GreedyBoss. Specific-decision rate = share of the bot's (non-forced) decisions made by its archetype logic rather than the shared best-attack fallback. Action labels: switch, each utility move by id, damaging moves by category (attack_hafif, attack_agir, ...).

| Archetype | specific-decision rate, own moves (Exp. 2) | with common moveset | player win vs Greedy (own → common) | most common actions (common moveset) |
|---|---|---|---|---|
| supurucu | 6% | **23%** | 53.0% → 76.7% | attack_agir:0.34 attack_hafif:0.28 guc_topla:0.23 attack_normal:0.11 attack_hizli:0.03 |
| duvar | 32% | **96%** | 57.3% → 68.7% | kalkan:0.37 sifa_isigi:0.24 toksin:0.19 paslandir:0.17 attack_agir:0.02 |
| pivot | 15% | **15%** | 63.3% → 63.3% | attack_agir:0.41 attack_hafif:0.28 switch:0.15 attack_normal:0.12 recharge:0.03 |
| kontrol | 21% | **49%** | 44.7% → 19.3% | kafa_karistir:0.35 attack_hafif:0.26 attack_normal:0.13 attack_agir:0.12 korkut:0.10 |

Pairwise total variation of the player-action distributions (own moves → common moveset):

| Pair | TV own moves | TV common moveset |
|---|---|---|
| supurucu – duvar | 0.33 | **0.96** |
| supurucu – pivot | 0.22 | **0.24** |
| supurucu – kontrol | 0.18 | **0.48** |
| duvar – pivot | 0.33 | **0.96** |
| duvar – kontrol | 0.30 | **0.95** |
| pivot – kontrol | 0.28 | **0.48** |
