"""In-fight player model, v0: decayed frequencies of the player's habits.

The boss policy gets these numbers as part of its observation, which is how it can
"learn you" inside one fight without any gradient update. Step 4 of the roadmap
extends this with n-gram next-action prediction and archetype scores; the RL
ablation compares a policy that sees these features with one that gets zeros.
"""
from __future__ import annotations

import numpy as np

from .models import Recharge, Switch, UseMove

DECAY = 0.85
CATEGORIES = ("hafif", "normal", "hizli", "agir", "destek", "kontrol", "koruma", "switch", "recharge")

FEATURE_NAMES = (
    # decayed rates, 0..1
    "protect_when_attacked",   # used koruma on turns the boss telegraphed an attack
    "switch",
    "heal",
    "setup",                   # self stat boosts
    "status_or_debuff",        # kontrol moves
    "heavy",
    "reaction_setup",          # moves that place a mark (islak, kok, golge)
    "switch_on_shell",         # switched on turns the boss announced a shell change
    # last player action, one-hot
    *(f"last_{c}" for c in CATEGORIES),
    # how much history the rates are based on, 0..1
    "confidence",
)
N_FEATURES = len(FEATURE_NAMES)


def action_category(data, action) -> str:
    if isinstance(action, Switch):
        return "switch"
    if isinstance(action, Recharge):
        return "recharge"
    return data.moves[action.move_id].category


def features(battle) -> np.ndarray:
    data = battle.data
    out = np.zeros(N_FEATURES, dtype=np.float32)
    hist = battle.history
    if not hist:
        return out

    sums = dict.fromkeys(FEATURE_NAMES[:8], 0.0)
    norm_all = norm_attacked = norm_shell = 0.0
    w = 1.0
    for rec in reversed(hist):
        a = rec.player_action
        move = data.moves[a.move_id] if isinstance(a, UseMove) else None
        cat = action_category(data, a)
        norm_all += w
        if rec.intent.category in ("saldiri", "agir"):
            norm_attacked += w
            sums["protect_when_attacked"] += w * (cat == "koruma")
        if rec.intent.category == "kabuk":
            norm_shell += w
            sums["switch_on_shell"] += w * (cat == "switch")
        sums["switch"] += w * (cat == "switch")
        sums["heavy"] += w * (cat == "agir")
        sums["status_or_debuff"] += w * (cat == "kontrol")
        if move is not None:
            sums["heal"] += w * move.has("heal")
            sums["setup"] += w * any(e["kind"] == "stage" and e.get("target") == "self" and e["delta"] > 0
                                     for e in move.effects)
            sums["reaction_setup"] += w * move.has("mark")
        w *= DECAY

    for i, name in enumerate(FEATURE_NAMES[:8]):
        if name == "protect_when_attacked":
            denom = norm_attacked
        elif name == "switch_on_shell":
            denom = norm_shell
        else:
            denom = norm_all
        out[i] = sums[name] / denom if denom else 0.0

    last = action_category(data, hist[-1].player_action)
    out[8 + CATEGORIES.index(last)] = 1.0
    out[-1] = min(1.0, len(hist) / 8)
    return out
