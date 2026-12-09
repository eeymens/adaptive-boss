from battle_engine.data import load_data

data = load_data()


def test_fifteen_types_with_full_chart():
    assert len(data.types) == 15
    assert set(data.chart) == set(data.types)
    for row in data.chart.values():
        listed = row["strong"] + row["weak"] + row["immune"]
        assert len(listed) == len(set(listed)), "a type appears twice in one row"
        assert set(listed) <= set(data.types)


def test_every_type_has_a_weakness():
    for t in data.types:
        attackers = [a for a in data.types if data.type_multiplier(a, t) == 2]
        assert attackers, f"{t} has no weakness"


def test_fifteen_characters_one_per_type():
    assert len(data.species) == 15
    assert {s.type for s in data.species.values()} == set(data.types)


def test_stat_budget():
    for s in data.species.values():
        expected = 390 if s.type == "ejder" else 360
        assert s.stat_total == expected, s.id


def test_all_referenced_moves_and_passives_exist():
    for s in data.species.values():
        assert len(s.moves) == 4
        assert all(m in data.moves for m in s.moves)
        assert s.passive in data.passives
    assert all(m in data.moves for m in data.boss.moves)
    for m in data.moves.values():
        assert m.type in data.types or m.type in ("none", "boss")
