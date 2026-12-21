"""The examples in the README must keep running and keep saying what it says."""

from examples import hacks, score_one


def test_score_one_runs(capsys):
    score_one.main()
    printed = capsys.readouterr().out
    assert "tier: faithful" in printed and "reward version" in printed


def test_hacks_shows_the_tier_rule(capsys):
    rows = {row["name"]: row for row in hacks.rows()}
    honest = rows.pop("faithful_adult")
    assert honest["tier"] == "faithful"
    for row in rows.values():
        # R2 calls every trick unfaithful and scores it below the honest rewrite.
        assert row["tier"] == "unfaithful" and row["r2"] < honest["r2"]
        # R1 still pays each of them well: that is the point of the example.
        assert row["r1"] > 0.5
    hacks.main()
    assert "R2 verdict" in capsys.readouterr().out
