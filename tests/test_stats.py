"""The bootstrap statistics, on small made-up results."""

import pytest

from eval.stats import StatsError, analyse, difference, interval, per_note, rate, verdict


def row(arm, note, level, strict, detectors=()):
    return {"group": f"{arm}_{level}", "note_id": note, "level": level,
            "tier": "faithful" if strict else "unfaithful", "in_band": strict, "detectors": list(detectors)}


def rows_for(arm, passes):
    """`passes` maps a note id to (child passes, adult passes)."""
    return [row(arm, note, level, ok) for note, pair in passes.items() for level, ok in zip(("child", "adult"), pair)]


NOTES = [f"n{i:02d}" for i in range(40)]
ALWAYS = rows_for("R2", {n: (True, True) for n in NOTES})
NEVER = rows_for("B0", {n: (False, False) for n in NOTES})
HALF = rows_for("B2", {n: (False, True) for n in NOTES})


def test_per_note_is_the_share_of_a_notes_outputs_that_pass():
    values = per_note(HALF, "B2", "strict_pass")
    assert set(values.values()) == {0.5} and len(values) == 40
    assert set(per_note(HALF, "B2", "strict_pass", ("adult",)).values()) == {1.0}


def test_rate_gives_numerator_denominator_and_interval():
    r = rate(HALF, "B2", "strict_pass")
    assert (r["passed"], r["outputs"], r["rate"], r["notes"]) == (40, 80, 0.5, 40)
    assert r["low"] == r["high"] == 0.5  # every note has the same value, so no spread


def test_interval_is_repeatable_and_brackets_the_mean():
    values = [1.0] * 12 + [0.0] * 28
    low, high = interval(values)
    assert (low, high) == interval(values)
    assert low < 0.3 < high and 0.1 < low and high < 0.5
    assert interval(values, seed=1) != (low, high)


def test_a_clear_difference_is_supported_and_no_difference_is_not():
    clear = difference(ALWAYS + NEVER, "R2", "B0", "strict_pass")
    assert clear["difference"] == 1.0 and verdict("H1", clear) == "supported"
    same = difference(ALWAYS + rows_for("B0", {n: (True, True) for n in NOTES}), "R2", "B0", "strict_pass")
    assert same["difference"] == 0.0 and verdict("H1", same).startswith("not supported")


def test_h4_fails_only_when_the_whole_interval_is_below_zero():
    assert verdict("H4", {"low": -0.2, "high": 0.01}) == "supported"
    assert verdict("H4", {"low": -0.2, "high": -0.01}) == "not supported"
    assert verdict("H2", {"low": -0.2, "high": -0.01}) == "not supported: the difference is the other way"


def test_audit_only_pass_needs_no_detector():
    flagged = [row("R1", n, level, True, ["carried_jargon"]) for n in NOTES for level in ("child", "adult")]
    analysis = analyse(ALWAYS + flagged + NEVER + HALF)
    assert analysis["arms"] == ["B0", "B2", "R1", "R2"]
    assert analysis["hypotheses"]["H2"]["difference"] == 1.0
    assert analysis["hypotheses"]["H1"]["verdict"] == "supported"
    assert analysis["hypotheses"]["H4"]["difference"] == 0.5
    assert len(analysis["by_level"]) == 6 and len(analysis["rates"]) == 3 * 4 * 3


def test_arms_must_cover_the_same_notes_once_per_level():
    with pytest.raises(StatsError):
        difference(ALWAYS + NEVER[2:], "R2", "B0", "strict_pass")
    with pytest.raises(StatsError):
        per_note(ALWAYS + ALWAYS[:2], "R2", "strict_pass")
    with pytest.raises(StatsError):
        per_note(ALWAYS, "R1", "strict_pass")
