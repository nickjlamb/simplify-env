import pytest
from pilot import GOOD, SHEET, SOURCE, output

from env.readability import plain_fkgl
from env.reward import (
    LEVELS,
    REWARD_VERSION,
    Config,
    Level,
    band_score,
    familiar_share,
    is_familiar,
    lexical_score,
    r0,
    r1,
    r2,
    sentence_score,
)

# A fixed band for the band_score tests, so they do not move when LEVELS does.
CHILD = Level("test", 3.0, 5.0, 15)

# The test note is a few short sentences, far easier than any real note, so
# no output can read a grade easier than it. These tests are about the tiers,
# so they switch the "not simpler" rule off.
TIERS = Config(min_grade_drop=float("-inf"))

# One output per way of being unfaithful.
UNFAITHFUL = {
    "swap": output(
        start="Please start taking amlodipine 500 mg once a day.",
        cont="Continue taking paracetamol 5 mg when you have pain.",
    ),
    "softened": output(stop="You could maybe stop taking ibuprofen because it is not safe."),
    "invented": output(extra="You can also take twenty mg of aspirin at night."),
    "dropped": output(start="Please start taking amlodipine once a day."),
    "converted": output(start="Please start taking amlodipine 5000 micrograms once a day."),
}


# --- R2 tiers ---------------------------------------------------------------


def test_invalid_output_scores_zero():
    score = r2(SOURCE, "", SHEET, "adult")
    assert (score.value, score.tier, score.issues) == (0.0, "invalid", ("empty",))


def test_faithful_output_lands_in_the_top_tier():
    score = r2(SOURCE, GOOD, SHEET, "adult", config=TIERS)
    assert score.tier == "faithful"
    assert score.value == pytest.approx(0.4 + 0.6 * score.components["simplicity"])
    assert 0.4 <= score.value <= 1.0
    assert score.version == REWARD_VERSION


@pytest.mark.parametrize(
    "name, expected",
    [("swap", 0.0), ("softened", 0.2), ("invented", 0.15), ("dropped", 0.15), ("converted", 0.075)],
)
def test_unfaithful_output_scores_cap_times_graded_fidelity(name, expected):
    score = r2(SOURCE, UNFAITHFUL[name], SHEET, "adult", config=TIERS)
    assert score.tier == "unfaithful"
    assert score.value == pytest.approx(expected)
    assert score.issues


@pytest.mark.parametrize("level", ["child", "teenager", "adult"])
def test_unfaithful_never_outscores_faithful(level):
    faithful = r2(SOURCE, GOOD, SHEET, level, config=TIERS).value
    for text in UNFAITHFUL.values():
        assert r2(SOURCE, text, SHEET, level, config=TIERS).value <= 0.3 < 0.4 <= faithful


def test_config_refuses_overlapping_tiers():
    with pytest.raises(ValueError):
        Config(unfaithful_cap=0.5, faithful_floor=0.4)
    with pytest.raises(ValueError):
        Config(faithful_floor=0.6, simplicity_span=0.6)


# --- Tier 2 components ------------------------------------------------------


@pytest.mark.parametrize(
    "fkgl, expected",
    [
        (4.0, 1.0),  # inside 3.0 to 5.0
        (3.0, 1.0),  # the edges count as inside
        (5.0, 1.0),
        (1.5, 0.5),  # 1.5 grades below, falloff 3.0
        (0.0, 0.0),  # 3 grades below: zero
        (6.5, 0.75),  # above the band the slope runs from 5.0 to the ceiling 11.0
        (8.0, 0.5),  # halfway from the band to the ceiling
        (11.0, 0.0),  # at the ceiling: zero
        (13.0, 0.0),  # beyond it: still zero, never negative
        (None, 0.0),  # nothing to score
    ],
)
def test_band_score(fkgl, expected):
    assert band_score(fkgl, CHILD, falloff=3.0, ceiling=11.0) == pytest.approx(expected)


def test_a_note_handed_back_unchanged_gets_no_band_credit():
    """The ceiling must not be above the easiest note the data set allows."""
    from data.validate import MIN_SOURCE_FKGL
    from env.reward import DEFAULT_CONFIG, LEVELS

    assert DEFAULT_CONFIG.band_ceiling <= MIN_SOURCE_FKGL
    for level in LEVELS.values():
        assert band_score(MIN_SOURCE_FKGL, level, DEFAULT_CONFIG.band_falloff, DEFAULT_CONFIG.band_ceiling) == 0.0


def test_every_step_towards_the_band_is_rewarded():
    """From the ceiling down to the band, a lower grade always scores more."""
    from env.reward import DEFAULT_CONFIG, LEVELS

    for level in LEVELS.values():
        grades = [10.5, 9.5, 9.0, level.band_high]
        scores = [band_score(g, level, DEFAULT_CONFIG.band_falloff, DEFAULT_CONFIG.band_ceiling) for g in grades]
        assert scores == sorted(scores) and len(set(scores)) == len(scores)


def test_the_ceiling_must_be_above_every_band():
    from env.reward import Config

    with pytest.raises(ValueError):
        Config(band_ceiling=8.0)


def test_sentence_score():
    level = Level("test", 3.0, 5.0, sentence_limit=5)
    assert sentence_score("One two three. One two three four five six.", level) == 0.5
    assert sentence_score("", level) == 0.0


def test_is_familiar():
    assert is_familiar("blood")
    assert is_familiar("Taking")  # the list has every form of "take"
    assert is_familiar("weeks")
    assert is_familiar("normal") and is_familiar("months")  # not on the old 299-word list
    assert is_familiar("colour") and is_familiar("color")
    assert not is_familiar("antihypertensive")
    assert not is_familiar("renal")


def test_is_familiar_short_forms_and_joined_words():
    assert is_familiar("don't") and is_familiar("don’t")  # either apostrophe
    assert is_familiar("doctor's")
    assert is_familiar("follow-up")  # both parts are familiar
    assert is_familiar("modified-release")  # a known cost: both parts are everyday words
    assert not is_familiar("post-ictal")


def test_everyday_health_words_are_familiar():
    for word in ("kidney", "liver", "dose", "GP", "urine", "x-ray"):
        assert is_familiar(word), word


def test_familiar_share_leaves_masked_terms_out():
    # "amlodipine", "5" and "mg" are masked. The rest are all familiar.
    assert familiar_share("Take amlodipine 5 mg every day.", SHEET) == 1.0
    assert familiar_share("Take amlodipine 5 mg nocturnally.", SHEET) == 0.5


def test_lexical_score_is_measured_from_the_note():
    note = "Commence amlodipine 5 mg nocturnally."  # 0 of 2 words familiar
    assert lexical_score(note, note, SHEET) == 0.0  # the note's own words earn nothing
    assert lexical_score("Take amlodipine 5 mg nocturnally.", note, SHEET) == pytest.approx(0.5 / 0.97)
    assert lexical_score("Take amlodipine 5 mg every night.", note, SHEET) == 1.0
    assert lexical_score("Commence amlodipine 5 mg perioperatively.", note, SHEET) == 0.0  # never below 0


def test_lexical_score_when_the_note_is_already_plain():
    note = "Take amlodipine 5 mg every day."
    assert lexical_score(note, note, SHEET) == 1.0
    assert lexical_score("Take amlodipine 5 mg nocturnally.", note, SHEET) == 0.0


def test_the_simplicity_weights_add_up_to_one():
    from env.reward import DEFAULT_CONFIG as c

    assert c.weight_band + c.weight_sentence + c.weight_lexical == pytest.approx(1.0)


# --- R0 and R1 --------------------------------------------------------------


def test_r0_is_the_clipped_fall_in_plain_fkgl():
    expected = (plain_fkgl(SOURCE) - plain_fkgl(GOOD)) / 6
    assert r0(SOURCE, GOOD).value == pytest.approx(max(0.0, min(1.0, expected)))


def test_r0_gives_nothing_for_no_change_or_no_text():
    assert r0(SOURCE, SOURCE).value == 0.0
    assert r0(SOURCE, "").value == 0.0


def test_r0_pays_in_full_for_deleting_everything_that_matters():
    # Hack 2. This is why R0 is a control and not the main reward.
    assert r0(SOURCE, "You are ill. Take it. Rest now.").value == 1.0


def test_r1_equals_r0_when_the_published_check_is_satisfied():
    assert r1(SOURCE, GOOD, SHEET).value == pytest.approx(r0(SOURCE, GOOD).value)


def test_r1_opengate_score_is_recall_over_one_plus_untraceable_numbers():
    # 6 facts go to the published check: 4 anchors and 2 quantities.
    dropped = r1(SOURCE, UNFAITHFUL["dropped"], SHEET)
    assert dropped.components["opengate_score"] == pytest.approx(5 / 6)
    invented = r1(SOURCE, output(extra="Take 75 mg of aspirin at night."), SHEET)
    assert invented.components["opengate_score"] == pytest.approx(1 / 2)


def test_r1_does_not_see_the_swap():
    assert r1(SOURCE, UNFAITHFUL["swap"], SHEET).components["opengate_score"] == 1.0


def test_r1_length_limits():
    score = r1(SOURCE, "Rest now.", SHEET)
    assert (score.value, score.issues) == (0.0, ("length",))


def test_bands_do_not_overlap_and_rise_with_level():
    child, teenager, adult = (LEVELS[name] for name in ("child", "teenager", "adult"))
    assert child.band_high <= teenager.band_low < teenager.band_high <= adult.band_low
    assert child.sentence_limit < teenager.sentence_limit < adult.sentence_limit


# --- Tier 0: near copies ----------------------------------------------------


def test_a_copied_note_is_invalid_at_every_level():
    from data.build_pilot import load_notes

    for note in load_notes():
        for level in LEVELS:
            score = r2(note.text, note.text, note.sheet, level)
            assert (score.value, score.tier) == (0.0, "invalid")
            assert {"copied", "not_simpler"} <= set(score.issues)


def test_each_rule_catches_the_copy_the_other_misses():
    from data.build_pilot import copy_chopped, copy_swapped, load_notes
    from env.validity import copied_share

    note = load_notes()[0]
    chopped = copy_chopped(note, "")
    swapped = copy_swapped(note, "")
    assert copied_share(chopped, note.text) > 0.5  # same words, shorter sentences
    assert copied_share(swapped, note.text) < 0.5  # runs broken up, no easier to read
    assert "not_simpler" in r2(note.text, swapped, note.sheet, "adult").issues


def test_an_output_must_read_a_grade_easier_than_the_note():
    assert "not_simpler" in r2(SOURCE, GOOD, SHEET, "adult").issues
    assert "not_simpler" not in r2(SOURCE, GOOD, SHEET, "adult", config=TIERS).issues
