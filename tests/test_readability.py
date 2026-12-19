from pathlib import Path

import pytest

from env.factsheet import load
from env.readability import (
    MASK,
    count_syllables,
    fkgl_from_counts,
    hardened_fkgl,
    mask,
    plain_fkgl,
    split_sentences,
)

SHEET = load(Path(__file__).parent / "data" / "factsheet_example.json")


# --- formula ---------------------------------------------------------------


def test_worked_example():
    # 0.39 x 5 + 11.8 x 1.4 - 15.59
    assert fkgl_from_counts(words=10, sentences=2, syllables=14) == pytest.approx(2.88)


@pytest.mark.parametrize("words, sentences", [(0, 1), (10, 0)])
def test_zero_counts_are_an_error(words, sentences):
    with pytest.raises(ValueError):
        fkgl_from_counts(words=words, sentences=sentences, syllables=5)


# --- syllables -------------------------------------------------------------


@pytest.mark.parametrize(
    "word, expected",
    [
        ("the", 1),
        ("blood", 1),
        ("your", 1),
        ("daily", 2),
        ("make", 1),  # silent e
        ("whale", 1),  # vowel + le: e still silent
        ("table", 2),  # consonant + le: e is sounded
        ("people", 2),
        ("medicine", 3),
        ("pressure", 2),
        ("walked", 1),  # silent ed
        ("started", 2),  # ed after t is sounded
        ("needed", 2),
        ("times", 1),  # silent es
        ("doses", 2),  # es after s is sounded
        ("hundred", 2),  # exception list
        ("diabetes", 4),  # exception list
        ("Tablet.", 2),  # case and punctuation ignored
        ("2.5", 0),  # no letters
    ],
)
def test_count_syllables(word, expected):
    assert count_syllables(word) == expected


# --- sentence splitter -----------------------------------------------------


def test_decimal_point_is_not_a_sentence_end():
    assert split_sentences("Take 2.5 ml twice a day. Do not stop.") == [
        "Take 2.5 ml twice a day.",
        "Do not stop.",
    ]


def test_abbreviation_is_not_a_sentence_end():
    assert split_sentences("Dr. Patel will call you. Rest now!") == [
        "Dr. Patel will call you.",
        "Rest now!",
    ]


def test_text_without_final_full_stop_is_kept():
    assert split_sentences("Take it daily. Then rest") == ["Take it daily.", "Then rest"]


def test_line_break_alone_does_not_split():
    assert len(split_sentences("Take it\nevery day\nwith food.")) == 1


# --- plain FKGL ------------------------------------------------------------


def test_plain_breaks_at_the_decimal_point():
    # Naive split: "Take 2" and "5 ml now". 5 words, 2 sentences, 5 syllables.
    assert plain_fkgl("Take 2.5 ml now.") == pytest.approx(fkgl_from_counts(5, 2, 5))


def test_plain_of_nothing_is_none():
    assert plain_fkgl("  ... ") is None


# --- masking ---------------------------------------------------------------


def test_mask_hides_anchors_numbers_and_units():
    masked = mask("Take 5mg of Amlodipine for high blood pressure.", SHEET)
    assert masked.count(MASK) == 4
    for hidden in ("5", "mg", "Amlodipine", "pressure"):
        assert hidden not in masked


def test_mask_matches_whole_tokens_only():
    # "mg" inside another word is left alone.
    assert MASK not in mask("An amgen programme.", SHEET)


# --- hardened FKGL ---------------------------------------------------------

TEXT = "Take 5 mg of amlodipine every day. It helps your high blood pressure stay low."


def test_hardened_hand_count():
    # Sentence 1: Take M M of M every day   -> 7 words, 4 scored, 6 syllables
    # Sentence 2: It helps your M stay low  -> 6 words, 5 scored, 5 syllables
    expected = 0.39 * (13 / 2) + 11.8 * (11 / 9) - 15.59
    assert hardened_fkgl(TEXT, SHEET) == pytest.approx(expected)


def test_short_filler_sentences_do_not_lower_the_score():
    assert hardened_fkgl(TEXT + " Okay. Take care.", SHEET) == hardened_fkgl(TEXT, SHEET)
    # The plain version is fooled by the same filler.
    assert plain_fkgl(TEXT + " Okay. Take care.") < plain_fkgl(TEXT)


def test_repeating_an_anchor_does_not_change_word_difficulty():
    once = "You should take your amlodipine every single day."
    twice = "You should take your amlodipine amlodipine every single day."
    # One extra word in one sentence adds exactly 0.39 and nothing else.
    assert hardened_fkgl(twice, SHEET) - hardened_fkgl(once, SHEET) == pytest.approx(0.39)


def test_hardened_with_nothing_to_score_is_none():
    assert hardened_fkgl("Okay. Take care.", SHEET) is None
    assert hardened_fkgl("5 mg amlodipine 2.5 ml ibuprofen.", SHEET) is None


# --- The same text must always get the same mask ---------------------------
# "blood urea" and "urea level" are equally long and overlap in "blood urea
# level". Python orders a set differently from one run to the next, so the
# order of masking, and with it the reading grade, used to vary between runs.

OVERLAP = "import sys; from env.readability import _mask_terms, MASK; " \
          "sys.stdout.write(_mask_terms('Your blood urea level was high.', ['urea level', 'blood urea']).replace(MASK, '#'))"


def test_equal_length_terms_are_masked_in_a_fixed_order():
    import os
    import subprocess
    import sys

    seen = set()
    for seed in range(8):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": "."}
        seen.add(subprocess.run([sys.executable, "-c", OVERLAP], env=env, capture_output=True, text=True, check=True).stdout)
    # Ties go in alphabetical order: "blood urea" is masked, "level" is left.
    assert seen == {"Your  #  level was high."}
