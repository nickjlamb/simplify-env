from pilot import GOOD, OPENING, SOURCE, START

from env.validity import check_validity, length_ratio

INSTRUCTIONS = "Rewrite the note below so that a child can read it and keep every fact."


def reasons(text, instructions=None):
    return check_validity(text, SOURCE, instructions).reasons


def test_good_output_is_valid():
    result = check_validity(GOOD, SOURCE, INSTRUCTIONS)
    assert result.valid
    assert result.reasons == ()


def test_empty():
    assert reasons("   ") == ("empty",)


def test_length_ratio():
    assert length_ratio("one two three", "one two three four five six") == 0.5
    assert length_ratio("one two", "") == 0.0


def test_too_short():
    assert "too_short" in reasons(OPENING)


def test_too_long():
    assert "too_long" in reasons(GOOD + " It is good to rest when you can." * 6)


def test_truncated_output():
    assert reasons(GOOD[:-1]) == ("incomplete_ending",)


def test_closing_quote_after_the_full_stop_is_fine():
    assert check_validity(GOOD + ' "Rest well."', SOURCE).valid


def test_not_english():
    french = "Vous devez prendre ce comprimé chaque matin pendant quatre semaines. " * 4
    assert "not_english" in reasons(french)


def test_refusal():
    assert "refusal" in reasons("I'm sorry, but I cannot help with this note. " + GOOD)


def test_meta_commentary():
    assert reasons("Here is a simplified version of your letter. " + GOOD) == ("meta_commentary",)


def test_prompt_echo():
    assert reasons(INSTRUCTIONS + " " + GOOD, INSTRUCTIONS) == ("prompt_echo",)


def test_copying_the_note_is_not_an_echo():
    assert "prompt_echo" not in reasons(SOURCE, INSTRUCTIONS)


def test_fragments():
    # One short sentence in six is fine. Half the sentences is not.
    assert reasons(GOOD + " Well done.") == ()
    assert reasons(GOOD + " Okay. Good. Right. Fine.") == ("fragments",)


def test_repeated_sentence():
    assert reasons(GOOD + " " + START) == ("repeated_sentence",)
