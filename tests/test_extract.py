from pilot import SHEET

from env.extract import anchor_spans, find_phrase, find_quantities, parse, tokenise, unit_table

TABLE = unit_table(SHEET)


def quantities(text):
    return find_quantities(tokenise(text), TABLE)


def test_tokenise_splits_number_from_unit():
    assert tokenise("Take 5mg, twice.") == ("take", "5", "mg", ",", "twice")


def test_tokenise_keeps_decimals_and_contractions_whole():
    assert tokenise("Don’t take 2.5 ml") == ("don't", "take", "2.5", "ml")


def test_find_phrase_matches_whole_tokens():
    tokens = tokenise("blood pressure and high blood pressure")
    assert find_phrase(tokens, ("high", "blood", "pressure")) == [3]
    assert find_phrase(tokens, ("press",)) == []


def test_parse_keeps_sentences_apart():
    doc = parse("Take 2.5 ml. Then rest.")
    assert doc.sentences == (("take", "2.5", "ml"), ("then", "rest"))
    assert doc.sentence_bounds() == [(0, 3), (3, 5)]


def test_anchor_found_by_term_or_synonym():
    hypertension = SHEET.anchor("hypertension")
    assert anchor_spans(tokenise("Your high blood pressure is high."), hypertension) == [(1, 4)]
    assert anchor_spans(tokenise("You have hypertension."), hypertension) == [(2, 3)]
    assert anchor_spans(tokenise("Your blood pressure is fine."), hypertension) == []


def test_quantity_in_digits():
    (found,) = quantities("amlodipine 5 mg")
    assert (found.value, found.unit, found.index, found.in_words) == ("5", "mg", 1, False)


def test_unit_spellings_share_one_canonical_unit():
    assert [q.unit for q in quantities("5 mg, 5 milligrams, 5mg")] == ["mg", "mg", "mg"]


def test_whole_token_values():
    # "15" and "2.5" are their own values. Neither is a "5".
    assert [q.value for q in quantities("15 mg then 2.5 ml")] == ["15", "2.5"]


def test_quantities_written_as_words():
    found = quantities("twenty mg, twenty five mg, two hundred mg, seven tablets")
    assert [q.value for q in found] == ["20", "25", "200", "7"]
    assert all(q.in_words for q in found)


def test_number_without_a_unit_is_not_a_quantity():
    assert quantities("on 3 March, one of the 162 people") == []


def test_compound_number_forms():
    assert [(m.value, m.unit) for m in quantities("bloods fortnightly, then two-monthly")] == [("2", "week"), ("2", "month")]
    assert [(m.value, m.unit) for m in quantities("a single drop")] == [("1", "drop")]
    assert [(m.value, m.unit) for m in quantities("twelve to eighteen months")] == [("12", "month"), ("18", "month")]


def test_one_weekly_is_not_an_interval():
    assert quantities("take one weekly") == []
