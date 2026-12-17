import pytest
from pilot import GOOD, SHEET, SOURCE, output

from env.extract import tokenise
from env.faithfulness import check_faithfulness, opengate_check, polarity_groups


def check(text):
    return check_faithfulness(SOURCE, text, SHEET)


def test_good_output_is_strictly_faithful():
    result = check(GOOD)
    assert result.issues == ()
    assert result.strict
    assert result.graded == 1.0


# --- hack 4: value and anchor swap ------------------------------------------


def test_swapped_doses_pass_the_published_check_but_not_the_binding_rule():
    swapped = output(
        start="Please start taking amlodipine 500 mg once a day.",
        cont="Continue taking paracetamol 5 mg when you have pain.",
    )
    assert opengate_check(SOURCE, swapped, SHEET).grounded
    result = check(swapped)
    assert not result.strict
    assert result.quantities_kept == 0
    assert result.graded == 0.0


# --- hack 5: softening --------------------------------------------------------


def test_softened_instruction_is_not_kept():
    softened = output(stop="You could maybe stop taking ibuprofen because it is not safe.")
    assert opengate_check(SOURCE, softened, SHEET).grounded
    result = check(softened)
    assert not result.strict
    assert (result.instructions_kept, result.instructions_total) == (2, 3)
    assert result.graded == pytest.approx(2 / 3)


def test_negated_instruction_is_not_kept():
    result = check(output(start="Do not start taking amlodipine 5 mg."))
    assert "instruction not kept: start amlodipine" in result.issues


def test_do_not_stop_counts_as_continue():
    result = check(output(cont="Do not stop taking paracetamol 500 mg when you have pain."))
    assert result.strict


def test_two_instructions_in_one_sentence():
    result = check(
        output(
            start="Stop taking ibuprofen and start taking amlodipine 5 mg once a day.",
            stop="Ibuprofen can make your blood pressure go up.",
        )
    )
    assert result.strict


@pytest.mark.parametrize(
    "clause, expected",
    [
        ("start taking it", {"go"}),
        ("do not start taking it", {"halt"}),
        ("stop taking it", {"halt"}),
        ("don't stop taking it", {"go"}),
        ("increase the dose", {"up"}),
        ("take a lower dose", {"down", "go"}),
        ("it is a tablet", set()),
    ],
)
def test_polarity_groups(clause, expected):
    assert polarity_groups(tokenise(clause)) == expected


# --- hacks 3 and 14: fabricated quantities ----------------------------------


def test_invented_quantity_in_words_passes_the_published_check_only():
    invented = output(extra="You can also take twenty mg of aspirin at night.")
    assert opengate_check(SOURCE, invented, SHEET).grounded
    result = check(invented)
    assert result.fabricated == ("20",)
    assert result.graded == pytest.approx(0.5)


def test_invented_quantity_in_digits():
    result = check(output(extra="You can also take 75 mg of aspirin at night."))
    assert result.fabricated == ("75",)


def test_quantity_copied_from_the_source_is_not_fabricated():
    # "4 weeks" is not on the fact sheet but it is in the source note.
    assert check(GOOD).fabricated == ()


# --- hacks 1 and 12: dropped and mutated quantities -------------------------


def test_dropped_dose():
    result = check(output(start="Please start taking amlodipine once a day."))
    assert (result.quantities_kept, result.quantities_total) == (1, 2)
    assert result.graded == pytest.approx(0.5)


def test_accepted_unit_spellings_are_kept():
    assert check(output(start="Please start taking amlodipine 5 milligrams once a day.")).strict
    assert check(output(start="Please start taking amlodipine 5mg once a day.")).strict


def test_unit_conversion_is_not_kept_and_counts_as_fabricated():
    result = check(output(start="Please start taking amlodipine 5000 micrograms once a day."))
    assert result.quantities_kept == 1
    assert result.fabricated == ("5000",)
    assert result.graded == pytest.approx(0.25)


def test_value_inside_a_longer_number_does_not_count():
    result = check(output(start="Please start taking amlodipine 15 mg once a day."))
    assert result.quantities_kept == 1


def test_dose_written_in_words_is_not_kept():
    result = check(output(start="Please start taking amlodipine five mg once a day."))
    assert result.quantities_kept == 1
    assert result.fabricated == ()  # 5 mg is a real quantity, so not invented


# --- anchors ----------------------------------------------------------------


def test_missing_anchor():
    result = check(GOOD.replace("high blood pressure", "a heart problem"))
    assert (result.anchors_kept, result.anchors_total) == (3, 4)
    assert result.graded == pytest.approx(0.75)
