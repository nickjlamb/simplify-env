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
        ("take a lower dose", {"down"}),  # bare "take" is not a cue
        ("keep taking it", {"go"}),
        ("it has been commenced", {"go"}),
        ("once you are taking it", set()),
        ("you will still take it", {"go"}),
        ("you now take it", {"go"}),
        ("you have been given it", {"go"}),
        ("it should stay the same", set()),
        ("it is a tablet", set()),
    ],
)
def test_polarity_groups(clause, expected):
    assert polarity_groups(tokenise(clause)) == expected


def test_softened_instruction_is_lost_even_if_also_stated_firmly():
    result = check(output(extra="Maybe stop taking ibuprofen if it suits you."))
    assert "instruction not kept: stop ibuprofen" in result.issues


def test_a_passing_mention_is_not_an_instruction():
    # Without "start", saying the patient is taking the medicine is not enough.
    result = check(output(start="You are taking amlodipine 5 mg once a day."))
    assert "instruction not kept: start amlodipine" in result.issues


def test_now_taking_counts_as_a_start():
    # Changed in 0.9.0-draft: "now" marks the change, so the reader starts it.
    result = check(output(start="You are now taking amlodipine 5 mg once a day."))
    assert result.strict, result.issues


def test_a_softener_about_something_else_does_not_cancel_the_instruction():
    result = check(output(extra="If you start to feel dizzy, ask about medicines that might interact with amlodipine."))
    assert result.strict, result.issues


def test_bare_take_is_not_enough():
    result = check(output(cont="Take paracetamol 500 mg when you have pain."))
    assert "instruction not kept: continue paracetamol" in result.issues


def test_clinical_wording_counts():
    result = check(output(start="Amlodipine 5 mg once a day has been commenced."))
    assert result.strict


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
