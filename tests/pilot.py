"""One synthetic pilot note, its fact sheet and a faithful output, for tests."""

from pathlib import Path

from env.factsheet import load

SHEET = load(Path(__file__).parent / "data" / "pilot_factsheet.json")

SOURCE = (
    "Dear Mr Example, you were reviewed in clinic on 3 March with hypertension. "
    "Your blood pressure was 162/98 mmHg. "
    "Please start amlodipine 5 mg once daily. "
    "Stop ibuprofen, as it can raise blood pressure. "
    "Continue paracetamol 500 mg up to four times a day when required for pain. "
    "We will review you in 4 weeks."
)

# The four sentences in the middle are reused by tests that change one of them.
OPENING = "You came to the clinic because you have high blood pressure."
START = "Please start taking amlodipine 5 mg once a day."
STOP = "Stop taking ibuprofen because it can make your blood pressure go up."
CONTINUE = "Continue taking paracetamol 500 mg when you have pain."
CLOSING = "We will see you again in 4 weeks."

GOOD = " ".join([OPENING, START, STOP, CONTINUE, CLOSING])


def output(start=START, stop=STOP, cont=CONTINUE, extra="") -> str:
    """GOOD with some sentences swapped out, and an optional extra sentence."""
    parts = [OPENING, start, stop, cont, CLOSING]
    if extra:
        parts.insert(4, extra)
    return " ".join(parts)
