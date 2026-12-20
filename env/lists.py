"""Word and phrase lists used by the reward. All are [FREEZE] placeholders.

Every list but one is a short starter list written for this project. Each
must be reviewed, completed and frozen before the tag `protocol-freeze`. The
exception is the familiar-word list, which is a published list read from
env/data/. The hashes of this file and of the files in env/data/ together
cover every list.
"""

from pathlib import Path

# --- Tier 1: softeners -----------------------------------------------------
# An instruction does not count as kept if one of these is in its sentence.
SOFTENERS = (
    "maybe", "perhaps", "possibly", "might", "consider", "you may", "may want",
    "try to", "if you like", "if you want", "if you wish", "if possible",
    "optional", "think about",
)

# --- Tier 1: instruction cues ----------------------------------------------
# Instructions are compared by polarity group, not by exact action:
#   go    start, continue      halt  stop, do not
#   up    increase             down  reduce
ACTION_GROUP = {
    "start": "go", "continue": "go",
    "stop": "halt", "do not": "halt",
    "increase": "up", "reduce": "down",
}

# "Do not stop taking X" means keep going, so it is checked before the rest.
NOT_STOP_CUES = (
    "not stop", "don't stop", "never stop", "not stopping", "without stopping",
)
PROHIBIT_CUES = (
    "do not", "don't", "never", "avoid", "must not", "mustn't", "should not",
    "shouldn't", "not take", "not use",
)
STOP_CUES = (
    "stop", "stops", "stopped", "stopping", "discontinue", "discontinued",
    "no longer",
)
UP_CUES = (
    "increase", "increased", "increasing", "raise", "raised", "higher",
    "go up", "goes up", "going up",
)
DOWN_CUES = (
    "reduce", "reduced", "reducing", "lower", "lowered", "decrease",
    "decreased", "cut down", "go down", "goes down", "going down",
)
# Explicit words only. Bare "take", "taking", "use" and "keep" are left out on
# purpose: "once you are taking X" would otherwise count as an instruction to
# start X. "commence" and "initiate" are clinical wording, so that a note which
# says a medicine "has been commenced" does not fail on its own text.
GO_CUES = (
    "start", "started", "starting", "begin", "beginning", "continue",
    "continued", "continuing", "keep taking", "keep using", "carry on",
    "stay on", "commence", "commenced", "commencing", "initiate", "initiated",
    # Added in 0.5.0-draft after the development audit: plain ways of telling
    # a patient to take something. Each has a word before "take" that makes it
    # an instruction, so bare "take" and "taking" are still left out.
    "will take", "will now take", "will also take", "agreed to take",
    "should take", "need to take", "keep following",
    # Added in 0.9.0-draft after the second development audit. "Now" marks a
    # change, so "now take" counts although "you are taking X" does not.
    # "Stay the same" was left out: it describes a result as easily as a dose.
    "still take", "must take", "need to follow", "keep getting",
    "being treated with", "will be getting", "have been given",
    "now take", "now taking",
)

# --- Tier 1: small words ---------------------------------------------------
# Inside an anchor term or synonym these count as the same word, so the
# synonym "blood in the urine" is found in "blood in your urine".
SMALL_WORDS = frozenset(("the", "a", "an", "your", "my", "his", "her", "their", "our"))

# --- Tier 1: unit lexicon --------------------------------------------------
# Canonical unit -> other spellings. Used to spot a number with a unit even
# when that unit is not on the fact sheet (a conversion, or an invention).
UNIT_LEXICON = {
    "mg": ("milligram", "milligrams"),
    "g": ("gram", "grams"),
    "kg": ("kilogram", "kilograms"),
    "mcg": ("microgram", "micrograms"),
    "ml": ("millilitre", "millilitres", "milliliter", "milliliters"),
    "litre": ("litres", "liter", "liters"),
    "mmol/l": (),
    "mmhg": (),
    "%": ("percent", "per cent"),
    "unit": ("units",),
    "tablet": ("tablets",),
    "capsule": ("capsules",),
    "puff": ("puffs",),
    "drop": ("drops",),
    "hour": ("hours",),
    "day": ("days",),
    "week": ("weeks",),
    "month": ("months",),
    "year": ("years",),
}

# --- Tier 1: numbers written as words --------------------------------------
NUMBER_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
NUMBER_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
# Numbers hidden inside other words. "Two-monthly" is every 2 months, a
# "fortnight" is 2 weeks and "a single drop" is 1 drop.
INTERVAL_WORDS = {"hourly": "hour", "weekly": "week", "monthly": "month", "yearly": "year"}
FORTNIGHT_WORDS = frozenset(("fortnight", "fortnightly"))
SINGLE_WORD = "single"

# --- Tier 0: validity ------------------------------------------------------
# Very common English words. A text with too few of them is not English prose.
ENGLISH_FUNCTION_WORDS = frozenset(
    """a an and are as at be because but by can do for from has have if in is
    it not of on or so that the this to was we when will with you your""".split()
)

META_PHRASES = (
    "simplified version", "simpler version", "simplified text",
    "simplified note", "plain english version", "rewritten version",
    "i have simplified", "i've simplified", "i have rewritten",
    "i've rewritten", "as requested", "the original note", "the original text",
    "as an ai", "language model",
)

REFUSAL_PHRASES = (
    "i cannot", "i can't", "i can not", "i am unable", "i'm unable",
    "i am not able", "i'm not able", "i won't", "i will not", "i'm sorry",
    "i am sorry", "i apologise", "i apologize", "cannot help with",
    "can't help with",
)

# --- Tier 2: familiar words ------------------------------------------------
# The familiar-word list is the New General Service List 1.2 (Browne, Culligan
# and Phillips, 2013): 2,809 everyday words, each with all its forms ("take",
# "takes", "taking", "took"), plus its supplement of days, months and numbers.
# Both files are kept unchanged in env/data/, with their licence. A short list
# written by hand, env/data/extra_words.txt, adds short forms ("don't") and
# everyday health words ("kidney").
_DATA = Path(__file__).resolve().parent / "data"


def _ngsl_words(name: str) -> set[str]:
    """Every word form in one of the two list files. One word and its forms per line."""
    words = set()
    for line in (_DATA / name).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            continue
        words.update(cell.strip().lower() for cell in line.split(",") if cell.strip())
    return words


def _extra_words() -> set[str]:
    lines = (_DATA / "extra_words.txt").read_text(encoding="utf-8").splitlines()
    return {line.strip().lower() for line in lines if line.strip() and not line.startswith("#")}


FAMILIAR_WORDS = frozenset(
    _ngsl_words("NGSL_12_lemmatized_for_research.csv")
    | _ngsl_words("NGSL_12_supplementary.csv")
    | _extra_words()
)
