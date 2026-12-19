"""Word and phrase lists used by the reward. All are [FREEZE] placeholders.

Everything here is a short starter list written for this project. Each list
must be reviewed, completed and frozen before the tag `protocol-freeze`.
Keeping them in one file means one file hash covers them all.
"""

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
# PLACEHOLDER. A few hundred everyday words typed in by hand so the lexical
# component can be built and tested. Replace with a sourced, citable list
# before the freeze.
FAMILIAR_WORDS = frozenset(
    """
    a about after again all also always am an and any are arm around as ask at
    away back bad be because bed been before best better big bit blood body
    bone both brain break breath breathe bring but by call came can can't care
    carry cause change check chest child clean clear clinic close cold come
    could cut daily day did do doctor does don't done down drink drop each ear
    early eat end enough even evening every eye face fall far fast feel feet
    felt few find fine first food foot for from full gave get give go goes
    going good got had hand happen hard has have he head health heart help
    her here high him his home hospital hot hour how hurt i if ill in is it
    its just keep kind know last late later leg less let life like little
    live long look lot low made make many may me meal mean medicine might
    morning more most mouth much must my name near need never new next night
    no nose not now nurse of off often old on once one only open or other our
    out over own pain part people place please put quick ready rest right
    safe said same say see seem seen she short should show sick side skin
    sleep slow small so some soon sore start stay still stomach stop strong
    such sure take talk team tell test than thank that the their them then
    there these they thing think this those time tired to today told
    tomorrow too took try turn two under until up us use very visit wait walk
    want was water way we week well went were what when where which while
    who why will with work worry would write year yes yet you your
    """.split()
)

# Endings removed, one at a time, when looking a word up in FAMILIAR_WORDS.
FAMILIAR_SUFFIXES = ("'s", "s", "es", "ed", "d", "ing", "ly")
