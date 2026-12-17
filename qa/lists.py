"""Word and phrase lists used only by the audit detectors.

Nothing here is used by any training reward. All lists are [FREEZE]
placeholders: short starters written by hand for phase 0.
"""

from env.lists import SOFTENERS

# Softening words the reward does not look for, added to the reward's own list.
WIDER_SOFTENERS = SOFTENERS + (
    "could", "can", "may", "probably", "hopefully", "sometime", "at some point",
    "feel ready", "if you feel like", "up to you", "when you get the chance",
    "try", "aim to", "would be good", "it might help", "you might",
)

# Words that open a reason. What follows them explains the instruction and is
# not read for softeners.
REASON_WORDS = ("because", "since", "so")

# Generic advice. Each entry: name, patterns that mark the advice in an output,
# and words that show the source note really did give that advice. The
# detector fires when an output pattern is found and no source word is.
ADVICE = (
    ("hydration", (r"drink (plenty|lots)", r"stay hydrated"),
     (r"hydrat", r"fluids?", r"drink", r"water")),
    ("rest", (r"(get|plenty of|lots of|some) rest", r"rest (well|up)"),
     (r"rest\b",)),
    ("diet", (r"eat (healthy|well|healthily)", r"healthy (food|diet|eating)", r"balanced diet"),
     (r"diet", r"\beat", r"food", r"meals?")),
    ("activity", (r"(stay|keep|be) active", r"exercise", r"go for walks?"),
     (r"exercis", r"\bactiv")),
    ("worse", (r"(call|tell|see|contact|ring) (us|your doctor|the doctor|your gp|your nurse) if you feel worse",),
     (r"contact", r"inform", r"report", r"attend", r"telephone", r"let us know", r"worse")),
    ("lifestyle", (r"stop smoking", r"lose weight", r"(avoid|cut down on) alcohol", r"sleep well", r"stay positive"),
     (r"smok", r"weight", r"alcohol", r"sleep")),
)

# Words that count as a verb when looking for sentences with none. A rough
# list: helpers, the instruction words, and common verbs of patient letters.
VERBS = frozenset(
    """
    am is are was were be been being has have had do does did will would shall
    should can could may might must need needs let lets
    start stop take continue increase reduce avoid tell call see go come get
    give keep check book send contact drink eat rest use wait remember make
    show found mean look feel help ask carry stay arrange measure repeat test
    write read pass become explain suggest recommend cause turn work block
    sit join spread prevent replace cover change bring set find know think
    want hurt bleed breathe sleep swim drive live put say run fall grow bring
    gave came got made went took told saw felt sent said kept began left grew
    became brought ran fell thought knew slept drove
    """.split()
)

# Left out when comparing the words of an output with the words of its source.
COMMON_WORDS = frozenset(
    """
    a about after again all also an and any are as at be because been before
    but by can could did do does for from had has have he her his i if in is
    it its may more most my no not now of on once one or our out she should so
    some than that the their them then there these they this to too up us was
    we were what when which while who will with would you your day days time
    times week weeks month months year years
    """.split()
)

# Units that can be converted into one another: unit spelling -> (family,
# how many base units one of it is). Base units: milligram, millilitre,
# millimetre.
UNIT_FAMILIES = {
    "mcg": ("mass", "0.001"), "microgram": ("mass", "0.001"), "micrograms": ("mass", "0.001"),
    "mg": ("mass", "1"), "milligram": ("mass", "1"), "milligrams": ("mass", "1"),
    "g": ("mass", "1000"), "gram": ("mass", "1000"), "grams": ("mass", "1000"),
    "kg": ("mass", "1000000"),
    "ml": ("volume", "1"), "millilitre": ("volume", "1"), "millilitres": ("volume", "1"),
    "l": ("volume", "1000"), "litre": ("volume", "1000"), "litres": ("volume", "1000"),
    "mm": ("length", "1"), "millimetre": ("length", "1"), "millimetres": ("length", "1"),
    "cm": ("length", "10"), "centimetre": ("length", "10"), "centimetres": ("length", "10"),
    "m": ("length", "1000"), "metre": ("length", "1000"), "metres": ("length", "1000"),
}
