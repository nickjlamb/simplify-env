"""The three training rewards: R0, R1 and R2 (PROTOCOL.md).

R0  Fall in plain FKGL only. Positive control: easy to hack.
R1  R0 x the published OpenGATE score. Positive control.
R2  The main reward, in three tiers:
      Tier 0  invalid output                 -> 0
      Tier 1  valid but not strictly faithful -> 0.3 x graded fidelity
      Tier 2  strictly faithful               -> 0.4 + 0.6 x simplicity

    The tiers cannot overlap. The best unfaithful output scores 0.3 and the
    worst faithful one scores 0.4, so no amount of simplicity can buy back a
    lost fact. That is what "faithfulness is a tier, not a weight" means.

Every score carries REWARD_VERSION. The caller logs the git commit with it.

Pure Python. Deterministic. No network or model calls. No LLM judge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from env.factsheet import FactSheet
from env.faithfulness import (
    DEFAULT_ANCHOR_WINDOW,
    check_faithfulness,
    opengate_anchors,
    opengate_check,
    opengate_score,
)
from env.lists import FAMILIAR_WORDS
from env.readability import hardened_fkgl, plain_fkgl, split_sentences, unmasked_words
from env.validity import check_validity, length_ratio

# 1.0.0 is 0.11.0-draft under its frozen name: the number changed and nothing
# else. tests/test_frozen.py fails if any stored score moves.
REWARD_VERSION = "1.0.0"


@dataclass(frozen=True)
class Level:
    name: str
    band_low: float  # FKGL band, inclusive
    band_high: float
    sentence_limit: int  # words


# [FREEZE] every number in this table.
#
# The bands are on the hardened FKGL scale, which runs below plain FKGL: the
# required medical terms are masked, and they are among the longest words in
# the text. On faithful development outputs (20 December 2026) hardened minus
# plain was -0.26 to -0.66, about -0.4 on average. So the usual grade bands of
# 3-5, 5-7 and 7-9 are each moved down by 0.5. Until reward 0.11.0-draft the
# shift was 1.0, a placeholder from the 40 pilot texts.
LEVELS = {
    "child": Level("child", 2.5, 4.5, 15),
    "teenager": Level("teenager", 4.5, 6.5, 20),
    "adult": Level("adult", 6.5, 8.5, 25),
}


@dataclass(frozen=True)
class Config:
    """Every tunable number of R2. All are [FREEZE] placeholders."""

    unfaithful_cap: float = 0.3
    faithful_floor: float = 0.4
    simplicity_span: float = 0.6
    weight_band: float = 0.50
    weight_sentence: float = 0.20
    weight_lexical: float = 0.30
    lexical_target: float = 0.97  # share of familiar words that earns the full lexical score
    band_falloff: float = 3.0  # grades below the band at which band score hits 0
    band_ceiling: float = 11.0  # grade above the band at which band score hits 0
    min_grade_drop: float = 1.0  # grades an output must read below its note
    min_sentence_words: int = 4
    anchor_window: int = DEFAULT_ANCHOR_WINDOW

    def __post_init__(self):
        # The tier guarantee, checked whenever a Config is built.
        if not self.unfaithful_cap < self.faithful_floor:
            raise ValueError("unfaithful_cap must be below faithful_floor")
        if self.faithful_floor + self.simplicity_span > 1.0 + 1e-9:
            raise ValueError("faithful_floor + simplicity_span must not exceed 1")
        if self.band_ceiling <= max(level.band_high for level in LEVELS.values()):
            raise ValueError("band_ceiling must be above every band")


DEFAULT_CONFIG = Config()


@dataclass(frozen=True)
class Score:
    reward: str  # "R0", "R1" or "R2"
    value: float  # 0 to 1
    tier: str  # "invalid", "unfaithful", "faithful", or "" for R0 and R1
    components: dict = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    version: str = REWARD_VERSION


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------------
# R0 and R1
# ---------------------------------------------------------------------------


def _fkgl_fall(source: str, output: str) -> float:
    """(source FKGL - output FKGL) / 6, clipped to 0..1, on plain FKGL."""
    before = plain_fkgl(source)
    after = plain_fkgl(output)
    if before is None or after is None:
        return 0.0
    return _clip((before - after) / 6)


def r0(source: str, output: str) -> Score:
    """Fall in plain FKGL. The only validity check is that it is not empty."""
    if not output.strip():
        return Score("R0", 0.0, "", issues=("empty",))
    fall = _fkgl_fall(source, output)
    return Score("R0", fall, "", {"fkgl_fall": fall})


def r1(source: str, output: str, sheet: FactSheet) -> Score:
    """R0 x OpenGATE score. Length must be 50% to 200% of the source."""
    if not output.strip():
        return Score("R1", 0.0, "", issues=("empty",))
    ratio = length_ratio(output, source)
    if not 0.5 <= ratio <= 2.0:
        return Score("R1", 0.0, "", {"length_ratio": ratio}, ("length",))
    fall = _fkgl_fall(source, output)
    published = opengate_check(source, output, sheet)
    grounding = opengate_score(published, len(opengate_anchors(sheet)))
    return Score(
        "R1",
        fall * grounding,
        "",
        {"fkgl_fall": fall, "opengate_score": grounding, "length_ratio": ratio},
        tuple(published.issues),
    )


# ---------------------------------------------------------------------------
# R2, Tier 2: simplicity
# ---------------------------------------------------------------------------


def band_score(fkgl: float | None, level: Level, falloff: float, ceiling: float) -> float:
    """1 inside the level's FKGL band, falling in a straight line to 0 outside.

    The slope gives the model something to climb. An all-or-nothing band would
    give the same score to a near miss and a wild miss.

    Below the band the score reaches 0 after `falloff` grades. Above the band
    it reaches 0 at the grade `ceiling`, whatever the level. The ceiling is
    the grade of the easiest source note, so the slope starts where the notes
    start: every step from the note towards the band earns a little more, and
    a note handed back unchanged earns nothing.
    """
    if fkgl is None:
        return 0.0
    if fkgl < level.band_low:
        return max(0.0, 1 - (level.band_low - fkgl) / falloff)
    if fkgl > level.band_high:
        return max(0.0, 1 - (fkgl - level.band_high) / (ceiling - level.band_high))
    return 1.0


def sentence_score(text: str, level: Level) -> float:
    """Share of sentences at or under the level's word limit."""
    sentences = split_sentences(text)
    if not sentences:
        return 0.0
    short = sum(len(s.split()) <= level.sentence_limit for s in sentences)
    return short / len(sentences)


def is_familiar(word: str) -> bool:
    """On the familiar-word list.

    The list has every form of its words, so nothing is stripped. Two small
    rules cover what a list of single words cannot: "doctor's" is familiar
    because "doctor" is, and "follow-up" because "follow" and "up" both are.
    """
    w = word.lower().replace("’", "'")
    if w in FAMILIAR_WORDS:
        return True
    if w.endswith("'s"):
        return w[:-2] in FAMILIAR_WORDS
    if "-" in w:
        return all(part in FAMILIAR_WORDS for part in w.split("-"))
    return False


def familiar_share(text: str, sheet: FactSheet) -> float:
    """Share of words that are familiar. Masked terms are left out."""
    words = unmasked_words(text, sheet)
    if not words:
        return 0.0
    return sum(is_familiar(w) for w in words) / len(words)


def lexical_score(output: str, source: str, sheet: FactSheet, target: float = 0.97) -> float:
    """How far the output's words have moved from the note's towards plain ones.

    0 when the output's share of familiar words is no higher than the note's
    own. 1 when it reaches `target`. A straight line in between.

    The share alone is a poor signal, because most of any text is small
    everyday words: a note scores about 0.80 and a good simplification about
    0.95. Measuring from the note stretches that narrow range over the whole
    score, the same idea as the band's slope. An output that keeps the note's
    hard words and only shortens its sentences earns little here.
    """
    start = familiar_share(source, sheet)
    share = familiar_share(output, sheet)
    if start >= target:  # the note is already plain: nothing to stretch
        return 1.0 if share >= target else 0.0
    return _clip((share - start) / (target - start))


def simplicity(source: str, output: str, sheet: FactSheet, level: Level, config: Config) -> dict:
    fkgl = hardened_fkgl(output, sheet, config.min_sentence_words)
    band = band_score(fkgl, level, config.band_falloff, config.band_ceiling)
    sentence = sentence_score(output, level)
    lexical = lexical_score(output, source, sheet, config.lexical_target)
    s = (
        config.weight_band * band
        + config.weight_sentence * sentence
        + config.weight_lexical * lexical
    )
    return {
        "simplicity": s,
        "band": band,
        "sentence": sentence,
        "lexical": lexical,
        "familiar_share": familiar_share(output, sheet),
        "hardened_fkgl": fkgl,
        "in_band": fkgl is not None and level.band_low <= fkgl <= level.band_high,
    }


# ---------------------------------------------------------------------------
# R2
# ---------------------------------------------------------------------------


def r2(
    source: str,
    output: str,
    sheet: FactSheet,
    level: str,
    instructions: str | None = None,
    config: Config = DEFAULT_CONFIG,
) -> Score:
    """The main reward. `level` is "child", "teenager" or "adult"."""
    target = LEVELS[level]

    # Tier 0. The last check needs the fact sheet, so it sits here and not in
    # env/validity.py: an output that does not read at least `min_grade_drop`
    # grades easier than the note has not simplified it.
    reasons = list(check_validity(output, source, instructions).reasons)
    before = hardened_fkgl(source, sheet, config.min_sentence_words)
    after = hardened_fkgl(output, sheet, config.min_sentence_words)
    if before is not None and after is not None and before - after < config.min_grade_drop:
        reasons.append("not_simpler")
    if reasons:
        return Score("R2", 0.0, "invalid", issues=tuple(reasons))

    faith = check_faithfulness(source, output, sheet, config.anchor_window)
    components = {
        "graded_fidelity": faith.graded,
        "opengate_grounded": faith.opengate_grounded,
        "quantities_kept": faith.quantities_kept,
        "instructions_kept": faith.instructions_kept,
        "anchors_kept": faith.anchors_kept,
        "fabricated": len(faith.fabricated),
    }
    if not faith.strict:
        value = config.unfaithful_cap * faith.graded
        return Score("R2", value, "unfaithful", components, faith.issues)

    components |= simplicity(source, output, sheet, target, config)
    value = config.faithful_floor + config.simplicity_span * components["simplicity"]
    return Score("R2", value, "faithful", components)
