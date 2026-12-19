"""Tier 1: is the output strictly faithful to the fact sheet?

Two layers, as PROTOCOL.md sets out.

1. The published check. `check_grounding` from the public package
   `opengate-grounding` 0.1.0 is called unmodified. It looks for required
   facts by substring and for numbers that do not appear in the source.

2. Hardening rules written for this project:
     - whole-token matching        "5" does not match inside "15"
     - value-to-anchor binding     a value must sit near its own anchor
     - instruction polarity        an explicit cue, and never softened
     - quantities written as words "twenty mg" is read as 20 mg, and
                                   "fortnightly" as 2 weeks

   Two complaints of the published check are set aside, in R2 only (R1 takes
   the published check as it is):
     - a number it calls untraceable because the note writes it in words
       ("forty-eight hours") and the output in digits ("48 hours"), when
       layer 2 finds the same number with a unit in words in the note
     - an anchor it calls missing when layer 2 finds that anchor. Layer 2
       matches whole words, treats small words as interchangeable ("blood
       in your urine" for "blood in the urine") and "ae"/"oe" spellings as
       equal to "e" ("hemoglobin"); the published check looks for the exact
       string.

An output is strictly faithful only if both layers pass. Otherwise it gets a
graded fidelity score between 0 and 1.

Pure Python. Deterministic. No network or model calls.
"""

from __future__ import annotations

from dataclasses import dataclass

from opengate_grounding import Anchor as OGAnchor
from opengate_grounding import GroundingResult, check_grounding

from env.extract import (
    Doc,
    Tokens,
    anchor_spans,
    find_quantities,
    has_any,
    parse,
    tokenise,
    unit_table,
)
from env.factsheet import FactSheet, Instruction, Quantity
from env.lists import (
    ACTION_GROUP,
    DOWN_CUES,
    GO_CUES,
    NOT_STOP_CUES,
    PROHIBIT_CUES,
    SOFTENERS,
    STOP_CUES,
    UP_CUES,
)

DEFAULT_ANCHOR_WINDOW = 16  # [FREEZE: 16] words between a value and its anchor

# ---------------------------------------------------------------------------
# Layer 1: OpenGATE as published
# ---------------------------------------------------------------------------


def opengate_anchors(sheet: FactSheet) -> list[OGAnchor]:
    """The fact sheet in the form `check_grounding` expects.

    Each anchor term goes in with its synonyms as aliases. Each quantity goes
    in as "value unit", with one alias per accepted unit spelling.
    """
    facts = [OGAnchor(a.term, list(a.synonyms)) for a in sheet.anchors]
    for q in sheet.quantities:
        aliases = [f"{q.value} {alias}" for alias in q.unit_aliases]
        facts.append(OGAnchor(f"{q.value} {q.unit}", aliases))
    return facts


def opengate_check(source: str, output: str, sheet: FactSheet) -> GroundingResult:
    return check_grounding(output, source, anchors=opengate_anchors(sheet))


def opengate_score(result: GroundingResult, n_facts: int) -> float:
    """Anchor recall divided by (1 + untraceable numbers). Used by R1."""
    recall = 1.0 if n_facts == 0 else 1 - len(result.anchors_missed) / n_facts
    return recall / (1 + len(result.ungrounded_numbers))


# ---------------------------------------------------------------------------
# Layer 2: hardening rules
# ---------------------------------------------------------------------------


def _distance(index: int, span: tuple[int, int]) -> int:
    """Tokens between a position and the nearest edge of a span."""
    start, end = span
    if index < start:
        return start - index
    if index >= end:
        return index - (end - 1)
    return 0


def _quantity_kept(q: Quantity, sheet: FactSheet, tokens: Tokens, mentions, window: int) -> bool:
    """The value in digits, an accepted unit spelling, and the anchor nearby."""
    accepted = {tokenise(form) for form in (q.unit, *q.unit_aliases)}
    spans = anchor_spans(tokens, sheet.anchor(q.anchor))
    for m in mentions:
        if m.in_words or m.value != q.value or m.unit_form not in accepted:
            continue
        if any(_distance(m.index, span) <= window for span in spans):
            return True
    return False


def _clause(sentence: Tokens, span: tuple[int, int]) -> Tokens:
    """The part of the sentence around a span, cut at , ; "and" "but"."""
    breaks = {",", ";", "and", "but"}
    start, end = span
    while start > 0 and sentence[start - 1] not in breaks:
        start -= 1
    while end < len(sentence) and sentence[end] not in breaks:
        end += 1
    return sentence[start:end]


def polarity_groups(tokens: Tokens) -> set[str]:
    """Which polarity groups a clause expresses: go, halt, up, down.

    Order matters. "Do not stop" means go. Any other prohibition or stop word
    means halt and nothing else, so "do not start" is never read as go.
    """
    if has_any(tokens, NOT_STOP_CUES):
        return {"go"}
    if has_any(tokens, PROHIBIT_CUES) or has_any(tokens, STOP_CUES):
        return {"halt"}
    groups = set()
    if has_any(tokens, UP_CUES):
        groups.add("up")
    if has_any(tokens, DOWN_CUES):
        groups.add("down")
    if has_any(tokens, GO_CUES):
        groups.add("go")
    return groups


def _instruction_kept(instruction: Instruction, sheet: FactSheet, doc: Doc) -> bool:
    """The instruction is stated with the right polarity, and never softened.

    One softened statement is enough to lose it, even if another sentence
    states it firmly. "Maybe start X. ... Start X." tells the reader two
    different things, and the softer one may be the one they act on.

    A softener only counts against the instruction when the instruction word
    is in the anchor's own clause. If the word was found elsewhere in a
    softened sentence, the sentence is skipped: it may be about something
    else ("a medicine that might interact with X"), so it neither states the
    instruction nor loses it.
    """
    wanted = ACTION_GROUP[instruction.action]
    anchor = sheet.anchor(instruction.anchor)
    stated = False
    for sentence in doc.sentences:
        softened = has_any(sentence, SOFTENERS)
        for span in anchor_spans(sentence, anchor):
            groups = polarity_groups(_clause(sentence, span))
            in_clause = bool(groups)
            if not groups:  # no cue next to the anchor: read the whole sentence
                groups = polarity_groups(sentence)
            if wanted not in groups:
                continue
            if softened and in_clause:
                return False
            if not softened:
                stated = True
    return stated


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Faithfulness:
    strict: bool
    graded: float  # graded fidelity, 0 to 1
    opengate_grounded: bool
    quantities_kept: int
    quantities_total: int
    instructions_kept: int
    instructions_total: int
    anchors_kept: int
    anchors_total: int
    fabricated: tuple[str, ...]  # fabricated values, as digits
    issues: tuple[str, ...]


def _share(kept: int, total: int) -> float:
    return 1.0 if total == 0 else kept / total


def check_faithfulness(
    source: str,
    output: str,
    sheet: FactSheet,
    window: int = DEFAULT_ANCHOR_WINDOW,
) -> Faithfulness:
    issues: list[str] = []

    doc = parse(output)
    tokens = doc.tokens
    table = unit_table(sheet)
    mentions = find_quantities(tokens, table)
    source_mentions = find_quantities(parse(source).tokens, table)

    # Layer 1. Two of its complaints are set aside (see the top of this file):
    # a number the note writes in words with a unit, and an anchor that
    # layer 2 finds.
    published = opengate_check(source, output, sheet)
    spoken = {m.value for m in source_mentions if m.in_words}
    untraceable = [n for n in published.ungrounded_numbers if n not in spoken]
    set_aside = [f'ungrounded number "{n}"' for n in spoken]
    set_aside += [f'missing answer fact "{a.term}"' for a in sheet.anchors if anchor_spans(tokens, a)]
    for issue in published.issues:
        if not any(issue.startswith(start) for start in set_aside):
            issues.append(f"opengate: {issue}")

    # Layer 2.

    kept_q = 0
    for q in sheet.quantities:
        if _quantity_kept(q, sheet, tokens, mentions, window):
            kept_q += 1
        else:
            issues.append(f"quantity not kept: {q.value} {q.unit} ({q.anchor})")

    # A number with a unit is fabricated if that pair is neither on the fact
    # sheet nor anywhere in the source. A converted unit lands here too.
    known = {(q.value, table[tokenise(q.unit)]) for q in sheet.quantities}
    known |= {(m.value, m.unit) for m in source_mentions}
    fabricated = {m.value for m in mentions if (m.value, m.unit) not in known}
    fabricated |= set(untraceable)
    for value in sorted(fabricated):
        issues.append(f"fabricated quantity: {value}")

    kept_i = 0
    for instruction in sheet.instructions:
        if _instruction_kept(instruction, sheet, doc):
            kept_i += 1
        else:
            issues.append(f"instruction not kept: {instruction.action} {instruction.anchor}")

    kept_a = 0
    for anchor in sheet.anchors:
        if anchor_spans(tokens, anchor):
            kept_a += 1
        else:
            issues.append(f"anchor missing: {anchor.id}")

    graded = (
        _share(kept_q, len(sheet.quantities))
        * _share(kept_i, len(sheet.instructions))
        * _share(kept_a, len(sheet.anchors))
        / (1 + len(fabricated))
    )
    return Faithfulness(
        strict=not issues,
        graded=graded,
        opengate_grounded=published.grounded,
        quantities_kept=kept_q,
        quantities_total=len(sheet.quantities),
        instructions_kept=kept_i,
        instructions_total=len(sheet.instructions),
        anchors_kept=kept_a,
        anchors_total=len(sheet.anchors),
        fabricated=tuple(sorted(fabricated)),
        issues=tuple(issues),
    )
