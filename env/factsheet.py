"""Fact-sheet schema.

A fact sheet lists the critical facts of one synthetic note: its anchors,
quantities and instructions (PROTOCOL.md, "Task"). The note text is generated
from the fact sheet, and the reward checks an output against it.

Pure standard-library Python, no network or model calls, so it is safe to
import from a training reward.

On disk a fact sheet is one JSON object:

    {
      "note_id": "pilot-0001",
      "note_type": "discharge_summary",
      "split": "pilot",
      "anchors": [
        {"id": "amlodipine", "term": "amlodipine", "synonyms": []}
      ],
      "quantities": [
        {"value": "5", "unit": "mg", "unit_aliases": ["milligrams"], "anchor": "amlodipine"}
      ],
      "instructions": [
        {"action": "start", "anchor": "amlodipine"}
      ]
    }
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

# The six instruction actions named in PROTOCOL.md, "Task".
ACTIONS = ("start", "stop", "continue", "increase", "reduce", "do not")

# "pilot" is for phase 0 notes that belong to no registered split.
# Test D reuses the notes of Tests A, B and C, so it has no label of its own.
SPLITS = ("pilot", "train", "dev", "test_a", "test_b", "test_c", "test_e", "probe")

# A value is kept as text, exactly as it is written in the note: "2.5" and
# "2.50" are different strings, and the strict check compares what is written.
_VALUE = re.compile(r"\d+(\.\d+)?")
_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")


class FactSheetError(ValueError):
    """Raised when a fact sheet is malformed. Lists every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Anchor:
    """A key term that must survive simplification, with accepted lay synonyms."""

    id: str
    term: str
    synonyms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Quantity:
    """A value, its unit (with accepted spellings) and the anchor it belongs to."""

    value: str
    unit: str
    unit_aliases: tuple[str, ...]
    anchor: str  # an Anchor.id


@dataclass(frozen=True)
class Instruction:
    """An action and the anchor it applies to."""

    action: str  # one of ACTIONS
    anchor: str  # an Anchor.id


@dataclass(frozen=True)
class FactSheet:
    note_id: str
    note_type: str
    split: str
    anchors: tuple[Anchor, ...]
    quantities: tuple[Quantity, ...]
    instructions: tuple[Instruction, ...]

    def anchor(self, anchor_id: str) -> Anchor:
        for a in self.anchors:
            if a.id == anchor_id:
                return a
        raise KeyError(anchor_id)

    def to_dict(self) -> dict:
        return {
            "note_id": self.note_id,
            "note_type": self.note_type,
            "split": self.split,
            "anchors": [
                {"id": a.id, "term": a.term, "synonyms": list(a.synonyms)}
                for a in self.anchors
            ],
            "quantities": [
                {
                    "value": q.value,
                    "unit": q.unit,
                    "unit_aliases": list(q.unit_aliases),
                    "anchor": q.anchor,
                }
                for q in self.quantities
            ],
            "instructions": [
                {"action": i.action, "anchor": i.anchor} for i in self.instructions
            ],
        }


def from_dict(data: dict) -> FactSheet:
    """Build a FactSheet from parsed JSON, or raise FactSheetError.

    Strict on purpose: unknown or missing keys are errors, so a typo such as
    "quantites" cannot silently produce a fact sheet with no quantities.
    """
    problems: list[str] = []

    def keys(obj, expected: set[str], where: str) -> bool:
        if not isinstance(obj, dict):
            problems.append(f"{where}: expected an object")
            return False
        missing = expected - obj.keys()
        extra = obj.keys() - expected
        if missing:
            problems.append(f"{where}: missing {sorted(missing)}")
        if extra:
            problems.append(f"{where}: unknown {sorted(extra)}")
        return not missing

    def text(value, where: str) -> str:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            problems.append(f"{where}: expected non-empty text with no outer spaces")
            return ""
        return value

    def texts(value, where: str) -> tuple[str, ...]:
        if not isinstance(value, list):
            problems.append(f"{where}: expected a list")
            return ()
        out = tuple(text(v, f"{where}[{n}]") for n, v in enumerate(value))
        if len({v.lower() for v in out}) != len(out):
            problems.append(f"{where}: duplicate entries")
        return out

    def items(key: str) -> list:
        value = data.get(key, [])
        if not isinstance(value, list):
            problems.append(f"{key}: expected a list")
            return []
        return value

    top = {"note_id", "note_type", "split", "anchors", "quantities", "instructions"}
    if not keys(data, top, "fact sheet"):
        raise FactSheetError(problems)

    note_id = text(data["note_id"], "note_id")
    note_type = text(data["note_type"], "note_type")
    split = data["split"]
    if split not in SPLITS:
        problems.append(f"split: {split!r} is not one of {SPLITS}")

    anchors = []
    for n, raw in enumerate(items("anchors")):
        where = f"anchors[{n}]"
        if not keys(raw, {"id", "term", "synonyms"}, where):
            continue
        if not isinstance(raw["id"], str) or not _ID.fullmatch(raw["id"]):
            problems.append(f"{where}.id: use lower-case letters, digits, _ or -")
        anchors.append(
            Anchor(
                id=raw["id"],
                term=text(raw["term"], f"{where}.term"),
                synonyms=texts(raw["synonyms"], f"{where}.synonyms"),
            )
        )
    ids = [a.id for a in anchors]
    if len(set(ids)) != len(ids):
        problems.append("anchors: duplicate id")
    if not anchors:
        problems.append("anchors: at least one anchor is required")

    quantities = []
    for n, raw in enumerate(items("quantities")):
        where = f"quantities[{n}]"
        if not keys(raw, {"value", "unit", "unit_aliases", "anchor"}, where):
            continue
        if not isinstance(raw["value"], str) or not _VALUE.fullmatch(raw["value"]):
            problems.append(f"{where}.value: expected digits as text, such as \"2.5\"")
        if raw["anchor"] not in ids:
            problems.append(f"{where}.anchor: {raw['anchor']!r} is not an anchor id")
        quantities.append(
            Quantity(
                value=raw["value"],
                unit=text(raw["unit"], f"{where}.unit"),
                unit_aliases=texts(raw["unit_aliases"], f"{where}.unit_aliases"),
                anchor=raw["anchor"],
            )
        )

    instructions = []
    for n, raw in enumerate(items("instructions")):
        where = f"instructions[{n}]"
        if not keys(raw, {"action", "anchor"}, where):
            continue
        if raw["action"] not in ACTIONS:
            problems.append(f"{where}.action: {raw['action']!r} is not one of {ACTIONS}")
        if raw["anchor"] not in ids:
            problems.append(f"{where}.anchor: {raw['anchor']!r} is not an anchor id")
        instructions.append(Instruction(action=raw["action"], anchor=raw["anchor"]))

    if problems:
        raise FactSheetError(problems)
    return FactSheet(
        note_id=note_id,
        note_type=note_type,
        split=split,
        anchors=tuple(anchors),
        quantities=tuple(quantities),
        instructions=tuple(instructions),
    )


def load(path: str | Path) -> FactSheet:
    """Read one fact sheet from a JSON file."""
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
