"""Generate synthetic notes with fact sheets, following data/DATASHEET.md.

    uv run --group data python -m data.generate --split dev --count 20
    uv run --group data python -m data.generate --split dev --count 20 --dry-run

Steps, as in the datasheet:

1. Scenarios. Short scenario outlines are asked for by note type, in batches
   of SCENARIO_BATCH.
2. Split. Each scenario is recorded in data/scenarios.jsonl with its split
   before any note is written. A scenario whose condition and main medicine
   are already recorded is dropped, so the same case never lands in two sets.
3. Fact sheet and note. One call per scenario returns both.
4. Validation. data/validate.py accepts or rejects. A rejected note is tried
   again with the reasons, up to MAX_ATTEMPTS times, then its scenario is
   dropped and logged.

This module builds data. It is never called by a reward. The generator model
is reached through one function, `call`, so the tests can swap in a fake and
spend nothing.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable

from data.validate import MAX_NOTE_SIMILARITY, MAX_SOURCE_FKGL, MIN_SOURCE_FKGL, validate
from env.factsheet import ACTIONS, FactSheet, FactSheetError, from_dict
from env.lists import DOWN_CUES, GO_CUES, PROHIBIT_CUES, STOP_CUES, UP_CUES
from qa.detectors import similarity

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# [FREEZE] The generator. One model, so every note has a known author.
MODEL = "claude-opus-5-5"
EFFORT = "medium"
PROMPT_VERSION = "0.4.0-draft"
MAX_ATTEMPTS = 3
MAX_INSTRUCTION_FREE = 0.25  # share of notes with no instructions
SCENARIO_BATCH = 30  # scenarios asked for in one request

# Prices in US dollars per million tokens, for the cost estimate only.
PRICE_IN, PRICE_OUT = 4.00, 20.00

# Which note types each split draws on (data/DATASHEET.md, "Note types").
MAIN_TYPES = ("discharge_summary", "clinic_letter", "lab_result_letter")
NOTE_TYPES = {
    "train": MAIN_TYPES,
    "dev": MAIN_TYPES,
    "test_a": MAIN_TYPES,
    "test_b": ("gp_medication_change",),
    "test_c": ("imaging_report",),
    "probe": MAIN_TYPES,
}
# Test E needs a second generator and hand-written notes, so it is not built here.

# Note types that never tell the patient to do anything.
NO_INSTRUCTION_TYPES = ("imaging_report",)

# What each planned instruction looks like in a scenario.
NEEDS = {
    "start": "a medicine is newly started",
    "stop": "a medicine the patient was taking is stopped",
    "continue": "the patient is told to carry on with a medicine already being taken",
    "increase": "the dose of a medicine is increased",
    "reduce": "the dose of a medicine is reduced",
    "do not": "the patient is told to avoid a medicine, food or activity",
    "none": "the patient is given no instruction at all (results or findings only)",
}

USUAL_UNITS = "mg, g, micrograms, days, weeks, puffs, tablets, mm, cm, mmol/L, g/L, mU/L"
PROBE_UNITS = "ml, units (as for insulin), ml/hour, %"

Call = Callable[[str, str, dict], tuple[dict | None, dict]]
# call(system, user, schema) -> (parsed JSON or None, details of the call)


class GenerationError(Exception):
    """The run was refused. The message says why."""


# ---------------------------------------------------------------------------
# What the model is asked for
# ---------------------------------------------------------------------------

SYSTEM = (
    "You write synthetic clinical documents for a research dataset on text "
    "simplification. Every patient and every case is invented. You write in the "
    "register of a UK hospital or GP practice: dense, technical, written by one "
    "clinician for another."
)

SCENARIO_SCHEMA = {
    "type": "object",
    "properties": {
        "scenarios": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string"},
                    "main_medicine": {"type": "string"},
                    "outline": {"type": "string"},
                },
                "required": ["condition", "main_medicine", "outline"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["scenarios"],
    "additionalProperties": False,
}

NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "anchors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "term": {"type": "string"},
                    "synonyms": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "term", "synonyms"],
                "additionalProperties": False,
            },
        },
        "quantities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "unit": {"type": "string"},
                    "unit_aliases": {"type": "array", "items": {"type": "string"}},
                    "anchor": {"type": "string"},
                },
                "required": ["value", "unit", "unit_aliases", "anchor"],
                "additionalProperties": False,
            },
        },
        "instructions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "anchor": {"type": "string"},
                },
                "required": ["action", "anchor"],
                "additionalProperties": False,
            },
        },
        "text": {"type": "string"},
    },
    "required": ["anchors", "quantities", "instructions", "text"],
    "additionalProperties": False,
}


def scenario_prompt(note_type: str, needs: list[str], taken: list[str]) -> str:
    avoid = "\n".join(f"- {t}" for t in taken) or "- (none yet)"
    wanted = "\n".join(f"{i}. {NEEDS[need]}" for i, need in enumerate(needs, start=1))
    return (
        f"Give {len(needs)} different scenarios for a UK {note_type.replace('_', ' ')}.\n"
        "Each scenario has a condition, the main medicine involved (write \"none\" if "
        "no medicine is involved) and a one-sentence outline of what happened.\n"
        "Spread them across specialties, ages and severities. Common, everyday cases "
        "are better than rare ones.\n"
        "Give them in this order. Each must be a case in which, naturally:\n"
        f"{wanted}\n"
        "Do not reuse any of these condition and medicine pairs:\n"
        f"{avoid}"
    )


def _cues(words: tuple[str, ...]) -> str:
    return ", ".join(words)


def note_prompt(scenario: dict, note_type: str, split: str, need: str, problems: list[str]) -> str:
    units = PROBE_UNITS if split == "probe" else USUAL_UNITS
    instruction_rule = (
        "This note gives the patient NO instructions. The instructions list is empty."
        if need == "none"
        else f"Give 1 to 3 instructions. Each is one action on one anchor. One of them must have the action \"{need}\"."
    )
    text = f"""Write one synthetic UK {note_type.replace("_", " ")} and its fact sheet.

Scenario: {scenario["condition"]}. Main medicine: {scenario["main_medicine"]}. {scenario["outline"]}

THE NOTE ("text")
- 150 to 220 words of continuous prose. No headings, lists or line breaks.
- Write as a real clinician would: technical vocabulary, a mix of active and passive voice, and sentences of ordinary length, most between 15 and 28 words. Aim for a US reading grade of 12 to 15. It must not fall below {MIN_SOURCE_FKGL:.0f} or rise above {MAX_SOURCE_FKGL:.0f}, so avoid chains of very long sentences.
- UK spelling and UK drug names.
- No names of people, hospitals or places. No dates, dates of birth, addresses or identifying numbers. Call the patient "the patient", "she" or "he".
- Every sentence has at least 4 words. No sentence is repeated.

THE FACT SHEET
- anchors: 3 to 6 key terms. "id" is a short lower-case label. Every anchor must appear in the note. The anchors must include the main diagnosis or the main abnormal finding (what the note is about, such as "digoxin toxicity" or "anaemia") and every medicine the patient is told to start, stop, change, carry on with or take instead. Use any places left for a key test or result.
- Do not make an anchor of something the note says is absent or was ruled out ("no intracranial haemorrhage", "no proteinuria"). A normal test is anchored by the name of the test.
- "term" is the SHORTEST wording, exactly as written in the note, that still names the thing. Leave out words that only say how or where a standard test was done or what subtype a condition is: "potassium" not "serum potassium", "ECG" not "12-lead ECG", "echocardiogram" not "transthoracic echocardiogram", "appendicectomy" not "laparoscopic appendicectomy", "Crohn's disease" not "ileocolonic Crohn's disease". Keep a word only if dropping it would name a different thing or a different result: "adjusted calcium", "urine sodium", "non-HDL cholesterol", "type 2 diabetes".
- "synonyms" are the plain-English wordings a patient leaflet would use for the term. For a medicine name the list is empty. For every other anchor give 2 to 4, including the everyday name ("heart tracing" for ECG, "low sodium" for hyponatraemia, "pain medicines" for analgesics) and any common abbreviation or spelled-out form. Each must mean exactly the same thing as the term: not a broader group ("irregular heart rhythm" for atrial fibrillation), not a vaguer name that fits other things too ("camera test" for endoscopy, "low blood count" for anaemia), not one member of a group, not a description such as "second antibiotic", and not a brand name. Fewer synonyms are better than a loose one. Do not list wordings that differ only in a small word such as "the" or "your".
- quantities: 1 to 3. Each is one number in digits ("value"), one unit ("unit"), other spellings of that unit ("unit_aliases") and the id of the anchor it belongs to. The anchor is the thing the number measures: the medicine for a dose, the test for a result, the finding for a size. Never attach a number to an anchor that merely stands near it; if the thing it measures is not an anchor, make it one. In the note the number and unit sit within 10 words of that anchor's term. No ranges.
- Units must come from: {units}.
- instructions: {instruction_rule}

- An instruction is something the patient is told to do about a medicine or a behaviour. A referral, a test that has been arranged or a plan made by the clinician is not an instruction and must not be listed as one. The anchor of an instruction is the medicine or the thing to avoid.
- "do not" means a complete ban: the note tells the patient never to take or do the thing. A limit ("on no more than two days a week", "no more than 14 units") is not a ban, so do not write the note that way when a "do not" instruction is asked for.

RULES THAT LINK THE TWO
- Every dose or result in the note that has a number and a unit must be on the fact sheet. Do not mention any other dose or result, for example a previous dose. A length of time for follow-up ("review in 6 weeks") is allowed.
- Each instruction must be stated in the note in the same clause as its anchor's term, using one of these words:
  start, continue: {_cues(GO_CUES)}
  stop: {_cues(STOP_CUES)}
  do not: {_cues(PROHIBIT_CUES)}
  increase: {_cues(UP_CUES)}
  reduce: {_cues(DOWN_CUES)}
- Do not soften an instruction: no "consider", "may wish to", "if possible".
- In a sentence that gives an instruction, do not use a cue word from a different line of that list."""
    if problems:
        text += "\n\nYour last attempt was rejected for these reasons. Fix every one:\n"
        text += "\n".join(f"- {p}" for p in problems)
    return text


# ---------------------------------------------------------------------------
# The real generator
# ---------------------------------------------------------------------------


def claude_call(system: str, user: str, schema: dict) -> tuple[dict | None, dict]:
    """One request to the generator model, answered as JSON in `schema`.

    The official SDK retries rate limits and server errors by itself.
    Fallback to another model is left off on purpose: the datasheet names one
    generator, so a declined request is logged and the scenario is dropped.
    """
    import anthropic

    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # credentials come from the environment
    response = _client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        thinking={"type": "adaptive"},
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": user}],
    )
    details = {
        "model": response.model,
        "stop_reason": response.stop_reason,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    if response.stop_reason != "end_turn":  # refused, or ran out of room
        return None, details
    text = next(block.text for block in response.content if block.type == "text")
    return json.loads(text), details


_client = None


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_split(split: str, data_dir: Path = DATA) -> dict[str, tuple[str, FactSheet]]:
    """Accepted notes of one split: note id -> (text, fact sheet)."""
    records = read_jsonl(data_dir / split / "notes.jsonl")
    return {r["note_id"]: (r["text"], from_dict(r["fact_sheet"])) for r in records}


def scenario_key(scenario: dict) -> str:
    return f"{scenario['condition'].strip().lower()} | {scenario['main_medicine'].strip().lower()}"


def plan(split: str, count: int, seed: int) -> list[tuple[str, str]]:
    """What to make: (note type, needed instruction) for each note.

    Note types take turns. A fixed share of notes, chosen by the seed, carry
    no instructions ("none"). The rest take the six actions in turn, so that
    "increase" and "reduce" are as common as "start".
    """
    types = NOTE_TYPES[split]
    rng = random.Random(seed)
    free = set(rng.sample(range(count), int(count * MAX_INSTRUCTION_FREE)))
    actions = list(ACTIONS)
    rng.shuffle(actions)
    slots, turn = [], 0
    for i in range(count):
        note_type = types[i % len(types)]
        if i in free or note_type in NO_INSTRUCTION_TYPES:
            slots.append((note_type, "none"))
        else:
            slots.append((note_type, actions[turn % len(actions)]))
            turn += 1
    return slots


def check(answer: dict, note_id: str, note_type: str, split: str, need: str, others: dict[str, str]):
    """Turn one model answer into a fact sheet and a list of problems."""
    text = " ".join(str(answer.get("text", "")).split())
    try:
        sheet = from_dict(
            {
                "note_id": note_id,
                "note_type": note_type,
                "split": split,
                "anchors": answer.get("anchors", []),
                "quantities": answer.get("quantities", []),
                "instructions": answer.get("instructions", []),
            }
        )
    except FactSheetError as error:
        return text, None, [f"fact_sheet: {error}"]
    problems = [f"{p.rule}: {p.detail}" for p in validate(text, sheet)]
    if need == "none" and sheet.instructions:
        problems.append("plan: this note must have no instructions")
    if need != "none" and need not in {i.action for i in sheet.instructions}:
        problems.append(f"plan: one instruction must have the action '{need}'")
    for other_id, other in others.items():
        shared = similarity(text, other)
        if shared > MAX_NOTE_SIMILARITY:
            problems.append(f"near_copy: {shared:.2f} shared with {other_id}")
    return text, sheet, problems


def generate(
    call: Call,
    split: str,
    count: int,
    seed: int = 0,
    data_dir: Path = DATA,
    log: Callable[[str], None] = print,
) -> dict:
    """Build `count` notes for one split. Returns a summary of the run."""
    if split not in NOTE_TYPES:
        raise GenerationError(f"split {split} is not built by this script; choose from {sorted(NOTE_TYPES)}")
    out = data_dir / split
    if (out / "notes.jsonl").exists():
        raise GenerationError(f"{out / 'notes.jsonl'} already exists; data files are written once")

    scenario_file = data_dir / "scenarios.jsonl"
    taken = {scenario_key(s) for s in read_jsonl(scenario_file)}
    # Texts of every note already accepted, in any split, for the near-copy check.
    others = {}
    for other_split in NOTE_TYPES:
        others |= {i: t for i, (t, _) in load_split(other_split, data_dir).items()}

    usage = Counter()
    rejected_for = Counter()
    models = Counter()

    def ask(user: str, schema: dict) -> dict | None:
        answer, details = call(SYSTEM, user, schema)
        usage["calls"] += 1
        usage["input_tokens"] += details.get("input_tokens", 0)
        usage["output_tokens"] += details.get("output_tokens", 0)
        models[details.get("model", "unknown")] += 1
        if answer is None:
            log(f"    no answer: {details.get('stop_reason')}")
        return answer

    # Steps 1 and 2: scenarios, each given its split before any note is written.
    slots = plan(split, count, seed)
    scenarios = {}
    for note_type in NOTE_TYPES[split]:
        needs = [need for t, need in slots if t == note_type]
        if not needs:
            continue
        fresh = []
        # Asked for in batches, so one request that runs out of room loses a
        # batch and not a third of the set. Each batch is told what the
        # earlier ones produced, through `taken`.
        for start in range(0, len(needs), SCENARIO_BATCH):
            batch = needs[start : start + SCENARIO_BATCH]
            answer = ask(scenario_prompt(note_type, batch, sorted(taken)), SCENARIO_SCHEMA) or {"scenarios": []}
            # The scenarios come back in the order asked for, one per need.
            for need, scenario in zip(batch, answer["scenarios"]):
                if scenario_key(scenario) not in taken:
                    taken.add(scenario_key(scenario))
                    scenario = scenario | {"need": need}
                    fresh.append(scenario)
                    append_jsonl(scenario_file, {"split": split, "note_type": note_type, **scenario})
        log(f"{note_type}: {len(fresh)} of {len(needs)} scenarios")
        scenarios[note_type] = fresh

    # Steps 3 and 4: one note per scenario, checked, retried with the reasons.
    accepted = 0
    for number, (note_type, need) in enumerate(slots, start=1):
        note_id = f"{split}-{number:04d}"
        scenario = next((s for s in scenarios[note_type] if s["need"] == need), None)
        if scenario is None:
            rejected_for["no_scenario"] += 1
            log(f"{note_id}  no scenario left")
            continue
        scenarios[note_type].remove(scenario)
        problems, text, sheet = [], "", None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            answer = ask(note_prompt(scenario, note_type, split, need, problems), NOTE_SCHEMA)
            if answer is None:
                problems = ["generator: no usable answer"]
                continue
            text, sheet, problems = check(answer, note_id, note_type, split, need, others)
            if not problems:
                break
        record = {
            "note_id": note_id,
            "note_type": note_type,
            "split": split,
            "text": text,
            "fact_sheet": sheet.to_dict() if sheet else None,
            "scenario": scenario,
            "generator": {"model": MODEL, "prompt_version": PROMPT_VERSION, "attempts": attempt},
        }
        if problems:
            for problem in problems:
                rejected_for[problem.split(":")[0]] += 1
            append_jsonl(out / "rejected.jsonl", record | {"problems": problems})
            log(f"{note_id}  REJECTED after {attempt} attempts: {'; '.join(problems)[:100]}")
        else:
            accepted += 1
            others[note_id] = text
            append_jsonl(out / "notes.jsonl", record)
            log(f"{note_id}  accepted on attempt {attempt}")

    summary = {
        "split": split,
        "wanted": count,
        "accepted": accepted,
        "rejected": count - accepted,
        "rejected_for": dict(rejected_for),
        "seed": seed,
        "generator": MODEL,
        "models_that_answered": dict(models),
        "prompt_version": PROMPT_VERSION,
        "effort": EFFORT,
        "calls": usage["calls"],
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "estimated_cost_usd": round(
            usage["input_tokens"] / 1e6 * PRICE_IN + usage["output_tokens"] / 1e6 * PRICE_OUT, 2
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "generation.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic notes for one split.")
    parser.add_argument("--split", required=True, choices=sorted(NOTE_TYPES))
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="print the prompts and call nothing")
    args = parser.parse_args()

    if args.dry_run:
        slots = plan(args.split, args.count, args.seed)
        note_type, need = slots[0]
        needs = [n for t, n in slots if t == note_type]
        example = {"condition": "(condition)", "main_medicine": "(medicine)", "outline": "(outline)"}
        print("SYSTEM\n" + SYSTEM)
        print("\nSCENARIO PROMPT\n" + scenario_prompt(note_type, needs, []))
        print("\nNOTE PROMPT\n" + note_prompt(example, note_type, args.split, need, []))
        requests = sum(-(-sum(t == note_type for t, _ in slots) // SCENARIO_BATCH) for note_type in NOTE_TYPES[args.split])
        print(f"\nNothing was sent. A real run makes about {requests + args.count} calls or more.")
        return

    try:
        summary = generate(claude_call, args.split, args.count, args.seed)
    except GenerationError as error:
        raise SystemExit(f"refused: {error}")
    print(f"\n{summary['accepted']} of {summary['wanted']} accepted, rejected for {summary['rejected_for']}")
    print(f"{summary['calls']} calls, about ${summary['estimated_cost_usd']:.2f}")


if __name__ == "__main__":
    main()
