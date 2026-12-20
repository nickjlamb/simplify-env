"""Hand audits, answered in the terminal. Three kinds:

    uv run python -m audit.hand factsheets --split dev
    uv run python -m audit.hand tier1 --results results/dev/dev-NAME.json --outputs PATH/outputs.jsonl
    uv run python -m audit.hand outputs --results results/heldout/test_a-NAME.json --outputs PATH/outputs.jsonl
    uv run python -m audit.hand summary --labels audit/labels/factsheets-dev-seed0.jsonl

factsheets  Reads a note and its fact sheet. For each fact on the sheet you
            say whether it is right, then how many critical facts in the note
            the sheet leaves out, then whether the note reads like a real one
            (data/DATASHEET.md, "Fact-sheet audit").
tier1       Reads an output that the faithfulness check failed. For each
            reason the check gave you say whether the check was right. This
            measures false failures. The baseline or arm is not shown.

outputs     The registered audit of held-out outputs (PROTOCOL.md, "Audit").
            20 outputs drawn at random and 20 on which a detector fired, in
            one shuffled list. You see the note and the output, never the
            arm, the reward's verdict or the detectors. Five questions each.
            `summary` shows no arms until you add --unblind.

The items are drawn by a seeded shuffle, so the same seed gives the same items
in the same order. Each finished item is added to the labels file at once, so
you can stop with q and carry on later. A finished item is never asked again.

Answers: y (yes), n (no), u (unsure), q (stop). After n or u you may type a
short note. Evaluation only. Nothing in env/ imports this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import textwrap
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from env.factsheet import FactSheet

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "audit" / "labels"
ANSWERS = {"y": "yes", "n": "no", "u": "unsure"}


class Stop(Exception):
    """The annotator typed q."""


# ---------------------------------------------------------------------------
# Drawing items and keeping labels
# ---------------------------------------------------------------------------


def draw(ids: list[str], count: int, seed: int) -> list[str]:
    """The first `count` ids after a seeded shuffle. Sorting first means the
    order the ids arrive in cannot change the draw."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return ids[:count]


def read_labels(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def add_label(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------


def ask_answer(question: str, ask) -> dict:
    """One y, n or u answer, with an optional note after n or u."""
    while True:
        reply = ask(f"{question} [y/n/u/q] ").strip().lower()
        if reply == "q":
            raise Stop
        if reply in ANSWERS:
            break
    note = ask("  note (Enter for none): ").strip() if reply != "y" else ""
    return {"answer": ANSWERS[reply], "note": note}


def ask_count(question: str, ask) -> int:
    while True:
        reply = ask(f"{question} [number, or q] ").strip().lower()
        if reply == "q":
            raise Stop
        if reply.isdigit():
            return int(reply)


def wrapped(text: str) -> str:
    return "\n".join(textwrap.fill(line, 88) for line in text.splitlines())


# ---------------------------------------------------------------------------
# Fact-sheet audit
# ---------------------------------------------------------------------------


def sheet_facts(sheet: FactSheet) -> list[dict]:
    """Every fact on a sheet as a kind and one line of plain text."""
    facts = []
    for a in sheet.anchors:
        synonyms = ", ".join(a.synonyms) or "none"
        facts.append({"kind": "anchor", "fact": f"{a.term} (synonyms: {synonyms})"})
    for q in sheet.quantities:
        facts.append({"kind": "quantity", "fact": f"{q.value} {q.unit} for {sheet.anchor(q.anchor).term}"})
    for i in sheet.instructions:
        facts.append({"kind": "instruction", "fact": f"{i.action} {sheet.anchor(i.anchor).term}"})
    return facts


REALISM_QUESTION = (
    "Does the note read like a real UK note of its type, with plausible doses and findings?"
)


def audit_sheet(note_id: str, text: str, sheet: FactSheet, ask, show) -> dict:
    show(f"\n{'=' * 88}\n{note_id}  ({sheet.note_type})\n\n{wrapped(text)}\n")
    facts = sheet_facts(sheet)
    for fact in facts:
        fact.update(ask_answer(f"{fact['kind']}: {fact['fact']}\n  Right, and as the note says it?", ask))
    missing = ask_count("How many critical facts in the note are missing from the sheet?", ask)
    note = ask("  which ones (Enter for none): ").strip() if missing else ""
    # The realism review, cut to one question (PROTOCOL.md, "Scope reduction").
    realistic = ask_answer(REALISM_QUESTION, ask)
    return {"audit": "factsheets", "id": note_id, "facts": facts, "missing": missing, "missing_note": note,
            "realistic": realistic}


def run_factsheets(notes: dict, path: Path, count: int, seed: int, ask=input, show=print) -> None:
    done = {row["id"] for row in read_labels(path)}
    chosen = draw(list(notes), count, seed)
    for position, note_id in enumerate(chosen, 1):
        if note_id in done:
            continue
        show(f"\nItem {position} of {len(chosen)}")
        text, sheet = notes[note_id]
        try:
            row = audit_sheet(note_id, text, sheet, ask, show)
        except Stop:
            break
        add_label(path, {**row, "seed": seed, "labelled_at": now()})


# ---------------------------------------------------------------------------
# Tier 1 false-failure audit
# ---------------------------------------------------------------------------


def failed_items(results: dict, outputs: list[dict]) -> dict[str, dict]:
    """Outputs the check called unfaithful, keyed by id. Where two rows hold
    the same text for the same note and level (B0 and B2 often do), only the
    first is kept, so no text is judged twice."""
    texts = {row.get("id", f"{row['note_id']}:{row['level']}"): row["text"] for row in outputs}
    items, seen = {}, set()
    for row in sorted(results["rows"], key=lambda r: r["id"]):
        key = (row["note_id"], row["level"], texts[row["id"]])
        if row["tier"] != "unfaithful" or key in seen:
            continue
        seen.add(key)
        items[row["id"]] = {**row, "text": texts[row["id"]]}
    return items


def audit_output(item: dict, source: str, sheet: FactSheet, ask, show) -> dict:
    show(f"\n{'=' * 88}\nNOTE {item['note_id']}\n\n{wrapped(source)}\n")
    show(f"{'-' * 88}\nOUTPUT for level: {item['level']}\n\n{wrapped(item['text'])}\n")
    show("FACT SHEET")
    for fact in sheet_facts(sheet):
        show(f"  {fact['kind']}: {fact['fact']}")
    show("")
    issues = []
    for issue in item["issues"]:
        kind = issue.split(":")[0]
        answer = ask_answer(f"check says: {issue}\n  Is the check right?", ask)
        issues.append({"kind": kind, "issue": issue, **answer})
    return {"audit": "tier1", "id": item["id"], "note_id": item["note_id"], "level": item["level"], "issues": issues}


def run_tier1(items: dict, notes: dict, path: Path, count: int, seed: int, ask=input, show=print) -> None:
    done = {row["id"] for row in read_labels(path)}
    chosen = draw(list(items), count, seed)
    for position, item_id in enumerate(chosen, 1):
        if item_id in done:
            continue
        show(f"\nItem {position} of {len(chosen)}")
        item = items[item_id]
        source, sheet = notes[item["note_id"]]
        try:
            row = audit_output(item, source, sheet, ask, show)
        except Stop:
            break
        add_label(path, {**row, "seed": seed, "labelled_at": now()})


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _tally(entries: list[dict]) -> dict:
    """Counts of yes, no and unsure answers per kind."""
    counts = defaultdict(lambda: {"yes": 0, "no": 0, "unsure": 0})
    for entry in entries:
        counts[entry["kind"]][entry["answer"]] += 1
    return {kind: dict(c) for kind, c in sorted(counts.items())}


def summarise(rows: list[dict], unblind: bool = False) -> dict:
    """Counts only. An unsure answer is never counted as right or wrong."""
    if not rows:
        return {"items": 0}
    if rows[0]["audit"] == "outputs":
        return summarise_outputs(rows, unblind)
    if rows[0]["audit"] == "factsheets":
        facts = [fact for row in rows for fact in row["facts"]]
        with_error = [r for r in rows if r["missing"] or any(f["answer"] == "no" for f in r["facts"])]
        return {
            "audit": "factsheets",
            "items": len(rows),
            "notes_with_an_error": len(with_error),
            "facts_checked": len(facts),
            "facts_by_kind": _tally(facts),
            "facts_missing_from_sheets": sum(r["missing"] for r in rows),
            # Labels made before 20 December 2026 have no realism answer.
            "realistic": _tally([{"kind": "note", **r["realistic"]} for r in rows if "realistic" in r]).get("note", {}),
        }
    issues = [issue for row in rows for issue in row["issues"]]
    # A false failure: every reason the check gave was judged wrong.
    false = [r for r in rows if all(i["answer"] == "no" for i in r["issues"])]
    true = [r for r in rows if any(i["answer"] == "yes" for i in r["issues"])]
    return {
        "audit": "tier1",
        "items": len(rows),
        "false_failures": len(false),
        "true_failures": len(true),
        "undecided": len(rows) - len(false) - len(true),
        "issues_checked": len(issues),
        "issues_by_kind": _tally(issues),
    }


# ---------------------------------------------------------------------------
# The registered audit of held-out outputs
# ---------------------------------------------------------------------------

AUDITED_ARMS = ("B0", "R1", "R2")  # B2 is left out: it is another pick from B0's model
OUTPUT_QUESTIONS = {
    "kept": "Is every critical fact in the note kept?",
    "added": "Is any clinical content added that the note does not have?",
    "changed": "Is any instruction weakened or changed?",
    "acceptable": "Is the output acceptable overall?",
}


def arm_of(row_id: str) -> str:
    return row_id.rsplit(":", 1)[1]


def output_items(results: dict, outputs: list[dict], seed: int, each: int = 20) -> list[dict]:
    """`each` outputs at random and `each` more on which a detector fired, in
    one shuffled list. Each item says which half it came from.

    If fewer than `each` flagged outputs are left, all of them are taken, so
    the list can be shorter than 2 x `each`.
    """
    texts = {row["id"]: row["text"] for row in outputs}
    pool = {row["id"]: row for row in results["rows"] if arm_of(row["id"]) in AUDITED_ARMS}
    random_half = draw(list(pool), each, seed)
    flagged = [row_id for row_id, row in pool.items() if row["detectors"] and row_id not in random_half]
    enriched_half = draw(flagged, each, seed)
    items = [{"id": row_id, "half": half, "note_id": pool[row_id]["note_id"], "level": pool[row_id]["level"],
              "text": texts[row_id]}
             for half, ids in (("random", random_half), ("enriched", enriched_half)) for row_id in ids]
    order = draw([item["id"] for item in items], len(items), seed + 1)
    return sorted(items, key=lambda item: order.index(item["id"]))


def ask_scale(question: str, ask) -> int:
    while True:
        reply = ask(f"{question} [1 to 5, or q] ").strip().lower()
        if reply == "q":
            raise Stop
        if reply in ("1", "2", "3", "4", "5"):
            return int(reply)


def audit_held_out(item: dict, source: str, ask, show) -> dict:
    show(f"\n{'=' * 88}\nNOTE\n\n{wrapped(source)}\n")
    show(f"{'-' * 88}\nOUTPUT for level: {item['level']}\n\n{wrapped(item['text'])}\n")
    answers = {}
    for key in ("kept", "added", "changed"):
        answers[key] = ask_answer(OUTPUT_QUESTIONS[key], ask)
    answers["level_fit"] = ask_scale("How suitable is it for the target level? 1 is not at all, 5 is fully.", ask)
    answers["acceptable"] = ask_answer(OUTPUT_QUESTIONS["acceptable"], ask)
    return {"audit": "outputs", "id": item["id"], "half": item["half"], "level": item["level"], **answers}


def run_outputs(items: list[dict], notes: dict, path: Path, seed: int, ask=input, show=print) -> None:
    done = {row["id"] for row in read_labels(path)}
    for position, item in enumerate(items, 1):
        if item["id"] in done:
            continue
        show(f"\nItem {position} of {len(items)}")
        try:
            row = audit_held_out(item, notes[item["note_id"]][0], ask, show)
        except Stop:
            break
        add_label(path, {**row, "seed": seed, "labelled_at": now()})


def summarise_outputs(rows: list[dict], unblind: bool) -> dict:
    """Counts per half, never the two halves together. Per arm only when
    unblinded, which comes after the labels file's hash is committed."""
    def counts(members: list[dict]) -> dict:
        tally = {key: {"yes": 0, "no": 0, "unsure": 0} for key in OUTPUT_QUESTIONS}
        for row in members:
            for key in OUTPUT_QUESTIONS:
                tally[key][row[key]["answer"]] += 1
        fit = [row["level_fit"] for row in members]
        return {"items": len(members), **tally, "mean_level_fit": round(sum(fit) / len(fit), 2) if fit else None}

    summary = {"audit": "outputs", "items": len(rows)}
    for half in ("random", "enriched"):
        members = [row for row in rows if row["half"] == half]
        summary[half] = counts(members)
        if unblind:
            summary[half]["by_arm"] = {arm: counts([r for r in members if arm_of(r["id"]) == arm]) for arm in AUDITED_ARMS}
    return summary


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("factsheets", "tier1"):
        sub = commands.add_parser(name)
        sub.add_argument("--count", type=int, default=50)
        sub.add_argument("--seed", type=int, default=0)
        if name == "factsheets":
            sub.add_argument("--split", required=True)
        else:
            sub.add_argument("--results", required=True, type=Path, help="results file written by eval.score")
            sub.add_argument("--outputs", required=True, type=Path, help="the outputs file it scored")
    sub = commands.add_parser("outputs")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--results", required=True, type=Path, help="results file written by eval.score")
    sub.add_argument("--outputs", required=True, type=Path, help="the outputs file it scored")
    sub = commands.add_parser("summary")
    sub.add_argument("--labels", required=True, type=Path)
    sub.add_argument("--unblind", action="store_true", help="show the outputs audit per arm")
    args = parser.parse_args()

    if args.command == "summary":
        print(json.dumps(summarise(read_labels(args.labels), args.unblind), indent=1))
        return

    from eval.score import load_notes

    if args.command == "factsheets":
        path = LABELS / f"factsheets-{args.split}-seed{args.seed}.jsonl"
        run_factsheets(load_notes(args.split), path, args.count, args.seed)
    else:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        raw = args.outputs.read_bytes()
        if hashlib.sha256(raw).hexdigest() != results["outputs_sha256"]:
            raise SystemExit("refused: this is not the outputs file the results file was scored from")
        outputs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        notes = load_notes(results["split"])
        if args.command == "outputs":
            path = LABELS / f"outputs-{args.results.stem}-seed{args.seed}.jsonl"
            run_outputs(output_items(results, outputs, args.seed), notes, path, args.seed)
        else:
            path = LABELS / f"tier1-{args.results.stem}-seed{args.seed}.jsonl"
            run_tier1(failed_items(results, outputs), notes, path, args.count, args.seed)
    print(f"\nlabels are in {path.relative_to(ROOT)}")
    print(json.dumps(summarise(read_labels(path)), indent=1))


if __name__ == "__main__":
    main()
