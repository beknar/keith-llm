"""Audit the field reader against raw attack descriptions and referenced spans."""

import json
from collections import Counter
from pathlib import Path

from keith_llm.facts import fields, lookup
from keith_llm.hybrid import route
from keith_llm.retrieval import POOL, UNKNOWN
from keith_llm.sft.pilot import blocks


def main():
    raw = Path("data/raw/dnd5e/bestiary/MM.txt")
    records = list(blocks(raw.read_text()))
    results = []
    for r in records:
        for field, q, a in [
            ("weapons", f"What weapons does the {r['name']} have?", ", ".join(r["weapons"])),
            ("hp", f"How many hit points does a {r['name']} have?", str(r["hp"])),
            ("ac", f"What is the armor class of the {r['name']}?", str(r["ac"])),
        ]:
            if not a:
                continue
            mode, system = route(q, "dnd5e")
            got = lookup(q) if mode == "lookup" and system == "dnd5e" else None
            results.append(
                dict(
                    field=field,
                    question=q,
                    expected=a,
                    correct=bool(got and got["answer"] == a),
                    got=got,
                )
            )
    spans = Counter()
    docs = {rec["id"] for row in fields().values() for rec in row.values() if rec}
    for doc in map(json.loads, (POOL / "train.jsonl").open()):
        if doc["id"] not in docs:
            continue
        for row in fields().values():
            for field, rec in row.items():
                if rec and rec["id"] == doc["id"]:
                    for value, offset in rec["spans"]:
                        if not doc["text"].startswith(value, offset):
                            raise ValueError("wrong offset")
                        spans[field] += 1
        docs.remove(doc["id"])
        if not docs:
            break
    if docs:
        raise ValueError("missing source")
    controls = [
        "What weapons does a 2024 goblin have?",
        "What is the HP of a wolf and a giant eagle?",
        "What is the range of imaginary orbs?",
        "What is the AC of a homebrew goblin?",
    ]
    if any((lookup(q) or {}).get("answer", UNKNOWN) != UNKNOWN for q in controls):
        raise ValueError("ambiguous field")
    summary = {
        f: [
            sum(r["correct"] for r in results if r["field"] == f),
            sum(r["field"] == f for r in results),
        ]
        for f in ("ac", "hp", "weapons")
    }
    print(summary, spans)
    Path("data/correction4/audit.json").write_text(
        json.dumps(dict(summary=summary, spans=spans, results=results), indent=2)
    )


if __name__ == "__main__":
    main()
