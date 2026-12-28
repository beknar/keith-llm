"""Score the selected four-book campaign and verify literal training-source citations."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from campaign_audit import CASES

from keith_llm.hybrid import Keith
from keith_llm.monster_stats import MANUAL, SRD, records
from keith_llm.retrieval import POOL, UNKNOWN

PHB = "6f4bde61a6fe3be609278c98bd9df72e5f98bf98"
DMG = "0c3bc0fe2b664c1b86276f40f3b6aaf239607fa1"
BOOKS = [MANUAL, PHB, DMG, SRD]
QUESTIONS = [(q, a) for q, a, _ in CASES] + [
    ("What is the armor class of an adult red dragon?", "19"),
    ("How many hit points does an adult red dragon have?", "256"),
]


def sources():
    manifest = json.loads((POOL / "manifest.json").read_text())
    digest = hashlib.sha256()
    docs = {}
    with (POOL / "train.jsonl").open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            row = json.loads(raw)
            if row["id"] in BOOKS:
                if (
                    row["system"] != "dnd5e"
                    or manifest["groups"][row["source_group"]] != "train"
                    or hashlib.sha1(row["text"].encode()).hexdigest() != row["id"]
                ):
                    raise ValueError("Invalid document")
                docs[row["id"]] = row["text"]
    if (
        set(docs) != set(BOOKS)
        or not manifest["artifacts"]["verified"]
        or digest.hexdigest() != manifest["files"]["train"]
    ):
        raise ValueError("Invalid campaign pool")
    return docs


PROBES = [
    (MANUAL, "How many hit points does a banshee have?", "58"),
    (
        PHB,
        "How far away can friendly creatures have advantage on saving throws "
        "against being frightened or charmed?",
        "30 feet",
    ),
    (
        DMG,
        "Within what distance does the artifact dilute magic potions and render them nonmagical?",
        "10 feet",
    ),
    (SRD, "What is the HP formula for an adult red dragon?", "19d12 + 133"),
]


def main():
    docs = sources()
    spans = Counter()
    for doc, entries in records().items():
        for record in entries.values():
            for value, offset in (record or {}).values():
                if not docs[doc].startswith(value, offset):
                    raise ValueError("Bad stat offset")
                spans[doc] += 1
    bot = Keith(sentence_search=True)
    results = []
    counts = Counter(dict.fromkeys(BOOKS, 0))
    for question, expected in QUESTIONS:
        hit = bot.ask(question, "dnd5e", books=BOOKS)
        if hit["route"] == "lookup" and hit["answer"] != UNKNOWN:
            if hit["system"] != "dnd5e" or hit["id"] not in docs:
                raise ValueError("Unscoped answer")
            for c in hit.get("citations", [dict(text=hit["answer"], offset=hit["offset"])]):
                doc = c.get("id", hit["id"])
                if c["offset"] < 0 or not docs[doc].startswith(c["text"], c["offset"]):
                    raise ValueError("Invalid citation")
                counts[doc] += 1
        results.append(
            dict(
                question=question, expected=expected, result=hit, correct=hit["answer"] == expected
            )
        )
    probes = []
    for doc, question, expected in PROBES:
        hit = bot.ask(question, "dnd5e", books=BOOKS, source=doc)
        if hit["answer"] != UNKNOWN:
            if (
                hit["id"] != doc
                or hit["system"] != "dnd5e"
                or not docs[doc].startswith(hit["answer"], hit["offset"])
            ):
                raise ValueError("Bad book probe citation")
        probes.append(
            dict(
                question=question,
                source=doc,
                expected=expected,
                result=hit,
                correct=hit["answer"] == expected,
            )
        )
    summary = dict(
        book_probes=sum(r["correct"] for r in probes),
        correct=sum(x["correct"] for x in results),
        total=len(results),
        abstained=sum(x["result"]["answer"] == UNKNOWN for x in results),
        clarifications=sum(x["result"]["route"] == "clarify" for x in results),
        citations=counts,
        verified_fields=spans,
    )
    path = Path("checkpoints/hybrid/expanded-v2/campaign-dnd5e-selected-v3.json")
    path.write_text(json.dumps(dict(summary=summary, results=results, probes=probes), indent=2))
    print(summary)


if __name__ == "__main__":
    main()
