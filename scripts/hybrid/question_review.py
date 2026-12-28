"""Prepare a private review before any candidate sees the new questions."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.retrieval import connect
from keith_llm.source_choice import title

SHEET = Path("checkpoints/hybrid/expanded-v2/question-review.csv")
DIGESTS = {
    1: "e2d44c47a574112405849aaf0c7e0d2ce42f59cf27bc397d9ab5045abf867a68",
    2: "b2c03c51faa539117f922feef829e825284f57b1bb35df22016d625cd1c73f63",
}


def sheet(batch):
    return SHEET if batch == 1 else SHEET.with_name(f"question-review-{batch}.csv")


def rows(batch):
    questions = Path(__file__).with_name(
        "review_questions.json" if batch == 1 else f"review_questions_{batch}.json"
    )
    reference = Path("data/correction3/lookup.jsonl")
    if (
        fingerprint(questions) != DIGESTS[batch]
        or fingerprint(reference)
        != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc"
    ):
        raise ValueError("Changed review inputs")
    refs = list(map(json.loads, reference.read_text().splitlines()))
    with closing(connect()) as db:
        for index, question in json.loads(questions.read_text()).items():
            ref = refs[int(index)]
            (path,) = db.execute(
                "SELECT source FROM docs WHERE id=? AND system=?", (ref["source"], ref["system"])
            ).fetchone()
            yield dict(
                index=index,
                system=ref["system"],
                book=title(path),
                question=question,
                passage=ref["sentence"],
                quantity=ref["value"],
                approve="",
                notes="",
            )


def approved(batch=1):
    template = sheet(batch)
    answers = template.with_name(template.stem + "-answers.csv")
    expected = {r["index"]: r for r in rows(batch)}
    selected = {}
    with answers.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            decision = row.pop("approve").strip().lower()
            row.pop("notes")
            original = expected.pop(row["index"], None)
            if original != dict(row, approve="", notes="") or decision not in {"yes", "no"}:
                raise ValueError(f"Check review row {row['index']}")
            if decision == "yes":
                selected[row["index"]] = row["question"]
    if expected or not selected:
        raise ValueError("Missing rows or no approved questions")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=DIGESTS, default=1)
    batch = parser.parse_args().batch
    items = list(rows(batch))
    target = sheet(batch)
    with target.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    target.chmod(0o600)
