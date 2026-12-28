"""Prepare a private human review of complete, equal-quantity menus with wording differences."""

import argparse
import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path

from benchmark import QUESTIONS
from citations import ROOT

from keith_llm.artifacts import fingerprint
from keith_llm.quantities import INDEX, candidates, eligible, rule_text
from keith_llm.retrieval import connect
from keith_llm.source_choice import title


def rows(db):
    questions = {str(i): q for i, q in QUESTIONS.items()}
    for src in [
        Path("scripts/correction3/questions.json"),
        *[
            Path(__file__).with_name(name + ".json")
            for name in ("fresh", "holdout", "review_questions", "review_questions_2")
        ],
    ]:
        questions.update(json.loads(src.read_text()))
    for group in ("", "-holdout", "-reviewed", "-reviewed-2"):
        path = ROOT / f"lookup-sentences{group}-choices-v7.json"
        report = json.loads(path.with_name(path.stem + "-citations.json").read_text())
        if fingerprint(path) != report["input_sha256"]:
            raise ValueError("Changed run")
        for result in json.loads(path.read_text())["results"]:
            hit = result["hit"]
            if not hit.get("choices"):
                continue
            system = hit["system"]
            index = str(result["index"])
            q = questions[index]
            if hashlib.sha256(q.encode()).hexdigest() != result["question_sha256"]:
                raise ValueError("Changed question")
            floor = eligible(candidates(db, system, q), q)[0][0] - 0.02
            matches = candidates(db, system, q, minimum=floor)
            if matches is None:
                continue
            matches = [r for r in matches if r[0] >= floor]
            options = eligible(matches, q)
            if (
                len(options) != len(matches)
                or {o[2] for o in options} != {c["id"] for c in hit["choices"]}
                or len({o[4][0] for o in options}) != 1
                or len({rule_text(o[1]) for o in options}) < 2
            ):
                continue
            passages = []
            for _, body, doc, start, *_ in sorted(options, key=lambda x: (x[2], x[3])):
                (src,) = db.execute(
                    "SELECT source FROM docs WHERE id=? AND system=?", (doc, system)
                ).fetchone()
                passages.append(f"{title(src)} [{doc[:10]} @ {start}] — {body}")
            yield dict(
                index=index,
                system=system,
                question=q,
                quantity=options[0][4][0],
                passages="\n\n".join(passages),
                same_rule="",
                notes="",
            )


def validate(items, answers):
    expected = {r["index"]: r for r in items}
    decisions = {}
    with answers.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(items[0]):
            raise ValueError("Changed rule review columns")
        for row in reader:
            decision = (row.pop("same_rule") or "").strip().casefold()
            row.pop("notes")
            index = row["index"]
            if decision not in {"yes", "no"} or expected.pop(index, None) != dict(
                row, same_rule="", notes=""
            ):
                raise ValueError(f"Invalid, duplicate or edited review row {index}")
            decisions[index] = decision
    if expected:
        raise ValueError("Missing rule review rows")
    return decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    target = ROOT / "rule-review.csv"
    if args.validate:
        if (
            fingerprint(target)
            != "3adee84e4f0deeac4ef86df12481818758db922d2213f9f5697afbd8a38a6161"
        ):
            raise ValueError("Changed review template")
        with target.open(newline="", encoding="utf-8") as f:
            items = list(csv.DictReader(f))
        answers = ROOT / "rule-review-answers.csv"
        decisions = validate(items, answers)
        report = dict(
            template=fingerprint(target), answers=fingerprint(answers), decisions=decisions
        )
        output = ROOT / "rule-review-results.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(report)
        return
    with closing(connect(INDEX)) as db:
        items = list(rows(db))
    if not items:
        raise SystemExit("No menus eligible for review")
    with target.open("x", encoding="utf-8", newline="") as f:
        target.chmod(0o600)
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    print(target, len(items))


if __name__ == "__main__":
    main()
