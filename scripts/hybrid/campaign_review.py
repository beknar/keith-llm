"""Freeze campaign questions for review and evaluate only approved rows."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from citations import ROOT, score
from selected_campaign import BOOKS, PROBES, QUESTIONS, sources

from keith_llm.artifacts import fingerprint
from keith_llm.hybrid import Keith, route

SPEC = Path(__file__).with_name("campaign_questions.json")
DIGEST = "1ab18dea0b9e11ed69e35dd87bf3ec26a5d15c4271e4d03ba4dbde8925483cca"
NAMES = ["Monster Manual", "Player's Handbook", "Dungeon Master's Guide", "SRD 5.1"]
SECOND = SPEC.with_name("campaign_questions_2.json")
SECOND_DIGEST = "f51fb463bfb1836a51271b2d3337b7ee043d10256694fd499fdda9089c5a57d2"


THIRD = SPEC.with_name("campaign_questions_3.json")
THIRD_DIGEST = "785df5b93b9b22da6fa26e5d3f74a9c877e4292dbd60aa2ad648a82749ae34c6"
FOURTH = SPEC.with_name("campaign_questions_4.json")
FOURTH_DIGEST = "e6922fc1b348d2a148994a2b55263d81edaac235f234f58d8902dcc73510dcb2"
FIFTH = SPEC.with_name("campaign_questions_5.json")
FIFTH_DIGEST = "1b820511138f12095909114c5c5fedbde1fcfd0463013c245d3dbdde30bc423f"
SIXTH = SPEC.with_name("campaign_questions_6.json")
SIXTH_DIGEST = "75a464215efb3a3f4edb5d812c5147f6d153de789f21dfab94663008de9308d1"
SEVENTH = SPEC.with_name("campaign_questions_7.json")
SEVENTH_DIGEST = "c76bca3070babe90c2527427d66714912c244d882c8ef350ab140ca06e720ae6"
EIGHTH = SPEC.with_name("campaign_questions_8.json")
EIGHTH_DIGEST = "ec91caed2269a25e75336a5520e2408c767af727f9524371cf351174fdcfceac"
NINTH = SPEC.with_name("campaign_questions_9.json")
NINTH_DIGEST = "893dff11abffac0a54541fc9b6a7dabca55c889a1739cbfa592b7740f69ffee0"
TENTH = SPEC.with_name("campaign_questions_10.json")
TENTH_DIGEST = "028a5cef41559c73307a34bc31584bf8167a337763e4a395826384301d6e0b2f"
ELEVENTH = SPEC.with_name("campaign_questions_11.json")
ELEVENTH_DIGEST = "f62a2dba485b28630fc1fdbf5dee68aae309fa05db8ad7510e521709ab9f136a"
TWELFTH = SPEC.with_name("campaign_questions_12.json")
TWELFTH_DIGEST = "3bccd4976799ff388f91aa55f0466a600e3c6e402ea55accbcc9c42a707b9af1"
BATCHES = {
    1: (SPEC, DIGEST, "campaign-review", "campaign-review-v14"),
    2: (SECOND, SECOND_DIGEST, "campaign-review-2", "campaign-review-2-v12"),
    3: (THIRD, THIRD_DIGEST, "campaign-review-3", "campaign-review-3-v10"),
    4: (FOURTH, FOURTH_DIGEST, "campaign-review-4", "campaign-review-4-v10"),
    5: (FIFTH, FIFTH_DIGEST, "campaign-review-5", "campaign-review-5-v9"),
    6: (SIXTH, SIXTH_DIGEST, "campaign-review-6", "campaign-review-6-v8"),
    7: (SEVENTH, SEVENTH_DIGEST, "campaign-review-7", "campaign-review-7-v6"),
    8: (EIGHTH, EIGHTH_DIGEST, "campaign-review-8", "campaign-review-8-v6"),
    9: (NINTH, NINTH_DIGEST, "campaign-review-9", "campaign-review-9-v4"),
    10: (TENTH, TENTH_DIGEST, "campaign-review-10", "campaign-review-10-v3"),
    11: (ELEVENTH, ELEVENTH_DIGEST, "campaign-review-11", "campaign-review-11-v2"),
    12: (TWELFTH, TWELFTH_DIGEST, "campaign-review-12", "campaign-review-12-v1"),
}


def prepare(docs, spec=SPEC, digest=DIGEST):
    if fingerprint(spec) != digest:
        raise ValueError("Changed campaign questions")
    items = json.loads(spec.read_text())
    if Counter(i["book"] for i in items) != Counter(dict.fromkeys(range(4), 8)):
        raise ValueError("Expected eight questions per book")
    seen = {q.casefold() for q, _ in QUESTIONS} | {q.casefold() for _, q, _ in PROBES}
    for previous, expected, _, _ in BATCHES.values():
        if previous == spec:
            break
        if fingerprint(previous) != expected:
            raise ValueError("Changed earlier questions")
        earlier = json.loads(previous.read_text())
        seen.update(r["question"].casefold() for r in earlier)
        if {(r["book"], r["offset"]) for r in earlier} & {(r["book"], r["offset"]) for r in items}:
            raise ValueError("Reused reference answer")
    for p in ROOT.glob("lookup-sentences*choices-v9.json"):
        prior = {r["question_sha256"] for r in json.loads(p.read_text())["results"]}
        if any(sha256(i["question"].encode()).hexdigest() in prior for i in items):
            raise ValueError("Repeated evaluation question")
    rows = {}
    for index, item in enumerate(items, 1):
        book = item["book"]
        text = docs[BOOKS[book]]
        start = item["start"]
        pos = item["offset"] - start
        passage = text[start : start + item["length"]].strip()
        question = item["question"]
        if question.casefold() in seen or pos < 0 or not passage.startswith(item["answer"], pos):
            raise ValueError(f"Invalid or duplicate question {index}")
        seen.add(question.casefold())
        rows[str(index)] = dict(
            index=str(index),
            book=NAMES[book],
            question=question,
            passage=passage,
            quantity=item["answer"],
            approve="",
            notes="",
        )
    return rows


def approved(rows, path):
    pending = rows.copy()
    selected = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(next(iter(rows.values()))):
            raise ValueError("Changed columns")
        for r in reader:
            decision = (r.pop("approve") or "").strip().lower()
            r.pop("notes")
            r["passage"] = r["passage"].replace("\r\n", "\n")
            original = pending.pop(r["index"], None)
            if decision not in {"yes", "no"} or dict(r, approve="", notes="") != original:
                raise ValueError(f"Check review row {r['index']}")
            if decision == "yes":
                selected.append(original)
    if pending or not selected:
        raise ValueError("Missing rows or no approvals")
    return selected


def evaluate(selected, questions, digest, answers, prefix):
    spec = json.loads(questions.read_text())
    bot = Keith(sentence_search=True)
    references = {}
    results = {mode: [] for mode in ("unrestricted", "campaign", "followup")}
    for row in selected:
        index = int(row["index"])
        item = spec[index - 1]
        doc = BOOKS[item["book"]]
        pos = item["offset"] - item["start"]
        passage = row["passage"]
        question = row["question"]
        references[index] = dict(
            source=doc,
            system="dnd5e",
            question=question,
            value=item["answer"],
            sentence=passage,
            query=passage[:pos] + "___" + passage[pos + len(item["answer"]) :],
        )
        negative = bot.ask(question, "dnd_4e")
        plain = bot.ask(question, "dnd5e")
        # Keep misrouted questions in the denominator. Other errors must propagate.
        mode, _ = route(question, "dnd5e")
        if mode != "lookup":
            first = dict(route="routing_error", attempted=mode, answer="")
        else:
            first = bot.ask(question, "dnd5e", books=BOOKS)
        after = first
        if first.get("choices"):
            reply = next(
                (str(i) for i, b in enumerate(first["choices"], 1) if b["id"] == doc), "unsure"
            )
            after = bot.ask(reply, "dnd5e", books=BOOKS, history=[(question, first["answer"])])
        for mode, hit in (("unrestricted", plain), ("campaign", first), ("followup", after)):
            if mode != "unrestricted":
                for entry in [hit, *hit.get("choices", []), *hit.get("citations", [])]:
                    if entry.get("id") is not None and entry["id"] not in BOOKS:
                        raise ValueError("Campaign scope violation")
            results[mode].append(
                dict(
                    index=index,
                    label=row["book"],
                    hit=hit,
                    negative=negative,
                    question_sha256=sha256(question.encode()).hexdigest(),
                )
            )
    for mode, items in results.items():
        path = ROOT / f"{prefix}-{mode}.json"
        path.write_text(
            json.dumps(
                dict(spec=digest, review=fingerprint(answers), books=BOOKS, results=items), indent=2
            )
        )
        score(path, references=references)

    comparison(selected, prefix, answers, digest)


def comparison(selected, prefix, answers, digest):
    """Combine the three graded modes after checking the shared controls."""
    reports = {}
    expected = {int(row["index"]): row for row in selected}
    for mode in ("unrestricted", "campaign", "followup"):
        path = ROOT / f"{prefix}-{mode}.json"
        raw = json.loads(path.read_text())
        report = json.loads((ROOT / f"{prefix}-{mode}-citations.json").read_text())
        if (
            raw["review"] != fingerprint(answers)
            or raw["spec"] != digest
            or raw["books"] != BOOKS
            or report["input_sha256"] != fingerprint(path)
        ):
            raise ValueError("Mismatched campaign inputs")
        rows = {row["index"]: row for row in report["results"]}
        if rows.keys() != expected.keys() or len(rows) != len(report["results"]):
            raise ValueError("Mismatched campaign rows")
        reports[mode] = rows
    columns = [mode + suffix for mode in reports for suffix in ("_answer", "_credit", "_document")]
    lines = [["index", "book", "question", "expected", *columns, "control"]]
    for index, row in expected.items():
        results = [rows[index] for rows in reports.values()]
        if any(
            r["question_sha256"] != sha256(row["question"].encode()).hexdigest()
            or r["negative"] != results[0]["negative"]
            or r["control_status"] != results[0]["control_status"]
            for r in results
        ):
            raise ValueError("Mismatched question or alternate control")
        values = [
            value
            for r in results
            for value in (r["hit"]["answer"], r["credit"], r["hit"].get("id", ""))
        ]
        lines.append(
            [
                index,
                row["book"],
                row["question"],
                row["quantity"],
                *values,
                results[0]["control_status"],
            ]
        )
    output = ROOT / f"{prefix}-comparison.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        output.chmod(0o600)
        csv.writer(stream).writerows(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--batch", type=int, choices=BATCHES, default=1)
    args = parser.parse_args()
    spec, digest, name, prefix = BATCHES[args.batch]
    template = ROOT / f"{name}.csv"
    answers = ROOT / f"{name}-answers.csv"
    rows = prepare(sources(), spec, digest)
    if args.validate or args.evaluate:
        selected = approved(rows, answers)
        print(len(selected), "approved,", len(rows) - len(selected), "excluded")
        if args.evaluate:
            evaluate(selected, spec, digest, answers, prefix)
        return
    with template.open("x", encoding="utf-8", newline="") as f:
        template.chmod(0o600)
        writer = csv.DictWriter(f, fieldnames=list(rows["1"]))
        writer.writeheader()
        writer.writerows(rows.values())
    print(template, len(rows), fingerprint(template))


if __name__ == "__main__":
    main()
