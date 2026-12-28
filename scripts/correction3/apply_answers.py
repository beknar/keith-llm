"""Apply the user's accepted answers to a versioned RPG evaluation set."""

import csv
import json
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.sft.balanced import read

SOURCE = Path("data/correction3/answers.csv")
FROZEN = Path("data/correction3/lookup.jsonl")
OUT = Path("data/correction3/reviewed-v1.jsonl")
REPORT = Path("data/correction3/reviewed-v1-report.json")


def main():
    rows = list(csv.DictReader(SOURCE.open(encoding="cp1252", newline="")))
    if len(rows) != 23 or len({r["index"] for r in rows}) != 23:
        raise ValueError("expected 23 unique answers")
    questions = json.loads(Path(__file__).with_name("questions.json").read_text())
    if {r["index"]: r["question"] for r in rows} != questions:
        raise ValueError("reviewed questions changed")
    baseline = read(FROZEN)
    output = []
    for r in rows:
        i = int(r["index"])
        if not 0 <= i < len(baseline):
            raise ValueError(f"bad index {i}")
        original = baseline[i]
        for field in ("system", "source", "sentence", "value"):
            expected = original[field]
            supplied = r[{"source": "document", "value": "quantity"}.get(field, field)]
            if supplied != expected:
                raise ValueError(f"baseline mismatch at {i}: {field}")
        answer = r["decision"].strip()
        if not answer:
            raise ValueError(f"empty accepted answer at {i}")
        output.append(
            dict(
                index=i,
                system=r["system"],
                question=r["question"],
                source=r["document"],
                evidence=r["sentence"],
                expected=answer,
                reference_quantity=r["quantity"],
                decision="accept",
                notes=r["notes"],
                provenance="user-accepted data/correction3/answers.csv",
            )
        )

    def save(path, text):
        if path.exists():
            if path.read_text() != text:
                raise ValueError(f"Existing artifact differs: {path}")
            return
        with path.open("x") as f:
            path.chmod(0o600)
            f.write(text)

    def lines(items):
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)

    save(OUT, lines(output))
    report = dict(
        answers_sha256=fingerprint(SOURCE),
        frozen_sha256=fingerprint(FROZEN),
        reviewed_sha256=fingerprint(OUT),
        count=len(output),
        decision="accept-all",
        note="Expected answers are preserved exactly as supplied by the user.",
    )
    save(REPORT, json.dumps(report, indent=2) + "\n")
    grounded = []
    for r in output:
        quantity = r["reference_quantity"]
        if quantity not in r["evidence"]:
            raise ValueError("unsupported quantity")
        grounded.append(
            dict(
                index=r["index"],
                system=r["system"],
                question=r["question"],
                source=r["source"],
                evidence=r["evidence"],
                expected=quantity,
                accepted_answer=r["expected"],
                accepted_decision=r["decision"],
                answer_matches_source=r["expected"].casefold() == quantity.casefold(),
                ground_truth="cited-source-passage-and-quantity",
            )
        )
    target = OUT.with_name("reviewed-v2.jsonl")
    save(target, lines(grounded))
    report = dict(
        source_sha256=fingerprint(SOURCE),
        baseline_sha256=fingerprint(FROZEN),
        reviewed_sha256=fingerprint(target),
        count=len(grounded),
        ground_truth="cited source passage and quantity",
        answer_matches=sum(r["answer_matches_source"] for r in grounded),
    )
    save(target.with_name("reviewed-v2-report.json"), json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
