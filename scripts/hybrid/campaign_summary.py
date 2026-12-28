"""Audit saved campaign results without loading a model or scoring unseen rows."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256

from campaign_review import BATCHES, BOOKS, ROOT
from citations import evidence

from keith_llm.artifacts import fingerprint
from keith_llm.sft.excerpts import VALUE


def checked_rows(prefix, spec, review, selected):
    path = ROOT / f"{prefix}-campaign.json"
    raw = json.loads(path.read_text())
    report = json.loads(path.with_name(path.stem + "-citations.json").read_text())
    if (
        raw["spec"] != spec
        or raw["review"] != review
        or raw["books"] != BOOKS
        or report["input_sha256"] != fingerprint(path)
    ):
        raise ValueError(f"Mismatched inputs for {prefix}")
    rows = {}
    for original, row in zip(raw["results"], report["results"], strict=True):
        i = row["index"]
        if (
            i in rows
            or i not in selected
            or any(row.get(k) != v for k, v in original.items())
            or sha256(selected[i]["question"].encode()).hexdigest() != row["question_sha256"]
        ):
            raise ValueError(f"Mismatched result for {prefix} row {i}")
        rows[i] = row
    if rows.keys() != selected.keys():
        raise ValueError(f"Missing results for {prefix}")
    return rows


def quantity_position(item, passage):
    """Use the reviewed offset so repeated values remain distinguishable."""
    offset = item["offset"] - item["start"]
    passage = passage.replace("\r\n", "\n")
    if offset < 0 or not passage.startswith(item["answer"], offset):
        raise ValueError("Invalid reviewed quantity location")
    spans = list(VALUE.finditer(passage))
    for i, span in enumerate(spans):
        if span.start() == offset and span[0] == item["answer"]:
            if len(spans) == 1:
                return "single"
            return "later" if i else "first_of_multiple"
    # Some structured fields, e.g. bare armor classes, have no VALUE match.
    return "other"


def summarize(batch):
    path, digest, name, current = BATCHES[batch]
    answers = ROOT / f"{name}-answers.csv"
    if fingerprint(path) != digest:
        raise ValueError(f"Changed questions for batch {batch}")
    items = json.loads(path.read_text())
    with answers.open(encoding="utf-8-sig", newline="") as stream:
        approvals = list(csv.DictReader(stream))
    decisions = {int(row["index"]): row["approve"].strip().lower() for row in approvals}
    if (
        len(approvals) != len(items)
        or set(decisions) != set(range(1, len(items) + 1))
        or set(decisions.values()) - {"yes", "no"}
    ):
        raise ValueError(f"Invalid review for batch {batch}")
    selected = {i: items[i - 1] for i, choice in decisions.items() if choice == "yes"}
    positions = {
        int(row["index"]): quantity_position(selected[int(row["index"])], row["passage"])
        for row in approvals
        if int(row["index"]) in selected
    }
    review = fingerprint(answers)
    first = name if batch == 1 else name + "-v1"
    result = {"batch": batch, "approved": len(selected)}
    for label, prefix in (("fresh", first), ("development", current)):
        rows = checked_rows(prefix, digest, review, selected)
        credited = {i for i, row in rows.items() if row["credit"] != "none"}
        different = []
        for i in sorted(credited):
            item = selected[i]
            if not any(
                c["id"] == BOOKS[item["book"]] and c["offset"] == item["offset"]
                for c in evidence(rows[i]["hit"])
            ):
                different.append(i)
        result[label] = {
            "report": prefix,
            "credited": len(credited),
            "other_reference_locations": different,
            "quantity_position": {
                group: {
                    "total": total,
                    "credited": sum(positions[i] == group for i in credited),
                }
                for group, total in sorted(Counter(positions.values()).items())
            },
            "controls": Counter(r["control_status"] for r in rows.values()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, choices=BATCHES, required=True)
    args = parser.parse_args()
    print(json.dumps([summarize(i) for i in range(1, args.through + 1)], indent=2))
