"""Summarize completed human score sheets while retaining private responses."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("checkpoints/hybrid/expanded-v2")
COLUMNS = {
    "goal_0_1": 1,
    "choice_0_1": 1,
    "consequence_0_1": 1,
    "coherence_0_2": 2,
    "originality_0_2": 2,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sheet", type=Path)
    args = parser.parse_args()
    key = json.loads((ROOT / "writing-key.json").read_text())
    with args.sheet.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(key) or {int(r["id"]) for r in rows} != set(range(1, len(key) + 1)):
        raise ValueError("expected every review ID once")
    totals = defaultdict(list)
    for r in rows:
        model, index = key[int(r["id"]) - 1]
        answer = json.loads((ROOT.parent / model / "benchmark.json").read_text())["results"][index][
            "result"
        ]["answer"]
        if r["answer"] not in (answer, "'" + answer):
            raise ValueError("mismatched review ID and response")
        decision = r["approve_yes_no"].strip().lower()
        if decision not in ("yes", "no") or any(
            r[c].strip() not in {str(i) for i in range(n + 1)} for c, n in COLUMNS.items()
        ):
            raise ValueError(f"missing or invalid scores for ID {r['id']}")
        totals[model].append((sum(int(r[c]) for c in COLUMNS), decision == "yes"))
    for model, scores in totals.items():
        print(
            model,
            "approved",
            sum(ok for _, ok in scores),
            "of",
            len(scores),
            "mean score out of 7",
            round(sum(x for x, _ in scores) / len(scores), 2),
        )


if __name__ == "__main__":
    main()
