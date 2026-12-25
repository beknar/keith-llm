"""Score retrieval independently of generation and export a private review sheet."""

import csv
import json
from collections import Counter
from pathlib import Path

from retrieve import FROZEN, fingerprint, read

from keith_llm.retrieval import connect, search


def main():
    path = Path(__file__).with_name("questions.json")
    if (
        fingerprint(path) != "e54633ff5712cbd912fe8ce356d928913aa8551e170377e02f999d7810eb09c8"
        or fingerprint(FROZEN) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc"
    ):
        raise ValueError("questions changed")
    db = connect()
    rows = read(FROZEN)
    directory = FROZEN.parent
    review = directory / "review.csv"
    questions = json.loads(path.read_text())
    if not review.exists():
        # The sheet contains private source excerpts.
        with review.open("x") as f:
            review.chmod(0o600)
            writer = csv.writer(f)
            writer.writerow(
                [
                    "index",
                    "system",
                    "question",
                    "sentence",
                    "quantity",
                    "document",
                    "decision",
                    "notes",
                ]
            )
            for key, q in questions.items():
                r = rows[int(key)]
                writer.writerow(
                    [key, r["system"], q, r["sentence"], r["value"], r["source"], "", ""]
                )
    counts = Counter()
    results = []
    for key, q in questions.items():
        r = rows[int(key)]
        for mode in ("strict", "relaxed"):
            hits = search(db, r["system"], q, relaxed=mode == "relaxed")
            rank = next(
                (
                    i
                    for i, h in enumerate(hits, 1)
                    if h["id"] == r["source"] and r["sentence"] in h["text"]
                ),
                None,
            )
            counts[mode + "_top1"] += int(rank == 1)
            counts[mode + "_top4"] += int(rank is not None)
            counts[mode + "_returned"] += int(bool(hits))
            results.append(
                dict(
                    index=int(key), mode=mode, rank=rank, hits=[(h["id"], h["start"]) for h in hits]
                )
            )
        print(key, counts, flush=True)
    db.close()
    (directory / "recall.json").write_text(
        json.dumps(dict(counts=counts, results=results), indent=2)
    )


if __name__ == "__main__":
    main()
