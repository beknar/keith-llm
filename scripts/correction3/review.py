"""Keep the human review sheet and answer key separate from the model metrics."""

import csv
import json
import random
from pathlib import Path

ROOT = Path("checkpoints/correction3")


def review():
    items = []
    for label in ("direct", "teacher", "authored", "curriculum"):
        results = json.loads((ROOT / label / "benchmark/greedy.json").read_text())["results"]
        for r in results:
            if r["reference"] is None:
                items.append((label, r))
    if len(items) != 48:
        raise ValueError("incomplete review set")
    random.Random(41722).shuffle(items)
    with (ROOT / "creative-review.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "prompt",
                "answer",
                "goal_0_1",
                "choice_0_1",
                "consequence_0_1",
                "coherence_0_2",
                "originality_0_2",
                "notes",
            ]
        )
        for i, (_, r) in enumerate(items):
            value = r["answer"]
            if value.lstrip().startswith(("=", "+", "-", "@")):
                value = "'" + value
            w.writerow([i, r["prompt"], value, "", "", "", "", "", ""])
    (ROOT / "creative-key.json").write_text(json.dumps([(k, r["index"]) for k, r in items]))


if __name__ == "__main__":
    review()
