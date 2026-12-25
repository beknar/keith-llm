"""Verify citations directly from the original training pool, without the search index."""

import json
from collections import defaultdict
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.retrieval import POOL
from keith_llm.sft.balanced import read


def verify():
    query_path = Path("data/correction3/lookup.jsonl")
    rows = read(query_path)
    expected = defaultdict(list)
    for arm in ("authored", "curriculum", "evidence"):
        d = Path("checkpoints/correction3") / arm
        evaluation = json.loads((d / "evaluation.json").read_text())
        lookup = json.loads((d / "lookup.json").read_text())
        if (
            lookup["questions"] != fingerprint(query_path)
            or lookup["ckpt"] != evaluation["checkpoint"]
        ):
            raise ValueError("identity mismatch")
        for i, (r, record) in enumerate(zip(rows, lookup["results"], strict=True)):
            if record["index"] != i:
                raise ValueError("question mismatch")
            hit = record["assisted"]
            if "id" in hit:
                expected[hit["id"]].append((r, hit))
    n = 0
    with (POOL / "train.jsonl").open() as f:
        for doc in map(json.loads, f):
            for row, hit in expected.pop(doc["id"], []):
                start = hit["offset"] - row["query"].index("___")
                if (
                    doc["source"] != hit["source"]
                    or doc["system"] != row["system"]
                    or not doc["text"].startswith(row["query"].replace("___", hit["answer"]), start)
                ):
                    raise ValueError("citation mismatch")
                n += 1
    if expected or not n:
        raise ValueError("missing citations")
    print("verified citations", n)


if __name__ == "__main__":
    verify()
