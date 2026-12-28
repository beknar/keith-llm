"""Verify reviewed spans in original documents and identify repeated evidence."""

import json
from collections import defaultdict

from score_reviewed import BASE, DATA, fingerprint

from keith_llm.retrieval import POOL


def main():
    if fingerprint(DATA) != BASE:
        raise ValueError("review changed")
    rows = list(map(json.loads, DATA.open()))
    groups = defaultdict(list)
    for r in rows:
        groups[r["system"]].append(r)
    found = defaultdict(list)
    with (POOL / "train.jsonl").open() as f:
        for doc in map(json.loads, f):
            for r in groups[doc["system"]]:
                offset = doc["text"].find(r["evidence"])
                if offset >= 0:
                    found[r["index"]].append(
                        dict(document=doc["id"], group=doc["source_group"], offset=offset)
                    )
    for r in rows:
        if r["expected"] not in r["evidence"] or not any(
            h["document"] == r["source"] for h in found[r["index"]]
        ):
            raise ValueError(f"unverified reference {r['index']}")
    print("verified", len(found), "multiple documents", sum(len(v) > 1 for v in found.values()))
    DATA.with_name("reviewed-v2-sources.json").write_text(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
