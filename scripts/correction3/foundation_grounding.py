"""Run the frozen paired and retrieval diagnostics on the local candidate."""

import json

from foundation import OUT, reply, save, verify
from paired import compare_pairs, pairs
from ranking import compare_ranking
from score_reviewed import BASE, DATA, cited_answer, fingerprint


def main():
    verify()
    OUT.mkdir(mode=0o700, exist_ok=True)
    if fingerprint(DATA) != BASE:
        raise ValueError("review changed")
    if not (OUT / "ranking-v2.json").exists():
        report = compare_ranking(reply)
        save("ranking-v2.json", report)
        print(report["counts"], flush=True)
    if not (OUT / "supplied.json").exists():
        rows = []
        for r in map(json.loads, DATA.open()):
            hit = dict(
                id=r["source"],
                source="reviewed-v2",
                system=r["system"],
                text=r["evidence"],
                start=0,
            )
            got = cited_answer([hit], r["question"], reply)
            rows.append(
                dict(
                    index=r["index"],
                    hit=got,
                    correct=got["answer"] == r["expected"] and got.get("id") == r["source"],
                )
            )
        save("supplied.json", dict(data=BASE, rows=rows, correct=sum(r["correct"] for r in rows)))
    if not (OUT / "pairs.json").exists():
        report = compare_pairs(list(pairs()), reply, OUT.parent / "evidence/pairs.json")
        save("pairs.json", report)
        print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
